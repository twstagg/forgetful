"""Turn a page into readable text and metadata, whether this server fetched it or not.

Two inputs, one classifier. ``WebSourceFetcher`` retrieves a URL and hands the bytes to the
interpretation below. ``capture_supplied`` takes bytes a caller already has, which is the
right input for a page that only makes sense after a browser has run it: the caller renders
it and posts it, and the server never requests the URL. Both produce the same
``SourceFetchResult``, the same statuses and the same extraction, and both record in
``metadata.retrieved_via`` which of the two happened.

The transport is a seam for the outbound half only. This module decides what a response
*means*: whether the bytes are HTML, whether the page is a paywall or a challenge page, and
what text and metadata can be extracted. ``HttpPageTransport`` decides how bytes travel.
Ordinary failures come back as a status in the result rather than as an exception, so a
caller working through a batch of URLs keeps the rest of the batch.

Politeness rules applied here:

- robots.txt is consulted before the page is requested, using the configured product
  token, and matched with RFC 9309 semantics rather than ``urllib.robotparser``'s
  substring test. When robots.txt says 401 or 403 the path is refused; when it says 404 or
  another 4xx it is treated as absent and the page is fetched; when it says 5xx or cannot
  be reached the result reports ``blocked_by_robots`` with the reason, because RFC 9309
  asks a crawler to assume disallow and the caller can retry rather than lose the page
  silently.
- The request carries an identifying user agent and an ``Accept`` header that asks for HTML.
- A wall-clock timeout applies to the whole request, including the body read.
- The body is streamed and abandoned once it exceeds the configured byte cap.
- Redirects are followed but capped, and the final URL is reported.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from app.config.settings import settings
from app.models.source_fetch_models import (
    SourceFetchResult,
    SourceFetchStatus,
    SourceMetadata,
)
from app.repositories.fetching.html_extraction import extract
from app.repositories.fetching.http_transport import HttpPageTransport
from app.repositories.fetching.robots import RobotsRules, parse_robots, product_token
from app.repositories.fetching.transport import (
    PageTransport,
    TransportFailure,
    TransportResponse,
)

HTML_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml"})
PLAIN_TEXT_MEDIA_TYPES = frozenset({"text/plain"})

# Statuses that mean the server refused to serve the document itself.
PAYWALL_STATUSES = frozenset({401, 402})
BOT_WALL_STATUSES = frozenset({403, 429, 503})

# Markers are matched against the extracted text, not the raw markup, and a match only
# counts when the page is short or the marker also appears in the title. A long article that
# merely discusses paywalls or bot checks must not be mistaken for one. Both lists are
# heuristics, which is why the outcome is a countable status rather than a silent skip.
PAYWALL_MARKERS = (
    "subscribe to continue reading",
    "to continue reading, subscribe",
    "this article is for subscribers",
    "already a subscriber? log in",
    "start your free trial to continue",
    "subscribers only. ",
    "become a member to read",
)
BOT_WALL_MARKERS = (
    "enable javascript and cookies to continue",
    "checking your browser before accessing",
    "verify you are a human",
    "unusual traffic from your computer",
    "please complete the security check",
    "just a moment...",
)
# Below this length a page is mostly the block message rather than an article around it.
_MAX_BLOCK_PAGE_CHARS = 2000

_CHUNK_SIZE = 65_536


@dataclass(frozen=True)
class _RobotsDecision:
    """A cached robots.txt outcome. ``rules`` is None when the path is allowed."""

    rules: RobotsRules | None
    reason: str | None
    unreachable: bool = False
    failure: TransportFailure | None = None


_DENY_ALL = RobotsRules(((False, "/"),))


class WebSourceFetcher:
    """Fetches web pages over HTTP and extracts readable text."""

    def __init__(
        self,
        transport: PageTransport | None = None,
        user_agent: str | None = None,
        respect_robots: bool | None = None,
        robots_cache_seconds: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        """Configure one fetcher.

        Args:
            transport: Where the bytes come from. Defaults to HTTP.
            user_agent: Identifying user agent, used for the request and for robots.txt.
            respect_robots: When false, skip the robots.txt check entirely.
            robots_cache_seconds: How long parsed robots.txt rules are reused per origin.
            monotonic: Clock used for the robots.txt cache. Tests inject a fake clock.
        """
        self.transport = transport or HttpPageTransport(user_agent=user_agent)
        self.user_agent = user_agent or settings.SOURCE_FETCH_USER_AGENT
        self.respect_robots = (
            respect_robots if respect_robots is not None else settings.SOURCE_FETCH_RESPECT_ROBOTS
        )
        self.robots_cache_seconds = (
            robots_cache_seconds
            if robots_cache_seconds is not None
            else settings.SOURCE_FETCH_ROBOTS_CACHE_SECONDS
        )
        self._monotonic = monotonic
        self._robots_cache: dict[str, tuple[_RobotsDecision, float]] = {}

    async def fetch(self, url: str) -> SourceFetchResult:
        """Fetch one URL and extract its readable content. See the protocol for the contract."""
        requested = url.strip()
        metadata = SourceMetadata(requested_url=requested)
        parsed = urlsplit(requested)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return SourceFetchResult(
                status=SourceFetchStatus.INVALID_URL,
                metadata=metadata,
                detail="URL must be absolute and use http or https",
            )

        if self.respect_robots:
            permission = await self._robots_allows(requested)
            if permission.unreachable:
                return SourceFetchResult(
                    status=_failure_status(permission.failure or TransportFailure.NETWORK_ERROR),
                    metadata=metadata,
                    detail=permission.reason,
                )
            if permission.rules is not None:
                return SourceFetchResult(
                    status=SourceFetchStatus.BLOCKED_BY_ROBOTS,
                    metadata=metadata,
                    detail=permission.reason,
                )

        response = await self.transport.get(requested)
        if response.failure is not None:
            return SourceFetchResult(
                status=_failure_status(response.failure),
                metadata=metadata,
                detail=response.detail,
            )
        return interpret_response(response, metadata)

    async def _robots_allows(self, url: str) -> _RobotsDecision:
        parsed = urlsplit(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        decision = await self._robots_decision(origin)
        if decision.rules is None:
            return decision
        if decision.rules.allows(parsed.path or "/"):
            return _RobotsDecision(rules=None, reason=None)
        return _RobotsDecision(
            rules=decision.rules,
            reason=decision.reason or "disallow rule matched",
            unreachable=decision.unreachable,
            failure=decision.failure,
        )

    async def _robots_decision(self, origin: str) -> _RobotsDecision:
        cached = self._robots_cache.get(origin)
        now = self._monotonic()
        if cached is not None and cached[1] > now:
            return cached[0]

        decision = _RobotsDecision(rules=None, reason=None)
        response = await self.transport.get(f"{origin}/robots.txt")
        if response.failure is not None:
            if response.failure is TransportFailure.BLOCKED_ADDRESS:
                # The page itself would be refused for the same reason; say that rather
                # than blaming robots.txt.
                decision = _RobotsDecision(
                    rules=_DENY_ALL,
                    reason=f"address refused: {response.detail}",
                    unreachable=True,
                    failure=TransportFailure.BLOCKED_ADDRESS,
                )
            else:
                decision = _RobotsDecision(
                    rules=_DENY_ALL,
                    reason=f"robots.txt unreachable ({response.detail})",
                    unreachable=True,
                    failure=response.failure,
                )
        elif response.status_code in {401, 403}:
            decision = _RobotsDecision(
                rules=_DENY_ALL,
                reason=f"robots.txt returned {response.status_code}",
            )
        elif response.status_code is not None and response.status_code >= 500:
            decision = _RobotsDecision(
                rules=_DENY_ALL,
                reason=(
                    f"robots.txt returned {response.status_code}; RFC 9309 asks a crawler "
                    "to assume disallow while the server is failing"
                ),
            )
        elif response.status_code is not None and response.status_code < 400:
            decision = _RobotsDecision(
                rules=parse_robots(
                    response.body.decode(response.charset or "utf-8", errors="replace"),
                    product_token(self.user_agent),
                ),
                reason=None,
            )
        # Other 4xx: robots.txt is absent, which means no restrictions.

        self._robots_cache[origin] = (decision, now + self.robots_cache_seconds)
        return decision


def _is_textual(media_type: str | None) -> bool:
    if media_type is None:
        # A missing Content-Type is common on hand-rolled servers; try HTML rather than
        # discarding the page, and let extraction report emptiness if it is binary.
        return True
    return media_type in HTML_MEDIA_TYPES or media_type in PLAIN_TEXT_MEDIA_TYPES


def _status_failure(code: int | None) -> SourceFetchStatus | None:
    if code is None:
        return None
    if code in PAYWALL_STATUSES:
        return SourceFetchStatus.PAYWALL
    if code in BOT_WALL_STATUSES:
        return SourceFetchStatus.BOT_WALL
    if code >= 400:
        return SourceFetchStatus.HTTP_ERROR
    return None


def _failure_status(failure: TransportFailure) -> SourceFetchStatus:
    """Map a transport failure to the status the caller sees."""
    return {
        TransportFailure.NETWORK_ERROR: SourceFetchStatus.NETWORK_ERROR,
        TransportFailure.TIMEOUT: SourceFetchStatus.TIMEOUT,
        TransportFailure.TOO_MANY_REDIRECTS: SourceFetchStatus.TOO_MANY_REDIRECTS,
        TransportFailure.BLOCKED_ADDRESS: SourceFetchStatus.BLOCKED_ADDRESS,
    }[failure]


def _block_page(page) -> tuple[SourceFetchStatus | None, str | None]:
    """Classify a block page from extracted text, or return (None, None)."""
    text = (page.text or "").lower()
    if not text:
        return None, None
    title = (page.title or "").lower()
    short = len(text) < _MAX_BLOCK_PAGE_CHARS
    for status, markers in (
        (SourceFetchStatus.BOT_WALL, BOT_WALL_MARKERS),
        (SourceFetchStatus.PAYWALL, PAYWALL_MARKERS),
    ):
        for marker in markers:
            in_title = marker in title
            if marker in text and (short or in_title):
                return status, marker
    return None, None


def interpret_response(
    response: TransportResponse, metadata: SourceMetadata,
) -> SourceFetchResult:
    metadata.final_url = response.url
    metadata.status_code = response.status_code
    metadata.content_type = response.content_type

    failure = _status_failure(response.status_code)
    if failure is not None:
        return SourceFetchResult(
            status=failure, metadata=metadata, detail=f"HTTP {response.status_code}",
        )

    if response.body_truncated:
        return SourceFetchResult(
            status=SourceFetchStatus.RESPONSE_TOO_LARGE,
            metadata=metadata,
            detail="body exceeded the configured byte cap",
        )

    if not _is_textual(response.content_type):
        return SourceFetchResult(
            status=SourceFetchStatus.UNSUPPORTED_CONTENT_TYPE,
            metadata=metadata,
            detail=f"content type {response.content_type!r} is not HTML or plain text",
        )

    raw = response.body.decode(response.charset or "utf-8", errors="replace")
    if (response.content_type or "") in PLAIN_TEXT_MEDIA_TYPES:
        text = raw.strip()
        if not text:
            return SourceFetchResult(
                status=SourceFetchStatus.EXTRACTION_EMPTY, metadata=metadata,
                detail="plain-text body was empty",
            )
        return SourceFetchResult(
            status=SourceFetchStatus.FETCHED, metadata=metadata, text=text,
        )

    page = extract(raw)
    metadata.title = page.title
    metadata.author = page.author
    metadata.published_at = page.published_at
    metadata.site_name = page.site_name
    metadata.language = page.language

    # A challenge or paywall page can be served with 200, so the extracted text is
    # inspected as well, restricted to pages that are mostly the block message.
    block_status, marker = _block_page(page)
    if block_status is not None:
        return SourceFetchResult(
            status=block_status,
            metadata=metadata,
            detail=f"served page is a block page: marker {marker!r}",
        )

    if not page.text.strip():
        return SourceFetchResult(
            status=SourceFetchStatus.EXTRACTION_EMPTY,
            metadata=metadata,
            detail="HTML parsed but no readable text was found",
        )

    return SourceFetchResult(
        status=SourceFetchStatus.FETCHED, metadata=metadata, text=page.text,
    )



@dataclass(frozen=True)
class SuppliedPage:
    """A page a caller already rendered or fetched, handed over as bytes.

    Use this when the server should not request the URL: a page behind a script-rendered
    front end, a page that needs the caller's network position, or content the caller is
    authorised to read and the server is not. The server extracts text and metadata from
    these bytes exactly as it would from a response it fetched itself.
    """

    source_url: str
    body: str | bytes
    content_type: str | None = "text/html"
    charset: str | None = None
    final_url: str | None = None
    status_code: int | None = None


def capture_supplied(page: SuppliedPage) -> SourceFetchResult:
    """Extract text and metadata from content a caller supplied. Never fetches.

    Args:
        page: The content, the URL it belongs to, and whatever the caller knows about the
            response it came from

    Returns:
        The same result shape a fetch produces, with ``metadata.retrieved_via`` set to
        ``client_supply``. Every typed status still applies: a challenge page or a
        non-HTML body is reported rather than stored as if it were the article.
    """
    requested = page.source_url.strip()
    metadata = SourceMetadata(requested_url=requested, retrieved_via="client_supply")
    parsed = urlsplit(requested)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return SourceFetchResult(
            status=SourceFetchStatus.INVALID_URL,
            metadata=metadata,
            detail="URL must be absolute and use http or https",
        )

    if isinstance(page.body, str):
        body = page.body.encode(page.charset or "utf-8")
    else:
        body = page.body
    response = TransportResponse(
        url=(page.final_url or requested).strip(),
        status_code=page.status_code,
        content_type=_normalise_media_type(page.content_type),
        charset=page.charset,
        body=body,
    )
    return interpret_response(response, metadata)


def _normalise_media_type(value: str | None) -> str | None:
    if not value:
        return None
    return value.split(";", 1)[0].strip().lower() or None


async def fetch_source(url: str, **kwargs) -> SourceFetchResult:
    """Convenience wrapper for one-off fetches."""
    return await WebSourceFetcher(**kwargs).fetch(url)


__all__ = ["WebSourceFetcher", "fetch_source"]
