"""Adapter tests for fetching a page: one test per outcome.

Every request goes through an httpx MockTransport, so the suite is deterministic and makes
no network calls. The live-web behaviour is checked separately by hand, not here.
"""
import httpx
import pytest

from app.models.source_fetch_models import SourceFetchStatus
from app.repositories.fetching.http_transport import HttpPageTransport
from app.repositories.fetching.web_source_fetcher import WebSourceFetcher

PAGE = b"""<html lang="en"><head><title>Fetched page</title>
<meta name="author" content="A. Writer"></head>
<body><nav>menu</nav><article><p>Body text that survived extraction.</p></article></body></html>"""


def _html_response(body: bytes = PAGE, status: int = 200, headers: dict | None = None):
    return httpx.Response(
        status,
        headers={"content-type": "text/html; charset=utf-8", **(headers or {})},
        content=body,
    )


PUBLIC_ADDRESS = ["93.184.216.34"]


async def _resolve_public(host: str) -> list[str]:
    """Test hosts resolve to a public address unless a test overrides the resolver."""
    return PUBLIC_ADDRESS


def make_fetcher(recorder, *, resolver=None, **kwargs) -> WebSourceFetcher:
    """Build a fetcher over an httpx mock, with DNS kept out of the suite.

    Arguments the transport owns are split out here so each test reads as the single thing
    it is checking.
    """
    transport_keys = (
        "user_agent", "timeout_seconds", "max_bytes", "max_redirects",
        "allow_private_addresses",
    )
    transport_kwargs = {key: kwargs.pop(key) for key in transport_keys if key in kwargs}
    transport = HttpPageTransport(
        transport=recorder.transport if recorder is not None else None,
        resolver=resolver or _resolve_public,
        **transport_kwargs,
    )
    return WebSourceFetcher(transport=transport, **kwargs)


def _recorder(handler) -> "Recorder":
    return Recorder({}, default=handler)


class Recorder:
    """Mock transport that records requests and answers from a table."""

    def __init__(self, routes: dict[str, object], default=None):
        self.routes = routes
        self.default = default
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(str(request.url))
        handler = self.routes.get(request.url.path) or self.default
        if handler is None:
            return httpx.Response(404)
        if isinstance(handler, Exception):
            raise handler
        if callable(handler):
            return handler(request)
        return handler

    @property
    def transport(self):
        return httpx.MockTransport(self)


async def test_fetch_returns_text_and_metadata():
    recorder = Recorder({"/page": _html_response()}, default=httpx.Response(404))
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.FETCHED
    assert result.text == "Body text that survived extraction."
    assert result.metadata.title == "Fetched page"
    assert result.metadata.author == "A. Writer"
    assert result.metadata.content_type == "text/html"
    assert result.metadata.final_url == "https://example.test/page"
    assert result.metadata.status_code == 200
    assert result.metadata.requested_url == "https://example.test/page"


async def test_identifying_user_agent_and_accept_header_are_sent():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return _html_response()

    fetcher = make_fetcher(_recorder(handler), user_agent="test-agent/9")
    await fetcher.fetch("https://example.test/page")

    assert seen["user-agent"] == "test-agent/9"
    assert "text/html" in seen["accept"]


async def test_redirects_are_followed_and_final_url_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        return _html_response()

    fetcher = make_fetcher(_recorder(handler))

    result = await fetcher.fetch("https://example.test/old")

    assert result.status is SourceFetchStatus.FETCHED
    assert result.metadata.requested_url == "https://example.test/old"
    assert result.metadata.final_url == "https://example.test/new"


async def test_redirect_loop_is_capped():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": request.url.path})

    fetcher = make_fetcher(_recorder(handler), max_redirects=2)

    result = await fetcher.fetch("https://example.test/loop")

    assert result.status is SourceFetchStatus.TOO_MANY_REDIRECTS


async def test_plain_text_is_returned_as_is():
    recorder = Recorder(
        {"/notes.txt": httpx.Response(
            200, headers={"content-type": "text/plain; charset=utf-8"},
            content=b"line one\nline two\n")},
    )
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/notes.txt")

    assert result.status is SourceFetchStatus.FETCHED
    assert result.text == "line one\nline two"
    assert result.metadata.content_type == "text/plain"


async def test_non_html_response_is_reported_not_parsed():
    recorder = Recorder(
        {"/paper.pdf": httpx.Response(
            200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.7 ...")},
    )
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/paper.pdf")

    assert result.status is SourceFetchStatus.UNSUPPORTED_CONTENT_TYPE
    assert result.text is None
    assert result.metadata.content_type == "application/pdf"
    assert result.metadata.status_code == 200


@pytest.mark.parametrize("code,expected", [
    (404, SourceFetchStatus.HTTP_ERROR),
    (410, SourceFetchStatus.HTTP_ERROR),
    (500, SourceFetchStatus.HTTP_ERROR),
    (401, SourceFetchStatus.PAYWALL),
    (402, SourceFetchStatus.PAYWALL),
    (403, SourceFetchStatus.BOT_WALL),
    (429, SourceFetchStatus.BOT_WALL),
    (503, SourceFetchStatus.BOT_WALL),
])
async def test_status_codes_map_to_typed_outcomes(code, expected):
    recorder = Recorder({"/page": httpx.Response(code, content=b"nope")})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is expected
    assert result.text is None
    assert result.metadata.status_code == code


async def test_challenge_page_served_with_200_is_a_bot_wall():
    body = b"<html><body><h1>Just a moment...</h1><p>Checking your browser.</p></body></html>"
    recorder = Recorder({"/page": _html_response(body)})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.BOT_WALL
    assert result.text is None


async def test_paywall_marker_in_body_is_a_paywall():
    body = b"<html><body><p>Subscribe to continue reading this article.</p></body></html>"
    recorder = Recorder({"/page": _html_response(body)})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.PAYWALL


async def test_html_without_readable_text_is_reported():
    recorder = Recorder({"/app": _html_response(b"<html><body><div id='root'></div></body></html>")})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/app")

    assert result.status is SourceFetchStatus.EXTRACTION_EMPTY
    assert result.text is None


async def test_network_error_is_a_result_not_an_exception():
    recorder = Recorder({"/page": httpx.ConnectError("connection refused")})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.NETWORK_ERROR
    assert "ConnectError" in (result.detail or "")


async def test_timeout_is_reported_as_timeout():
    recorder = Recorder({"/slow": httpx.ReadTimeout("too slow")})
    fetcher = make_fetcher(recorder, timeout_seconds=0.5)

    result = await fetcher.fetch("https://example.test/slow")

    assert result.status is SourceFetchStatus.TIMEOUT
    assert "0.5s" in (result.detail or "")


async def test_size_cap_abandons_a_large_body():
    big = b"<html><body><p>" + b"x" * 5000 + b"</p></body></html>"
    recorder = Recorder({"/big": _html_response(big)})
    fetcher = make_fetcher(recorder, max_bytes=1000)

    result = await fetcher.fetch("https://example.test/big")

    assert result.status is SourceFetchStatus.RESPONSE_TOO_LARGE
    assert result.text is None


async def test_robots_disallow_prevents_the_page_request():
    def robots(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")

    recorder = Recorder({"/robots.txt": robots, "/private": _html_response()})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/private")

    assert result.status is SourceFetchStatus.BLOCKED_BY_ROBOTS
    assert result.metadata.status_code is None
    assert "https://example.test/private" not in recorder.calls
    assert recorder.calls == ["https://example.test/robots.txt"]


async def test_robots_can_be_ignored_by_configuration():
    recorder = Recorder(
        {"/robots.txt": httpx.Response(200, text="User-agent: *\nDisallow: /private\n"),
         "/private": _html_response()},
    )
    fetcher = make_fetcher(recorder, respect_robots=False)

    result = await fetcher.fetch("https://example.test/private")

    assert result.status is SourceFetchStatus.FETCHED
    assert "https://example.test/robots.txt" not in recorder.calls


async def test_missing_robots_txt_is_permission():
    recorder = Recorder({"/page": _html_response()}, default=httpx.Response(404))
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.FETCHED


async def test_robots_is_cached_per_origin():
    recorder = Recorder({"/robots.txt": httpx.Response(404)}, default=_html_response())
    fetcher = make_fetcher(recorder)

    await fetcher.fetch("https://example.test/one")
    await fetcher.fetch("https://example.test/two")

    assert recorder.calls.count("https://example.test/robots.txt") == 1


async def test_robots_cache_expires():
    now = [0.0]
    recorder = Recorder({"/robots.txt": httpx.Response(404)}, default=_html_response())
    fetcher = make_fetcher(
        recorder, robots_cache_seconds=60, monotonic=lambda: now[0],
    )

    await fetcher.fetch("https://example.test/one")
    now[0] = 61.0
    await fetcher.fetch("https://example.test/two")

    assert recorder.calls.count("https://example.test/robots.txt") == 2


@pytest.mark.parametrize("url", ["", "example.com/page", "ftp://example.test/x", "file:///etc/passwd"])
async def test_invalid_url_is_reported_without_any_request(url):
    recorder = Recorder({})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch(url)

    assert result.status is SourceFetchStatus.INVALID_URL
    assert recorder.calls == []


async def test_declared_charset_is_honoured():
    body = "<html><body><p>na\u00efve M\u00fcller</p></body></html>".encode("iso-8859-1")
    recorder = Recorder({"/page": httpx.Response(
        200, headers={"content-type": "text/html; charset=iso-8859-1"}, content=body)})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.FETCHED
    assert "naïve" in (result.text or "")
    assert "Müller" in (result.text or "")


@pytest.mark.parametrize("robots_status,fetches", [
    (404, True),
    (410, True),
    (401, False),
    (403, False),
    (500, False),
    (503, False),
])
async def test_robots_status_decides_whether_the_page_is_requested(robots_status, fetches):
    recorder = Recorder(
        {"/robots.txt": httpx.Response(robots_status, text=""),
         "/page": _html_response()},
    )
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://example.test/page")

    if fetches:
        assert result.status is SourceFetchStatus.FETCHED
    else:
        assert result.status is SourceFetchStatus.BLOCKED_BY_ROBOTS
        assert str(robots_status) in (result.detail or "")


async def test_specific_robots_group_does_not_catch_a_similar_agent_name():
    """A host blocking ``Fetch`` must not block ``forgetful-source-fetcher``."""
    recorder = Recorder(
        {"/robots.txt": httpx.Response(200, text="User-agent: Fetch\nDisallow: /\n"),
         "/page": _html_response()},
    )
    fetcher = make_fetcher(recorder, user_agent="forgetful-source-fetcher/1.0")

    result = await fetcher.fetch("https://example.test/page")

    assert result.status is SourceFetchStatus.FETCHED


async def test_unreachable_host_is_a_network_error_even_with_robots_enabled():
    recorder = Recorder({"/robots.txt": httpx.ConnectError("Name or service not known")})
    fetcher = make_fetcher(recorder)

    result = await fetcher.fetch("https://does-not-exist.invalid/page")

    assert result.status is SourceFetchStatus.NETWORK_ERROR
    assert "robots.txt unreachable" in (result.detail or "")


async def test_blocked_address_is_reported_as_such_not_as_robots():
    async def resolve_loopback(host: str) -> list[str]:
        return ["127.0.0.1"]

    recorder = Recorder({})
    transport = HttpPageTransport(
        transport=recorder.transport, resolver=resolve_loopback,
    )
    fetcher = WebSourceFetcher(transport=transport)

    result = await fetcher.fetch("http://127.0.0.1:8020/health")

    assert result.status is SourceFetchStatus.BLOCKED_ADDRESS
    assert "loopback" in (result.detail or "")
    assert recorder.calls == []
