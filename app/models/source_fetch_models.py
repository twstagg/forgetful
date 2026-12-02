"""Models for fetching a web page and extracting its readable content.

The types here describe one fetch attempt. Every attempt produces a result, including
the attempts that failed, because callers work through batches of URLs and a failure
for one URL must not discard the rest of the batch.
"""
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class SourceFetchStatus(StrEnum):
    """Outcome of a single fetch attempt."""

    FETCHED = "fetched"
    INVALID_URL = "invalid_url"
    BLOCKED_BY_ROBOTS = "blocked_by_robots"
    BLOCKED_ADDRESS = "blocked_address"
    NETWORK_ERROR = "network_error"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    RESPONSE_TOO_LARGE = "response_too_large"
    UNSUPPORTED_CONTENT_TYPE = "unsupported_content_type"
    EXTRACTION_EMPTY = "extraction_empty"
    PAYWALL = "paywall"
    BOT_WALL = "bot_wall"


class SourceMetadata(BaseModel):
    """What is known about the page, whether or not extraction succeeded.

    Every field except ``retrieved_at`` is optional. A page that returned a paywall still
    has a final URL, a status code and a content type, and those are worth keeping even
    though there is no text. A caller-supplied page may have no URL at all, in which case
    ``requested_url`` is null.
    """

    requested_url: str | None = Field(
        default=None,
        description="URL as supplied by the caller; null when the caller supplied content without one",
    )
    final_url: str | None = Field(
        default=None,
        description="URL after redirects, when a response was received",
    )
    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the content was obtained (UTC)",
    )
    retrieved_via: Literal["server_fetch", "client_supply"] = Field(
        default="server_fetch",
        description=(
            "Who did the network work: 'server_fetch' when this server requested the URL, "
            "'client_supply' when a caller rendered or fetched it and handed over the body"
        ),
    )
    status_code: int | None = Field(default=None, description="HTTP status code")
    content_type: str | None = Field(
        default=None,
        description="Media type from the Content-Type header, without parameters",
    )
    title: str | None = Field(default=None, description="Page title")
    author: str | None = Field(default=None, description="Author, when declared in the page")
    published_at: datetime | None = Field(
        default=None,
        description="Publication date when the page declares a parseable one",
    )
    site_name: str | None = Field(default=None, description="Site name, when declared")
    language: str | None = Field(default=None, description="Language tag, when declared")


class SourceFetchResult(BaseModel):
    """Result of one attempt: a typed status, the metadata, and text when present.

    ``text`` is only set when ``status`` is ``fetched``. ``detail`` carries a short
    machine-readable reason for a failure, such as the HTTP status or the exception type,
    so a caller can log or count failures without parsing prose.

    Guidance on the common statuses:

    - ``blocked_by_robots``: robots.txt for the origin disallowed this path for the
      configured user agent. Nothing was requested.
    - ``unsupported_content_type``: the response was not HTML or plain text, for example a
      PDF or an image. Use a format-specific reader instead.
    - ``paywall``: the response carried a paywall signal, an authentication demand or a
      payment-required status.
    - ``bot_wall``: the response was a challenge or block page rather than the content.
    - ``response_too_large``: the body exceeded the configured byte cap and was abandoned.
    - ``extraction_empty``: HTML was served but no readable text could be found. This is what
      a page whose content arrives by script looks like when the HTML is fetched without
      running it; a caller that rendered the page should supply the rendered body instead.
    - ``blocked_address``: the URL or a redirect pointed at loopback, link-local, private or
      reserved address space, and the transport refused to contact it.
    """

    status: SourceFetchStatus
    metadata: SourceMetadata
    text: str | None = Field(
        default=None,
        description="Extracted readable text, only when status is 'fetched'",
    )
    detail: str | None = Field(
        default=None,
        description="Short reason for the status, for logging and counting",
    )


@dataclass(frozen=True)
class SuppliedPage:
    """A page a caller already rendered or fetched, handed over as bytes.

    Use this when the server should not request the URL: a page behind a script-rendered
    front end, a page that needs the caller's network position, or content the caller is
    authorised to read and the server is not. The server extracts text and metadata from
    these bytes exactly as it would from a response it fetched itself.
    """

    body: str | bytes
    source_url: str | None = None
    content_type: str | None = "text/html"
    charset: str | None = None
    final_url: str | None = None
    status_code: int | None = None
