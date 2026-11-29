"""The fetcher runs over any transport, not only the HTTP one.

The transport covers the server's own outbound retrieval. These tests replace it with a stub
that knows nothing about httpx, so extraction, metadata assembly and the typed statuses stay
independent of the client, and the classifier can be exercised without a network.
"""
import pytest

from app.models.source_fetch_models import SourceFetchStatus
from app.repositories.fetching.transport import (
    TransportFailure,
    TransportResponse,
)
from app.repositories.fetching.web_source_fetcher import WebSourceFetcher

PAGE = b"""<html lang="en"><head><title>A page from elsewhere</title>
<meta name="author" content="A. Writer"></head>
<body><article><p>Text that arrives over an arbitrary wire.</p></article></body></html>"""


class StubTransport:
    """A transport that returns canned responses and records what was asked for."""

    def __init__(self, responses: dict[str, TransportResponse]):
        self.responses = responses
        self.requested: list[str] = []

    async def get(self, url: str) -> TransportResponse:
        self.requested.append(url)
        return self.responses.get(url, TransportResponse(url=url, status_code=404))


def _html(url: str) -> TransportResponse:
    return TransportResponse(
        url=url, status_code=200, content_type="text/html", charset="utf-8", body=PAGE,
    )


def _fetcher(responses: dict[str, TransportResponse]) -> tuple[WebSourceFetcher, StubTransport]:
    transport = StubTransport(responses)
    return WebSourceFetcher(transport=transport, respect_robots=False), transport


async def test_a_non_http_transport_produces_the_same_result_shape():
    fetcher, transport = _fetcher({"https://elsewhere.test/a": _html("https://elsewhere.test/a")})

    result = await fetcher.fetch("https://elsewhere.test/a")

    assert transport.requested == ["https://elsewhere.test/a"]
    assert result.status is SourceFetchStatus.FETCHED
    assert result.text == "Text that arrives over an arbitrary wire."
    assert result.metadata.title == "A page from elsewhere"
    assert result.metadata.author == "A. Writer"
    assert result.metadata.content_type == "text/html"


@pytest.mark.parametrize("failure,expected", [
    (TransportFailure.NETWORK_ERROR, SourceFetchStatus.NETWORK_ERROR),
    (TransportFailure.TIMEOUT, SourceFetchStatus.TIMEOUT),
    (TransportFailure.TOO_MANY_REDIRECTS, SourceFetchStatus.TOO_MANY_REDIRECTS),
    (TransportFailure.BLOCKED_ADDRESS, SourceFetchStatus.BLOCKED_ADDRESS),
])
async def test_transport_failures_map_to_typed_statuses(failure, expected):
    fetcher, _ = _fetcher({
        "https://elsewhere.test/a": TransportResponse(
            url="https://elsewhere.test/a", failure=failure, detail="stub reason",
        ),
    })

    result = await fetcher.fetch("https://elsewhere.test/a")

    assert result.status is expected
    assert result.detail == "stub reason"
    assert result.text is None


async def test_robots_also_travels_through_the_substituted_transport():
    transport = StubTransport({
        "https://elsewhere.test/robots.txt": TransportResponse(
            url="https://elsewhere.test/robots.txt", status_code=200,
            content_type="text/plain", charset="utf-8",
            body=b"User-agent: *\nDisallow: /private\n",
        ),
        "https://elsewhere.test/private": _html("https://elsewhere.test/private"),
    })
    fetcher = WebSourceFetcher(transport=transport)

    result = await fetcher.fetch("https://elsewhere.test/private")

    assert result.status is SourceFetchStatus.BLOCKED_BY_ROBOTS
    assert transport.requested == ["https://elsewhere.test/robots.txt"]


async def test_a_truncating_transport_reports_a_large_body():
    fetcher, _ = _fetcher({
        "https://elsewhere.test/big": TransportResponse(
            url="https://elsewhere.test/big", status_code=200,
            content_type="text/html", body=PAGE[:20], body_truncated=True,
        ),
    })

    result = await fetcher.fetch("https://elsewhere.test/big")

    assert result.status is SourceFetchStatus.RESPONSE_TOO_LARGE
