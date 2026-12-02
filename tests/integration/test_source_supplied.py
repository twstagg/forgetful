"""Content a caller supplies, extracted without the server fetching anything.

A caller that has already rendered a page posts the body. These tests pin that path: the
result shape is the one a fetch produces, the typed statuses still apply, and no transport
is consulted.
"""
import pytest

from app.models.source_fetch_models import SourceFetchStatus
from app.repositories.fetching import web_source_fetcher
from app.repositories.fetching.web_source_fetcher import (
    SuppliedPage,
    capture_supplied,
)

ARTICLE = """<html lang="en-GB"><head>
  <title>Rendered by the client</title>
  <meta property="og:title" content="A Page Only a Browser Could See">
  <meta name="author" content="A. Writer">
  <meta property="article:published_time" content="2024-05-06T07:08:09Z">
</head><body>
  <nav><a href="/">Home</a></nav>
  <article><h1>A Page Only a Browser Could See</h1>
  <p>The content arrived by script and the client rendered it.</p></article>
  <footer>Copyright nobody</footer>
</body></html>"""


def test_supplied_html_produces_the_same_result_shape_as_a_fetch():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/rendered",
        body=ARTICLE,
        content_type="text/html; charset=utf-8",
        final_url="https://example.test/rendered?after=redirect",
        status_code=200,
    ))

    assert result.status is SourceFetchStatus.FETCHED
    assert result.text == "A Page Only a Browser Could See\nThe content arrived by script and the client rendered it."
    assert result.metadata.title == "A Page Only a Browser Could See"
    assert result.metadata.author == "A. Writer"
    assert result.metadata.published_at is not None
    assert result.metadata.language == "en-GB"
    assert result.metadata.requested_url == "https://example.test/rendered"
    assert result.metadata.final_url == "https://example.test/rendered?after=redirect"
    assert result.metadata.status_code == 200
    assert result.metadata.content_type == "text/html"


def test_supplied_content_is_marked_as_supplied():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/a", body=ARTICLE,
    ))

    assert result.metadata.retrieved_via == "client_supply"


def test_a_fetch_is_marked_as_a_server_fetch():
    from app.repositories.fetching.transport import TransportResponse

    result = web_source_fetcher.interpret_response(
        TransportResponse(
            url="https://example.test/a", status_code=200,
            content_type="text/html", charset="utf-8", body=ARTICLE.encode(),
        ),
        web_source_fetcher.SourceMetadata(requested_url="https://example.test/a"),
    )

    assert result.metadata.retrieved_via == "server_fetch"


def test_supplied_plain_text_is_kept_as_text():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/notes.txt",
        body="line one\nline two\n",
        content_type="text/plain",
    ))

    assert result.status is SourceFetchStatus.FETCHED
    assert result.text == "line one\nline two"


def test_supplied_non_html_is_reported_not_stored():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/paper.pdf",
        body=b"%PDF-1.7",
        content_type="application/pdf",
    ))

    assert result.status is SourceFetchStatus.UNSUPPORTED_CONTENT_TYPE
    assert result.text is None


def test_a_supplied_challenge_page_is_reported():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/blocked",
        body="<html><body><h1>Just a moment...</h1>"
             "<p>Enable JavaScript and cookies to continue</p></body></html>",
    ))

    assert result.status is SourceFetchStatus.BOT_WALL


def test_supplied_html_without_prose_is_reported():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/app",
        body="<html><body><div id='root'></div></body></html>",
    ))

    assert result.status is SourceFetchStatus.EXTRACTION_EMPTY


@pytest.mark.parametrize("url", ["  ", "example.test/page", "ftp://example.test/x"])
def test_supplied_content_with_a_malformed_url_is_rejected(url):
    result = capture_supplied(SuppliedPage(source_url=url, body=ARTICLE))

    assert result.status is SourceFetchStatus.INVALID_URL


def test_supplied_content_without_any_url_is_accepted():
    result = capture_supplied(SuppliedPage(source_url=None, body=ARTICLE))

    assert result.status is SourceFetchStatus.FETCHED
    assert result.metadata.requested_url is None
    assert result.metadata.final_url is None
    assert result.metadata.title == "A Page Only a Browser Could See"
    assert result.text is not None and "arrived by script" in result.text


def test_supplied_bytes_are_decoded_with_the_declared_charset():
    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/page",
        body="<html><body><p>na\u00efve M\u00fcller</p></body></html>".encode("iso-8859-1"),
        content_type="text/html",
        charset="iso-8859-1",
    ))

    assert "naïve" in (result.text or "")
    assert "Müller" in (result.text or "")


def test_supplying_content_never_opens_a_socket(monkeypatch):
    """The guarantee: a caller with rendered text needs no outbound request at all.

    A socket is the last thing every HTTP client needs, so refusing to create one catches
    any client, not only the one this module happens to use.
    """
    import socket

    def refuse_socket(*_args, **_kwargs):
        raise AssertionError("capture_supplied must not open a network connection")

    monkeypatch.setattr(socket, "socket", refuse_socket)
    monkeypatch.setattr(socket, "create_connection", refuse_socket)
    monkeypatch.setattr(
        "app.repositories.fetching.http_transport.HttpPageTransport.get", refuse_socket,
    )

    result = capture_supplied(SuppliedPage(
        source_url="https://example.test/rendered", body=ARTICLE,
    ))

    assert result.status is SourceFetchStatus.FETCHED
    assert result.text
