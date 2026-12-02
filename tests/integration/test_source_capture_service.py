"""The supplied-content service: classify, then store through the document write path."""
import pytest
from pydantic import ValidationError

from app.config.settings import settings
from app.models.source_capture_models import SuppliedSourceRequest
from app.repositories.fetching.web_source_fetcher import capture_supplied
from app.services.document_service import DocumentService
from app.services.source_capture_service import SourceCaptureService

ARTICLE = """<html lang="en"><head><title>Declared Title</title>
<meta name="author" content="A. Writer"></head>
<body><article><p>The body the caller rendered.</p></article></body></html>"""


def request(**changes) -> SuppliedSourceRequest:
    return SuppliedSourceRequest(**({
        "url": "https://example.test/rendered",
        "body": ARTICLE,
    } | changes))


async def test_capture_stores_a_document_with_the_retrieval_method(document_store):
    repo, user_id, bus = document_store
    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=capture_supplied,
    )

    result, document, warnings = await service.capture(user_id, request())

    assert result.text == "The body the caller rendered."
    assert document is not None
    assert document.title == "Declared Title"
    assert document.content == "The body the caller rendered."
    assert document.source_url == "https://example.test/rendered"
    assert document.retrieved_via == "client_supply"
    assert warnings == []

    stored = await DocumentService(repo, event_bus=bus).get_document(user_id, document.id)
    assert stored.retrieved_via == "client_supply"
    assert stored.content == "The body the caller rendered."


async def test_caller_title_and_description_win_over_the_declared_ones(document_store):
    repo, user_id, bus = document_store
    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=capture_supplied,
    )

    _, document, _ = await service.capture(user_id, request(
        title="Caller title", description="Caller description", tags=["source"],
    ))

    assert document.title == "Caller title"
    assert document.description == "Caller description"
    assert document.tags == ["source"]


async def test_unusable_content_is_reported_and_not_stored(document_store):
    repo, user_id, bus = document_store
    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=capture_supplied,
    )

    result, document, warnings = await service.capture(user_id, request(
        body="<html><body><h1>Just a moment...</h1>"
             "<p>Enable JavaScript and cookies to continue</p></body></html>",
    ))

    assert result.status.value == "bot_wall"
    assert document is None
    assert warnings == []


async def test_a_body_over_the_declared_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "FILE_MAX_SIZE_BYTES", 100)

    with pytest.raises(ValidationError) as excinfo:
        request(body="x" * 101)

    assert "exceeds maximum" in str(excinfo.value)


async def test_extracted_text_over_the_document_limit_is_rejected(document_store):
    """The document write path keeps its own limit; the service does not bypass it."""
    repo, user_id, bus = document_store
    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=capture_supplied,
    )
    oversized = "<html><body><article><p>" + ("long " * 25_000) + "</p></article></body></html>"

    with pytest.raises(ValidationError) as excinfo:
        await service.capture(user_id, request(body=oversized))

    assert "content" in str(excinfo.value)


async def test_capture_without_a_url_stores_a_document_with_no_source_url(document_store):
    """The NIST case: captured bytes with no address still become a citable record."""
    repo, user_id, bus = document_store
    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=capture_supplied,
    )

    result, document, warnings = await service.capture(
        user_id, request(url=None, title="Scanned standard"),
    )

    assert result.status.value == "fetched"
    assert result.metadata.requested_url is None
    assert document is not None
    assert document.title == "Scanned standard"
    assert document.source_url is None
    assert document.retrieved_via == "client_supply"
    assert warnings == []

    stored = await DocumentService(repo, event_bus=bus).get_document(user_id, document.id)
    assert stored.source_url is None


async def test_capture_without_a_url_or_any_title_is_rejected(document_store):
    """Without a URL there is no fallback title; the document write fails loudly."""
    from pydantic import ValidationError

    repo, user_id, bus = document_store
    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=capture_supplied,
    )

    with pytest.raises(ValidationError):
        await service.capture(
            user_id,
            request(
                url=None,
                title=None,
                body="<html><body><article><p>No title anywhere.</p></article></body></html>",
            ),
        )
