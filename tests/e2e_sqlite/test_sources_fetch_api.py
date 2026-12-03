"""Server-side fetching over REST, against the in-memory SQLite server.

The fetch callable is stubbed at the service, so no test here touches the network:
what is exercised is the route wiring, the response shape, and storage through the
ordinary document write path. The two paths that need no fetch at all (missing or
malformed URL) run against the real fetcher. Live-network behaviour is measured
separately, not asserted here.
"""
import pytest

from app.models.source_fetch_models import (
    SourceFetchResult,
    SourceFetchStatus,
    SourceMetadata,
)
from app.repositories.fetching.web_source_fetcher import capture_supplied
from app.services.source_capture_service import SourceCaptureService

URL = "https://example.test/article"


def fetched() -> SourceFetchResult:
    return SourceFetchResult(
        status=SourceFetchStatus.FETCHED,
        metadata=SourceMetadata(
            requested_url=URL, retrieved_via="server_fetch", title="Declared Title",
        ),
        text="The body the server fetched.",
    )


def failed(status: SourceFetchStatus) -> SourceFetchResult:
    return SourceFetchResult(
        status=status,
        metadata=SourceMetadata(requested_url=URL, retrieved_via="server_fetch"),
        detail="unusable",
    )


def use_stub_fetch(sqlite_app, result: SourceFetchResult):
    """Point the app's capture service at a canned fetch instead of the network."""
    async def stub_fetch(url: str) -> SourceFetchResult:
        assert url == URL, url
        return result

    from app.repositories.embeddings.bounded_executor import BoundedExecutor

    sqlite_app.source_capture_service = SourceCaptureService(
        sqlite_app.document_service,
        capture=capture_supplied,
        fetch=stub_fetch,
        fetch_workers=BoundedExecutor(4),
    )


@pytest.mark.asyncio
async def test_rest_fetches_and_stores_with_server_attribution(sqlite_app, http_client):
    use_stub_fetch(sqlite_app, fetched())

    response = await http_client.post("/api/v1/sources/fetch", json={"url": URL})

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "fetched"
    assert body["text"] == "The body the server fetched."
    assert body["metadata"]["retrieved_via"] == "server_fetch"
    assert body["metadata"]["title"] == "Declared Title"
    assert body["document_id"] is not None

    stored = await http_client.get(f"/api/v1/documents/{body['document_id']}")
    assert stored.status_code == 200
    document = stored.json()
    assert document["retrieved_via"] == "server_fetch"
    assert document["source_url"] == URL
    assert document["content"] == "The body the server fetched."


@pytest.mark.asyncio
async def test_rest_reports_unusable_fetch_as_422(sqlite_app, http_client):
    use_stub_fetch(sqlite_app, failed(SourceFetchStatus.BOT_WALL))

    response = await http_client.post("/api/v1/sources/fetch", json={"url": URL})

    assert response.status_code == 422
    result = response.json()
    assert result["status"] == "bot_wall"
    assert result["document_id"] is None
    assert result["text"] is None


@pytest.mark.asyncio
async def test_rest_reports_failed_attempt_as_422(sqlite_app, http_client):
    use_stub_fetch(sqlite_app, failed(SourceFetchStatus.TIMEOUT))

    response = await http_client.post("/api/v1/sources/fetch", json={"url": URL})

    assert response.status_code == 422
    assert response.json()["status"] == "timeout"
    assert response.json()["document_id"] is None


@pytest.mark.asyncio
async def test_rest_rejects_a_relative_url_with_400(http_client):
    response = await http_client.post("/api/v1/sources/fetch", json={"url": "example.test/page"})

    assert response.status_code == 400
    result = response.json()
    assert result["status"] == "invalid_url"
    assert result["document_id"] is None


@pytest.mark.asyncio
async def test_rest_rejects_a_missing_url_with_400(http_client):
    response = await http_client.post("/api/v1/sources/fetch", json={})

    assert response.status_code == 400
