"""Server-side fetching through the bounded executor, with a stubbed transport.

The fetch callable is injected, so no test here touches the network: what is
exercised is the service contract (store on fetched, report otherwise), the
bounded-executor wiring, and the missing-fetcher guard. Live-network behaviour
is measured separately, not asserted here.
"""
import asyncio
import threading

import pytest

from app.models.source_capture_models import FetchSourceRequest
from app.models.source_fetch_models import (
    SourceFetchResult,
    SourceFetchStatus,
    SourceMetadata,
)
from app.services.document_service import DocumentService
from app.services.source_capture_service import SourceCaptureService


def fetched(text: str = "Rendered by the test double.", **metadata_changes) -> SourceFetchResult:
    metadata = SourceMetadata(
        requested_url="https://example.test/article",
        retrieved_via="server_fetch",
        title="Declared Title",
        **metadata_changes,
    )
    return SourceFetchResult(status=SourceFetchStatus.FETCHED, metadata=metadata, text=text)


def failed(status: SourceFetchStatus) -> SourceFetchResult:
    return SourceFetchResult(
        status=status,
        metadata=SourceMetadata(requested_url="https://example.test/article"),
        detail="unusable",
    )


def request(**changes) -> FetchSourceRequest:
    return FetchSourceRequest(**({"url": "https://example.test/article"} | changes))


async def test_fetch_stores_a_document_and_marks_how_it_arrived(document_store):
    repo, user_id, bus = document_store
    seen = []

    async def stub_fetch(url: str) -> SourceFetchResult:
        seen.append(url)
        return fetched()

    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=_unused_capture, fetch=stub_fetch,
    )

    result, document, warnings = await service.fetch(user_id, request())

    assert seen == ["https://example.test/article"]
    assert result.status is SourceFetchStatus.FETCHED
    assert document is not None
    assert document.title == "Declared Title"
    assert document.content == "Rendered by the test double."
    assert document.source_url == "https://example.test/article"
    assert document.retrieved_via == "server_fetch"
    assert warnings == []

    stored = await DocumentService(repo, event_bus=bus).get_document(user_id, document.id)
    assert stored.retrieved_via == "server_fetch"
    assert stored.content == "Rendered by the test double."


async def test_caller_title_and_description_win_over_the_declared_ones(document_store):
    repo, user_id, bus = document_store

    async def stub_fetch(url: str) -> SourceFetchResult:
        return fetched()

    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=_unused_capture, fetch=stub_fetch,
    )

    _, document, _ = await service.fetch(
        user_id, request(title="Caller title", description="Caller description"),
    )

    assert document.title == "Caller title"
    assert document.description == "Caller description"


async def test_unusable_content_is_reported_and_not_stored(document_store):
    repo, user_id, bus = document_store

    async def stub_fetch(url: str) -> SourceFetchResult:
        return failed(SourceFetchStatus.BOT_WALL)

    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=_unused_capture, fetch=stub_fetch,
    )

    result, document, warnings = await service.fetch(user_id, request())

    assert result.status is SourceFetchStatus.BOT_WALL
    assert document is None
    assert warnings == []


async def test_failed_attempt_is_reported_and_not_stored(document_store):
    repo, user_id, bus = document_store

    async def stub_fetch(url: str) -> SourceFetchResult:
        return failed(SourceFetchStatus.TIMEOUT)

    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=_unused_capture, fetch=stub_fetch,
    )

    result, document, _ = await service.fetch(user_id, request())

    assert result.status is SourceFetchStatus.TIMEOUT
    assert document is None


async def test_fetch_without_a_configured_fetcher_raises(document_store):
    repo, user_id, bus = document_store
    service = SourceCaptureService(DocumentService(repo, event_bus=bus), capture=_unused_capture)

    with pytest.raises(RuntimeError, match="not configured"):
        await service.fetch(user_id, request())


async def test_concurrent_fetches_stay_within_capacity(document_store):
    """Two overlapping fetches with capacity 1 never run at the same time."""
    repo, user_id, bus = document_store
    entered = threading.Event()
    release = threading.Event()
    in_flight = 0
    max_in_flight = 0

    async def stub_fetch(url: str) -> SourceFetchResult:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            entered.set()
            await asyncio.to_thread(release.wait, 10)
            return fetched()
        finally:
            in_flight -= 1

    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus),
        capture=_unused_capture,
        fetch=stub_fetch,
        fetch_max_concurrency=1,
    )

    first = asyncio.ensure_future(service.fetch(user_id, request()))
    # Wait off-loop: a blocking wait here would starve the tasks being observed.
    assert await asyncio.to_thread(entered.wait, 10)
    second = asyncio.ensure_future(service.fetch(user_id, request()))
    await asyncio.sleep(0.5)
    # The second fetch is still queued: capacity 1 means no overlap, ever.
    assert max_in_flight == 1
    assert not second.done()
    release.set()
    first_result, first_doc, _ = await first
    second_result, second_doc, _ = await second

    assert max_in_flight == 1
    assert first_result.status is SourceFetchStatus.FETCHED
    assert second_result.status is SourceFetchStatus.FETCHED
    assert first_doc is not None and second_doc is not None


async def test_close_joins_workers(document_store):
    repo, user_id, bus = document_store

    async def stub_fetch(url: str) -> SourceFetchResult:
        return fetched()

    service = SourceCaptureService(
        DocumentService(repo, event_bus=bus), capture=_unused_capture, fetch=stub_fetch,
    )
    await service.aclose()

    with pytest.raises(RuntimeError):
        await service.fetch(user_id, request())


def _unused_capture(page):
    raise AssertionError("capture must not run during fetch tests")
