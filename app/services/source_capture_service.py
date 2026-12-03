"""Store content a caller supplied, using the ordinary document write path.

The caller posts the page as it saw it, the capture adapter classifies and extracts it exactly
as it would a fetched response, and the extracted text is written as a document. Nothing here
performs a network request: the bytes are already in hand.

The same service also performs server-side fetches on explicit request. The fetch runs
inside the shared bounded executor rather than on the request handler directly, so a slow
upstream ties up a worker slot instead of the event loop, and concurrent fetches stay
capped. The executor is the same admission-control shape the embedding adapters use, not
a new concurrency mechanism.
"""
import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from app.config.logging_config import logging
from app.config.settings import settings
from app.models.document_models import Document, DocumentCreate
from app.models.source_capture_models import FetchSourceRequest, SuppliedSourceRequest
from app.models.source_fetch_models import (
    SourceFetchResult,
    SourceFetchStatus,
    SuppliedPage,
)
from app.models.write_plugin_models import PluginWarning

logger = logging.getLogger(__name__)


class SourceCaptureService:
    """Captures caller-supplied content and stores it when it is usable."""

    def __init__(
        self,
        document_service,
        capture: Callable[[SuppliedPage], SourceFetchResult],
        fetch: Callable[[str], Awaitable[SourceFetchResult]] | None = None,
        fetch_workers: Any = None,
    ):
        """Wire the document writer and the pure capture adapter.

        Args:
            document_service: The ordinary document service; its validation, write plugin and
                ownership rules apply to the stored record unchanged
            capture: Callable that classifies and extracts supplied bytes. Passed in rather
                than imported so this service depends on the capability, not the adapter package
            fetch: Async callable that fetches a URL and returns the same result shape.
                When None, server-side fetching is unavailable and fetch() raises.
            fetch_workers: Bounded executor that runs fetches. Passed in (by the composition
                root, which owns integrations) rather than imported, for the same reason as
                capture: services must not depend on repository packages. Must be supplied
                together with fetch; without it, fetch() raises.
        """
        self._document_service = document_service
        self._capture = capture
        self._fetch = fetch
        self._fetch_workers = fetch_workers
        if fetch is not None and fetch_workers is None:
            raise ValueError("fetch_workers is required when fetch is provided")

    async def capture(
        self,
        user_id: UUID,
        request: SuppliedSourceRequest,
    ) -> tuple[SourceFetchResult, Document | None, list[PluginWarning]]:
        """Classify the supplied body and store it when it is readable.

        Returns:
            The capture result, the stored document when one was written, and any write plugin
            warnings. Content that cannot be stored (a challenge page, a non-HTML body, a page
            with no prose) comes back with no document and no exception, because which of those
            happened is a property of the content rather than a fault in the request.
        """
        result = self._capture(SuppliedPage(
            source_url=request.url,
            body=request.body,
            content_type=request.content_type,
            charset=request.charset,
            final_url=request.final_url,
            status_code=request.status_code,
        ))
        if result.status is not SourceFetchStatus.FETCHED or not result.text:
            logger.info(
                "supplied content not stored",
                extra={"status": result.status.value, "url": request.url},
            )
            return result, None, []

        title = request.title or result.metadata.title
        if title is None and request.url is not None:
            title = _fallback_title(request.url)
        document_data = DocumentCreate(
            title=title,
            description=request.description or _fallback_description(result),
            content=result.text,
            document_type="text",
            tags=request.tags,
            project_id=request.project_id,
            source_url=request.url,
            # The record says who did the network work: the caller, not this server.
            retrieved_via="client_supply",
        )
        write_result = await self._document_service.create_document(
            user_id=user_id, document_data=document_data,
        )
        logger.info(
            "supplied content stored",
            extra={"document_id": write_result.document.id, "url": request.url},
        )
        return result, write_result.document, write_result.plugin_warnings

    async def fetch(
        self,
        user_id: UUID,
        request: FetchSourceRequest,
    ) -> tuple[SourceFetchResult, Document | None, list[PluginWarning]]:
        """Fetch a URL inline and store it when it is readable.

        The fetch runs inside the shared bounded executor rather than on the request
        handler directly, so the outcome classes are the same ones the supplied path
        produces but a slow upstream ties up a worker slot instead of the event loop.
        Like capture(), content that cannot be stored comes back with no document and
        no exception. Raises RuntimeError when no fetch callable was wired.
        """
        if self._fetch is None or self._fetch_workers is None:
            raise RuntimeError("server-side fetch is not configured")
        result = await self._fetch_workers.run(self._fetch_sync, request.url)
        if result.status is not SourceFetchStatus.FETCHED or not result.text:
            logger.info(
                "fetched content not stored",
                extra={"status": result.status.value, "url": request.url},
            )
            return result, None, []
        document_data = DocumentCreate(
            title=request.title or result.metadata.title or _fallback_title(request.url),
            description=request.description or _fallback_description(result, supplied=False),
            content=result.text,
            document_type="text",
            tags=request.tags,
            project_id=request.project_id,
            source_url=request.url,
            # The record says who did the network work: this server, not the caller.
            retrieved_via="server_fetch",
        )
        write_result = await self._document_service.create_document(
            user_id=user_id, document_data=document_data,
        )
        logger.info(
            "fetched content stored",
            extra={"document_id": write_result.document.id, "url": request.url},
        )
        return result, write_result.document, write_result.plugin_warnings

    def _fetch_sync(self, url: str) -> SourceFetchResult:
        """Drive one async fetch to completion inside a bounded-executor worker.

        The executor only runs sync functions; asyncio.run bridges the async fetcher
        without touching shared code. The worker thread owns its event loop, so the
        per-request httpx client is created and used on the same loop.
        """
        fetch = self._fetch
        if fetch is None:  # Unreachable: fetch() guards before submitting.
            raise RuntimeError("server-side fetch is not configured")
        return asyncio.run(fetch(url))

    async def aclose(self) -> None:
        """Drain in-flight fetches and join the workers."""
        if self._fetch_workers is not None:
            await self._fetch_workers.aclose()


def _fallback_title(url: str) -> str:
    """Use the URL when the page declared no title, trimmed to the document limit."""
    return url[: settings.DOCUMENT_TITLE_MAX_LENGTH]


def _fallback_description(result: SourceFetchResult, supplied: bool = True) -> str:
    """Describe where the content came from when the caller did not say."""
    host = result.metadata.site_name or result.metadata.final_url or result.metadata.requested_url
    fetched = "Fetched by the server" if not supplied else "Content supplied by the caller"
    if host:
        return f"{fetched} from {host}"
    return fetched
