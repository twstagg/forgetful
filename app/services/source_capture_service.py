"""Store content a caller supplied, using the ordinary document write path.

The caller posts the page as it saw it, the capture adapter classifies and extracts it exactly
as it would a fetched response, and the extracted text is written as a document. Nothing here
performs a network request: the bytes are already in hand.
"""
from collections.abc import Callable
from uuid import UUID

from app.config.logging_config import logging
from app.models.document_models import Document, DocumentCreate
from app.models.source_capture_models import SuppliedSourceRequest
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
    ):
        """Wire the document writer and the pure capture adapter.

        Args:
            document_service: The ordinary document service; its validation, write plugin and
                ownership rules apply to the stored record unchanged
            capture: Callable that classifies and extracts supplied bytes. Passed in rather
                than imported so this service depends on the capability, not the adapter package
        """
        self._document_service = document_service
        self._capture = capture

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


def _fallback_title(url: str) -> str:
    """Use the URL when the page declared no title, trimmed to the document limit."""
    from app.config.settings import settings

    return url[: settings.DOCUMENT_TITLE_MAX_LENGTH]


def _fallback_description(result: SourceFetchResult) -> str:
    """Describe where the content came from when the caller did not say."""
    host = result.metadata.site_name or result.metadata.final_url or result.metadata.requested_url
    if host:
        return f"Content supplied by the caller from {host}"
    return "Content supplied by the caller"
