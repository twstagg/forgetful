"""Transport models for content a caller supplies instead of asking the server to fetch it.

The body a caller posts is the page as it saw it: rendered, or fetched from a network the
server cannot reach. The server classifies and extracts from those bytes with the same code
path a fetch uses, then stores the result through the ordinary document write path.
"""
from pydantic import BaseModel, Field, field_validator

from app.config.settings import settings
from app.models.source_fetch_models import (
    SourceFetchResult,
    SourceFetchStatus,
    SourceMetadata,
)
from app.models.write_plugin_models import PluginWarning


class SuppliedSourceRequest(BaseModel):
    """One page handed over by a caller.

    ``body`` is the page markup or text, not a base64 payload: the caller is posting content
    it has already decoded. The declared content type and charset are whatever the caller saw,
    and are used exactly as a response header would be.
    """

    url: str | None = Field(
        default=None,
        max_length=2048,
        description=(
            "URL the content came from; optional, since a scan or a file has no address. "
            "When absent, the stored document carries no source_url and the title must come "
            "from the caller or the page itself."
        ),
    )
    body: str = Field(
        min_length=1,
        description="Page body as the caller saw it: HTML or plain text",
    )
    content_type: str | None = Field(
        default="text/html",
        max_length=255,
        description="Declared media type, for example 'text/html' or 'text/plain'",
    )
    charset: str | None = Field(
        default=None,
        max_length=50,
        description="Declared charset, for example 'utf-8'",
    )
    final_url: str | None = Field(
        default=None,
        max_length=2048,
        description="URL after redirects, when the caller followed any",
    )
    status_code: int | None = Field(
        default=None,
        ge=100,
        le=599,
        description="HTTP status the caller saw, when it has one",
    )
    title: str | None = Field(
        default=None,
        max_length=settings.DOCUMENT_TITLE_MAX_LENGTH,
        description="Override for the stored document title; the page title is used otherwise",
    )
    description: str | None = Field(
        default=None,
        max_length=settings.DOCUMENT_DESCRIPTION_MAX_LENGTH,
        description="Override for the stored document description",
    )
    tags: list[str] = Field(
        default_factory=list,
        max_length=settings.DOCUMENT_TAGS_MAX_COUNT,
        description="Tags for the stored document",
    )
    project_id: int | None = Field(
        default=None,
        description="Optional project for the stored document",
    )

    @field_validator("url")
    @classmethod
    def _clean_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("body")
    @classmethod
    def _body_within_limit(cls, value: str) -> str:
        encoded = value.encode("utf-8")
        if len(encoded) > settings.FILE_MAX_SIZE_BYTES:
            raise ValueError(
                f"body size ({len(encoded)} bytes) exceeds maximum "
                f"({settings.FILE_MAX_SIZE_BYTES} bytes)",
            )
        return value


class FetchSourceRequest(BaseModel):
    """One URL the caller asks the server to fetch itself.

    The same fields the supplied path accepts, minus everything the caller would have
    observed: there is no body to post and no response to describe, because the server
    performs the request. ``url`` is required here, where the supplied path leaves it
    optional for scans and files the caller already holds.
    """

    url: str = Field(
        min_length=1,
        max_length=2048,
        description="URL for the server to fetch",
    )
    title: str | None = Field(
        default=None,
        max_length=settings.DOCUMENT_TITLE_MAX_LENGTH,
        description="Override for the stored document title; the page title is used otherwise",
    )
    description: str | None = Field(
        default=None,
        max_length=settings.DOCUMENT_DESCRIPTION_MAX_LENGTH,
        description="Override for the stored document description",
    )
    tags: list[str] = Field(
        default_factory=list,
        max_length=settings.DOCUMENT_TAGS_MAX_COUNT,
        description="Tags for the stored document",
    )
    project_id: int | None = Field(
        default=None,
        description="Optional project for the stored document",
    )

    @field_validator("url")
    @classmethod
    def _clean_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("url must be a non-empty string")
        return cleaned


class SuppliedSourceResponse(BaseModel):
    """A capture result, plus the document it produced when there was one.

    The result fields are the same ones a server-side fetch produces. ``document_id`` is set
    only when the content was stored, which is only when the status is ``fetched``.
    """

    status: SourceFetchStatus
    metadata: SourceMetadata
    text: str | None = None
    detail: str | None = None
    document_id: int | None = Field(
        default=None,
        description="Stored document, or null when the content was not stored",
    )
    plugin_warnings: list[PluginWarning] = Field(default_factory=list)

    @classmethod
    def from_outcome(
        cls,
        result: SourceFetchResult,
        document_id: int | None = None,
        plugin_warnings: list[PluginWarning] | None = None,
    ) -> "SuppliedSourceResponse":
        return cls(
            status=result.status,
            metadata=result.metadata,
            text=result.text,
            detail=result.detail,
            document_id=document_id,
            plugin_warnings=plugin_warnings or [],
        )

