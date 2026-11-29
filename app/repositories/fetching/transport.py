"""Transport contract for the server's own retrieval of one URL.

The fetcher above this layer decides what a response means: whether the body is HTML,
whether it is a paywall or a challenge page, and what text and metadata can be extracted
from it. This layer decides how bytes travel when the server goes to get them. Keeping the
two apart means the classification of outcomes is not welded to one HTTP client, and the
address guard, redirect policy and size cap have a single place to live.

This is not a place to grow a rendering tier. A page whose content arrives by script is
better rendered by the caller, which already has a browser and the caller's network, and
handed to the server as content; ``capture_supplied`` in the fetcher module takes that
path. A transport therefore only has to get bytes over the wire.

A transport reports transport-level trouble as a failure kind instead of raising. The
fetcher maps the kind to its own status.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class TransportFailure(StrEnum):
    """Transport-level outcomes that are not an HTTP response."""

    NETWORK_ERROR = "network_error"
    TIMEOUT = "timeout"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    BLOCKED_ADDRESS = "blocked_address"


@dataclass(frozen=True)
class TransportResponse:
    """What a transport observed for one request.

    ``failure`` is set when no usable HTTP response was obtained. Otherwise
    ``status_code`` and ``body`` describe the final response, after redirects.
    """

    url: str
    status_code: int | None = None
    content_type: str | None = None
    charset: str | None = None
    body: bytes = b""
    failure: TransportFailure | None = None
    detail: str | None = None
    body_truncated: bool = False

    @property
    def ok(self) -> bool:
        """Whether an HTTP response was obtained, whatever its status code."""
        return self.failure is None


class PageTransport(Protocol):
    """Contract for the layer that turns a URL into bytes."""

    async def get(self, url: str) -> TransportResponse:
        """Request one URL.

        Args:
            url: Absolute HTTP or HTTPS URL

        Returns:
            The final response, or a failure kind. Must not raise for network trouble.
            Implementations are responsible for their own redirect policy, size cap and
            timeout, because those are properties of the wire rather than of the document.
        """
        ...
