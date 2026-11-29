"""Contract for fetching a web page and returning its readable content."""
from typing import Protocol

from app.models.source_fetch_models import SourceFetchResult


class SourceFetcher(Protocol):
    """Contract for a source fetcher.

    Implementations perform one fetch attempt and report the outcome as a result rather
    than raising for the ordinary failures: an unreachable host, a timeout, a non-HTML
    response, a robots.txt disallow, a paywall or a bot wall. Raising is reserved for
    programming errors, so a caller can iterate a batch of URLs without losing the rest
    of the batch to one bad URL.
    """

    async def fetch(self, url: str) -> SourceFetchResult:
        """Fetch one URL and extract its readable content.

        Args:
            url: Absolute HTTP or HTTPS URL to fetch

        Returns:
            Result with a typed status, the metadata that could be established, and the
            extracted text when the status is ``fetched``. Never ``None``.
        """
        ...
