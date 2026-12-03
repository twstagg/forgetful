"""REST endpoint for content a caller supplies instead of asking the server to fetch it.

A browser extension, or any client that can reach a page the server cannot, renders the page
and posts the body here. The server classifies and extracts it with the same code a fetch uses
and stores the text as a document.

The address guard on the server-side fetch exists to stop this server being aimed at internal
addresses. It has no meaning here: a supplied body performs no outbound request, so there is
nothing to guard. The URL is still required to be absolute and http or https, so it can be
stored as a citation, but its destination is never contacted, and a caller may legitimately
supply an intranet page that the server could not and should not reach.
"""
import logging

from fastmcp import FastMCP
from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.exceptions import (
    NotFoundError,
    WritePluginRejectedError,
    WritePluginUnavailableError,
)
from app.middleware.auth import get_user_from_request
from app.models.source_capture_models import (
    FetchSourceRequest,
    SuppliedSourceRequest,
    SuppliedSourceResponse,
)
from app.models.source_fetch_models import SourceFetchStatus

logger = logging.getLogger(__name__)


def _serialisable_errors(error: ValidationError) -> list[dict]:
    """Validation errors without the raising exception, which JSON cannot encode."""
    return error.errors(include_url=False, include_context=False)


def register(mcp: FastMCP):
    """Register source capture routes with FastMCP"""

    @mcp.custom_route("/api/v1/sources/fetch", methods=["POST"])
    async def fetch_source(request: Request) -> JSONResponse:
        """Fetch a URL inline and store it when it is readable.

        Request body: url is required; title, description, tags and project_id are
        optional. Unlike /supplied, the server performs the request itself, behind
        the same address guard and redirect cap as any server-side fetch: loopback,
        link-local, private and reserved destinations are refused.

        The fetch runs inside a bounded worker pool rather than on the request
        handler, so a slow upstream ties up a worker slot instead of the event
        loop; concurrent fetches stay capped. The response carries the same typed
        outcome the supplied path produces, so the two paths are comparable.

        Responses:
            201: stored. The payload is the capture result plus document_id.
            400: the request was malformed, for example invalid JSON, a missing or
                non-http(s) URL, or a missing title when neither the caller nor the
                page supplies one (the payload then carries status invalid_url).
            422: the request was well formed and the fetch ran, but the content was
                not stored. The payload carries the same shape with status set to
                the typed outcome: timeout, network_error, too_many_redirects,
                response_too_large, blocked_by_robots, blocked_address,
                unsupported_content_type, bot_wall, paywall or extraction_empty.
                That status is how a caller tells "the page had no prose" from
                "the fetch failed" from "your request was malformed".
            401, 404, 503 as for the other write routes.
        """
        try:
            user = await get_user_from_request(request, mcp)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=401)

        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "Request body must be JSON"}, status_code=400)

        try:
            fetch_request = FetchSourceRequest(**body)
        except ValidationError as e:
            return JSONResponse({"error": _serialisable_errors(e)}, status_code=400)

        try:
            result, document, plugin_warnings = await mcp.source_capture_service.fetch(
                user_id=user.id, request=fetch_request,
            )
        except WritePluginRejectedError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except WritePluginUnavailableError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except NotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        except ValidationError as e:
            # The extracted text can exceed the document limits even though the fetch fit.
            return JSONResponse({"error": _serialisable_errors(e)}, status_code=400)

        response = SuppliedSourceResponse.from_outcome(
            result,
            document_id=document.id if document is not None else None,
            plugin_warnings=plugin_warnings,
        )
        payload = response.model_dump(mode="json")
        if result.status is SourceFetchStatus.FETCHED:
            return JSONResponse(payload, status_code=201)
        if result.status is SourceFetchStatus.INVALID_URL:
            # A URL the caller mistyped is a request problem, not a page problem.
            return JSONResponse(payload, status_code=400)
        return JSONResponse(payload, status_code=422)

    @mcp.custom_route("/api/v1/sources/supplied", methods=["POST"])
    async def capture_supplied_source(request: Request) -> JSONResponse:
        """Capture content a caller already retrieved, and store it when it is readable.

        Request body: body is required and url is optional; content_type, charset,
        final_url, status_code, title, description, tags and project_id are optional.
        A caller capturing a scan or a file omits the url; then the stored document
        carries no source_url and the title must come from the caller or the page.

        Responses:
            201: stored. The payload is the capture result plus document_id.
            400: the request was malformed, for example a body over the size limit or an
                invalid URL.
            400 also covers a provided URL that is not absolute http or https, because
                that is a malformed request rather than an unusable page, and a missing
                title when neither the caller, the page nor a URL supplies one.
            422: the request was well formed and the content could not be stored. The payload
                carries the same shape with a status of unsupported_content_type, bot_wall,
                paywall or extraction_empty, which is how a caller tells "this page had no
                prose" from "your request was malformed".
            401, 404, 503 as for the other write routes.
        """
        try:
            user = await get_user_from_request(request, mcp)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=401)

        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "Request body must be JSON"}, status_code=400)

        try:
            supplied = SuppliedSourceRequest(**body)
        except ValidationError as e:
            return JSONResponse({"error": _serialisable_errors(e)}, status_code=400)

        try:
            result, document, plugin_warnings = await mcp.source_capture_service.capture(
                user_id=user.id, request=supplied,
            )
        except WritePluginRejectedError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except WritePluginUnavailableError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except NotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        except ValidationError as e:
            # The extracted text can exceed the document limits even though the body fitted.
            return JSONResponse({"error": _serialisable_errors(e)}, status_code=400)

        response = SuppliedSourceResponse.from_outcome(
            result,
            document_id=document.id if document is not None else None,
            plugin_warnings=plugin_warnings,
        )
        payload = response.model_dump(mode="json")
        if result.status is SourceFetchStatus.FETCHED:
            return JSONResponse(payload, status_code=201)
        if result.status is SourceFetchStatus.INVALID_URL:
            # A URL the caller mistyped is a request problem, not a page problem.
            return JSONResponse(payload, status_code=400)
        return JSONResponse(payload, status_code=422)
