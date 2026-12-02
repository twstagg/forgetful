"""Supplied content over REST and MCP, against the in-memory SQLite server.

Every typed outcome the capture module can produce is exercised through the transport, not
only the success path, so a caller can tell an unusable page from a malformed request.
"""
import json

import pytest

ARTICLE = """<html lang="en"><head><title>Rendered Title</title>
<meta name="author" content="A. Writer"></head>
<body><nav>menu</nav><article><p>The body the caller rendered.</p></article></body></html>"""

URL = "https://example.test/rendered"


def payload(**changes) -> dict:
    return {"url": URL, "body": ARTICLE} | changes


@pytest.mark.asyncio
async def test_rest_stores_supplied_content_and_marks_how_it_arrived(http_client):
    response = await http_client.post("/api/v1/sources/supplied", json=payload())

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "fetched"
    assert body["text"] == "The body the caller rendered."
    assert body["metadata"]["retrieved_via"] == "client_supply"
    assert body["metadata"]["title"] == "Rendered Title"
    assert body["document_id"] is not None

    stored = await http_client.get(f"/api/v1/documents/{body['document_id']}")
    assert stored.status_code == 200
    document = stored.json()
    assert document["retrieved_via"] == "client_supply"
    assert document["source_url"] == URL
    assert document["content"] == "The body the caller rendered."


@pytest.mark.asyncio
@pytest.mark.parametrize("body,status", [
    ("<html><body><div id='root'></div></body></html>", "extraction_empty"),
    (
        "<html><body><h1>Just a moment...</h1><p>Enable JavaScript and cookies to continue</p></body></html>",
        "bot_wall",
    ),
    ("<html><body><p>Subscribe to continue reading this article.</p></body></html>", "paywall"),
])
async def test_rest_reports_content_outcomes_with_422(http_client, body, status):
    response = await http_client.post(
        "/api/v1/sources/supplied", json=payload(body=body),
    )

    assert response.status_code == 422
    result = response.json()
    assert result["status"] == status
    assert result["document_id"] is None
    assert result["text"] is None


@pytest.mark.asyncio
async def test_rest_reports_a_non_html_body_with_422(http_client):
    response = await http_client.post(
        "/api/v1/sources/supplied",
        json=payload(body="JVBERi0xLjc=", content_type="application/pdf"),
    )

    assert response.status_code == 422
    assert response.json()["status"] == "unsupported_content_type"


@pytest.mark.asyncio
async def test_rest_rejects_a_relative_url_with_400(http_client):
    response = await http_client.post(
        "/api/v1/sources/supplied", json=payload(url="example.test/page"),
    )

    assert response.status_code == 400
    result = response.json()
    assert result["status"] == "invalid_url"
    assert result["document_id"] is None


@pytest.mark.asyncio
async def test_rest_rejects_a_missing_body_with_400(http_client):
    response = await http_client.post(
        "/api/v1/sources/supplied",
        content=json.dumps({"url": URL}),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_rest_rejects_a_body_over_the_declared_limit(http_client, monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "FILE_MAX_SIZE_BYTES", 64)

    response = await http_client.post(
        "/api/v1/sources/supplied", json=payload(body="x" * 65),
    )

    assert response.status_code == 400
    assert "exceeds maximum" in json.dumps(response.json())


@pytest.mark.asyncio
async def test_supplied_content_never_opens_a_socket(http_client, monkeypatch):
    import socket

    def refuse(*_args, **_kwargs):
        raise AssertionError("the supplied path must not open a network connection")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    response = await http_client.post("/api/v1/sources/supplied", json=payload())

    assert response.status_code == 201
    assert response.json()["document_id"] is not None


@pytest.mark.asyncio
async def test_mcp_tool_stores_supplied_content(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "capture_supplied_source",
        "arguments": {"url": URL, "body": ARTICLE},
    })

    result = created.data
    assert result["status"] == "fetched"
    assert result["metadata"]["retrieved_via"] == "client_supply"
    assert result["document_id"] is not None

    fetched = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "get_document", "arguments": {"document_id": result["document_id"]},
    })
    assert fetched.data["retrieved_via"] == "client_supply"


@pytest.mark.asyncio
async def test_mcp_tool_returns_the_status_instead_of_raising_for_unusable_content(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "capture_supplied_source",
        "arguments": {
            "url": URL,
            "body": "<html><body><div id='root'></div></body></html>",
        },
    })

    assert created.data["status"] == "extraction_empty"
    assert created.data["document_id"] is None


@pytest.mark.asyncio
async def test_mcp_tool_rejects_a_body_over_the_declared_limit(mcp_client, monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "FILE_MAX_SIZE_BYTES", 64)

    with pytest.raises(Exception) as excinfo:
        await mcp_client.call_tool("execute_forgetful_tool", {
            "tool_name": "capture_supplied_source",
            "arguments": {"url": URL, "body": "x" * 65},
        })

    assert "exceeds maximum" in str(excinfo.value)


@pytest.mark.asyncio
async def test_rest_stores_url_less_content_with_caller_title(http_client):
    """The NIST case: bytes with no address still become a citable record."""
    response = await http_client.post("/api/v1/sources/supplied", json={
        "body": ARTICLE,
        "title": "Scanned standard",
    })

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "fetched"
    assert body["metadata"]["requested_url"] is None
    assert body["document_id"] is not None

    stored = await http_client.get(f"/api/v1/documents/{body['document_id']}")
    assert stored.status_code == 200
    document = stored.json()
    assert document["title"] == "Scanned standard"
    assert document["source_url"] is None
    assert document["retrieved_via"] == "client_supply"


@pytest.mark.asyncio
async def test_rest_rejects_url_less_content_with_no_title_anywhere(http_client):
    response = await http_client.post("/api/v1/sources/supplied", json={
        "body": "<html><body><article><p>No title anywhere.</p></article></body></html>",
    })

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_mcp_tool_stores_url_less_content(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "capture_supplied_source",
        "arguments": {"body": ARTICLE, "title": "Scanned standard"},
    })

    result = created.data
    assert result["status"] == "fetched"
    assert result["metadata"]["requested_url"] is None
    assert result["document_id"] is not None

    fetched = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "get_document", "arguments": {"document_id": result["document_id"]},
    })
    assert fetched.data["title"] == "Scanned standard"
    assert fetched.data["source_url"] is None
