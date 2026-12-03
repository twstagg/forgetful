"""Supplied content on PostgreSQL.

Covers the stored record on the second backend: the retrieval method persists, and a content
outcome is reported without a row being written.
"""
import pytest

pytestmark = pytest.mark.asyncio(loop_scope="session")

ARTICLE = """<html lang="en"><head><title>Rendered Title</title></head>
<body><article><p>The body the caller rendered.</p></article></body></html>"""


@pytest.mark.e2e
async def test_postgres_stores_supplied_content_and_marks_the_retrieval_method(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "capture_supplied_source",
        "arguments": {"url": "https://example.test/rendered", "body": ARTICLE},
    })

    result = created.data
    assert result["status"] == "fetched"
    assert result["metadata"]["retrieved_via"] == "client_supply"
    assert result["document_id"] is not None

    fetched = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "get_document", "arguments": {"document_id": result["document_id"]},
    })
    assert fetched.data["retrieved_via"] == "client_supply"
    assert fetched.data["content"] == "The body the caller rendered."


@pytest.mark.e2e
@pytest.mark.parametrize("body,status", [
    ("<html><body><div id='root'></div></body></html>", "extraction_empty"),
    ("<html><body><p>Subscribe to continue reading this article.</p></body></html>", "paywall"),
])
async def test_postgres_reports_content_outcomes(mcp_client, body, status):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "capture_supplied_source",
        "arguments": {"url": "https://example.test/blocked", "body": body},
    })

    assert created.data["status"] == status
    assert created.data["document_id"] is None


@pytest.mark.e2e
async def test_postgres_stores_url_less_content_with_caller_title(mcp_client):
    """The NIST case: bytes with no address still become a citable record."""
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


@pytest.mark.e2e
async def test_postgres_reports_a_malformed_url_instead_of_raising(mcp_client):
    """A URL without a scheme is a malformed request, reported as a status like any
    other unusable content: the MCP tool returns the outcome, it does not raise."""
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "capture_supplied_source",
        "arguments": {"url": "example.test/page", "body": ARTICLE},
    })

    assert created.data["status"] == "invalid_url"
    assert created.data["document_id"] is None
