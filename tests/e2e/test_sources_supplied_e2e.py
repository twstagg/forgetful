"""Supplied content on PostgreSQL.

Covers the stored record on the second backend: the retrieval method persists, and a content
outcome is reported without a row being written.
"""
import pytest
from fastmcp.exceptions import ToolError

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
async def test_postgres_rejects_a_malformed_request(mcp_client):
    with pytest.raises(ToolError, match="url"):
        await mcp_client.call_tool("execute_forgetful_tool", {
            "tool_name": "capture_supplied_source",
            "arguments": {"body": ARTICLE},
        })
