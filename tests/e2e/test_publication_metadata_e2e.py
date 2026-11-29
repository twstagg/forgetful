"""Publication metadata on PostgreSQL.

Exercises the JSONB column and the migration that adds it, through the same MCP surface a
caller uses.
"""
import pytest
from fastmcp.exceptions import ToolError

pytestmark = pytest.mark.asyncio(loop_scope="session")

NIST = {
    "title": "Security and Privacy Controls for Information Systems and Organizations",
    "authors": ["Joint Task Force"],
    "year": 2020,
    "edition": "Revision 5",
    "publisher": "National Institute of Standards and Technology",
    "identifiers": {"doi": "10.6028/NIST.SP.800-53r5"},
    "locator": "AC-2 Account Management",
}


@pytest.mark.e2e
async def test_document_publication_round_trip_on_postgres(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "create_document", "arguments": {
            "title": "NIST SP 800-53",
            "description": "A standard with a citation record",
            "content": "# Body\n\nAC-2 Account Management.\n",
            "publication": NIST,
        },
    })
    document = created.data
    assert document["publication"] == NIST

    fetched = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "get_document", "arguments": {"document_id": document["id"]},
    })
    assert fetched.data["publication"] == NIST

    updated = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "update_document", "arguments": {
            "document_id": document["id"],
            "publication": {**NIST, "locator": "SI-4 System Monitoring"},
        },
    })
    assert updated.data["publication"]["locator"] == "SI-4 System Monitoring"
    assert updated.data["publication"]["identifiers"] == NIST["identifiers"]


@pytest.mark.e2e
async def test_file_publication_round_trip_on_postgres(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "create_file", "arguments": {
            "filename": "sp800-53r5.pdf",
            "description": "The standard, stored as bytes",
            "data": "JVBERi0xLjcgZml4dHVyZQ==",
            "mime_type": "application/pdf",
            "publication": NIST,
        },
    })
    stored = created.data
    assert stored["publication"] == NIST

    fetched = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "get_file", "arguments": {"file_id": stored["id"]},
    })
    assert fetched.data["publication"] == NIST


@pytest.mark.e2e
async def test_postgres_rejects_a_malformed_publication_record(mcp_client):
    with pytest.raises(ToolError, match="year"):
        await mcp_client.call_tool("execute_forgetful_tool", {
            "tool_name": "create_document", "arguments": {
                "title": "Bad citation",
                "description": "Should be rejected",
                "content": "# Body\n",
                "publication": {"year": 12},
            },
        })
