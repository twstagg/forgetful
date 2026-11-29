"""Publication metadata over REST and MCP, against the in-memory SQLite server."""
import pytest

NIST = {
    "title": "Security and Privacy Controls for Information Systems and Organizations",
    "authors": ["Joint Task Force"],
    "year": 2020,
    "edition": "Revision 5",
    "publisher": "National Institute of Standards and Technology",
    "identifiers": {"doi": "10.6028/NIST.SP.800-53r5", "nist": "SP 800-53 Rev. 5"},
    "locator": "AC-2 Account Management",
}


@pytest.mark.asyncio
async def test_rest_document_round_trip(http_client):
    created = await http_client.post("/api/v1/documents", json={
        "title": "NIST SP 800-53",
        "description": "A standard with a citation record",
        "content": "# Body\n\nAC-2 Account Management.\n",
        "tags": [],
        "publication": NIST,
    })

    assert created.status_code == 201
    body = created.json()
    assert body["publication"] == NIST

    fetched = await http_client.get(f"/api/v1/documents/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["publication"] == NIST

    updated = await http_client.put(f"/api/v1/documents/{body['id']}", json={
        "publication": {**NIST, "locator": "AC-3 Access Enforcement"},
    })
    assert updated.status_code == 200
    assert updated.json()["publication"]["locator"] == "AC-3 Access Enforcement"
    assert updated.json()["publication"]["identifiers"] == NIST["identifiers"]


@pytest.mark.asyncio
async def test_rest_file_round_trip(http_client):
    created = await http_client.post("/api/v1/files", json={
        "filename": "sp800-53r5.pdf",
        "description": "The standard, stored as bytes",
        "data": "JVBERi0xLjcgZml4dHVyZQ==",
        "mime_type": "application/pdf",
        "tags": [],
        "publication": NIST,
    })

    assert created.status_code == 201
    body = created.json()
    assert body["publication"] == NIST

    fetched = await http_client.get(f"/api/v1/files/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["publication"] == NIST


@pytest.mark.asyncio
async def test_rest_rejects_a_malformed_publication_record(http_client):
    response = await http_client.post("/api/v1/documents", json={
        "title": "Bad citation",
        "description": "Should be rejected",
        "content": "# Body\n",
        "tags": [],
        "publication": {"year": 12},
    })

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_rest_rejects_an_unknown_publication_field(http_client):
    response = await http_client.post("/api/v1/files", json={
        "filename": "x.pdf",
        "description": "Should be rejected",
        "data": "aGVsbG8=",
        "mime_type": "application/pdf",
        "tags": [],
        "publication": {"title": "T", "isbn_of_the_whole_series": "x"},
    })

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_mcp_document_round_trip(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "create_document",
        "arguments": {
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
        "tool_name": "update_document",
        "arguments": {
            "document_id": document["id"],
            "publication": {**NIST, "locator": "AU-2 Event Logging"},
        },
    })
    assert updated.data["publication"]["locator"] == "AU-2 Event Logging"
    assert updated.data["publication"]["year"] == 2020


@pytest.mark.asyncio
async def test_mcp_file_round_trip(mcp_client):
    created = await mcp_client.call_tool("execute_forgetful_tool", {
        "tool_name": "create_file",
        "arguments": {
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


@pytest.mark.asyncio
async def test_mcp_rejects_a_malformed_publication_record(mcp_client):
    with pytest.raises(Exception) as excinfo:
        await mcp_client.call_tool("execute_forgetful_tool", {
            "tool_name": "create_document",
            "arguments": {
                "title": "Bad citation",
                "description": "Should be rejected",
                "content": "# Body\n",
                "publication": {"year": 12},
            },
        })

    assert "year" in str(excinfo.value).lower()
