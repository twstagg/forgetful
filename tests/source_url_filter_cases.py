"""Source-URL filtering for the document and file REST lists.

Exercised unchanged against SQLite and PostgreSQL. The filter is additive: it
narrows the page the list endpoint already returns, so ownership, paging and
ordering keep their existing behaviour. A URL the caller cannot read is omitted
rather than reported, because a distinct error would disclose that it exists.

Matching is exact: the filter compares against the stored value byte for byte,
with no normalisation and no case folding. That is deliberate. Stored URLs are
written through verbatim, so an exact match is the only comparison that means
the same thing on both backends. A caller that wants a normalised lookup
normalises before it queries; the server must not decide that rule unilaterally.
"""

from contextlib import contextmanager

from app.config.settings import settings


@contextmanager
def acting_as_other(monkeypatch):
    """Create records owned by a second user through the same HTTP surface.

    Authentication is disabled in these test apps, so flipping the default user
    switches the owner of everything created inside the block.
    """
    with monkeypatch.context() as patch:
        patch.setattr(settings, "DEFAULT_USER_ID", "source-url-filter-other-owner")
        patch.setattr(settings, "DEFAULT_USER_EMAIL", "other-source-url@example.test")
        yield


async def create_document(http_client, title: str, source_url: str | None = None) -> dict:
    payload = {
        "title": title,
        "description": f"{title} description",
        "content": f"# {title}\n\nEnough content to be valid.",
        "tags": [],
    }
    if source_url is not None:
        payload["source_url"] = source_url
    response = await http_client.post("/api/v1/documents", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


async def create_file(http_client, filename: str, source_url: str | None = None) -> dict:
    payload = {
        "filename": filename,
        "description": f"{filename} description",
        "data": "aGVsbG8=",
        "mime_type": "text/plain",
        "tags": [],
    }
    if source_url is not None:
        payload["source_url"] = source_url
    response = await http_client.post("/api/v1/files", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


async def list_documents(http_client, **params) -> dict:
    response = await http_client.get("/api/v1/documents", params={"limit": 100, **params})
    assert response.status_code == 200, response.text
    return response.json()


async def list_files(http_client, **params) -> dict:
    response = await http_client.get("/api/v1/files", params={"limit": 100, **params})
    assert response.status_code == 200, response.text
    return response.json()


class TestDocumentSourceUrlFilterContract:
    async def test_filter_returns_only_the_matching_document(self, http_client):
        wanted = await create_document(http_client, "Wanted", "https://example.com/wanted")
        await create_document(http_client, "Unwanted", "https://example.com/unwanted")
        await create_document(http_client, "No URL at all")

        data = await list_documents(http_client, source_url="https://example.com/wanted")

        assert [document["id"] for document in data["documents"]] == [wanted["id"]]
        assert data["total"] == 1

    async def test_filter_omits_documents_the_caller_cannot_read(self, http_client, monkeypatch):
        mine = await create_document(http_client, "Mine", "https://example.com/shared")
        await create_document(http_client, "Mine without a URL")
        with acting_as_other(monkeypatch):
            theirs = await create_document(http_client, "Theirs", "https://example.com/shared")
            assert theirs["source_url"] == "https://example.com/shared"

        data = await list_documents(http_client, source_url="https://example.com/shared")

        assert [document["id"] for document in data["documents"]] == [mine["id"]]
        assert data["total"] == 1

    async def test_filter_that_matches_nothing_returns_an_empty_page(self, http_client):
        await create_document(http_client, "Present", "https://example.com/present")

        data = await list_documents(http_client, source_url="https://example.com/absent")

        assert data["documents"] == []
        assert data["total"] == 0

    async def test_no_filter_returns_everything_as_before(self, http_client):
        first = await create_document(http_client, "First", "https://example.com/first")
        second = await create_document(http_client, "Second")

        data = await list_documents(http_client)

        returned = {document["id"] for document in data["documents"]}
        assert {first["id"], second["id"]} <= returned
        assert data["total"] >= 2

    async def test_filter_composes_with_the_type_filter(self, http_client):
        wanted = await create_document(
            http_client, "Wanted note", "https://example.com/composed",
        )
        await http_client.post("/api/v1/documents", json={
            "title": "Same URL, other type",
            "description": "Same URL, other type description",
            "content": "# Same URL\n\nEnough content to be valid.",
            "document_type": "report",
            "tags": [],
            "source_url": "https://example.com/composed",
        })
        await create_document(http_client, "Same type, other URL", "https://example.com/elsewhere")

        data = await list_documents(
            http_client,
            source_url="https://example.com/composed",
            document_type="text",
        )

        assert [document["id"] for document in data["documents"]] == [wanted["id"]]
        assert data["total"] == 1

    async def test_blank_filter_value_is_rejected(self, http_client):
        for value in ("", "   "):
            response = await http_client.get("/api/v1/documents", params={"source_url": value})

            assert response.status_code == 400, repr(value)
            assert response.json()["error"] == (
                "Invalid value for 'source_url': must be a non-empty string"
            )

    async def test_filter_matches_exactly_not_approximately(self, http_client):
        stored = await create_document(
            http_client, "Trailing slash", "https://example.com/page/",
        )

        data = await list_documents(http_client, source_url="https://example.com/page")

        assert [document["id"] for document in data["documents"]] == []
        assert data["total"] == 0

        again = await list_documents(http_client, source_url="https://example.com/page/")

        assert [document["id"] for document in again["documents"]] == [stored["id"]]
        assert again["total"] == 1


class TestFileSourceUrlFilterContract:
    async def test_filter_returns_only_the_matching_file(self, http_client):
        wanted = await create_file(http_client, "wanted.txt", "https://example.com/wanted.bin")
        await create_file(http_client, "unwanted.txt", "https://example.com/unwanted.bin")
        await create_file(http_client, "no-url.txt")

        data = await list_files(http_client, source_url="https://example.com/wanted.bin")

        assert [stored["id"] for stored in data["files"]] == [wanted["id"]]
        assert data["total"] == 1

    async def test_filter_omits_files_the_caller_cannot_read(self, http_client, monkeypatch):
        mine = await create_file(http_client, "mine.txt", "https://example.com/shared.bin")
        await create_file(http_client, "mine-no-url.txt")
        with acting_as_other(monkeypatch):
            theirs = await create_file(http_client, "theirs.txt", "https://example.com/shared.bin")
            assert theirs["source_url"] == "https://example.com/shared.bin"

        data = await list_files(http_client, source_url="https://example.com/shared.bin")

        assert [stored["id"] for stored in data["files"]] == [mine["id"]]
        assert data["total"] == 1

    async def test_filter_that_matches_nothing_returns_an_empty_page(self, http_client):
        await create_file(http_client, "present.txt", "https://example.com/present.bin")

        data = await list_files(http_client, source_url="https://example.com/absent.bin")

        assert data["files"] == []
        assert data["total"] == 0

    async def test_no_filter_returns_everything_as_before(self, http_client):
        first = await create_file(http_client, "first.txt", "https://example.com/first.bin")
        second = await create_file(http_client, "second.txt")

        data = await list_files(http_client)

        returned = {stored["id"] for stored in data["files"]}
        assert {first["id"], second["id"]} <= returned
        assert data["total"] >= 2

    async def test_filter_composes_with_the_mime_filter(self, http_client):
        wanted = await create_file(http_client, "wanted.txt", "https://example.com/composed.bin")
        await create_file(http_client, "same-mime-other-url.txt", "https://example.com/elsewhere.bin")

        png = await http_client.post("/api/v1/files", json={
            "filename": "other.png",
            "description": "Other description",
            "data": "aGVsbG8=",
            "mime_type": "image/png",
            "tags": [],
            "source_url": "https://example.com/composed.bin",
        })
        assert png.status_code == 201

        data = await list_files(
            http_client,
            source_url="https://example.com/composed.bin",
            mime_type="text/plain",
        )

        assert [stored["id"] for stored in data["files"]] == [wanted["id"]]
        assert data["total"] == 1

    async def test_blank_filter_value_is_rejected(self, http_client):
        for value in ("", "   "):
            response = await http_client.get("/api/v1/files", params={"source_url": value})

            assert response.status_code == 400, repr(value)
            assert response.json()["error"] == (
                "Invalid value for 'source_url': must be a non-empty string"
            )

    async def test_filter_matches_exactly_not_approximately(self, http_client):
        stored = await create_file(http_client, "exact.txt", "https://example.com/FILE.BIN")

        data = await list_files(http_client, source_url="https://example.com/file.bin")

        assert [stored["id"] for stored in data["files"]] == []
        assert data["total"] == 0

        again = await list_files(http_client, source_url="https://example.com/FILE.BIN")

        assert [stored["id"] for stored in again["files"]] == [stored["id"]]
        assert again["total"] == 1
