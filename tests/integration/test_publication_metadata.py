"""Structured publication metadata on documents and files.

Covers validation, the round trip through a real SQLite repository, PATCH semantics on the
nested record, and the write plugin seeing the field.
"""
import base64

import pytest
from pydantic import ValidationError

from app.models.document_models import DocumentCreate, DocumentUpdate
from app.models.file_models import FileCreate, FileUpdate
from app.models.publication_models import Publication
from app.models.write_plugin_models import WriteDecision
from app.services.document_service import DocumentService
from app.services.file_service import FileService

# The design target: one control inside a 492 page standard, stored as bytes.
NIST = Publication(
    title="Security and Privacy Controls for Information Systems and Organizations",
    authors=["Joint Task Force"],
    year=2020,
    edition="Revision 5",
    publisher="National Institute of Standards and Technology",
    identifiers={"doi": "10.6028/NIST.SP.800-53r5", "nist": "SP 800-53 Rev. 5"},
    locator="AC-2 Account Management",
)


def document_data(**changes) -> DocumentCreate:
    return DocumentCreate(**({
        "title": "A standard",
        "description": "A document with publication details",
        "content": "# Body\n",
        "tags": [],
    } | changes))


def file_data(**changes) -> FileCreate:
    return FileCreate(**({
        "filename": "sp800-53r5.pdf",
        "description": "A standard stored as bytes",
        "data": base64.b64encode(b"%PDF-1.7 not really").decode(),
        "mime_type": "application/pdf",
        "tags": [],
    } | changes))


def test_a_full_bibliographic_record_validates():
    record = NIST.model_dump()

    assert record["year"] == 2020
    assert record["authors"] == ["Joint Task Force"]
    assert record["identifiers"]["doi"] == "10.6028/NIST.SP.800-53r5"
    assert record["locator"] == "AC-2 Account Management"


@pytest.mark.parametrize("payload", [
    {"year": 12},
    {"year": 3000},
    {"authors": ["  "]},
    {"authors": [1]},
    {"identifiers": {"DOI": "10.1/x"}},
    {"identifiers": {"doi": ""}},
    {"title": "   "},
    {"edition": "   "},
    {"unknown_field": "x"},
    {"identifiers": {f"k{i}": "v" for i in range(11)}},
])
def test_invalid_publication_records_are_rejected(payload):
    with pytest.raises(ValidationError):
        Publication(**payload)


def test_publication_reaches_the_model_through_a_document_create():
    data = document_data(publication={"title": "T", "year": 1999})

    assert isinstance(data.publication, Publication)
    assert data.publication.year == 1999


async def test_document_round_trip_preserves_every_field(document_store):
    repo, user_id, bus = document_store
    service = DocumentService(repo, event_bus=bus)

    created = (await service.create_document(
        user_id, document_data(publication=NIST),
    )).document

    stored = await service.get_document(user_id, created.id)

    assert stored.publication == NIST
    assert stored.publication.title == NIST.title
    assert stored.publication.authors == NIST.authors
    assert stored.publication.year == 2020
    assert stored.publication.edition == "Revision 5"
    assert stored.publication.publisher == NIST.publisher
    assert stored.publication.identifiers == NIST.identifiers
    assert stored.publication.locator == "AC-2 Account Management"


async def test_file_round_trip_preserves_the_standards_case(file_store):
    repo, user_id, bus = file_store
    service = FileService(repo, event_bus=bus)

    created = (await service.create_file(user_id, file_data(publication=NIST))).file

    stored = await service.get_file(user_id, created.id)

    assert stored.publication == NIST
    assert stored.publication.locator == "AC-2 Account Management"


async def test_update_changes_one_field_and_leaves_the_rest(file_store):
    repo, user_id, bus = file_store
    service = FileService(repo, event_bus=bus)
    created = (await service.create_file(user_id, file_data(publication=NIST))).file

    updated = (await service.update_file(
        user_id,
        created.id,
        FileUpdate(publication=Publication(**{**NIST.model_dump(), "locator": "AC-3"})),
    )).file

    assert updated.publication.locator == "AC-3"
    assert updated.publication.title == NIST.title
    assert updated.publication.identifiers == NIST.identifiers

    stored = await service.get_file(user_id, created.id)
    assert stored.publication.locator == "AC-3"


async def test_explicit_null_clears_the_publication_record(document_store):
    repo, user_id, bus = document_store
    service = DocumentService(repo, event_bus=bus)
    created = (await service.create_document(
        user_id, document_data(publication=NIST),
    )).document

    updated = (await service.update_document(
        user_id, created.id, DocumentUpdate(publication=None),
    )).document

    assert updated.publication is None
    stored = await service.get_document(user_id, created.id)
    assert stored.publication is None


async def test_omitting_publication_on_update_leaves_it_alone(document_store):
    repo, user_id, bus = document_store
    service = DocumentService(repo, event_bus=bus)
    created = (await service.create_document(
        user_id, document_data(publication=NIST),
    )).document

    updated = (await service.update_document(
        user_id, created.id, DocumentUpdate(title="Renamed"),
    )).document

    assert updated.title == "Renamed"
    assert updated.publication == NIST


async def test_a_document_without_publication_reads_back_null(document_store):
    repo, user_id, bus = document_store
    service = DocumentService(repo, event_bus=bus)

    created = (await service.create_document(user_id, document_data())).document
    stored = await service.get_document(user_id, created.id)

    assert stored.publication is None


async def test_before_save_sees_the_publication_record(file_store, monkeypatch):
    """The write plugin contract carries the field without special handling."""
    from app.protocols.write_plugin_protocol import FilePlugin
    from app.services.file_write_plugin_service import FileWritePluginService

    repo, user_id, bus = file_store
    seen = []

    async def handler(request):
        seen.append(request.proposed.publication)
        return WriteDecision(outcome="allow")

    plugin = FileWritePluginService(FilePlugin(before_save={"create": handler}))
    service = FileService(repo, event_bus=bus, write_plugin=plugin)

    await service.create_file(user_id, file_data(publication=NIST))

    assert seen and seen[0] == NIST
    # The plugin sees the validated record, not the dict it was serialised to.
    assert isinstance(seen[0], Publication)
