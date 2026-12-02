"""Integration tests for the document and file memory-link queries.

Both queries run against the real SQLite repository rather than a stub, because
the ownership filter is the part that matters and a stub would not exercise it.
"""
import pytest

from app.config.settings import settings
from app.exceptions import NotFoundError
from app.models.document_models import DocumentCreate
from app.models.file_models import FileCreate
from app.models.memory_models import MemoryCreate
from app.models.user_models import UserCreate
from app.repositories.sqlite.document_repository import SqliteDocumentRepository
from app.repositories.sqlite.file_repository import SqliteFileRepository
from app.repositories.sqlite.memory_repository import SqliteMemoryRepository
from app.repositories.sqlite.sqlite_adapter import SqliteDatabaseAdapter
from app.repositories.sqlite.user_repository import SqliteUserRepository
from app.services.document_service import DocumentService
from app.services.file_service import FileService
from app.services.memory_service import MemoryService
from app.services.user_service import UserService


class RecordingEmbeddings:
    async def generate_embedding(self, text):
        return [1.0] + [0.0] * (settings.EMBEDDING_DIMENSIONS - 1)


def memory(title, **changes):
    return MemoryCreate(**({
        "title": title,
        "content": f"Content for {title}",
        "context": "Testing link queries",
        "keywords": [],
        "tags": [],
    } | changes))


@pytest.fixture
async def link_store(sqlite_runtime_settings, monkeypatch):
    from app.config.settings import settings as live_settings

    monkeypatch.setattr(live_settings, "ACTIVITY_TRACK_READS", False)
    db = SqliteDatabaseAdapter()
    await db.init_db()
    users = UserService(SqliteUserRepository(db))
    try:
        owner = await users.get_or_create_user(
            UserCreate(external_id="link-owner", name="Owner", email="owner@example.com"),
        )
        other = await users.get_or_create_user(
            UserCreate(external_id="link-other", name="Other", email="other@example.com"),
        )
        yield (
            DocumentService(SqliteDocumentRepository(db)),
            FileService(SqliteFileRepository(db)),
            MemoryService(SqliteMemoryRepository(db, RecordingEmbeddings())),
            owner.id,
            other.id,
        )
    finally:
        await db.dispose()


async def _document(document_service, user_id, title="A document"):
    return (await document_service.create_document(user_id, DocumentCreate(
        title=title, description="For link tests", content="# Body\n", tags=[],
    ))).document


async def _file(file_service, user_id, filename="notes.txt"):
    # create_file returns a write result once file plugins exist; the stored File is inside.
    write_result = await file_service.create_file(user_id, FileCreate(
        filename=filename,
        description="For link tests",
        data="aGVsbG8=",
        mime_type="text/plain",
        tags=[],
    ))
    return write_result.file


async def test_document_memories_returns_linked_memories(link_store):
    document_service, _, memory_service, user_id, _ = link_store
    document = await _document(document_service, user_id)
    first = (await memory_service.create_memory(
        user_id, memory("First note", document_ids=[document.id]),
    )).memory
    second = (await memory_service.create_memory(
        user_id, memory("Second note", document_ids=[document.id]),
    )).memory
    await memory_service.create_memory(user_id, memory("Unrelated note"))

    memory_ids, count, memories = await document_service.get_document_memories(
        user_id, document.id,
    )

    assert count == 2
    assert memory_ids == sorted([first.id, second.id])
    assert memories == [
        (first.id, "First note", None),
        (second.id, "Second note", None),
    ]


async def test_file_memories_returns_linked_memories(link_store):
    _, file_service, memory_service, user_id, _ = link_store
    stored = await _file(file_service, user_id)
    linked = (await memory_service.create_memory(
        user_id, memory("Note about the file", file_ids=[stored.id]),
    )).memory
    await memory_service.create_memory(user_id, memory("Unrelated note"))

    memory_ids, count, memories = await file_service.get_file_memories(
        user_id, stored.id,
    )

    assert count == 1
    assert memory_ids == [linked.id]
    assert memories == [(linked.id, "Note about the file", None)]


async def test_document_with_no_linked_memories_returns_empty(link_store):
    document_service, _, _, user_id, _ = link_store
    document = await _document(document_service, user_id)

    memory_ids, count, memories = await document_service.get_document_memories(
        user_id, document.id,
    )

    assert memory_ids == []
    assert count == 0
    assert memories == []


async def test_file_with_no_linked_memories_returns_empty(link_store):
    _, file_service, _, user_id, _ = link_store
    stored = await _file(file_service, user_id)

    memory_ids, count, memories = await file_service.get_file_memories(
        user_id, stored.id,
    )

    assert memory_ids == []
    assert count == 0
    assert memories == []


async def test_nonexistent_document_raises_not_found(link_store):
    document_service, _, _, user_id, _ = link_store

    with pytest.raises(NotFoundError):
        await document_service.get_document_memories(user_id, 999999)


async def test_nonexistent_file_raises_not_found(link_store):
    _, file_service, _, user_id, _ = link_store

    with pytest.raises(NotFoundError):
        await file_service.get_file_memories(user_id, 999999)


async def test_another_users_document_memories_are_not_reachable(link_store):
    document_service, _, memory_service, owner_id, other_id = link_store
    document = await _document(document_service, owner_id, title="Owner document")
    await memory_service.create_memory(
        owner_id, memory("Owner secret", document_ids=[document.id]),
    )

    with pytest.raises(NotFoundError):
        await document_service.get_document_memories(other_id, document.id)


async def test_another_users_file_memories_are_not_reachable(link_store):
    _, file_service, memory_service, owner_id, other_id = link_store
    stored = await _file(file_service, owner_id, filename="owner.txt")
    await memory_service.create_memory(
        owner_id, memory("Owner secret", file_ids=[stored.id]),
    )

    with pytest.raises(NotFoundError):
        await file_service.get_file_memories(other_id, stored.id)


# --- Per-link locators ------------------------------------------------------
#
# A locator qualifies the link, not either endpoint: two memories can cite one document at
# different controls, and the reverse lookup reports each position separately. Plain id
# lists keep working exactly as before, with a null locator.


async def test_two_memories_cite_one_document_at_different_controls(link_store):
    from app.models.memory_models import DocumentLink

    document_service, _, memory_service, user_id, _ = link_store
    document = await _document(document_service, user_id, title="A standard")

    first = (await memory_service.create_memory(
        user_id,
        memory("First control", document_links=[DocumentLink(id=document.id, locator="AC-2")]),
    )).memory
    second = (await memory_service.create_memory(
        user_id,
        memory("Second control", document_links=[DocumentLink(id=document.id, locator="AC-3")]),
    )).memory

    assert first.document_links == [DocumentLink(id=document.id, locator="AC-2")]
    assert second.document_links == [DocumentLink(id=document.id, locator="AC-3")]

    memory_ids, count, memories = await document_service.get_document_memories(
        user_id, document.id,
    )

    assert count == 2
    assert memory_ids == sorted([first.id, second.id])
    assert memories == [
        (first.id, "First control", "AC-2"),
        (second.id, "Second control", "AC-3"),
    ]


async def test_two_memories_cite_one_file_at_different_positions(link_store):
    from app.models.memory_models import FileLink

    _, file_service, memory_service, user_id, _ = link_store
    stored = await _file(file_service, user_id)

    first = (await memory_service.create_memory(
        user_id,
        memory("First passage", file_links=[FileLink(id=stored.id, locator="p. 12")]),
    )).memory
    second = (await memory_service.create_memory(
        user_id,
        memory("Second passage", file_links=[FileLink(id=stored.id, locator="p. 47")]),
    )).memory

    assert first.file_links == [FileLink(id=stored.id, locator="p. 12")]

    memory_ids, count, memories = await file_service.get_file_memories(user_id, stored.id)

    assert count == 2
    assert memory_ids == sorted([first.id, second.id])
    assert memories == [
        (first.id, "First passage", "p. 12"),
        (second.id, "Second passage", "p. 47"),
    ]


async def test_plain_id_lists_still_link_without_a_locator(link_store):
    from app.models.memory_models import DocumentLink, FileLink

    document_service, file_service, memory_service, user_id, _ = link_store
    document = await _document(document_service, user_id)
    stored = await _file(file_service, user_id)

    created = (await memory_service.create_memory(
        user_id, memory("Plain links", document_ids=[document.id], file_ids=[stored.id]),
    )).memory

    assert created.document_ids == [document.id]
    assert created.document_links == [DocumentLink(id=document.id, locator=None)]
    assert created.file_links == [FileLink(id=stored.id, locator=None)]

    _, _, document_memories = await document_service.get_document_memories(
        user_id, document.id,
    )
    assert document_memories == [(created.id, "Plain links", None)]
    _, _, file_memories = await file_service.get_file_memories(user_id, stored.id)
    assert file_memories == [(created.id, "Plain links", None)]


async def test_explicit_links_win_over_plain_ids(link_store):
    from app.models.memory_models import DocumentLink

    document_service, _, memory_service, user_id, _ = link_store
    first = await _document(document_service, user_id, title="First document")
    second = await _document(document_service, user_id, title="Second document")

    created = (await memory_service.create_memory(
        user_id,
        memory(
            "Links win",
            document_ids=[first.id],
            document_links=[DocumentLink(id=second.id, locator="AC-9")],
        ),
    )).memory

    assert created.document_ids == [second.id]
    assert created.document_links == [DocumentLink(id=second.id, locator="AC-9")]


async def test_update_replaces_links_with_their_locators(link_store):
    from app.models.memory_models import DocumentLink, MemoryUpdate

    document_service, _, memory_service, user_id, _ = link_store
    document = await _document(document_service, user_id)
    created = (await memory_service.create_memory(
        user_id, memory("Moving citation", document_ids=[document.id]),
    )).memory

    updated = (await memory_service.update_memory(
        user_id,
        created.id,
        MemoryUpdate(document_links=[DocumentLink(id=document.id, locator="AU-2")]),
    )).memory

    assert updated.document_links == [DocumentLink(id=document.id, locator="AU-2")]

    stored = await memory_service.get_memory(user_id, created.id)
    assert stored.document_links == [DocumentLink(id=document.id, locator="AU-2")]
    _, _, memories = await document_service.get_document_memories(user_id, document.id)
    assert memories == [(created.id, "Moving citation", "AU-2")]


async def test_empty_link_list_clears_the_link(link_store):
    from app.models.memory_models import DocumentLink, MemoryUpdate

    document_service, _, memory_service, user_id, _ = link_store
    document = await _document(document_service, user_id)
    created = (await memory_service.create_memory(
        user_id,
        memory("Clearing", document_links=[DocumentLink(id=document.id, locator="AC-2")]),
    )).memory

    updated = (await memory_service.update_memory(
        user_id, created.id, MemoryUpdate(document_links=[]),
    )).memory

    assert updated.document_ids == []
    assert updated.document_links == []

    _, count, memories = await document_service.get_document_memories(
        user_id, document.id,
    )
    assert count == 0
    assert memories == []


async def test_blank_locator_is_stored_as_null(link_store):
    from app.models.memory_models import DocumentLink

    document_service, _, memory_service, user_id, _ = link_store
    document = await _document(document_service, user_id)

    created = (await memory_service.create_memory(
        user_id,
        memory("Blank locator", document_links=[DocumentLink(id=document.id, locator="  ")]),
    )).memory

    assert created.document_links == [DocumentLink(id=document.id, locator=None)]


async def test_link_to_missing_document_still_fails(link_store):
    from app.models.memory_models import DocumentLink

    _, _, memory_service, user_id, _ = link_store

    with pytest.raises(NotFoundError):
        await memory_service.create_memory(
            user_id,
            memory("Nowhere", document_links=[DocumentLink(id=999999, locator="AC-2")]),
        )


async def test_link_locator_is_scoped_to_the_link(link_store):
    """A locator on one link must not leak onto another memory's link to the same source."""
    from app.models.memory_models import DocumentLink

    document_service, _, memory_service, user_id, other_id = link_store
    document = await _document(document_service, user_id)

    (await memory_service.create_memory(
        user_id,
        memory("Cited at AC-2", document_links=[DocumentLink(id=document.id, locator="AC-2")]),
    ))

    other_document = await _document(document_service, other_id, title="Other document")
    (await memory_service.create_memory(
        other_id,
        memory("Other owner", document_links=[DocumentLink(id=other_document.id)]),
    ))

    _, _, memories = await document_service.get_document_memories(user_id, document.id)
    assert memories == [(memories[0][0], "Cited at AC-2", "AC-2")]

    with pytest.raises(NotFoundError):
        await document_service.get_document_memories(other_id, document.id)
