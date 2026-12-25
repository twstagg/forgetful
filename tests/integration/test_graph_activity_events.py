"""Graph-internal list reads emit internal activity events in every load mode.

A paginated graph load (the sequential and parallel canvas walks) and a
compact projection load both assemble collections server-side. Those reads
are not user searches, so with ``ACTIVITY_TRACK_READS`` enabled each one
records a count-only ``internal`` event per collection — never a
``queried`` event carrying result ids. Genuine user searches and list
requests still record ``queried`` events with their result ids.
"""

from contextlib import asynccontextmanager

import pytest
from fastmcp import Client, FastMCP
from httpx import ASGITransport, AsyncClient
from test_memory_write_plugin import RecordingEmbeddings, candidate

from app.bootstrap import build_runtime, dispose_runtime
from app.config.settings import settings
from app.models.activity_models import ActionType
from app.routes.api import graph, memories, projects

GRAPH_COLLECTIONS = {"entity", "project", "document", "code_artifact", "file", "skill"}


@pytest.fixture
async def graph_activity_app(sqlite_runtime_settings, monkeypatch):
    monkeypatch.setattr("app.bootstrap.get_embedding_adapter", RecordingEmbeddings)
    monkeypatch.setattr("app.bootstrap.check_first_run_models", lambda: None)
    # The runtime only wires an event bus into the services when activity is on.
    monkeypatch.setattr(settings, "ACTIVITY_ENABLED", True)
    monkeypatch.setattr(settings, "ACTIVITY_TRACK_READS", True)
    monkeypatch.setattr(settings, "SKILLS_ENABLED", True)
    monkeypatch.setattr(settings, "FILES_ENABLED", True)
    monkeypatch.setattr(settings, "PLANNING_ENABLED", True)
    collected = []

    async def collect(event):
        collected.append(event)

    @asynccontextmanager
    async def lifespan(app):
        runtime = await build_runtime()
        services = runtime.services
        app.user_service = services.user
        app.memory_service = services.memory
        app.project_service = services.project
        app.entity_service = services.entity
        app.document_service = services.document
        app.code_artifact_service = services.code_artifact
        app.file_service = services.file
        app.skill_service = services.skill
        app.plan_service = services.plan
        app.task_service = services.task
        app.activity_service = services.activity
        app.graph_service = services.graph
        app.registry = runtime.registry
        app._instance_permitted_tools = runtime.permitted_tools
        app._instance_scopes = runtime.instance_scopes
        bus = runtime.event_bus
        assert bus is not None, "activity must be wired into the services"
        bus.subscribe("*.*", collect)
        try:
            yield
        finally:
            await dispose_runtime(runtime)

    app = FastMCP("Graph activity events test", lifespan=lifespan)
    projects.register(app)
    memories.register(app)
    graph.register(app)
    async with Client(app):
        async with AsyncClient(
            transport=ASGITransport(app=app.http_app(), raise_app_exceptions=False),
            base_url="http://test",
        ) as http:
            yield http, collected, app


async def _drain(app, collected):
    await app.memory_service._event_bus.wait_for_pending()
    drained = list(collected)
    collected.clear()
    return drained


def _assert_graph_internal(events, project_id):
    internal = [e for e in events if e.action == ActionType.INTERNAL]
    assert {str(e.entity_type) for e in internal} == GRAPH_COLLECTIONS
    for event in internal:
        assert "result_ids" not in event.snapshot
        assert event.snapshot["count"] >= 0
        assert event.snapshot["total_count"] >= event.snapshot["count"]
        assert event.entity_id == 0
        assert event.metadata["limit"] is not None
    project_events = [e for e in internal if str(e.entity_type) == "project"]
    assert len(project_events) == 1
    assert project_events[0].snapshot == {"count": 1, "total_count": 1}
    assert not [e for e in events if e.action == ActionType.QUERIED]
    assert project_id is not None


async def test_graph_loads_emit_internal_events_in_both_modes(graph_activity_app):
    http, collected, app = graph_activity_app
    created_project = await http.post("/api/v1/projects", json={
        "name": "Graph Activity Project",
        "description": "project for graph activity events",
        "project_type": "development",
    })
    assert created_project.status_code == 201, created_project.text
    project_id = created_project.json()["id"]
    created_memory = await http.post(
        "/api/v1/memories",
        json=candidate(project_ids=[project_id]).model_dump(exclude_unset=True),
    )
    assert created_memory.status_code == 201, created_memory.text
    memory_id = created_memory.json()["id"]
    await _drain(app, collected)

    paginated = await http.get("/api/v1/graph?limit=10")
    assert paginated.status_code == 200, paginated.text
    _assert_graph_internal(await _drain(app, collected), project_id)

    compact = await http.get("/api/v1/graph?projection=compact")
    assert compact.status_code == 200, compact.text
    _assert_graph_internal(await _drain(app, collected), project_id)

    # A genuine user search still records a queried event with its result ids.
    search = await http.post("/api/v1/memories/search", json={
        "query": "single useful fact",
        "query_context": "Testing writes",
    })
    assert search.status_code == 200, search.text
    searched = await _drain(app, collected)
    queried = [e for e in searched if e.action == ActionType.QUERIED]
    assert len(queried) == 1
    assert queried[0].snapshot["result_ids"] == [memory_id]

    # A genuine list request still records a queried event with its result ids.
    listing = await http.get("/api/v1/projects")
    assert listing.status_code == 200, listing.text
    listed = await _drain(app, collected)
    queried_lists = [e for e in listed if e.action == ActionType.QUERIED]
    assert len(queried_lists) == 1
    assert str(queried_lists[0].entity_type) == "project"
    assert queried_lists[0].snapshot["result_ids"] == [project_id]
