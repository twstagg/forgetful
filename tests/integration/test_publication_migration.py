"""The publication metadata migration applies, reverses and reapplies on SQLite.

The upgrade path is exercised by every test that opens a database; this pins the shape of the
column and that the downgrade really removes it.
"""
from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, inspect

from alembic import command

PREVIOUS_REVISION = "20261111_skill_bundle_merge"


def _config(tmp_path) -> tuple[Config, object]:
    root = Path(__file__).resolve().parents[2]
    config = Config(str(root / "alembic.ini"))
    url = "sqlite:///" + str(tmp_path / "publication.db")
    config.set_main_option("sqlalchemy.url", url)
    return config, create_engine(url)


def _publication_column(connection):
    columns = {column["name"]: column for column in inspect(connection).get_columns("documents")}
    return columns.get("publication")


def test_publication_column_round_trips_through_the_migration(tmp_path, monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "DATABASE", "SQLite")
    config, engine = _config(tmp_path)
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            column = _publication_column(connection)
            assert column is not None
            assert column["nullable"] is True
            assert {
                c["name"] for c in inspect(connection).get_columns("files")
            } >= {"publication"}

        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, PREVIOUS_REVISION)
            assert _publication_column(connection) is None
            assert "publication" not in {
                c["name"] for c in inspect(connection).get_columns("files")
            }

        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            assert _publication_column(connection) is not None
    finally:
        engine.dispose()
