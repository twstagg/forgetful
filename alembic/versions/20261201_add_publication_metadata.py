"""add structured publication metadata to documents and files

Revision ID: 20261201_publication_metadata
Revises: 20261111_skill_bundle_merge
Create Date: 2026-12-01

A document or file can record the bibliographic details of the work it holds: title,
authors, year, edition, publisher, identifiers such as a DOI, and a locator inside the work.
The value is a JSON object because two of its fields are not scalar (a list of authors and an
open map of identifiers), and the shape follows the skill metadata precedent. The column is
nullable, so existing rows read back as null.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op
from app.config.settings import settings

# revision identifiers, used by Alembic.
revision: str = "20261201_publication_metadata"
down_revision: str | Sequence[str] | None = "20261111_skill_bundle_merge"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("documents", "files")


def _column() -> sa.Column:
    """The column type differs per backend: JSONB on Postgres, JSON on SQLite."""
    if settings.DATABASE == "Postgres":
        return sa.Column("publication", postgresql.JSONB(astext_type=sa.Text()), nullable=True)
    return sa.Column("publication", sa.JSON(), nullable=True)


def upgrade() -> None:
    for table in TABLES:
        op.add_column(table, _column())


def downgrade() -> None:
    for table in TABLES:
        op.drop_column(table, "publication")
