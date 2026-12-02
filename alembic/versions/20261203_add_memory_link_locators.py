"""add per-link locators to the memory-document and memory-file associations

Revision ID: 20261203_memory_link_locators
Revises: 20261201_publication_metadata
Create Date: 2026-12-02

A locator names the part of a source a memory cites (a control, a page, a section). It
qualifies the link, not either endpoint: two memories can cite one standard at different
controls, so the locator lives on the association row. Plain text, nullable, 200 characters
to match the source_repo convention; null means the work as a whole.
"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20261203_memory_link_locators"
down_revision: str | Sequence[str] | None = "20261201_publication_metadata"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("memory_document_association", "memory_file_association")


def upgrade() -> None:
    for table in TABLES:
        op.add_column(table, sa.Column("locator", sa.String(length=200), nullable=True))


def downgrade() -> None:
    for table in TABLES:
        op.drop_column(table, "locator")
