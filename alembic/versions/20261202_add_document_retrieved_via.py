"""record who retrieved a document's content

Revision ID: 20261202_document_retrieved_via
Revises: 20261201_publication_metadata
Create Date: 2026-12-02

A document can be captured by this server fetching the URL, or by a caller supplying the body
it already retrieved. Storing which one happened keeps the distinction visible on the record
rather than only in the response to the request that created it. Nullable, so existing rows
read back as null, which means the distinction was not recorded.
"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20261202_document_retrieved_via"
down_revision: str | Sequence[str] | None = "20261203_memory_link_locators"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("retrieved_via", sa.String(length=20), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "retrieved_via")
