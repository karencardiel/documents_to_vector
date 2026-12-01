"""Indexing stage tracking, recovery columns and vector-dimension integrity.

Revision ID: 0003_lifecycle_and_constraints
Revises: 0002_vector_search
"""
from alembic import op

revision = "0003_lifecycle_and_constraints"
down_revision = "0002_vector_search"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
    ALTER TABLE documents
      ADD COLUMN IF NOT EXISTS index_stage VARCHAR(96),
      ADD COLUMN IF NOT EXISTS index_started_at TIMESTAMPTZ,
      ADD COLUMN IF NOT EXISTS index_attempts INTEGER NOT NULL DEFAULT 0,
      ADD COLUMN IF NOT EXISTS active_changed_at TIMESTAMPTZ
    """)
    # The embedding column is a variable-dimension `vector` so that 384-d and 768-d models can
    # share one table. This CHECK restores the integrity a fixed vector(d) would give: the real
    # number of components must equal the declared dimension of the model configuration.
    op.execute("""
    ALTER TABLE chunk_embeddings
      ADD CONSTRAINT ck_embedding_dimension CHECK (vector_dims(embedding) = dimension)
    """)
    # A 768-d vector is 4*768+8 = 3,080 bytes, above PostgreSQL's ~2 kB TOAST threshold. PLAIN keeps vectors
    # inline in the heap (no compression attempt, no TOAST lookup per row), which is what exact scans want.
    op.execute("ALTER TABLE chunk_embeddings ALTER COLUMN embedding SET STORAGE PLAIN")
    op.execute("CREATE INDEX IF NOT EXISTS ix_documents_index_status ON documents(index_status)")


def downgrade():
    op.execute("DROP INDEX IF EXISTS ix_documents_index_status")
    op.execute("ALTER TABLE chunk_embeddings DROP CONSTRAINT IF EXISTS ck_embedding_dimension")
    op.execute("""
    ALTER TABLE documents
      DROP COLUMN IF EXISTS active_changed_at,
      DROP COLUMN IF EXISTS index_attempts,
      DROP COLUMN IF EXISTS index_started_at,
      DROP COLUMN IF EXISTS index_stage
    """)
