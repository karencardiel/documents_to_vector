"""Add pgvector document registry, chunks and embeddings.

Revision ID: 0002_vector_search
Revises: 0001_initial_jobs
"""
from alembic import op
revision = "0002_vector_search"
down_revision = "0001_initial_jobs"
branch_labels = None
depends_on = None

def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
    CREATE TABLE documents (
      id UUID PRIMARY KEY,
      job_id UUID NOT NULL UNIQUE REFERENCES jobs(id) ON DELETE CASCADE,
      filename VARCHAR(512) NOT NULL,
      active BOOLEAN NOT NULL DEFAULT TRUE,
      index_status VARCHAR(24) NOT NULL DEFAULT 'PENDING',
      chunk_count INTEGER NOT NULL DEFAULT 0,
      error_message TEXT,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      indexed_at TIMESTAMPTZ
    )
    """)
    op.execute("CREATE INDEX ix_documents_active ON documents(active)")
    op.execute("""INSERT INTO documents(id,job_id,filename,active,index_status)
      SELECT id,id,filename,TRUE,'PENDING' FROM jobs ON CONFLICT(job_id) DO NOTHING""")
    op.execute("""
    CREATE TABLE chunks (
      id BIGSERIAL PRIMARY KEY,
      document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
      position INTEGER NOT NULL,
      chunk_text TEXT NOT NULL,
      word_count INTEGER NOT NULL,
      UNIQUE(document_id, position)
    )
    """)
    op.execute("CREATE INDEX ix_chunks_document ON chunks(document_id)")
    op.execute("""
    CREATE TABLE chunk_embeddings (
      id BIGSERIAL PRIMARY KEY,
      chunk_id BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
      model_key VARCHAR(40) NOT NULL,
      model_id VARCHAR(256) NOT NULL,
      dimension INTEGER NOT NULL,
      embedding VECTOR NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      UNIQUE(chunk_id, model_key)
    )
    """)
    op.execute("CREATE INDEX ix_embeddings_model_chunk ON chunk_embeddings(model_key, chunk_id)")

def downgrade():
    op.execute("DROP TABLE IF EXISTS chunk_embeddings")
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS documents")
