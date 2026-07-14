CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS movies_series (
  id BIGSERIAL PRIMARY KEY,
  title TEXT NOT NULL,
  content_type TEXT NOT NULL CHECK (content_type IN ('movie', 'series')),
  release_year INT NOT NULL,
  genres TEXT[] NOT NULL,
  synopsis TEXT NOT NULL,
  cast_members TEXT[] NOT NULL DEFAULT '{}',
  director TEXT,
  country TEXT,
  language TEXT,
  imdb_rating NUMERIC(3,1),
  thumbnail_url TEXT,
  source TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (title, content_type, release_year)
);

CREATE TABLE IF NOT EXISTS document_chunks (
  id BIGSERIAL PRIMARY KEY,
  item_id BIGINT NOT NULL REFERENCES movies_series(id) ON DELETE CASCADE,
  chunk_index INT NOT NULL,
  chunk_text TEXT NOT NULL,
  chunk_tokens INT NOT NULL,
  metadata JSONB NOT NULL,
  embedding VECTOR(384) NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (item_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
ON document_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS rag_query_logs (
  id BIGSERIAL PRIMARY KEY,
  query TEXT NOT NULL,
  cached BOOLEAN NOT NULL DEFAULT FALSE,
  retrieved_count INT NOT NULL,
  retrieval_ms DOUBLE PRECISION NOT NULL,
  rerank_ms DOUBLE PRECISION NOT NULL,
  generation_ms DOUBLE PRECISION NOT NULL,
  total_ms DOUBLE PRECISION NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE movies_series
ADD COLUMN IF NOT EXISTS thumbnail_url TEXT;
