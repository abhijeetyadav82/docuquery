CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    document_name TEXT NOT NULL,
    chunk_text  TEXT NOT NULL,
    embedding   vector(384),
    page_num    INTEGER
);

-- No ANN index at this corpus size. With a few hundred chunks, exact
-- (sequential-scan) KNN is sub-millisecond and gives perfect recall. An
-- ivfflat index here only added approximation error — Postgres's default
-- ivfflat.probes=1 scans ~1 of 50 lists (~2% of vectors) — for zero speed
-- benefit. Add ivfflat/hnsw (and REINDEX after bulk loads + tune probes)
-- only when the table reaches ~10^5+ rows.
