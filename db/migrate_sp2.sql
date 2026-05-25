-- SP2: add strategy column and update index
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS strategy TEXT NOT NULL DEFAULT 'fixed';

-- drop old index, recreate including strategy so per-strategy queries stay fast
DROP INDEX IF EXISTS chunks_embedding_idx;

CREATE INDEX IF NOT EXISTS chunks_embedding_strategy_idx
    ON chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 50);

CREATE INDEX IF NOT EXISTS chunks_strategy_idx ON chunks (strategy);
