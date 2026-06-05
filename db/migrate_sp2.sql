-- SP2: add strategy column
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS strategy TEXT NOT NULL DEFAULT 'fixed';

-- Drop the premature ivfflat index(es). At this corpus size, exact
-- (sequential-scan) KNN is both faster and more accurate than approximate
-- ivfflat: the default probes=1 scanned only ~1 of 50 lists (~2% of vectors),
-- returning 2 hits when asked for 50, and ivfflat centroids are frozen at
-- build time so they go stale after a bulk re-ingest. Reintroduce ivfflat/hnsw
-- (with REINDEX-after-load + tuned probes) only at ~10^5+ rows.
DROP INDEX IF EXISTS chunks_embedding_idx;
DROP INDEX IF EXISTS chunks_embedding_strategy_idx;

-- btree on strategy is cheap and still helps the per-strategy WHERE filter
CREATE INDEX IF NOT EXISTS chunks_strategy_idx ON chunks (strategy);
