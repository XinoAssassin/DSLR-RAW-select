-- 0005_embeddings_hnsw.sql -- HNSW ANN index for 50k+ photo semantic search (siglip2_b16).
--
-- Runs inside the migration runner's transaction: no BEGIN / COMMIT / CONCURRENTLY here.
--
-- embeddings.vec is an untyped halfvec so multiple models share the table; pgvector HNSW
-- requires a fixed dimension, so the partial index casts vec::halfvec(768) scoped to
-- model = 'siglip2_b16' AND dim = 768. AnalysisRepository.search uses the matching cast
-- expression so PostgreSQL's planner selects this HNSW index.

CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw_siglip2_b16
    ON embeddings USING hnsw ((vec::halfvec(768)) halfvec_cosine_ops)
    WHERE model = 'siglip2_b16' AND dim = 768;
