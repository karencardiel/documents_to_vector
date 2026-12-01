-- Part 6 SQL analysis. Run with:
--   docker compose exec -T db psql -U user -d document_pipeline -f /dev/stdin < evaluation/sql_analysis.sql
-- (it uses a stored e5_correct vector as the query vector so it runs without the embedding model;
--  evaluation/explain_query.py does the same with a real embedded query text.)

\echo '== 1. How many vectors, how large is the table =='
SELECT (SELECT COUNT(*) FROM documents)                         AS documents,
       (SELECT COUNT(*) FROM documents WHERE active)            AS active_documents,
       (SELECT COUNT(*) FROM chunks)                            AS chunks,
       (SELECT COUNT(*) FROM chunk_embeddings)                  AS vectors,
       pg_size_pretty(pg_total_relation_size('chunk_embeddings')) AS embeddings_total,
       pg_size_pretty(pg_relation_size('chunk_embeddings'))     AS embeddings_heap,
       pg_size_pretty(pg_indexes_size('chunk_embeddings'))      AS embeddings_indexes,
       pg_size_pretty(pg_total_relation_size('chunks'))         AS chunks_total;

\echo '== 2. Vectors and bytes per configuration (pg_column_size = stored size incl. header) =='
SELECT model_key, MIN(dimension) AS dim, COUNT(*) AS vectors,
       ROUND(AVG(pg_column_size(embedding))) AS avg_bytes_per_vector,
       pg_size_pretty(SUM(pg_column_size(embedding))) AS raw_vector_bytes
FROM chunk_embeddings GROUP BY model_key ORDER BY model_key;

\echo '== 3. EXPLAIN ANALYZE: normal exact query (no lifecycle filter) =='
EXPLAIN (ANALYZE, BUFFERS)
SELECT c.id, d.filename, 1 - (e.embedding <=> q.v) AS similarity
FROM (SELECT embedding AS v FROM chunk_embeddings WHERE model_key='e5_correct' LIMIT 1) q,
     chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id JOIN documents d ON d.id=c.document_id
WHERE e.model_key='e5_correct'
ORDER BY e.embedding <=> q.v LIMIT 5;

\echo '== 4. EXPLAIN ANALYZE: same query with the active-only filter (what the app runs) =='
EXPLAIN (ANALYZE, BUFFERS)
SELECT c.id, d.filename, 1 - (e.embedding <=> q.v) AS similarity
FROM (SELECT embedding AS v FROM chunk_embeddings WHERE model_key='e5_correct' LIMIT 1) q,
     chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id JOIN documents d ON d.id=c.document_id
WHERE e.model_key='e5_correct' AND d.active=TRUE AND d.index_status='COMPLETED'
ORDER BY e.embedding <=> q.v LIMIT 5;

\echo '== 5. EXPLAIN ANALYZE: active-only filter with 1 document deactivated (rolled back) =='
BEGIN;
UPDATE documents SET active = FALSE WHERE filename = 'Inteligencia_artificial.pdf';
EXPLAIN (ANALYZE, BUFFERS)
SELECT c.id, d.filename, 1 - (e.embedding <=> q.v) AS similarity
FROM (SELECT embedding AS v FROM chunk_embeddings WHERE model_key='e5_correct' LIMIT 1) q,
     chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id JOIN documents d ON d.id=c.document_id
WHERE e.model_key='e5_correct' AND d.active=TRUE AND d.index_status='COMPLETED'
ORDER BY e.embedding <=> q.v LIMIT 5;
ROLLBACK;
