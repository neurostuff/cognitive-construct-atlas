-- Every analysis with peaks in each paper's current pipeline study, whatever its outcome or features, one row per peak,
-- for `construct-atlas export-contrasts` and `carry-over`. Read-only.
-- Columns (tab-separated, no header): analysis_id, base_study_id, key (source_id), split half, split original, outcome,
-- role, x, y, z, space. The atlas selection and the outcome from the record are applied later (construct_atlas).
BEGIN READ ONLY;
\copy (SELECT a.id, s.base_study_id, coalesce(a.source_id, ''), coalesce(a.metadata_->'split'->>'half', ''), coalesce(a.metadata_->'split'->>'original_analysis', ''), coalesce(a.outcome, ''), coalesce(a.role, ''), p.x, p.y, p.z, coalesce(p.space, '') FROM analyses a JOIN studies s ON s.id = a.study_id JOIN points p ON p.analysis_id = a.id WHERE s.source = 'study_schema') TO STDOUT
ROLLBACK;
