-- The record key of every analysis in a pipeline study, current or superseded by a revision, for `construct-atlas
-- carry-over`: the previous release's analyses are looked up here. Read-only.
-- Columns (tab-separated, no header): analysis_id, base_study_id, key (source_id).
BEGIN READ ONLY;
\copy (SELECT a.id, s.base_study_id, coalesce(a.source_id, '') FROM analyses a JOIN studies s ON s.id = a.study_id WHERE s.source IN ('study_schema', 'study_schema:superseded')) TO STDOUT
ROLLBACK;
