-- Production's significant analyses with peaks, one row per peak, for `construct-atlas export-contrasts`. Read-only.
-- Every analysis Neurostore has features for (the analyses of each paper's current study that its latest record
-- names), with its record key (source_id), its sign split, and its current features (used for papers the feature
-- source lacks). The atlas selection itself is applied later (construct_atlas.domain.selection).
-- Columns (tab-separated, no header): analysis_id, base_study_id, key, split half, split original, has_healthy,
-- has_patients, spatial_scope, measure_type, effect_kind, is_meta_analysis, task_ids, task_family_ids,
-- contrast_positive, contrast_negative, contrast_key_ids, x, y, z, space.
BEGIN READ ONLY;
SET paradedb.planner_warnings = 'off';
\copy (SELECT f.analysis_id, f.base_study_id, coalesce(a.source_id, ''), coalesce(a.metadata_->'split'->>'half', ''), coalesce(a.metadata_->'split'->>'original_analysis', ''), coalesce(f.has_healthy::text, ''), coalesce(f.has_patients::text, ''), coalesce(f.spatial_scope, ''), coalesce(f.measure_type, ''), coalesce(f.effect_kind, ''), coalesce(f.is_meta_analysis::text, ''), coalesce(array_to_string(f.task_ids, ','), ''), coalesce(array_to_string(f.task_family_ids, ','), ''), translate(coalesce(f.contrast_positive, ''), E'\t\n\r', '   '), translate(coalesce(f.contrast_negative, ''), E'\t\n\r', '   '), coalesce(array_to_string(f.contrast_key_ids, ','), ''), p.x, p.y, p.z, coalesce(p.space, '') FROM analysis_features f JOIN analyses a ON a.id = f.analysis_id JOIN points p ON p.analysis_id = f.analysis_id WHERE a.outcome = 'significant_effect') TO STDOUT
ROLLBACK;
