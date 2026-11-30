"""Which analyses enter the atlas, and the export row each of their peaks becomes.

An analysis's features are Neurostore's `analysis_features` columns (neurostore.ingest.analysis_features), whichever
source computed them. The selection is the original task-networks export's (sql/export_contrasts.sql in
neurostore-task-networks): healthy participants only, whole brain, BOLD, a plain comparison, a comparison with a
baseline or a one-sided effect (the record's `contrast_kind`: `condition_vs_condition`, `condition_vs_baseline`,
`main_effect`; Neurostore's `effect_kind` that stood for this, `contrast` or `simple_effect`, is gone), not a
meta-analysis, at least one task label. Its peaks come from analyses reported as a significant effect; that filter is
`significant` below.

Health has two rules:
- `healthy-only`: a healthy group and no patient group (the original export);
- `unstated-is-healthy` (James, 2026-11-28: "if a group does not have any conditions, they should be considered
  healthy"): also an analysis whose groups state no health at all (both columns null).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

RULES = ("healthy-only", "unstated-is-healthy")

#: the export's columns, in order (no header; the task-networks `build` command reads them by position)
EXPORT_COLUMNS = ("analysis_id", "base_study_id", "task_ids", "task_family_ids", "effect_kind", "contrast_positive",
                  "contrast_negative", "contrast_key_ids", "x", "y", "z", "space")

#: the feature columns the selection and the export read
FEATURE_COLUMNS = ("task_ids", "task_family_ids", "has_healthy", "has_patients", "spatial_scope", "measure_type",
                   "effect_kind", "is_meta_analysis", "contrast_positive", "contrast_negative", "contrast_key_ids")


#: the modality columns the corpus's modality and material authors read (the analysis's tasks' `stimulus_modality` and
#: `response_modality`); the tasks' stimuli text is read from the features' display as `stimuli`
MODALITY_COLUMNS = ("stimulus_modalities", "response_modalities")


#: the columns the contrast identity and the author rule read (neurostuff/neurostore#1978; `contrast_direction` is
#: study_schema's, in the key since study_schema#66)
IDENTITY_COLUMNS = ("contrast_kind", "contrast_direction", "contrast_positive_facets", "contrast_negative_facets",
                    "contrast_held_facets")


def significant(outcome: Optional[str], role: Optional[str], record_outcome: Optional[str]) -> bool:
    """whether an analysis reports a significant effect: Neurostore's outcome, or, where it holds none, the record's
    for a result analysis (what Neurostore's ingest does on upload)"""
    return (outcome or (record_outcome if role == "result" else None)) == "significant_effect"


#: the contrast kinds the atlas takes, and the export column's older vocabulary for each (`effect_kind`, which the
#: export's reader still takes)
KINDS = {"condition_vs_condition": "contrast", "condition_vs_baseline": "contrast", "main_effect": "simple_effect"}


def is_healthy(features: Mapping[str, Any], rule: str) -> bool:
    if rule not in RULES:
        raise ValueError(f"unknown health rule {rule!r}; one of {RULES}")
    healthy, patients = features.get("has_healthy"), features.get("has_patients")
    if healthy is True and patients is False:
        return True
    return rule == "unstated-is-healthy" and healthy is None and patients is None


def selected(features: Mapping[str, Any], rule: str) -> bool:
    return (is_healthy(features, rule)
            and features.get("spatial_scope") == "whole_brain"
            and features.get("measure_type") == "bold_response"
            and features.get("contrast_kind") in KINDS
            and not features.get("is_meta_analysis")
            and bool(features.get("task_ids")))


def _flat(text: Optional[str]) -> str:
    """a side name on one TSV line"""
    return (text or "").replace("\t", " ").replace("\n", " ").replace("\r", " ")


def export_row(analysis_id: str, paper: str, features: Mapping[str, Any], peak: Sequence[str]) -> list[str]:
    """one peak (x, y, z, space as the source wrote them) of a selected analysis, in EXPORT_COLUMNS order"""
    return [analysis_id, paper, ",".join(features["task_ids"]), ",".join(features.get("task_family_ids") or []),
            KINDS[features["contrast_kind"]], _flat(features.get("contrast_positive")), _flat(features.get("contrast_negative")),
            ",".join(features.get("contrast_key_ids") or []), *peak]
