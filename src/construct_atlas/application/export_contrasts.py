"""Use case: the atlas's contrast export (one row per peak of a selected analysis) and each exported analysis's
contrast identity.

Every analysis with peaks in a paper's current study is read. Its features come from the FeatureSource's record for
the paper, which is what Neurostore will hold once the records are uploaded (docs/REBUILD.md, step 1): an analysis the
record does not name, directly or through the upload's revision maps, is left out, as is a paper with no record. Its
outcome is Neurostore's, or the record's for a result analysis Neurostore holds none for.

A paper the source has no record for keeps the features Neurostore holds for its analyses, if the peak source read any.
"""
from __future__ import annotations

import collections
from typing import Any, Callable, Mapping, Optional

from ..domain.contrast_identity import identity
from ..domain.selection import FEATURE_COLUMNS, export_row, selected, significant
from ..ports.services import FeatureSource, PeakSource, RecordSink, RowSink

#: the feature columns compared between the two sources in the summary
COMPARED = ("task_ids", "has_healthy", "has_patients", "spatial_scope", "measure_type", "effect_kind")


def _same(column: str, a: Any, b: Any) -> bool:
    if column == "task_ids":
        return sorted(a or []) == sorted(b or [])
    return a == b


class ExportContrasts:
    def __init__(self, peaks: PeakSource, features: FeatureSource, sink: RowSink,
                 identities: Optional[RecordSink] = None, stem_of: Optional[Callable[[str], str]] = None):
        self.peaks, self.features, self.sink = peaks, features, sink
        self.identities, self.stem_of = identities, stem_of

    def run(self, rule: str) -> dict[str, Any]:
        papers = collections.Counter()
        peaks = collections.Counter()
        equal = collections.Counter()
        compared = 0
        analyses, kept_papers = set(), set()
        by_selection = collections.Counter()
        via_revisions: set[str] = set()
        outcome_from_record: set[str] = set()
        for paper, found in self.peaks.papers():
            fresh = self.features.for_paper(paper, found)
            papers["features from the source" if fresh is not None else "Neurostore's features (not in the source)"] += 1
            for a in found:
                if fresh is None:
                    f = a.features
                    if not f:
                        peaks["left out: no record for the paper and no Neurostore features"] += len(a.peaks)
                        continue
                elif a.key in fresh:
                    f = fresh[a.key]
                    compared += len(a.peaks)
                    for c in COMPARED:
                        equal[c] += _same(c, f.get(c), a.features.get(c)) * len(a.peaks)
                else:
                    peaks["left out: the record no longer names the analysis"] += len(a.peaks)
                    continue
                if not significant(a.outcome, a.role, f.get("record_outcome")):
                    by_selection["not a significant effect"] += len(a.peaks)
                    continue
                if not selected(f, rule):
                    by_selection["not selected"] += len(a.peaks)
                    continue
                if f.get("matched") == "revision map":
                    via_revisions.add(a.analysis_id)
                if not a.outcome and f.get("record_outcome"):
                    outcome_from_record.add(a.analysis_id)
                if self.identities is not None:
                    self._write_identity(a.analysis_id, paper, f)
                f = {c: f.get(c) for c in FEATURE_COLUMNS}
                for p in a.peaks:
                    self.sink.write(export_row(a.analysis_id, paper, f, p))
                peaks["exported"] += len(a.peaks)
                analyses.add(a.analysis_id)
                kept_papers.add(paper)
        return {
            "rule": rule,
            "papers": dict(papers),
            "peaks": dict(peaks),
            "peaks left out by the selection": dict(by_selection),
            "contrasts": len(analyses),
            "contrasts matched through a revision map": len(via_revisions & analyses),
            "contrasts whose outcome is the record's": len(outcome_from_record & analyses),
            "papers exported": len(kept_papers),
            "share of peaks whose feature equals Neurostore's": {c: round(equal[c] / compared, 4) if compared else None
                                                                 for c in COMPARED},
        }

    def _write_identity(self, analysis_id: str, paper: str, features: Mapping[str, Any]) -> None:
        ident = identity(features, self.stem_of)
        self.identities.write({
            "analysis": analysis_id, "paper": paper, "tasks": sorted(features["task_ids"]),
            "kind": features.get("contrast_kind"), "direction": features.get("contrast_direction"),
            "identity": ident.to_dict(), "poolable": ident.poolable, "material": sorted(ident.material)})
