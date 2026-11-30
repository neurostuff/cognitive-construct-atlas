"""Use case: the atlas's contrast export (one row per peak of a selected analysis), with every analysis's features
taken from a FeatureSource where it has the paper and from Neurostore's current features otherwise.

With the ns-pond catalog as the FeatureSource this is the atlas as it will be once the catalog's records are uploaded
(docs/REBUILD.md, stage 1): an analysis the paper's current record no longer names is left out, as Neurostore leaves
it out when the record is uploaded.
"""
from __future__ import annotations

import collections
from typing import Any

from ..domain.selection import FEATURE_COLUMNS, export_row, selected
from ..ports.services import FeatureSource, PeakSource, RowSink

#: the feature columns compared between the two sources in the summary
COMPARED = ("task_ids", "has_healthy", "has_patients", "spatial_scope", "measure_type", "effect_kind")


def _same(column: str, a: Any, b: Any) -> bool:
    if column == "task_ids":
        return sorted(a or []) == sorted(b or [])
    return a == b


class ExportContrasts:
    def __init__(self, peaks: PeakSource, features: FeatureSource, sink: RowSink):
        self.peaks, self.features, self.sink = peaks, features, sink

    def run(self, rule: str) -> dict[str, Any]:
        papers = collections.Counter()
        peaks = collections.Counter()
        equal = collections.Counter()
        compared = 0
        analyses, kept_papers = set(), set()
        for paper, found in self.peaks.papers():
            fresh = self.features.for_paper(paper, found)
            papers["features from the source" if fresh is not None else "Neurostore's features (not in the source)"] += 1
            for a in found:
                if fresh is None:
                    f = a.features
                elif a.key in fresh:
                    f = fresh[a.key]
                    compared += len(a.peaks)
                    for c in COMPARED:
                        equal[c] += _same(c, f.get(c), a.features.get(c)) * len(a.peaks)
                else:
                    peaks["left out: the record no longer names the analysis"] += len(a.peaks)
                    continue
                if not selected(f, rule):
                    continue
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
            "contrasts": len(analyses),
            "papers exported": len(kept_papers),
            "share of peaks whose feature equals Neurostore's": {c: round(equal[c] / compared, 4) if compared else None
                                                                 for c in COMPARED},
        }
