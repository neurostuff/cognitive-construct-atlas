"""Use case: the atlas's contrast export (one row per peak of a selected contrast) and each exported contrast's
identity.

Every analysis with peaks in a paper's current study is read. Its features come from the FeatureSource's record for
the paper, which is what Neurostore will hold once the records are uploaded (docs/REBUILD.md, step 1): an analysis the
record does not name is left out, as is a paper with no record. Its outcome is Neurostore's, or the record's for a
result analysis Neurostore holds none for.

An analysis whose coordinate sets belong to several record analyses is several contrasts with the same peaks, each
exported under the document id `<analysis id>#<record analysis id>`; an analysis with one record analysis keeps its id.
"""
from __future__ import annotations

import collections
from typing import Any, Callable, Mapping, Optional

from ..domain.contrast_identity import identity
from ..domain.selection import export_row, selected, significant
from ..ports.services import FeatureSource, PeakSource, RecordSink, RowSink

class ExportContrasts:
    def __init__(self, peaks: PeakSource, features: FeatureSource, sink: RowSink,
                 identities: Optional[RecordSink] = None, stem_of: Optional[Callable[[str], str]] = None):
        self.peaks, self.features, self.sink = peaks, features, sink
        self.identities, self.stem_of = identities, stem_of

    def run(self, rule: str) -> dict[str, Any]:
        papers = collections.Counter()
        peaks = collections.Counter()
        analyses, kept_papers = set(), set()
        by_selection = collections.Counter()
        outcome_from_record: set[str] = set()
        for paper, found in self.peaks.papers():
            fresh = self.features.for_paper(paper, found)
            papers["with a record" if fresh is not None else "no record"] += 1
            for a in found:
                if fresh is None:
                    peaks["left out: no record for the paper"] += len(a.peaks)
                    continue
                if a.key not in fresh:
                    peaks["left out: the record does not name the analysis"] += len(a.peaks)
                    continue
                described = fresh[a.key]
                if not described:
                    peaks["left out: features not computable"] += len(a.peaks)
                    continue
                for record_analysis, f in described.items():
                    doc = a.analysis_id if len(described) == 1 else f"{a.analysis_id}#{record_analysis}"
                    if not significant(a.outcome, a.role, f.get("record_outcome")):
                        by_selection["not a significant effect"] += len(a.peaks)
                        continue
                    if not selected(f, rule):
                        by_selection["not selected"] += len(a.peaks)
                        continue
                    if not a.outcome and f.get("record_outcome"):
                        outcome_from_record.add(doc)
                    if self.identities is not None:
                        self._write_identity(doc, a.analysis_id, record_analysis, paper, f)
                    for p in a.peaks:
                        self.sink.write(export_row(doc, paper, f, p))
                    peaks["exported"] += len(a.peaks)
                    analyses.add(doc)
                    kept_papers.add(paper)
        return {
            "rule": rule,
            "papers": dict(papers),
            "peaks": dict(peaks),
            "peaks left out by the selection": dict(by_selection),
            "contrasts": len(analyses),
            "contrasts whose outcome is the record's": len(outcome_from_record),
            "papers exported": len(kept_papers),
        }

    def _write_identity(self, doc: str, analysis_id: str, record_analysis: str, paper: str,
                        features: Mapping[str, Any]) -> None:
        ident = identity(features, self.stem_of)
        self.identities.write({
            "analysis": doc, "neurostore_analysis": analysis_id, "record_analysis": record_analysis, "paper": paper, "tasks": sorted(features["task_ids"]),
            "kind": features.get("contrast_kind"), "direction": features.get("contrast_direction"),
            "identity": ident.to_dict(), "poolable": ident.poolable, "material": sorted(ident.material),
            "modality": {"stimulus": features.get("stimulus_modalities") or [],
                         "response": features.get("response_modalities") or [], "stimuli": features.get("stimuli") or []}})
