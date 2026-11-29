"""Use case: carry the previous release's contrast-level evidence onto the current analyses (docs/V4_CONTRASTS.md
§4, step 1).

Each analysis of the release corpus is traced to its successor among the current analyses (`domain/carry_trace.py`).
What goes with it: the corpus's concept authors (the contrast-level constructs, with the phase reading and the audit's
changes already applied), whether the analysis had a phase reading, and whether the audit judged it.

Two release analyses can reach one successor (duplicates the release folded); the lowest id carries and the others
are counted. An analysis with no key in Neurostore's key list, or no successor, is counted with its reason.
"""
from __future__ import annotations

import collections
from typing import Any, Collection, Mapping

from ..domain.carry_trace import Analysis, rounded, trace
from ..domain.corpus import is_concept
from ..ports.services import PeakSource, RevisionSource
from ..ports.stores import CorpusRepository, TableSink


class CarryOver:
    def __init__(self, corpus: CorpusRepository, peaks: PeakSource, revisions: RevisionSource,
                 keys: Mapping[str, tuple[str, str]], sink: TableSink):
        self.corpus, self.peaks, self.revisions, self.keys, self.sink = corpus, peaks, revisions, keys, sink

    def run(self, corpus_name: str, phase: Collection[str], audited: Collection[str]) -> dict[str, Any]:
        release = self.corpus.load(corpus_name)
        current = [Analysis(a.analysis_id, paper, a.key, rounded(a.peaks))
                   for paper, found in self.peaks.papers() for a in found]
        old, missing = [], []
        for aid in sorted(release.docs):
            paper_key = self.keys.get(aid)
            if paper_key is None:
                missing.append(aid)
            else:
                old.append(Analysis(aid, paper_key[0], paper_key[1], rounded(release.docs[aid]["foci"])))
        traced = trace(old, current, self.revisions.steps)
        counts: collections.Counter[str] = collections.Counter()
        carried: dict[str, dict[str, Any]] = {}
        for o in old:
            s = traced[o.id]
            if s.target is None:
                counts[f"not carried: {s.how}"] += 1
            elif s.target in carried:
                counts["not carried: another analysis already carried onto the successor"] += 1
            else:
                counts[f"carried: {s.how}"] += 1
                carried[s.target] = {
                    "from": o.id, "how": s.how, "phase": o.id in phase, "audited": o.id in audited,
                    "constructs": [i for i in release.docs[o.id]["ids"] if is_concept(i)]}
        if missing:
            counts["not carried: no key in Neurostore's list"] = len(missing)
        self.sink.write_json("carry_map", {o.id: {"target": traced[o.id].target, "how": traced[o.id].how} for o in old})
        self.sink.write_json("carried", carried)
        return {"release analyses": len(release.docs), "carried": len(carried), "counts": dict(counts)}
