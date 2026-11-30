"""Use case: check that a feature function reproduces Neurostore's stored features from Neurostore's own records.

The contrast export computes features with Neurostore's code from records Neurostore has not seen yet; this check runs
that code on records Neurostore has stored and compares every column with the features it holds. Any difference means
the code and the deployed Neurostore disagree, and the export would not be what production will hold.
"""
from __future__ import annotations

import collections
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..domain.selection import FEATURE_COLUMNS
from ..ports.services import SourceAnalysis

#: (record, analyses) -> {key: features}, as a FeatureSource computes them for one paper
FeatureFunction = Callable[[Mapping[str, Any], Sequence[SourceAnalysis]], Mapping[str, Mapping[str, Any]]]


def _norm(v: Any) -> Any:
    return sorted(v) if isinstance(v, list) else v


def check_features(papers: Iterable[Mapping[str, Any]], compute: FeatureFunction) -> dict[str, Any]:
    """papers: {"base_study_id", "record", "features": [{"key", "split", <FEATURE_COLUMNS>}]} as sql/feature_parity.sql
    writes them"""
    differ = collections.Counter()
    examples: dict[str, list] = collections.defaultdict(list)
    analyses = missing = n_papers = 0
    for p in papers:
        n_papers += 1
        stored = p.get("features") or []
        found = [SourceAnalysis(s.get("analysis_id", ""), s["key"], (s.get("split") or {}).get("half", ""),
                                (s.get("split") or {}).get("original_analysis", "")) for s in stored]
        mine = compute(p["record"], found)
        for s in stored:
            m = mine.get(s["key"])
            if m is None:
                missing += 1
                continue
            analyses += 1
            for c in FEATURE_COLUMNS:
                if _norm(s.get(c)) != _norm(m.get(c)):
                    differ[c] += 1
                    if len(examples[c]) < 3:
                        examples[c].append({"paper": p["base_study_id"], "key": s["key"], "stored": s.get(c),
                                            "computed": m.get(c)})
    return {"papers": n_papers, "analyses compared": analyses, "analyses not computed": missing,
            "differences": dict(differ), "examples": dict(examples),
            "identical": analyses > 0 and not differ and not missing}
