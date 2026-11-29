"""Each analysis's constructs (pool-constructs' `analysis_constructs.json`) as its construct authors in the corpus.

The corpus comes with no construct authors (constructs are its tasks' parents). An analysis the author rule leaves out
leaves the corpus; the rest keep their task, modality, material and shared-pattern authors and add, as construct
authors, the constructs pool-constructs gave them, or the one deactivation author. A construct that is not a node yet becomes a node with no parent and is listed, for the attachment
step. The release built this with `contrast_construct_authors.py` and `within_corpus.py` from the contrast hub.
"""
from __future__ import annotations

import collections
from typing import Any, Mapping

from .authors import DEACTIVATION
from .corpus import Corpus, is_concept


def apply_constructs(corpus: Corpus, constructs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """`constructs`: analysis id -> {"rule", "reason", "constructs", "source"}; every analysis of the corpus has one"""
    n: collections.Counter[str] = collections.Counter()
    new_nodes: set[str] = set()
    for did in list(corpus.docs):
        v = constructs[did]
        if v["rule"] is None:
            del corpus.docs[did]
            n[f"left out: {v['reason']}"] += 1
            continue
        d = corpus.docs[did]
        authors = [DEACTIVATION] if v["rule"] == DEACTIVATION else list(v["constructs"])
        for c in authors:
            if c not in corpus.parents:
                corpus.parents[c] = []
                corpus.labels[c] = c[2:] if is_concept(c) else c
                new_nodes.add(c)
        d["ids"] = d["ids"] + authors
        n[f"{v['rule']}: {v['source']}"] += 1
    corpus.recount()
    new = sorted(c for c in new_nodes if c != DEACTIVATION)
    summary = {"counts": dict(n), "analyses": len(corpus.docs), "new construct nodes": new}
    corpus.extra["construct_authors"] = {"rule": "pool-constructs", **summary}
    return summary
