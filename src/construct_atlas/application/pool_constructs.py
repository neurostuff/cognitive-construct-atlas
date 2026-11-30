"""Use case: every exported analysis's constructs, by the author rule, the carried evidence, and the levels gated
against the task fallback (docs/V4_CONTRASTS.md §3-5).

Analyses are the export's identity records. The author rule (`domain/authors.py`) says what an analysis takes:
- the task's constructs, or the deactivation author, by its kind and direction;
- for the rest, the first source that has some, in the order the benchmark measured: its own carried constructs, its
  identity's pool, the coarse level (the same task and compared conditions, any held), the literature claims about
  the compared conditions, its task's constructs.
Levels are built only for plain comparisons, from papers the release carried and from literature claims, and each is
used for an identity only where its gate passes (or the identity has no carried analysis to gate it with).
Analyses the rule leaves out are listed with the reason. A carried analysis whose contrast was not exported under its
id (not exported, or split into several contrasts) is counted.
"""
from __future__ import annotations

import collections
import json
from typing import Any, Iterable, Mapping, Sequence

from ..domain.authors import DEACTIVATION, OWN, TASK, author_rule
from ..domain.contrast_identity import ContrastIdentity
from ..domain.claims import Credit, claims_level
from ..domain.pooling import (MIN_PAPERS, Carried, coarse_level, gate, gated, own_source, pool, task_constructs,
                              votes)
from ..ports.stores import CorpusRepository, TableSink


def _pool_key(identity: ContrastIdentity) -> str:
    task, positive, negative, held = identity.key("pool")
    return json.dumps([sorted(task), sorted(positive), sorted(negative), sorted(held)])


#: the literature claims' pooling, tuned on the benchmark's tuning half (docs/V4_CONTRASTS.md §5): a construct credited
#: at p >= 0.5 in 1 article (2 when only to the reversed comparison), every such construct
CLAIM_P, CLAIM_ARTICLES, CLAIM_TOP = 0.5, 1, None


class PoolConstructs:
    def __init__(self, corpus: CorpusRepository, sink: TableSink):
        self.corpus, self.sink = corpus, sink

    def run(self, corpus_name: str, identities: Iterable[Mapping[str, Any]],
            carried: Mapping[str, Mapping[str, Any]], claims: Sequence[Credit]) -> dict[str, Any]:
        """`claims`: the literature claims' credits, keyed by (task, positive, negative)"""
        parents = self.corpus.load(corpus_name).parents
        records = list(identities)
        members: dict[str, list[Carried]] = collections.defaultdict(list)
        by_identity: dict[tuple, list[Carried]] = collections.defaultdict(list)
        keyed: dict[str, ContrastIdentity] = {}
        for r in records:
            ident = ContrastIdentity.from_dict(r["identity"])
            if ident.poolable:
                key = _pool_key(ident)
                keyed[key] = ident
                own = frozenset(carried.get(r["analysis"], {}).get("constructs", ()))
                if own:
                    m = Carried(r["analysis"], r["paper"], own, task_constructs(parents, r["tasks"]))
                    members[key].append(m)
                    by_identity[ident.key("pool")].append(m)
        coarse = gated(coarse_level(by_identity), by_identity, parents, unscored_passes=True)
        literature = gated(claims_level(claims, CLAIM_P, CLAIM_ARTICLES, CLAIM_TOP, lambda k: k[:3]), by_identity, parents,
                           unscored_passes=True)
        pools: dict[str, dict[str, Any]] = {}
        admitted: dict[str, frozenset[str]] = {}
        for key, ms in sorted(members.items()):
            if len(votes(ms)) < MIN_PAPERS:
                continue
            g, constructs = gate(ms, parents), pool(votes(ms))
            used = g.passed and bool(constructs)
            pools[key] = {"identity": keyed[key].to_dict(), "papers": len(votes(ms)), "analyses": len(ms),
                          "pool": sorted(constructs), "scored": g.scored, "pool score": g.pool_score,
                          "fallback score": g.fallback_score, "agreement": g.counts, "used": used}
            if used:
                admitted[key] = constructs
        out: dict[str, dict[str, Any]] = {}
        counts: collections.Counter[str] = collections.Counter()
        for r in records:
            rule, reason = author_rule(r["kind"], r["direction"], bool(r["tasks"]))
            task = task_constructs(parents, r["tasks"])
            if rule is None:
                out[r["analysis"]] = {"paper": r["paper"], "rule": None, "reason": reason, "constructs": []}
                counts[f"left out: {reason}"] += 1
                continue
            if rule == DEACTIVATION:
                constructs, source = frozenset(), DEACTIVATION
            elif rule == TASK:
                constructs, source = task, TASK if task else "none"
            else:
                ident = ContrastIdentity.from_dict(r["identity"])
                key = ident.key("pool")
                levels = [("pool", admitted.get(_pool_key(ident), frozenset())),
                          ("coarse", coarse(key, frozenset()) or frozenset()),
                          ("claims", literature(key, frozenset()) or frozenset())] if ident.poolable else []
                own = frozenset(carried.get(r["analysis"], {}).get("constructs", ()))
                constructs, source = own_source(own, levels, task)
            out[r["analysis"]] = {"paper": r["paper"], "rule": rule, "reason": "", "constructs": sorted(constructs),
                                  "source": source}
            counts[f"{rule}: {source}"] += 1
        self.sink.write_json("analysis_constructs", out)
        self.sink.write_json("pools", pools)
        counts["carried constructs not applied: no exported contrast under the id"] = len(
            set(carried) - {r["analysis"] for r in records})
        return {"analyses": len(records), "counts": dict(counts), "identities with 2+ papers": len(pools),
                "pools used": len(admitted)}
