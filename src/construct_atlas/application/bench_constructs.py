"""Use case: score every construct source on the carried analyses, leaving each analysis's paper out
(`domain/benchmark.py`; docs/V4_CONTRASTS.md §5).

Truth is the exported analyses the author rule gives their own constructs (`domain/authors.py`) that carry the
release's constructs (`application/carry_over.py`), when those were read from the analysis (`release_source`). Every
carried analysis with constructs is evidence for the pooled levels, whatever its tier, as in `pool-constructs`.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable, Mapping, Optional, Sequence

from ..domain.authors import OWN, author_rule
from ..domain.benchmark import SPECIFIC, Predict, Truth, chain, half, release_source, score, specific
from ..domain.claims import Credit, claims_level
from ..domain.contrast_identity import ContrastIdentity
from ..domain.pooling import Carried, Level, coarse_level, gated, identity_level, task_constructs
from ..ports.catalogs import ContrastCatalog, TaskInventory
from ..ports.stores import CorpusRepository, TableSink


#: tiers made by the old claims pipeline: left out when a claims source is scored
CLAIMS_TIERS = frozenset({"claims", "hierarchy_claims"})
GRID_P, GRID_ARTICLES, GRID_TOP = (0.5, 0.7, 0.8, 0.9, 0.95), (1, 2, 3), (1, 2, 3, None)
GRID_PAPERS = (2, 3, 4)


def _on_identity(level: Level) -> Predict:
    def predict(t: Truth, exclude: frozenset) -> Optional[frozenset[str]]:
        return level(t.identity, exclude, False) if t.identity is not None else None
    return predict


def _task(t: Truth, exclude: frozenset) -> Optional[frozenset[str]]:
    return t.fallback or None


class BenchConstructs:
    def __init__(self, corpus: CorpusRepository, hub: ContrastCatalog, inventory: TaskInventory, sink: TableSink):
        self.corpus, self.hub, self.inventory, self.sink = corpus, hub, inventory, sink

    def run(self, corpus_name: str, identities: Iterable[Mapping[str, Any]], carried: Mapping[str, Mapping[str, Any]],
            tiers: Mapping[str, Mapping[str, Any]], assign: Mapping[str, Mapping[str, Any]],
            claims: Optional[Mapping[str, Sequence[Credit]]] = None, reps: int = 1000) -> dict[str, Any]:
        """`claims`: each claims source's credits; its threshold, article count and number of constructs are tuned on
        the tuning half, against truth not made by the old claims pipeline"""
        release = self.corpus.load(corpus_name)
        parents = release.parents
        members: dict[tuple, list[Carried]] = {}
        truth: list[Truth] = []
        sources: dict[str, int] = {}
        for r in sorted(identities, key=lambda r: r["analysis"]):
            aid = r["analysis"]
            rule, _ = author_rule(r["kind"], r["direction"], bool(r["tasks"]))
            own = frozenset((carried.get(aid) or {}).get("constructs") or ())
            if rule != OWN or not own:
                continue
            ident = ContrastIdentity.from_dict(r["identity"])
            key = ident.key("pool") if ident.poolable else None
            fallback = task_constructs(parents, r["tasks"])
            if key is not None:
                members.setdefault(key, []).append(Carried(aid, r["paper"], own, fallback))
            src = self._release_source(carried[aid]["from"], release, tiers, assign)
            sources[src] = sources.get(src, 0) + 1
            if specific(src):
                truth.append(Truth(aid, r["paper"], own, src, fallback, key, self._family(r["tasks"]), r["kind"]))
        tune = [t for t in truth if half(t.paper) == "tune"]
        no_claims = [t for t in truth if t.tier not in CLAIMS_TIERS]
        levels: dict[str, Level] = {
            "identity pool": gated(identity_level(members), members, parents, unscored_passes=False),
            "coarse": coarse_level(members),
        }
        levels["coarse, gated"] = gated(levels["coarse"], members, parents, unscored_passes=True)
        tune_no_claims = [t for t in tune if t.tier not in CLAIMS_TIERS]
        papers_grid = {m: _on_identity(gated(coarse_level(members, m), members, parents, unscored_passes=True))
                       for m in GRID_PAPERS}
        by_papers, _ = score(tune, papers_grid, parents, reps=0, halves=("all",))
        tuned: dict[str, Any] = {"coarse, gated: tune release by min papers": {
            m: round(by_papers["all"][m]["release"], 4) for m in GRID_PAPERS}}
        variants: dict[str, tuple[Sequence[Credit], Any]] = {}
        for name, found in (claims or {}).items():
            if found and len(found[0].key) == 4:
                variants[f"{name}, identity"] = (found, lambda k: k)
            variants[f"{name}, compared"] = ([replace(c, key=c.key[:3]) for c in found], lambda k: k[:3])
        if len(claims or {}) > 1:
            variants["claims, compared"] = ([c for found, _ in (v for k, v in variants.items() if k.endswith(", compared"))
                                             for c in found], lambda k: k[:3])
        for name, (found, key_of) in variants.items():
            grid = {(p, m, top): _on_identity(claims_level(found, p, m, top, key_of))
                    for p in GRID_P for m in GRID_ARTICLES for top in GRID_TOP}
            scores, _ = score(tune_no_claims, grid, parents, reps=0, halves=("all",))
            best = max(grid, key=lambda g: (scores["all"][g]["release"], -g[1], g[0]))
            tuned[name] = {"p": best[0], "min articles": best[1], "top": best[2], "credits": len(found),
                           "tune release by p, min articles, top": {str(g): round(scores["all"][g]["release"], 4)
                                                                    for g in grid}}
            levels[name] = claims_level(found, *best, key_of)
            levels[f"{name}, gated"] = gated(levels[name], members, parents, unscored_passes=True)
        predictors: dict[str, Predict] = {"task": _task, **{k: _on_identity(v) for k, v in levels.items()}}
        predictors["identity pool > coarse, gated"] = chain(predictors["identity pool"], predictors["coarse, gated"])
        if claims:
            # the order the tuning half supports: each level by its score where it predicts
            where, _ = score([t for t in no_claims if half(t.paper) == "tune"],
                             {k: predictors[k] for k in ("identity pool", "coarse, gated", *(f"{n}, gated" for n in variants))},
                             parents, reps=0, halves=("all",))
            order = sorted(where["all"], key=lambda k: -(where["all"][k]["where predicting"] or 0))
            tuned["chain order"] = order
            predictors["chain: " + " > ".join(order)] = chain(*(predictors[k] for k in order))
        groups = {"tier": lambda t: t.tier, "family": lambda t: t.family, "frame": lambda t: str(t.frame)}
        summary, per = score(truth, predictors, parents, groups, reps)
        out = {"truth": len(truth), "carried own-rule analyses by release source": dict(sorted(sources.items())),
               "specific tiers": sorted(SPECIFIC), "identities with carried evidence": len(members),
               "claims tuned": tuned, "all specific tiers": summary}
        if claims:
            out["without the claims tier"], _ = score(no_claims, predictors, parents, groups, reps)
        self.sink.write_json("verdicts", per)
        self.sink.write_json("bench", out)
        return out

    def _release_source(self, rid: str, release, tiers, assign) -> str:
        a = assign.get(rid)
        doc = release.docs.get(rid) or {"ids": []}
        tier = (tiers.get(rid) or {}).get("tier") or ""
        task_has = bool(task_constructs(release.parents, release.tasks_of(doc)))
        return release_source(self.hub.kind(a["hub"]) if a else None, (a or {}).get("sign", 1), tier, task_has)

    def _family(self, tasks) -> str:
        fams = sorted({(self.inventory.get(t) or {}).get("family") or t for t in tasks})
        return fams[0] if len(fams) == 1 else "several"

