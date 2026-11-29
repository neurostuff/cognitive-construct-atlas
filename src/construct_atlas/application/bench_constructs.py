"""Use case: score every construct source on the carried analyses, leaving each analysis's paper out
(`domain/benchmark.py`; docs/V4_CONTRASTS.md §5).

Truth is the exported analyses the author rule gives their own constructs (`domain/authors.py`) that carry the
release's constructs (`application/carry_over.py`), when those were read from the analysis (`release_source`). Every
carried analysis with constructs is evidence for the pooled levels, whatever its tier, as in `pool-constructs`.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from ..domain.authors import OWN, author_rule
from ..domain.benchmark import SPECIFIC, Predict, Truth, chain, release_source, score, specific
from ..domain.contrast_identity import ContrastIdentity
from ..domain.pooling import Carried, Level, coarse_level, gated, identity_level, task_constructs
from ..ports.catalogs import ContrastCatalog, TaskInventory
from ..ports.stores import CorpusRepository, TableSink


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
            reps: int = 1000) -> dict[str, Any]:
        release = self.corpus.load(corpus_name)
        parents = release.parents
        first: dict[str, Mapping[str, Any]] = {}
        lines: dict[str, int] = {}
        for r in identities:
            first.setdefault(r["analysis"], r)
            lines[r["analysis"]] = lines.get(r["analysis"], 0) + 1
        members: dict[tuple, list[Carried]] = {}
        truth: list[Truth] = []
        sources: dict[str, int] = {}
        for aid, r in sorted(first.items()):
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
        levels = {
            "identity pool": gated(identity_level(members), members, parents, unscored_passes=False),
        }
        for rule in ("shared", "majority"):
            coarse = coarse_level(members, parents, rule)
            levels[f"coarse {rule}"] = coarse
            levels[f"coarse {rule}, gated"] = gated(coarse, members, parents, unscored_passes=True)
        predictors: dict[str, Predict] = {"task": _task, **{k: _on_identity(v) for k, v in levels.items()}}
        for rule in ("shared", "majority"):
            predictors[f"identity pool > coarse {rule}, gated"] = chain(
                predictors["identity pool"], predictors[f"coarse {rule}, gated"])
        summary, per = score(truth, predictors, parents,
                             {"tier": lambda t: t.tier, "family": lambda t: t.family, "frame": lambda t: str(t.frame)},
                             reps)
        self.sink.write_json("verdicts", per)
        out = {"truth": len(truth), "carried own-rule analyses by release source": dict(sorted(sources.items())),
               "specific tiers": sorted(SPECIFIC), "identities with carried evidence": len(members),
               "analyses with several identity lines": sum(1 for v in lines.values() if v > 1), **summary}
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

