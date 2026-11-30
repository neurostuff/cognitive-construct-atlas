"""Use cases: the claims search's targets from the records, and the search over paper texts (`domain/claims.py`).

`ClaimTargets` reads every record once: each record condition (for the per-stem dictionary) and, for the articles
with a paper text, each plain comparison's identity and its sides' names. `ClaimSearch` reads every paper's sentences
against its scopes and writes the stance items; the stance model (legacy/contrast_hub/ft_stance.py `apply`) labels
them.
"""
from __future__ import annotations

import collections
import multiprocessing as mp
import re
from typing import Any, Callable, Iterable, Mapping, Optional

from ..domain.claims import (DictionaryScope, RecordScope, dictionary, fold, key_from_json, key_to_json, name_ok,
                             scan)
from ..domain.contrast_identity import identity
from ..ports.catalogs import TaskInventory
from ..ports.claims import PaperTexts, RecordConditions
from ..ports.services import RecordSink

IMAGING = "ns_"
#: a name is kept for a stem when one atom set has more than half its uses, in 2+ papers
DOMINANCE, DICTIONARY_PAPERS = 0.5, 2


def _words(atoms: Iterable[str]) -> set[str]:
    return {w for a in atoms for w in fold(a.replace(":", " ").replace("_", " ")).split()}


def _names(side: Optional[str], terms: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(n for n in (fold(x) for x in (side or "").split(" | ")) if name_ok(n, terms))


class ClaimTargets:
    def __init__(self, records: RecordConditions, stem_of: Callable[[str], str], terms: Mapping[str, Any]):
        self.records, self.stem_of, self.terms = records, stem_of, terms

    def run(self, imaging: set[str], workers: int) -> tuple[dict, dict, dict]:
        """(targets per imaging article, the per-stem dictionary, counts)"""
        n: collections.Counter = collections.Counter()
        targets: dict[str, dict] = {}
        conds = []
        for article, comparisons, conditions in self.records.articles(imaging, workers):
            paper = self.records.paper(article) or ""
            for task, name, atoms in conditions:
                conds.append((self.stem_of(task), paper or article, fold(name), frozenset(atoms)))
            if comparisons is None:
                continue
            scopes: dict[str, dict] = {}
            for c in comparisons:
                ident = identity(c["features"], self.stem_of)
                if not ident.poolable:
                    continue
                scope = scopes.setdefault(",".join(sorted(ident.task)), {"atoms": set(), "sides": {}})
                scope["atoms"] |= ident.positive | ident.negative | ident.held | ident.material
                # a construct term naming one of the paper's conditions ("reading" in typing > reading) is the condition
                scope["atoms"] |= {fold(x) for f in ("contrast_positive", "contrast_negative")
                                   for x in (c["features"].get(f) or "").split(" | ")}
                pos, neg = _names(c["features"].get("contrast_positive"), self.terms), \
                    _names(c["features"].get("contrast_negative"), self.terms)
                if not pos or not neg:
                    n["plain comparisons without side names"] += 1
                    continue
                key = ident.key("pool")
                scope["sides"].setdefault(str(key_to_json(key)), (key_to_json(key), sorted(pos), sorted(neg)))
                n["plain comparisons"] += 1
            scopes = {s: v for s, v in scopes.items() if v["sides"]}
            if scopes:
                targets[article] = {"paper": paper, "scopes": {
                    s: {"atoms": sorted(v["atoms"]), "sides": list(v["sides"].values())} for s, v in scopes.items()}}
        dic = dictionary(conds, DOMINANCE, DICTIONARY_PAPERS)
        n.update({"articles with targets": len(targets), "record conditions": len(conds),
                  "dictionary stems": len(dic), "dictionary names": sum(len(v) for v in dic.values())})
        return targets, {s: {k: sorted(v) for k, v in d.items()} for s, d in dic.items()}, dict(n)


_STATE: dict[str, Any] = {}


def _scopes(paper: Mapping[str, Any]) -> dict:
    s = _STATE
    article = paper["article"]
    if article.startswith(IMAGING):
        t = s["targets"].get(article[len(IMAGING):])
        if not t:
            return {}
        return {task: RecordScope([(key_from_json(k), frozenset(p), frozenset(n)) for k, p, n in v["sides"]],
                                  block=frozenset(s["block"](task.split(",")) | _words(v["atoms"])))
                for task, v in t["scopes"].items()}
    out = {}
    for stem in sorted({s["stem_of"](t) for t in paper.get("targets") or []}):
        atoms = s["dictionary"].get(stem)
        if atoms:
            out[stem] = DictionaryScope(frozenset({stem}), {k: frozenset(v) for k, v in atoms.items()},
                                        block=frozenset(s["block"]([stem]) | _words(a for v in atoms.values() for a in v)))
    return out


def _scan(ref: Any) -> tuple[list[dict], collections.Counter]:
    paper = _STATE["papers"].load(ref)
    scopes = _scopes(paper)
    if not scopes:
        return [], collections.Counter({"papers without targets": 1})
    items, n = scan(paper["article"], paper["units"], scopes, _STATE["others"], _STATE["terms"], _STATE["tfirst"])
    n["papers searched"] += 1
    for it in items:
        it["key"] = key_to_json(it["key"])
    return items, n


class ClaimSearch:
    def __init__(self, papers: PaperTexts, inventory: TaskInventory, tasks: Iterable[Mapping[str, Any]], sink: RecordSink):
        self.papers, self.inventory, self.tasks, self.sink = papers, inventory, list(tasks), sink

    def run(self, targets: Mapping[str, Any], dic: Mapping[str, Any], terms: Mapping[str, Any],
            workers: int) -> dict[str, Any]:
        stem_of = self.inventory.stem
        names: dict[str, list[str]] = collections.defaultdict(list)
        patterns: dict[str, list[str]] = collections.defaultdict(list)
        for t in self.tasks:
            stem = stem_of(t["id"])
            names[stem] += [t["name"], *(t.get("aliases") or [])]
            patterns[stem] += [re.escape(x) for x in (t["name"], *(t.get("aliases") or [])) if len(x) >= 4]
            patterns[stem] += [p for p in t.get("patterns") or [] if len(p) >= 4]
        others = {}
        for stem, ps in patterns.items():
            try:
                others[stem] = re.compile(r"\b(?:" + "|".join(ps) + r")", re.I)
            except re.error:
                others[stem] = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in ps) + r")", re.I)
        _STATE.update(papers=self.papers, targets=targets, dictionary=dic, stem_of=stem_of, others=others, tfirst={k.split()[0] for k in terms},
                      terms={k: frozenset(v) for k, v in terms.items()},
                      block=lambda stems: _words(n for s in stems for n in names.get(s, ())))
        n: collections.Counter = collections.Counter()
        with mp.get_context("fork").Pool(workers) as pool:
            for items, c in pool.imap_unordered(_scan, self.papers.refs(), chunksize=32):
                n.update(c)
                for it in items:
                    self.sink.write(it)
        return {k: v for k, v in sorted(n.items()) if k != "sentences"} | {"sentences": n["sentences"]}
