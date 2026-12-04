"""Use case: the text context of every analysis pooling leaves without contrast-specific constructs, grouped by
contrast identity (`domain/contrast_context.py`).

`ContrastContext` reads each paper once: its record's analyses (every one names conditions the paper's sentences are
searched for), its sentences, and the exported analyses that need a context. An exported analysis is left out, with
the reason, when its paper has no record, its record analysis is gone, or the record analysis's features no longer give
the exported identity.
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
import statistics
from typing import Any, Iterable, Mapping, Optional, Sequence

from ..domain.claims import RecordScope, reverse, scan, side_names, words
from ..domain.contrast_context import (WITHOUT_OWN, Sentence, Target, mentions, needs_context, orient, ranked,
                                      target_name, texts)
from ..domain.contrast_identity import ContrastIdentity, identity
from ..ports.catalogs import TaskInventory
from ..ports.contrast_context import PaperText, RecordAnalyses, TaskConstructs, Tokens
from ..ports.services import RecordSink
from .claim_search import task_patterns

NOT_IN_INVENTORY = "not in the inventory"
COVERAGE = ("sentences", "record only", "no text")

_STATE: dict[str, Any] = {}


def _pool_key(ident: ContrastIdentity) -> list[list[str]]:
    return [sorted(part) for part in ident.key("pool")]


def _record(a) -> dict[str, Any]:
    return {"name": a.name, "description": a.description,
            "cells": [{"sign": c.sign, "factor": c.factor, "level": c.level, "label": c.label,
                       "conditions": [{"name": d.name, "description": d.description, "atoms": list(d.atoms)}
                                      for d in c.conditions]} for c in a.cells],
            "sides": {"positive": a.features.get("contrast_positive"), "negative": a.features.get("contrast_negative")},
            "tasks": [{"task": t.task, "name": t.name, "description": t.description} for t in a.tasks]}


def _paper(job: tuple[str, list[Mapping[str, Any]]]) -> tuple[list[dict], collections.Counter]:
    paper, rows = job
    s = _STATE
    n: collections.Counter = collections.Counter()
    analyses = s["records"].analyses(paper)
    if analyses is None:
        n["left out: no record for the paper"] += len(rows)
        return [], n
    stem_of, terms = s["inventory"].stem, s["terms"]
    article = s["records"].article(paper)
    units, why = s["texts"].units(article)
    n["papers: text read" if units is not None else f"papers without a text: {why}"] += 1
    # every record analysis's sides, by task scope: the conditions the paper's sentences are searched for
    sides: dict[str, dict[tuple, tuple]] = collections.defaultdict(dict)
    atoms: dict[str, set[str]] = collections.defaultdict(set)
    for a in analyses:
        ident = identity(a.features, stem_of)
        task = ",".join(sorted(ident.task))
        pos, neg = (side_names(a.features.get(f"contrast_{x}"), terms) for x in ("positive", "negative"))
        if task and pos and neg:
            key = (frozenset({task}), pos, neg)
            sides[task].setdefault(key, (key, pos, neg))
            atoms[task] |= ident.positive | ident.negative | ident.held | ident.material | pos | neg
    scopes = {task: RecordScope(list(v.values()), block=frozenset(s["block"](task.split(",")) | words(atoms[task])))
              for task, v in sides.items()}
    by_id = {a.local_id: a for a in analyses}
    found: list[tuple[Mapping, Any, Target]] = []
    for r in rows:
        exported = ContrastIdentity.from_dict(r["identity"])
        a = by_id.get(r["record_analysis"])
        if a is None:
            n["left out: record analysis not in the record"] += 1
            continue
        oriented = orient(a, exported, stem_of)
        if oriented is None:
            n["left out: the record analysis no longer gives the exported identity"] += 1
            continue
        pos, neg = (side_names(oriented.features.get(f"contrast_{x}"), terms) for x in ("positive", "negative"))
        if not (pos and neg):
            n["analyses without condition names on both sides"] += 1
        found.append((r, oriented, Target(r["analysis"], ",".join(sorted(exported.task)), pos, neg,
                                          target_name(oriented.name))))
    sentences: dict[str, list] = collections.defaultdict(list)
    if units is not None and found:
        sentences.update(mentions(units, scopes, s["others"], [t for _, _, t in found]))
        if scopes:
            section = {u.get("i"): u.get("section") for u in units}
            items, _ = scan(f"ns_{article}", units, scopes, s["others"], s["terms"], s["tfirst"])
            for it in items:
                for _, _, t in found:
                    if (frozenset({t.task}), t.positive, t.negative) in (it["key"], reverse(it["key"])):
                        sentences[t.analysis].append(Sentence(it["i"], section.get(it["i"], ""), it["text"],
                                                              it["before"], it["kind"], True, tuple(it["constructs"])))
    out = []
    for r, a, t in found:
        ss = ranked(sentences.get(t.analysis, ()))
        label = "; ".join((s["inventory"].get(x) or {}).get("name") or x for x in r["tasks"])
        constructs = s["task_constructs"].constructs(r["tasks"]) if s["task_constructs"] is not None else None
        held = sorted(set(r["identity"]["held"]) | set(r["identity"]["material"]))
        coverage = "sentences" if ss else ("record only" if units is not None else "no text")
        n[f"analyses: {coverage}"] += 1
        out.append({"analysis": r["analysis"], "paper": paper, "article": article,
                    "record_analysis": r["record_analysis"], "reversed": a is not by_id[r["record_analysis"]],
                    "tasks": r["tasks"], "identity": r["identity"], "coverage": coverage, "record": _record(a),
                    "sentences": [x.to_dict() for x in ss],
                    **texts(a, held, label, ss, constructs, s["tokens"].count, s["tokens"].truncate)})
    return out, n


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    v = sorted(values)
    return {"median": statistics.median(v), "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1], "n": len(v)}


class ContrastContext:
    def __init__(self, records: RecordAnalyses, texts: PaperText, inventory: TaskInventory, tokens: Tokens,
                 task_constructs: Optional[TaskConstructs], sink: RecordSink):
        self.records, self.texts, self.inventory, self.tokens = records, texts, inventory, tokens
        self.task_constructs, self.sink = task_constructs, sink

    def run(self, constructs: Mapping[str, Mapping[str, Any]], identities: Iterable[Mapping[str, Any]],
            tasks: Iterable[Mapping[str, Any]], terms: Mapping[str, Sequence[str]], workers: int,
            sources: Iterable[str] = WITHOUT_OWN) -> dict[str, Any]:
        """constructs: a `pool-constructs` output; identities: the export's identity records; tasks: the inventory's
        tasks (names and patterns); terms: the claims search's construct terms (`claim-targets` terms.json); sources:
        the pooling sources whose analyses get a context (`needs_context`)"""
        wanted = needs_context(constructs, sources)
        by_paper: dict[str, list] = collections.defaultdict(list)
        for r in identities:
            if r["analysis"] in wanted:
                by_paper[r["paper"]].append(r)
        names, others = task_patterns(tasks, self.inventory.stem)
        _STATE.update(records=self.records, texts=self.texts, inventory=self.inventory, tokens=self.tokens,
                      task_constructs=self.task_constructs, others=others, tfirst={k.split()[0] for k in terms},
                      terms={k: frozenset(v) for k, v in terms.items()},
                      block=lambda stems: words(x for st in stems for x in names.get(st, ())))
        n: collections.Counter = collections.Counter()
        groups: dict[str, list] = collections.defaultdict(list)
        with mp.get_context("fork").Pool(workers) as pool:
            for out, c in pool.imap_unordered(_paper, sorted(by_paper.items()), chunksize=8):
                n.update(c)
                for x in out:
                    groups[json.dumps(_pool_key(ContrastIdentity.from_dict(x["identity"])))].append(x)
        return self._write(groups, n, len(wanted))

    def _family(self, task: str) -> str:
        return (self.inventory.get(task) or {}).get("family") or NOT_IN_INVENTORY

    def _write(self, groups: Mapping[str, list], n: collections.Counter, wanted: int) -> dict[str, Any]:
        by_family: dict[str, dict[str, collections.Counter]] = collections.defaultdict(
            lambda: {"identities": collections.Counter(), "analyses": collections.Counter()})
        sentences, sentences_found, compact, full, kinds = [], [], [], [], collections.Counter()
        for key in sorted(groups):
            xs = sorted(groups[key], key=lambda x: x["analysis"])
            tasks = sorted({t for x in xs for t in x["tasks"]})
            family = ", ".join(sorted({self._family(t) for t in tasks}))
            coverage = min((x["coverage"] for x in xs), key=COVERAGE.index)
            by_family[family]["identities"][coverage] += 1
            for x in xs:
                by_family[family]["analyses"][x["coverage"]] += 1
                sentences.append(len(x["sentences"]))
                if x["sentences"]:
                    sentences_found.append(len(x["sentences"]))
                compact.append(x["compact"]["tokens"])
                full.append(x["full"]["tokens"])
                kinds.update(s["kind"] for s in x["sentences"])
            constructs = (self.task_constructs.constructs(tasks) if self.task_constructs is not None else None)
            self.sink.write({"key": json.loads(key), "tasks": tasks, "family": family, "coverage": coverage,
                             "task_constructs": constructs, "analyses": xs})
        total = {k: collections.Counter() for k in ("identities", "analyses")}
        for v in by_family.values():
            for k in total:
                total[k].update(v[k])
        return {"analyses needing context": wanted, "identities": sum(total["identities"].values()),
                "counts": dict(sorted(n.items())), "coverage": {k: dict(v) for k, v in total.items()},
                "coverage by family": {f: {k: dict(c) for k, c in v.items()} for f, v in sorted(by_family.items())},
                "sentences per analysis": _quantiles(sentences),
                "sentences per analysis with any": _quantiles(sentences_found), "sentence kinds": dict(kinds),
                "compact tokens": _quantiles(compact), "full tokens": _quantiles(full),
                "task constructs": "filled" if self.task_constructs is not None else "pending"}
