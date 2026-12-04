"""Use cases: the labelling sample for the contrast-to-construct model, the labelling run, and its scores
(`domain/contrast_labels.py`).

`LabelSample` draws the identities to label from `contrast-context`'s output (and a check set from its output for the
analyses with carried constructs), builds each one's candidates and writes one item per identity. Items are written in labelling order: the pilot
(PILOT_CHECK check-set items, then PILOT_MAIN others), then the rest in a seeded order, so a run stopped early has
labelled a random part of the sample. `LabelContrasts` asks a reader for each item not yet labelled, at a pace, and keeps each reply the moment it arrives. `ScoreLabels`
reports what is done, the labels' agreement with the check set's carried constructs, and the labellers' proposals
with the existing node each maps onto (`MapProposals`).
"""
from __future__ import annotations

import collections
import statistics
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from ..domain.claims import Credit, fold
from ..domain.contrast_labels import (CHECK_SIZE, MAP_BATCH, MAP_SYSTEM, MIN_PER_FAMILY, MIN_PER_FAMILY_CHECK,
                                      PROMPT_VERSION, SAMPLE_SIZE, SYSTEM, agreement, candidates, check, digest, draw,
                                      identity_id, map_prompt, map_proposal, map_schema, pairs, prompt, read_mapping,
                                      schema, short, shortlist, shown, splits, stratum)
from ..domain.corpus import is_concept, is_task
from ..domain.hierarchy import children_of
from ..ports.catalogs import ConceptRegistry, TaskInventory
from ..ports.contrast_labels import LabelStore
from ..ports.services import Reader, RecordSink
from ..ports.stores import CorpusRepository
from .pool_constructs import CLAIM_P

MAIN, CHECK = "main", "check"
#: the pilot: the first items of the run, half of them from the check set
PILOT_CHECK, PILOT_MAIN = 25, 25


def _key3(key: Sequence[Sequence[str]]) -> tuple:
    return tuple(frozenset(part) for part in key[:3])


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    v = sorted(values)
    return {"median": statistics.median(v), "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1], "n": len(v)} if v else {}


class LabelSample:
    def __init__(self, corpus: CorpusRepository, inventory: TaskInventory, concepts: ConceptRegistry, sink: RecordSink):
        self.corpus, self.inventory, self.concepts, self.sink = corpus, inventory, concepts, sink

    def run(self, corpus_name: str, contexts: Sequence[Mapping[str, Any]], checks: Sequence[Mapping[str, Any]],
            pool: Mapping[str, Mapping[str, Any]], terms: Mapping[str, Sequence[str]], credits: Iterable[Credit],
            seed: str, size: int = SAMPLE_SIZE, check_size: int = CHECK_SIZE) -> dict[str, Any]:
        """contexts: `contrast-context` lines for the analyses needing constructs; checks: its lines for the analyses
        with carried constructs; pool: `pool-constructs`' analysis_constructs.json (the carried constructs); terms:
        the claims search's terms.json; credits: the literature claims' credits"""
        corpus = self.corpus.load(corpus_name)
        parents, children = corpus.parents, children_of(corpus.parents)
        name = lambda c: corpus.labels.get(c) or c[2:]
        definition = lambda c: short(self.concepts.definition(name(c).lower().replace("-", " ")))
        family_of = lambda t: (self.inventory.get(t) or {}).get("family")             
        by_family: dict[Optional[str], set[str]] = collections.defaultdict(set)
        for t, ps in parents.items():
            if is_task(t):
                cs = {p for p in ps if is_concept(p)}
                by_family[family_of(t)] |= cs
                by_family[None] |= cs
        articles: dict[tuple, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
        for c in credits:
            if c.p >= CLAIM_P:
                articles[c.key][c.construct].add(c.article)
        papers = corpus.extra.get("n_papers", {})
        n: collections.Counter = collections.Counter()
        used: collections.Counter = collections.Counter()
        drawn = [(MAIN, x) for x in draw(contexts, size, MIN_PER_FAMILY, True, used, seed)]
        # an identity with analyses of both kinds is labelled once, as a main item
        taken = {identity_id(x["key"]) for _, x in drawn}
        drawn += [(CHECK, x) for x in draw([x for x in checks if identity_id(x["key"]) not in taken], check_size,
                                           MIN_PER_FAMILY_CHECK, False, used, seed)]
        items = []
        for which, x in drawn:
            analyses = shown(x["analyses"])
            claim_nodes = set()
            for a in analyses:
                for s in a["sentences"]:
                    for term in s["constructs"]:
                        hits = [c for c in terms.get(term, ()) if c in parents]
                        n["claim terms"] += 1
                        n["claim terms without a corpus node"] += not hits
                        claim_nodes.update(hits)
            family = set().union(*(by_family[f] for f in {family_of(t) for t in x["tasks"]} if f))
            credited = {c: len(a) for c, a in articles.get(_key3(x["key"]), {}).items()}
            cands = candidates(x["tasks"], parents, children, papers, claim_nodes, credited,
                               (family, by_family[None]), name, definition, seed + identity_id(x["key"]))
            item = {"item": identity_id(x["key"]), "set": which, "key": x["key"], "tasks": x["tasks"],
                    "family": x["family"], "stratum": stratum(x["family"]), "coverage": x["coverage"],
                    "analyses": [{"analysis": a["analysis"], "paper": a["paper"], "coverage": a["coverage"],
                                  "text": a["full"]["text"]} for a in analyses],
                    "candidates": [c.to_dict() for c in cands]}
            if which == CHECK:
                gold = {c for a in analyses if (pool.get(a["analysis"]) or {}).get("source") == "carried"
                        for c in pool[a["analysis"]]["constructs"]}
                n["check: carried constructs outside the corpus"] += len(gold - set(parents))
                item["gold"] = sorted(gold & set(parents))
            items.append(item)
        if len({it["item"] for it in items}) != len(items):
            raise ValueError("two items share an identity id")
        split = splits({it["item"]: [a["paper"] for a in it["analyses"]] for it in items}, seed)
        first = _pilot(items, seed)
        items.sort(key=lambda it: (first.index(it["item"]) if it["item"] in first else len(first),
                                   digest(seed, "order", it["item"])))
        summary: dict[str, Any] = {"items": collections.Counter(), "by stratum": collections.defaultdict(
            collections.Counter), "splits": collections.Counter(), "candidate sources": collections.Counter()}
        sizes = collections.defaultdict(list)
        for it in items:
            it["split"] = split[it["item"]]
            self.sink.write(it)
            summary["items"][it["set"]] += 1
            summary["by stratum"][f"{it['set']}: {it['stratum']}"][it["coverage"]] += 1
            summary["splits"][f"{it['set']}: {it['split']}"] += 1
            sizes[it["set"]].append(len(it["candidates"]))
            for c in it["candidates"]:
                summary["candidate sources"].update(c["sources"])
        papers = collections.Counter(a["paper"] for it in items for a in it["analyses"])
        return {**{k: dict(v) if isinstance(v, collections.Counter) else {f: dict(c) for f, c in sorted(v.items())}
                   for k, v in summary.items()},
                "pairs": {k: sum(v) for k, v in sizes.items()}, "candidates per item": {
                    k: _quantiles(v) for k, v in sizes.items()},
                "most identities shown per paper": max(papers.values(), default=0), "counts": dict(n), "seed": seed}


class LabelContrasts:
    def __init__(self, reader: Reader, store: LabelStore, sleep: Callable[[float], None] = time.sleep):
        self.reader, self.store, self.sleep = reader, store, sleep

    def run(self, items: Iterable[Mapping[str, Any]], labeller: Mapping[str, str], limit: int = 0,
            pace: float = 0.0) -> dict[str, int]:
        """label each item not yet in the store (limit: at most this many calls, 0 for all); labeller: the model and
        effort, kept with each label; an incomplete reply is asked once more, then recorded as failed"""
        done = self.store.done()
        n: collections.Counter = collections.Counter()
        for item in items:
            if item["item"] in done:
                n["already labelled"] += 1
                continue
            if limit and n["calls"] >= limit:
                break
            for attempt in (1, 2):
                if n["calls"]:
                    self.sleep(pace)
                n["calls"] += 1
                started = time.time()
                try:
                    reply = dict(self.reader.ask(SYSTEM, prompt(item), schema(len(item["candidates"]))))
                except Exception as error:      # noqa: BLE001 - recorded; the item is asked again next run
                    self.store.fail({"item": item["item"], "attempt": attempt, "error": str(error)[-500:]})
                    n["failed calls"] += 1
                    break
                checked = check(item, reply)
                if checked["complete"]:
                    self.store.write({"item": item["item"], "set": item["set"], "split": item["split"],
                                      **labeller, "prompt_version": PROMPT_VERSION,
                                      "seconds": round(time.time() - started, 1), "reply": reply, "check": checked,
                                      "pairs": pairs(item, reply)})
                    n["labelled"] += 1
                    break
                self.store.fail({"item": item["item"], "attempt": attempt, "error": "incomplete reply",
                                 "check": checked, "reply": reply})
                n["incomplete replies"] += 1
        return dict(n)


def _proposals(labels: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """every distinct proposal (folded) in the labels: its first spelling and quote, and the items proposing it"""
    found: dict[str, dict[str, Any]] = {}
    for x in labels:
        for p in x["reply"]["proposals"]:
            row = found.setdefault(fold(p["construct"]), {"proposal": p["construct"], "evidence": p["evidence"],
                                                          "items": []})
            row["items"].append(x["item"])
    return found


def _node_names(corpus) -> dict[str, str]:
    return {k: corpus.labels.get(k) or k[2:] for k in corpus.parents if is_concept(k)}


class MapProposals:
    def __init__(self, reader: Reader, corpus: CorpusRepository, concepts: ConceptRegistry, store: LabelStore):
        self.reader, self.corpus, self.concepts, self.store = reader, corpus, concepts, store

    def run(self, corpus_name: str, labels: Iterable[Mapping[str, Any]], terms: Mapping[str, Sequence[str]],
            labeller: Mapping[str, str], limit: int = 0) -> dict[str, int]:
        """map each proposal not yet in the store: by name, else by the reader (MAP_BATCH at a time; limit: at most
        this many calls, 0 for all)"""
        names = _node_names(self.corpus.load(corpus_name))
        by_name = {fold(v): k for k, v in names.items()}
        done = self.store.done()
        n: collections.Counter = collections.Counter()
        ask = []
        for key, p in sorted(_proposals(labels).items()):
            if key in done:
                n["already mapped"] += 1
                continue
            node = map_proposal(key, by_name, terms)
            if node is not None:
                self.store.write({"item": key, "proposal": p["proposal"], "node": node, "match": "same",
                                  "new": False, "by": "name"})
                n["mapped by name"] += 1
                continue
            near = [{"node": c, "name": names[c], "definition": short(self.concepts.definition(
                names[c].lower().replace("-", " ")))} for c in shortlist(key, names)]
            ask.append({"key": key, "proposal": p["proposal"], "evidence": p["evidence"], "shortlist": near})
        for k in range(0, len(ask), MAP_BATCH):
            if limit and n["calls"] >= limit:
                break
            batch = ask[k:k + MAP_BATCH]
            n["calls"] += 1
            try:
                rows = read_mapping(batch, self.reader.ask(MAP_SYSTEM, map_prompt(batch), map_schema(len(batch))))
            except Exception as error:      # noqa: BLE001 - recorded; the batch is asked again next run
                self.store.fail({"items": [p["key"] for p in batch], "error": str(error)[-500:]})
                n["failed calls"] += 1
                continue
            if rows is None:
                self.store.fail({"items": [p["key"] for p in batch], "error": "unreadable mapping"})
                n["unreadable replies"] += 1
                continue
            for p, row in zip(batch, rows):
                self.store.write({"item": p["key"], **row, **labeller})
            n["mapped by the reader"] += len(rows)
        return dict(n)


class ScoreLabels:
    def __init__(self, corpus: CorpusRepository):
        self.corpus = corpus

    def run(self, corpus_name: str, items: Sequence[Mapping[str, Any]], labels: Iterable[Mapping[str, Any]],
            mapping: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """(summary, proposals): what is labelled and left, the check set's agreement, the verdicts, the quotes
        found; and every proposal with its mapping (`label-map`: the node it names or the nearest broader one, and
        whether it is a new construct; unmapped when not mapped yet)"""
        corpus = self.corpus.load(corpus_name)
        by_item = {it["item"]: it for it in items}
        latest = {x["item"]: x for x in labels}
        mapped = {m["item"]: m for m in mapping}
        n: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for it in items:
            state = "labelled" if it["item"] in latest else "left"
            n[it["set"]][f"identities {state}"] += 1
            n[it["set"]][f"pairs {state}"] += len(it["candidates"])
        verdicts: collections.Counter = collections.Counter()
        quotes: collections.Counter = collections.Counter()
        checked = []
        for x in latest.values():
            it = by_item[x["item"]]
            for r in x["pairs"]:
                verdicts[f"{it['set']}: {r['verdict']}"] += 1
                quotes[f"{it['set']}: {'quoted' if r['quoted'] else 'not found'}"] += 1
            if it["set"] == CHECK:
                same = {mapped[fold(p["construct"])]["node"] for p in x["reply"]["proposals"]
                        if mapped.get(fold(p["construct"]), {}).get("match") == "same"}
                checked.append((it, x["pairs"], same))
        proposals = []
        for key, p in _proposals(latest.values()).items():
            m = mapped.get(key)
            proposals.append({**p, "node": m["node"] if m else None, "match": m["match"] if m else "unmapped",
                              "new": m["new"] if m else None})
        proposals.sort(key=lambda r: (not r["new"], -len(r["items"]), r["proposal"]))
        summary = {"done": {k: dict(v) for k, v in n.items()}, "verdicts": dict(verdicts), "quotes": dict(quotes),
                   "check set agreement": agreement(checked, corpus.parents),
                   "proposals": {"distinct": len(proposals),
                                 **collections.Counter(f"match: {r['match']}" for r in proposals),
                                 "new constructs": sum(bool(r["new"]) for r in proposals)},
                   "labellers": dict(collections.Counter(f"{x['model']} {x['effort']} v{x['prompt_version']}"
                                                         for x in latest.values()))}
        return summary, proposals


def _pilot(items: Sequence[Mapping[str, Any]], seed: str) -> list[str]:
    """the items labelled first: PILOT_CHECK check-set items and PILOT_MAIN others, in a seeded order"""
    order = sorted(items, key=lambda it: digest(seed, "pilot", it["item"]))
    return ([it["item"] for it in order if it["set"] == CHECK][:PILOT_CHECK]
            + [it["item"] for it in order if it["set"] == MAIN][:PILOT_MAIN])
