"""A contrast's text context, for a model that reads it with candidate constructs: what its record says of it and the
sentences of its paper that discuss it.

The analyses that need it (`needs_context`) are those pooling leaves without contrast-specific constructs: under the
own rule, with their task's constructs or none (`pool-constructs`' sources "task" and "none").

Record context (`RecordAnalysis`, turned to the direction of the exported contrast by `orient`): the analysis's name and
description, its cells (sign, factor, level) with the conditions each level stands for (name, description, atoms), the
condition names Neurostore's features give each side, and its tasks as the record names and describes them.

Sentences, found with the claims search's rules (`domain/claims.py`) on the paper's own task scopes:
- `mentions`: in the results, discussion and methods, a sentence naming a condition of each side (`pair`), of one side
  (`single`), or "this effect / difference ..." after a sentence naming them (`anaphor`), or containing the analysis's
  name (`name`); each with the sentence before it;
- claims: the claims search's items for the comparison (`scan`: a condition and a construct term, any section it
  reads), the paper's statements of what the comparison measures, marked `claim` with their construct terms.
A sentence naming a task the paper does not use is skipped, as in the claims search.

An analysis's sentences are ranked (`ranked`) and two texts are filled from its context (`texts`): `compact`, within
CONTEXT_TOKENS so a 512-token cross-encoder can read it beside a candidate construct, and `full`, for a Claude
labeller, within FULL_TOKENS.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .authors import OWN
from .claims import ANAPHOR, SECTIONS, TABLE, Scope, conditions, fold
from .contrast_identity import ContrastIdentity, identity

#: an own-rule analysis's pooling sources (`own_source`), and those that leave it without contrast-specific constructs
OWN_SOURCES = ("carried", "pool", "coarse", "claims", "task", "none")
WITHOUT_OWN = frozenset({"task", "none"})
#: where `mentions` reads; the claims search also reads the introduction and abstract
MENTION_SECTIONS = ("results", "discussion", "methods")
KINDS = ("pair", "anaphor", "single", "name")
#: a cross-encoder's input is [CLS] context [SEP] candidate [SEP] within 512 tokens; a construct's name and short
#: definition take up to CANDIDATE_TOKENS
MODEL_TOKENS, CANDIDATE_TOKENS, SPECIAL_TOKENS = 512, 48, 3
CONTEXT_TOKENS = MODEL_TOKENS - CANDIDATE_TOKENS - SPECIAL_TOKENS
FULL_TOKENS = 2048
#: each record description in the compact text is cut to this many tokens
DESCRIPTION_TOKENS = 64
#: an analysis name is searched for only with this many characters and two words or more
MIN_NAME = 8


def needs_context(constructs: Mapping[str, Mapping[str, Any]], sources: Iterable[str] = WITHOUT_OWN) -> set[str]:
    """the own-rule analyses of a `pool-constructs` output (`analysis_constructs.json`) whose constructs came from one
    of `sources`: by default those left with their task's constructs or none; "carried" gives the analyses a labeller's
    answers can be checked against"""
    sources = frozenset(sources)
    return {a for a, v in constructs.items() if v["rule"] == OWN and v.get("source") in sources}


@dataclass(frozen=True)
class Condition:
    name: str
    description: Optional[str]
    atoms: tuple[str, ...]


@dataclass(frozen=True)
class Cell:
    """one cell of the analysis's effect: its sign (positive, negative, or None when held), its factor (the model
    term) and level, the record's label for it, and the conditions the level stands for"""
    sign: Optional[str]
    factor: Optional[str]
    level: Optional[str]
    label: Optional[str]
    conditions: tuple[Condition, ...]

    def text(self) -> str:
        out = self.level or self.label or "?"
        if self.label and fold(self.label) not in fold(out):
            out += f" ({self.label})"
        named = [c for c in self.conditions if c.name]
        if named and [fold(c.name) for c in named] != [fold(out)]:
            out += ": " + "; ".join(f"{c.name} [{', '.join(c.atoms)}]" if c.atoms else c.name for c in named)
        elif len(named) == 1 and named[0].atoms:
            out += f" [{', '.join(named[0].atoms)}]"
        return out


@dataclass(frozen=True)
class TaskText:
    task: Optional[str]          # the record task's canonical task
    name: Optional[str]          # as the record names it
    description: Optional[str]


@dataclass(frozen=True)
class RecordAnalysis:
    """one analysis of a record, with the features Neurostore computes from it"""
    local_id: str
    name: Optional[str]
    description: Optional[str]
    cells: tuple[Cell, ...]
    tasks: tuple[TaskText, ...]
    features: Mapping[str, Any]

    def reversed(self) -> "RecordAnalysis":
        """the inverse half of a sign split: its sides swapped, as Neurostore's `_reversed` swaps them"""
        f = dict(self.features)
        for name in self.features:
            if name.startswith("contrast_positive"):
                other = "contrast_negative" + name[len("contrast_positive"):]
                f[name], f[other] = self.features.get(other), self.features[name]
        swap = {"positive": "negative", "negative": "positive"}
        return replace(self, features=f, cells=tuple(replace(c, sign=swap.get(c.sign or "", c.sign)) for c in self.cells))


def orient(analysis: RecordAnalysis, exported: ContrastIdentity,
           stem_of: Callable[[str], str]) -> Optional[RecordAnalysis]:
    """the record analysis in the exported contrast's direction (reversed for an inverse half), or None when its
    features no longer give the exported identity"""
    own = identity(analysis.features, stem_of)
    if own == exported:
        return analysis
    if replace(own, positive=own.negative, negative=own.positive) == exported:
        return analysis.reversed()
    return None


@dataclass(frozen=True)
class Sentence:
    i: int
    section: str
    text: str
    before: str
    kind: str
    claim: bool = False
    constructs: tuple[str, ...] = ()     # a claim's construct terms

    def to_dict(self) -> dict[str, Any]:
        return {"i": self.i, "section": self.section, "kind": self.kind, "claim": self.claim, "text": self.text,
                "before": self.before, "constructs": list(self.constructs)}


@dataclass(frozen=True)
class Target:
    """an analysis to find sentences for: its task scope (comma-joined stems), its sides' condition names (folded),
    and its folded name ("" when too short to search for)"""
    analysis: str
    task: str
    positive: frozenset[str]
    negative: frozenset[str]
    name: str


def target_name(name: Optional[str]) -> str:
    folded = fold(name or "")
    return folded if len(folded) >= MIN_NAME and len(folded.split()) >= 2 else ""


def readable(units: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """the units the claims search reads (`scan`): its sections, no table rows"""
    return [u for u in units if u.get("section") in SECTIONS and not TABLE.search(u["text"])]


def mentions(units: Sequence[Mapping[str, Any]], scopes: Mapping[str, Scope], others: Mapping[str, Any],
             targets: Iterable[Target]) -> dict[str, list[Sentence]]:
    """the sentences naming each target's conditions or its name, per analysis; units are a paper's sentences
    ({"i", "text", "section"}), scopes its tasks' conditions by task scope, others every stem's name pattern"""
    own = {stem for k in scopes for stem in k.split(",")}
    by_task: dict[str, list[Target]] = collections.defaultdict(list)
    for t in targets:
        by_task[t.task].append(t)
    units = readable(units)
    out: dict[str, list[Sentence]] = collections.defaultdict(list)
    for j, u in enumerate(units):
        if u["section"] not in MENTION_SECTIONS:
            continue
        folded = f" {fold(u['text'])} "
        words = folded.split()
        for task, ts in by_task.items():
            scope, named, anaphor = scopes.get(task), set(), False
            text, before = u["text"], units[j - 1]["text"] if j else ""
            if scope is not None:
                named = {k for _, _, k in conditions(words, scope)}
                if not named and j and ANAPHOR.match(u["text"]):
                    named = {k for _, _, k in conditions(fold(units[j - 1]["text"]).split(), scope)}
                    anaphor = bool(named)
                    if anaphor:
                        text, before = units[j - 1]["text"] + " " + u["text"], units[j - 2]["text"] if j > 1 else ""
            found = []
            for t in ts:
                sides = bool(t.positive & named) + bool(t.negative & named)
                if sides:
                    found.append((t, "anaphor" if anaphor else ("pair" if sides == 2 else "single")))
                elif t.name and f" {t.name} " in folded:
                    found.append((t, "name"))
            if not found or any(rx.search(text) for o, rx in others.items() if o not in own):
                continue
            for t, kind in found:
                out[t.analysis].append(Sentence(u.get("i", j), u["section"], text, before, kind))
    return dict(out)


def ranked(sentences: Iterable[Sentence]) -> list[Sentence]:
    """one entry per sentence: its most specific kind, a claim when any entry is one (with every claim's construct
    terms); ranked by kind, a claim first, then section (results, discussion, methods, the rest), then place"""
    best: dict[int, Sentence] = {}
    claim: dict[int, bool] = collections.defaultdict(bool)
    terms: dict[int, list[str]] = collections.defaultdict(list)
    for s in sentences:
        claim[s.i] |= s.claim
        terms[s.i] += [c for c in s.constructs if c not in terms[s.i]]
        if s.i not in best or KINDS.index(s.kind) < KINDS.index(best[s.i].kind):
            best[s.i] = s
    order = {s: n for n, s in enumerate(MENTION_SECTIONS)}
    return sorted((replace(s, claim=claim[s.i], constructs=tuple(terms[s.i])) for s in best.values()),
                  key=lambda s: (KINDS.index(s.kind), not s.claim, order.get(s.section, len(order)), s.i))


def _held(cells: Sequence[Cell], held: Sequence[str]) -> str:
    fixed = [f"{c.factor} = {c.level}" if c.factor else (c.level or "") for c in cells if c.sign is None]
    return "; ".join([x for x in fixed if x] + list(held))


def texts(analysis: RecordAnalysis, held: Sequence[str], task_label: str, sentences: Sequence[Sentence],
          task_constructs: Optional[Sequence[str]], count: Callable[[str], int],
          truncate: Callable[[str, int], str]) -> dict[str, dict[str, Any]]:
    """the compact and the full text of one analysis's context, each filled in priority order (the header; the task's
    constructs; the analysis's description; its conditions' descriptions; its sentences, ranked; the task's
    description) with what fits its budget, shown in reading order; held: the exported identity's held atoms; count
    and truncate: the model's tokenizer"""
    record_task = "; ".join(t.name for t in analysis.tasks if t.name and fold(t.name) != fold(task_label))
    side = {s: " + ".join(c.text() for c in analysis.cells if c.sign == s) for s in ("positive", "negative")}
    header = [f"Task: {task_label}" + (f" ({record_task})" if record_task else ""),
              f"Contrast: {side['positive'] or '?'} > {side['negative'] or '?'}"]
    if _held(analysis.cells, held):
        header.append(f"Held: {_held(analysis.cells, held)}")
    if analysis.name:
        header.append(f"Analysis: {analysis.name}")
    seen: set[str] = set()
    described = []
    for c in analysis.cells:
        for cond in c.conditions:
            if cond.description and cond.name not in seen:
                seen.add(cond.name)
                described.append((cond.name, cond.description))
    task_descriptions = [t.description for t in analysis.tasks if t.description]

    def fill(budget: int, cap: Optional[int], with_before: bool) -> dict[str, Any]:
        def cut(text: str) -> str:
            return truncate(text, cap) if cap else text
        # (reading position, text); the list order is the priority
        segments = [(0, "\n".join(header))]
        if task_constructs:
            segments.append((1, "Task constructs: " + "; ".join(task_constructs)))
        if analysis.description:
            segments.append((2, "Description: " + cut(analysis.description)))
        segments += [(3, f"Condition {name}: {cut(d)}") for name, d in described]
        for s in sentences:
            body = f"{s.before} >> {s.text}" if with_before and s.before else s.text
            segments.append((4, f"Paper ({s.section}; {s.kind}{', claim' if s.claim else ''}): {body}"))
        segments += [(5, "Task description: " + cut(d)) for d in task_descriptions]
        def join(keys: list[int]) -> str:
            return "\n".join(segments[k][1] for k in sorted(keys, key=lambda k: (segments[k][0], k)))
        if count(segments[0][1]) > budget:
            text = truncate(segments[0][1], budget)
            return {"text": text, "tokens": count(text), "sentences": 0, "complete": False}
        # a joined text's tokens are about the sum of its segments'; the joined count is checked after
        chosen, used = [0], count(segments[0][1])
        for k in range(1, len(segments)):
            c = count(segments[k][1])
            if used + c <= budget:
                chosen.append(k)
                used += c
        while count(join(chosen)) > budget:
            chosen.pop()
        text = join(chosen)
        return {"text": text, "tokens": count(text), "sentences": sum(segments[k][0] == 4 for k in chosen),
                "complete": len(chosen) == len(segments)}
    return {"compact": fill(CONTEXT_TOKENS, DESCRIPTION_TOKENS, False), "full": fill(FULL_TOKENS, None, True)}
