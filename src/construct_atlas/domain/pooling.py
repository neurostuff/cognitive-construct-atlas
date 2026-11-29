"""Pooling constructs per contrast identity, and the gate that decides where a pool is used (docs/V4_CONTRASTS.md §4).

Evidence is what the previous release's analyses carried: each carried analysis has constructs of its own. An
identity's pool is built from the papers that carry it:
- a paper votes for every construct any of its analyses in the identity carries;
- a construct is pooled when a strict majority of the papers vote for it, and there are at least `MIN_PAPERS` papers.

The gate scores a pool against the task's own constructs (the fallback) on the carried analyses themselves, leaving one
paper out at a time: the pool of the other papers (one paper is enough for the held-out pool) and the fallback each
predict the held-out analysis's constructs, and a prediction agrees as
- `exact`: the same constructs;
- `parent_or_child`: not the same, but some construct of one is a construct of the other or a kind of it, along the
  hierarchy's edges;
- `different`.
An identity's pool is used only when its mean score beats the fallback's (exact 1, parent_or_child 0.5, different 0).
An identity with one paper cannot be scored and has no pool.

An analysis takes its constructs from the most specific source: its own carried constructs, then its identity's gated
pool, then its task's constructs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

from .corpus import is_concept
from .hierarchy import Parents, lowest_common, reaches

MIN_PAPERS = 2
SCORE = {"exact": 1.0, "parent_or_child": 0.5, "different": 0.0}

Constructs = frozenset[str]


def pool(votes: Mapping[str, Constructs], min_papers: int = MIN_PAPERS) -> Constructs:
    """the constructs a strict majority of the papers vote for, or none with fewer than `min_papers` papers"""
    if len(votes) < min_papers:
        return frozenset()
    need = len(votes) // 2 + 1
    count = Counter(c for v in votes.values() for c in v)
    return frozenset(c for c, n in count.items() if n >= need)


def agreement(predicted: Constructs, actual: Constructs, parents: Parents) -> str:
    if predicted == actual:
        return "exact"
    if any(reaches(parents, p, a) or reaches(parents, a, p) for p in predicted for a in actual):
        return "parent_or_child"
    return "different"


@dataclass(frozen=True)
class Carried:
    """a carried analysis in an identity, with the constructs its task would give it"""
    analysis: str
    paper: str
    constructs: Constructs
    fallback: Constructs


@dataclass(frozen=True)
class Gate:
    scored: int
    pool_score: float
    fallback_score: float
    counts: Mapping[str, Mapping[str, int]]   # "pool" / "fallback" -> agreement -> analyses

    @property
    def passed(self) -> bool:
        return self.scored > 0 and self.pool_score > self.fallback_score


def votes(members: Sequence[Carried]) -> dict[str, Constructs]:
    out: dict[str, Constructs] = {}
    for m in members:
        out[m.paper] = out.get(m.paper, frozenset()) | m.constructs
    return out


def gate(members: Sequence[Carried], parents: Parents) -> Gate:
    """leave-one-paper-out agreement of the pool and of the task fallback with each carried analysis's constructs"""
    def held_out_pool(m: Carried) -> Optional[Constructs]:
        others = {p: v for p, v in votes(members).items() if p != m.paper}
        return pool(others, 1) if others else None
    return gate_with(members, parents, held_out_pool)


def gate_with(members: Sequence[Carried], parents: Parents,
              predict: Callable[[Carried], Optional[Constructs]]) -> Gate:
    """`predict`'s agreement (None: the member cannot be scored; empty: different) and the task fallback's with each
    member's constructs"""
    counts: dict[str, Counter] = {"pool": Counter(), "fallback": Counter()}
    total = {"pool": 0.0, "fallback": 0.0}
    scored = 0
    for m in members:
        predicted_pool = predict(m)
        if predicted_pool is None:
            continue
        scored += 1
        for name, predicted in (("pool", predicted_pool), ("fallback", m.fallback)):
            verdict = agreement(predicted, m.constructs, parents)
            counts[name][verdict] += 1
            total[name] += SCORE[verdict]
    return Gate(scored, total["pool"] / scored if scored else 0.0, total["fallback"] / scored if scored else 0.0,
                {k: dict(v) for k, v in counts.items()})


def own_source(carried: Constructs, identity_pool: Constructs, task: Constructs) -> tuple[Constructs, str]:
    """an analysis's constructs and where they came from: "carried", "pool", "task" or "none" """
    for source, constructs in (("carried", carried), ("pool", identity_pool), ("task", task)):
        if constructs:
            return constructs, source
    return frozenset(), "none"


def task_constructs(parents: Parents, tasks: Sequence[str]) -> Constructs:
    """the constructs of an analysis's tasks: the concept nodes the corpus puts above each task"""
    return frozenset(p for t in tasks for p in parents.get(t, ()) if is_concept(p))



#: a level of evidence for an identity: (identity key, papers to leave out, held_out) -> constructs; empty when its
#: evidence agrees on none, None when it has no evidence. `held_out` is set when the gate predicts one of the identity's
#: own carried analyses: one paper is then enough.
Level = Callable[[tuple, frozenset, bool], Optional[Constructs]]


def identity_level(members: Mapping[tuple, Sequence[Carried]], min_papers: int = MIN_PAPERS) -> Level:
    """the identity's pool: the strict majority of its carried papers"""
    by_key = {k: votes(ms) for k, ms in members.items()}

    def predict(key: tuple, exclude: frozenset, held_out: bool = False) -> Optional[Constructs]:
        others = {p: v for p, v in by_key.get(key, {}).items() if p not in exclude}
        return pool(others, 1 if held_out else min_papers) if others else None
    return predict


def gated(level: Level, members: Mapping[tuple, Sequence[Carried]], parents: Parents,
          unscored_passes: bool) -> Level:
    """`level`, used for an identity only where it beats the task on the identity's carried analyses, each predicted
    leaving its own paper out (`gate_with`); where none can be scored, used when `unscored_passes`"""
    def predict(key: tuple, exclude: frozenset, held_out: bool = False) -> Optional[Constructs]:
        constructs = level(key, exclude, held_out)
        if not constructs:
            return constructs
        ms = [m for m in members.get(key, ()) if m.paper not in exclude]
        g = gate_with(ms, parents, lambda m: level(key, exclude | {m.paper}, True))
        return constructs if g.passed or (g.scored == 0 and unscored_passes) else frozenset()
    return predict


def coarse_level(members: Mapping[tuple, Sequence[Carried]], parents: Parents, rule: str,
                 min_papers: int = MIN_PAPERS) -> Level:
    """the identities with the same task and compared conditions, any held (pool keys are (task, positive, negative,
    held)): with rule "shared", the constructs every held group's pool has, else their lowest common parents; with
    "majority", the strict majority of all their papers"""
    groups: dict[tuple, list[tuple]] = {}
    for k in members:
        groups.setdefault(k[:3], []).append(k)
    by_key = {k: votes(ms) for k, ms in members.items()}

    def predict(key: tuple, exclude: frozenset, held_out: bool = False) -> Optional[Constructs]:
        pools, merged = [], {}
        for k in groups.get(key[:3], ()):
            others = {p: v for p, v in by_key[k].items() if p not in exclude}
            for p, v in others.items():
                merged[p] = merged.get(p, frozenset()) | v
            if others and pool(others, 1):
                pools.append(pool(others, 1))
        if not merged:
            return None
        if len(merged) < (1 if held_out else min_papers):
            return frozenset()
        if rule == "majority":
            return pool(merged, 1)
        if not pools:
            return frozenset()
        return frozenset.intersection(*pools) or lowest_common(parents, pools, is_concept)
    return predict
