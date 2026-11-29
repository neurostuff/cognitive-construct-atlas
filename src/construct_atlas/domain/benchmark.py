"""The construct benchmark: how well a source predicts the constructs the previous release gave an analysis
(docs/V4_CONTRASTS.md §5).

Truth is the carried analyses (`application/carry_over.py`) the author rule gives their own constructs, whose release
constructs were contrast-specific: read from the analysis (Codex's entry attribution, Claude's paper reading, its
phase reading, the old claims pipeline, the Cognitive Atlas), not copied from its task. `release_source` says which,
by the rule the release's corpus was built with (legacy/contrast_hub/contrast_construct_authors.py).

Each source predicts an analysis's constructs from evidence that leaves out the analysis's own paper, or abstains.
A prediction scores as the gate does (`domain/pooling.py`): exact 1, parent or child 0.5, different 0. Per source:
- coverage: the share of truth it predicts for;
- where it predicts: its mean score there;
- release: its mean score over all truth, an abstention scored as the task's constructs (what the release would get).
Confidence intervals resample papers. Truth is split by paper into a tuning half and a held-out half.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Optional, Sequence

from .pooling import SCORE, Constructs, agreement
from .hierarchy import Parents

#: release tiers read from the analysis itself (contrast_construct_authors.py's SPECIFIC, the paper's phase reading,
#: and the hierarchy tiers)
SPECIFIC = frozenset({"codex", "paper", "paper_phase", "claims", "atlas"})
TASK, DEACTIVATION, NONE = "task", "deactivation", "none"
HALVES = ("tune", "held-out")
ABSTAIN = "abstain"


def specific(tier: str) -> bool:
    return tier in SPECIFIC or tier.startswith("hierarchy_")


def release_source(kind: Optional[str], sign: int, tier: str, task_has_constructs: bool) -> str:
    """where a release analysis's constructs came from: its tier when read from the analysis, TASK when copied from its
    task, DEACTIVATION, or NONE. `kind` is the hub entry's ("task_vs_baseline", "simple", "condition"), None when the hub
    did not normalize the analysis."""
    own = tier if specific(tier) else NONE
    if kind is None:
        return tier if tier in ("paper", "paper_phase") else NONE
    if kind in ("task_vs_baseline", "simple"):
        if sign < 0:
            return DEACTIVATION
        return TASK if task_has_constructs else own
    return own


def half(paper: str) -> str:
    """the paper's half: fixed by its id, so every run splits the same way"""
    return HALVES[hashlib.sha256(paper.encode()).digest()[0] % 2]


@dataclass(frozen=True)
class Truth:
    analysis: str
    paper: str
    constructs: Constructs
    tier: str
    fallback: Constructs        # the task's constructs
    identity: Hashable          # the pool key of the analysis's identity
    family: str
    frame: Optional[str]


#: a source: (truth, papers to leave out) -> constructs, or None to abstain
Predict = Callable[[Truth, frozenset], Optional[Constructs]]


def verdict(predicted: Optional[Constructs], truth: Truth, parents: Parents) -> str:
    return ABSTAIN if not predicted else agreement(predicted, truth.constructs, parents)


def released(v: str, truth: Truth, parents: Parents) -> str:
    """the verdict the release gets: the source's, or the task's where it abstains (different when the task has none)"""
    return agreement(truth.fallback, truth.constructs, parents) if v == ABSTAIN else v


def chain(*sources: Predict) -> Predict:
    """the first source that predicts"""
    def predict(t: Truth, exclude: frozenset) -> Optional[Constructs]:
        for s in sources:
            p = s(t, exclude)
            if p:
                return p
        return None
    return predict


def _ci(by_paper: Mapping[str, tuple[float, int]], reps: int, seed: int) -> Optional[tuple[float, float]]:
    papers = sorted(by_paper)
    if not papers or not reps:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        s = n = 0.0
        for p in rng.choices(papers, k=len(papers)):
            s += by_paper[p][0]
            n += by_paper[p][1]
        means.append(s / n if n else 0.0)
    means.sort()
    return (means[int(0.025 * reps)], means[min(reps - 1, int(0.975 * reps))])


def summarize(truth: Sequence[Truth], verdicts: Sequence[str], parents: Parents, reps: int = 1000,
              seed: int = 0) -> dict:
    """coverage, mean score where predicting, release score (abstain -> task), with paper-bootstrap 95% CIs"""
    where: dict[str, list] = {}
    rel: dict[str, list] = {}
    counts: dict[str, int] = {}
    for t, v in zip(truth, verdicts):
        counts[v] = counts.get(v, 0) + 1
        r = SCORE[released(v, t, parents)]
        rel.setdefault(t.paper, [0.0, 0])
        rel[t.paper][0] += r
        rel[t.paper][1] += 1
        if v != ABSTAIN:
            where.setdefault(t.paper, [0.0, 0])
            where[t.paper][0] += SCORE[v]
            where[t.paper][1] += 1
    n = len(truth)
    predicted = n - counts.get(ABSTAIN, 0)
    return {
        "truth": n, "papers": len(rel), "predicted": predicted,
        "coverage": predicted / n if n else 0.0,
        "where predicting": sum(s for s, _ in where.values()) / predicted if predicted else None,
        "where predicting 95% CI": _ci({p: tuple(v) for p, v in where.items()}, reps, seed) if predicted else None,
        "release": sum(s for s, _ in rel.values()) / n if n else 0.0,
        "release 95% CI": _ci({p: tuple(v) for p, v in rel.items()}, reps, seed),
        "verdicts": dict(sorted(counts.items())),
    }


def score(truth: Sequence[Truth], sources: Mapping[str, Predict], parents: Parents,
          groups: Mapping[str, Callable[[Truth], str]] = {}, reps: int = 1000,
          halves: Sequence[str] = HALVES + ("all",)) -> tuple[dict, dict]:
    """every source on every truth analysis, leaving its paper out: (summary per source per half, and per group within
    each half; verdicts per analysis per source)"""
    verdicts = {name: [verdict(s(t, frozenset({t.paper})), t, parents) for t in truth] for name, s in sources.items()}
    out: dict = {}
    for h in halves:
        idx = [i for i, t in enumerate(truth) if h == "all" or half(t.paper) == h]
        sub = [truth[i] for i in idx]
        out[h] = {name: summarize(sub, [v[i] for i in idx], parents, reps) for name, v in verdicts.items()}
        for g, of in groups.items():
            values = sorted({of(t) for t in sub}, key=str)
            out[h][f"by {g}"] = {
                val: {name: _short(summarize([truth[i] for i in idx if of(truth[i]) == val],
                                             [v[i] for i in idx if of(truth[i]) == val], parents, 0))
                      for name, v in verdicts.items()}
                for val in values}
    per = {t.analysis: {name: v[i] for name, v in verdicts.items()} for i, t in enumerate(truth)}
    return out, per


def _short(s: dict) -> dict:
    return {k: s[k] for k in ("truth", "coverage", "where predicting", "release")}

