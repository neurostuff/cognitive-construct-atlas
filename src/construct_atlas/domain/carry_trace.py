"""Tracing the previous release's analyses to the current analyses (docs/V4_CONTRASTS.md §4, step 1).

An old analysis reaches its successor by the first of: the same id (it is still a current analysis); the same key in
the paper's current study; the key the upload's revision steps lead to; the same set of peaks, rounded to whole
millimetres. A step counts only when it names exactly one current analysis.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Collection, Mapping, Sequence


def translate(keys: Collection[str], steps: Sequence[Mapping]) -> dict[str, set[str]]:
    """each key and the keys it reaches through the upload's revision steps (`{"map": {old key: [new keys]}}`, oldest
    first)"""
    out = {}
    for k in keys:
        current = {k}
        for step in steps:
            moved = step.get("map") or {}
            current = {n for c in current for n in moved.get(c, [c])}
        out[k] = current
    return out


Peaks = tuple[tuple[int, int, int], ...]


def rounded(points: Sequence[Sequence[float | str]]) -> Peaks:
    """a peak set as sorted whole-millimetre (x, y, z), repeats kept"""
    return tuple(sorted(tuple(round(float(c)) for c in p[:3]) for p in points))


@dataclass(frozen=True)
class Analysis:
    """an analysis of the old release or a current one: id, paper, record key, peaks"""
    id: str
    paper: str
    key: str
    peaks: Peaks


@dataclass(frozen=True)
class Successor:
    target: str | None
    how: str    # "same id", "same key", "revision map", "same peaks", "ambiguous peaks", "no successor"


def trace(old: Sequence[Analysis], current: Sequence[Analysis],
          steps_of: Callable[[str], Sequence[Mapping]]) -> dict[str, Successor]:
    ids = {a.id for a in current}
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_peaks: dict[tuple[str, Peaks], list[str]] = defaultdict(list)
    for a in current:
        by_key[(a.paper, a.key)].append(a.id)
        by_peaks[(a.paper, a.peaks)].append(a.id)
    out = {}
    for o in old:
        if o.id in ids:
            out[o.id] = Successor(o.id, "same id")
        elif len(by_key.get((o.paper, o.key), ())) == 1:
            out[o.id] = Successor(by_key[(o.paper, o.key)][0], "same key")
        else:
            reached = translate([o.key], steps_of(o.paper))[o.key]
            hits = [i for c in sorted(reached) for i in by_key.get((o.paper, c), ())]
            if len(hits) == 1:
                out[o.id] = Successor(hits[0], "revision map")
            else:
                same = by_peaks.get((o.paper, o.peaks), [])
                out[o.id] = (Successor(same[0], "same peaks") if len(same) == 1
                             else Successor(None, "ambiguous peaks" if same else "no successor"))
    return out
