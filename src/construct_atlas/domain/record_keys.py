"""Following a record's analysis keys to the keys Neurostore holds now.

A record names its analyses by key. When the upload revised a paper's parse, the keys changed; each upload step keeps
a map {old key: [new keys]}. A current analysis is matched to a record key as `sync_analysis_features` matches it (its
own key, else the original of a sign split's inverse half), and then through the maps when exactly one record key
leads to it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Mapping, Optional, Sequence


def translate(keys: Collection[str], steps: Sequence[Mapping]) -> dict[str, set[str]]:
    """each key and the keys it reaches through the revision steps, applied in order"""
    out = {}
    for k in keys:
        current = {k}
        for step in steps:
            moved = step.get("map") or {}
            if any(c in moved for c in current):
                current = {n for c in current for n in moved.get(c, [c])}
        out[k] = current
    return out


def reached_through(record_keys: Collection[str], steps: Sequence[Mapping]) -> dict[str, set[str]]:
    """current key -> the record keys that reach it only through a revision (not the key itself)"""
    via: dict[str, set[str]] = {}
    for k, reached in translate(record_keys, steps).items():
        for c in reached - {k}:
            via.setdefault(c, set()).add(k)
    return via


@dataclass(frozen=True)
class RecordMatch:
    record_key: str
    inverse: bool    # the features are the record analysis's, reversed (the inverse half of a sign split)
    how: str         # "direct" or "revision map"


def match(key: str, half: str, original: str, record_keys: Collection[str],
          via: Mapping[str, Collection[str]]) -> Optional[RecordMatch]:
    """the record analysis a current analysis stands for, or None"""
    if key in record_keys:
        return RecordMatch(key, False, "direct")
    if half == "inverse" and original in record_keys:
        return RecordMatch(original, True, "direct")
    if len(via.get(key, ())) == 1:
        return RecordMatch(next(iter(via[key])), False, "revision map")
    if half == "inverse" and len(via.get(original, ())) == 1:
        return RecordMatch(next(iter(via[original])), True, "revision map")
    return None
