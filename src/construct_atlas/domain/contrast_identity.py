"""A contrast's identity: which conditions it compares, within its task (docs/V4_CONTRASTS.md §2).

It reads an analysis's features as Neurostore's `analysis_features` holds them (neurostuff/neurostore#1978):
`task_ids`, `contrast_kind`, and the facets of the record's resolved cells. `contrast_positive_facets` are the
condition atoms (`axis:value`) and kinds (`kind:<kind>`) that only the positive side's cells carry,
`contrast_negative_facets` likewise. `contrast_held_facets` is everything held fixed: the atoms and kinds both sides
carry, those of the held cells (a factor level fixed for both sides, such as "phase = anticipation"), and the atoms
the record states of the whole task.

- compared: each side's own atoms. Condition kinds are left out.
- held: the held atoms, except the stimulus material.
- material: the held atoms on the material axes. A pool takes them only when split by material.
- task: the analysis's tasks as their inventory stems: the Stroop colour-word and emotional Stroop tasks are one
  stem, `stroop` (James, 2026-11-29). A variant shows in what it compares (valence vs congruency), so one stem with
  its contrasts mapped out replaces separate variant tasks. With no stem map, the task ids are used as they are.

Only plain comparisons (`condition_vs_condition`) with atoms on both sides and a task are pooled. The same comparison
inside another frame (a group difference, a correlation, an interaction) still has an identity, so it can be found,
but it is not pooled.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Mapping, Optional

KIND_FACET = "kind:"
#: the axes of the stimulus material, kept out of `held` (James, 2026-11-29: pool across materials or split by them)
MATERIAL_AXES = frozenset({"stimulus", "modality", "content"})
#: the frame the atlas pools
PLAIN = "condition_vs_condition"
MATERIAL = ("pool", "split")


def _atoms(facets: Optional[Iterable[str]]) -> frozenset[str]:
    return frozenset(f for f in facets or () if not f.startswith(KIND_FACET))


def _axis(atom: str) -> str:
    return atom.split(":", 1)[0]


@dataclass(frozen=True)
class ContrastIdentity:
    task: frozenset[str]
    positive: frozenset[str]
    negative: frozenset[str]
    held: frozenset[str]
    material: frozenset[str]
    frame: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {"task": sorted(self.task), "positive": sorted(self.positive), "negative": sorted(self.negative),
                "held": sorted(self.held), "material": sorted(self.material), "frame": self.frame}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ContrastIdentity":
        return cls(frozenset(d["task"]), frozenset(d["positive"]), frozenset(d["negative"]), frozenset(d["held"]),
                   frozenset(d["material"]), d["frame"])

    @property
    def poolable(self) -> bool:
        return self.frame == PLAIN and bool(self.task) and bool(self.positive) and bool(self.negative)

    def key(self, material: str = "pool") -> tuple:
        """What two analyses must share to be pooled: the task, the conditions compared and what is held; with
        `split`, the material too."""
        if material not in MATERIAL:
            raise ValueError(f"unknown material option {material!r}; one of {MATERIAL}")
        key = (self.task, self.positive, self.negative, self.held)
        return key + (self.material,) if material == "split" else key


StemOf = Callable[[str], str]


def identity(features: Mapping[str, Any], stem_of: Optional[StemOf] = None) -> ContrastIdentity:
    held = _atoms(features.get("contrast_held_facets"))
    stem = stem_of or (lambda task: task)
    return ContrastIdentity(
        task=frozenset(stem(t) for t in features.get("task_ids") or ()),
        positive=_atoms(features.get("contrast_positive_facets")),
        negative=_atoms(features.get("contrast_negative_facets")),
        held=frozenset(a for a in held if _axis(a) not in MATERIAL_AXES),
        material=frozenset(a for a in held if _axis(a) in MATERIAL_AXES),
        frame=features.get("contrast_kind"),
    )


def pools(analyses: Iterable[tuple[Hashable, str, Mapping[str, Any]]], material: str = "pool",
          min_papers: int = 2, stem_of: Optional[StemOf] = None) -> dict[tuple, list[Hashable]]:
    """The poolable analyses grouped by identity, for (analysis id, paper, features) triples: only identities carried
    by analyses from at least `min_papers` papers."""
    members: dict[tuple, list[Hashable]] = defaultdict(list)
    papers: dict[tuple, set[str]] = defaultdict(set)
    for analysis, paper, features in analyses:
        ident = identity(features, stem_of)
        if ident.poolable:
            key = ident.key(material)
            members[key].append(analysis)
            papers[key].add(paper)
    return {key: ids for key, ids in members.items() if len(papers[key]) >= min_papers}
