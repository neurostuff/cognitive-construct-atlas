"""Which authors a contrast gets, by the record's kind and direction (docs/V4_CONTRASTS.md §3).

| kind, direction | authors |
|---|---|
| condition_vs_baseline, task>baseline; main_effect, positive | the task's constructs |
| condition_vs_baseline, baseline>task; main_effect, negative | the deactivation author |
| condition_vs_condition, and every other kind | the contrast's own constructs |
| no task, no_contrast, or a baseline or main effect whose direction is not stated | not in the corpus |
"""
from __future__ import annotations

from typing import Optional

TASK, DEACTIVATION, OWN = "task", "deactivation", "own"

_TASK_SIDE = {("condition_vs_baseline", "task>baseline"), ("main_effect", "positive")}
_DEACTIVATION_SIDE = {("condition_vs_baseline", "baseline>task"), ("main_effect", "negative")}
_DIRECTED = {kind for kind, _ in _TASK_SIDE | _DEACTIVATION_SIDE}


def author_rule(kind: Optional[str], direction: Optional[str], has_task: bool) -> tuple[Optional[str], str]:
    """(rule, reason): the rule is TASK, DEACTIVATION or OWN, or None with the reason the contrast is left out"""
    if not has_task:
        return None, "no task"
    if kind is None or kind == "no_contrast":
        return None, "no contrast"
    if (kind, direction) in _TASK_SIDE:
        return TASK, ""
    if (kind, direction) in _DEACTIVATION_SIDE:
        return DEACTIVATION, ""
    if kind in _DIRECTED:
        return None, "direction not stated"
    return OWN, ""
