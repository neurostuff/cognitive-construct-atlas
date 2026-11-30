"""Which authors a contrast gets, by the record's kind and direction (docs/V4_CONTRASTS.md §3).

| kind, direction | authors |
|---|---|
| condition_vs_baseline or main_effect, task side (task>baseline, positive) or no direction stated | the task's constructs |
| condition_vs_baseline, baseline>task; main_effect, negative | the deactivation author |
| condition_vs_condition, and every other kind | the contrast's own constructs |
| no task, no_contrast, or a group comparison (patients>controls, controls>patients) | not in the corpus |

The directions are study_schema's: task>baseline, baseline>task, patients>controls, controls>patients, positive,
negative, none. `none` is the usual value of a condition_vs_condition contrast; a baseline contrast or a main effect
with no direction stated is read as the task side (James, 2026-11-29). The atlas keeps healthy participants'
within-task comparisons, so a group comparison is left out.
"""
from __future__ import annotations

from typing import Optional

TASK, DEACTIVATION, OWN = "task", "deactivation", "own"

_DEACTIVATION_SIDE = {("condition_vs_baseline", "baseline>task"), ("main_effect", "negative")}
_TASK_KINDS = {"condition_vs_baseline", "main_effect"}
GROUP = {"patients>controls", "controls>patients"}


def author_rule(kind: Optional[str], direction: Optional[str], has_task: bool) -> tuple[Optional[str], str]:
    """(rule, reason): the rule is TASK, DEACTIVATION or OWN, or None with the reason the contrast is left out"""
    if not has_task:
        return None, "no task"
    if kind is None or kind == "no_contrast":
        return None, "no contrast"
    if direction in GROUP:
        return None, "group comparison"
    if (kind, direction) in _DEACTIVATION_SIDE:
        return DEACTIVATION, ""
    if kind in _TASK_KINDS:
        return TASK, ""
    return OWN, ""
