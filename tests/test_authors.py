"""The author rule by the record's kind and direction, one row per case of docs/V4_CONTRASTS.md §3."""
import pytest

from construct_atlas.domain.authors import DEACTIVATION, OWN, TASK, author_rule


@pytest.mark.parametrize("kind, direction, has_task, expected", [
    ("condition_vs_baseline", "task>baseline", True, (TASK, "")),
    ("condition_vs_baseline", "baseline>task", True, (DEACTIVATION, "")),
    ("main_effect", "positive", True, (TASK, "")),
    ("main_effect", "negative", True, (DEACTIVATION, "")),
    ("condition_vs_condition", "none", True, (OWN, "")),
    ("condition_vs_condition", None, True, (OWN, "")),
    ("group_by_condition", None, True, (OWN, "")),
    ("condition_vs_condition", "patients>controls", True, (None, "group comparison")),
    ("condition_vs_baseline", "controls>patients", True, (None, "group comparison")),
    # no direction stated: the task side
    ("condition_vs_baseline", "none", True, (TASK, "")),
    ("condition_vs_baseline", None, True, (TASK, "")),
    ("main_effect", "none", True, (TASK, "")),
    ("main_effect", None, True, (TASK, "")),
    ("main_effect", "patients>controls", True, (None, "group comparison")),
    ("condition_vs_condition", "none", False, (None, "no task")),
    ("no_contrast", None, True, (None, "no contrast")),
    (None, None, True, (None, "no contrast")),
])
def test_rule(kind, direction, has_task, expected):
    assert author_rule(kind, direction, has_task) == expected
