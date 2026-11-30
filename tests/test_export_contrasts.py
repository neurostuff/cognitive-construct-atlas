"""The atlas selection and the contrast export, on hand-written analyses; expected rows are written out by hand."""
import pytest

from construct_atlas.application.export_contrasts import ExportContrasts
from construct_atlas.domain.selection import is_healthy, selected
from construct_atlas.ports.services import SourceAnalysis

BOLD = {"spatial_scope": "whole_brain", "measure_type": "bold_response", "contrast_kind": "condition_vs_condition",
        "is_meta_analysis": False, "task_ids": ["hedtsk_stroop"], "task_family_ids": ["conflict"],
        "contrast_positive": "incongruent", "contrast_negative": "congruent", "contrast_key_ids": None}


def f(**kw):
    return {**BOLD, "has_healthy": True, "has_patients": False, **kw}


@pytest.mark.parametrize("healthy, patients, old, new", [
    (True, False, True, True),     # healthy group only
    (True, True, False, False),    # healthy and patients
    (False, True, False, False),   # patients only
    (None, None, False, True),     # no group states its health: healthy under the 2026-11-28 rule
    (True, None, False, False),    # one column stated, the other silent: not the unstated case
    (None, False, False, False),
])
def test_health_rules(healthy, patients, old, new):
    x = f(has_healthy=healthy, has_patients=patients)
    assert is_healthy(x, "healthy-only") is old
    assert is_healthy(x, "unstated-is-healthy") is new


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        is_healthy(f(), "everyone")


@pytest.mark.parametrize("change", [
    {"spatial_scope": "roi"}, {"measure_type": "connectivity_strength"}, {"contrast_kind": "correlation"},
    {"is_meta_analysis": True}, {"task_ids": None}, {"task_ids": []},
])
def test_each_filter_drops(change):
    assert selected(f(), "healthy-only")
    assert not selected(f(**change), "unstated-is-healthy")


def test_simple_effect_and_unknown_meta_are_kept():
    assert selected(f(contrast_kind="main_effect", is_meta_analysis=None), "healthy-only")


class Peaks:
    def __init__(self, papers):
        self._papers = papers

    def papers(self):
        yield from self._papers


class Features:
    """the records' features: p2 has no record"""

    def __init__(self, by_paper):
        self.by_paper = by_paper

    def for_paper(self, paper, analyses):
        return self.by_paper.get(paper)


class Rows(list):
    def write(self, row):
        self.append(list(row))


def test_export_takes_the_records_features_and_leaves_out_what_the_record_does_not_name():
    papers = [
        ("p1", [SourceAnalysis("a1", "k1", peaks=[("1", "2", "3", "MNI"), ("4", "5", "6", "MNI")]),
                SourceAnalysis("a2", "k2", peaks=[("7", "8", "9", "TAL")]),          # the record dropped k2
                SourceAnalysis("a3", "k3", peaks=[("0", "0", "0", "MNI")])]),        # patients in the record
        ("p2", [SourceAnalysis("a4", "k4", peaks=[("1", "1", "1", "MNI")])]),         # no record for the paper
    ]
    fresh = {"p1": {"k1": {"r1": f(task_ids=["hedtsk_stroop", "hedtsk_color"], contrast_positive="a\tb")},
                    "k3": {"r3": f(has_patients=True, task_ids=["hedtsk_flanker"])}}}
    rows = Rows()
    summary = ExportContrasts(Peaks(papers), Features(fresh), rows).run("unstated-is-healthy")
    assert rows == [
        ["a1", "p1", "hedtsk_stroop,hedtsk_color", "conflict", "contrast", "a b", "congruent", "", "1", "2", "3", "MNI"],
        ["a1", "p1", "hedtsk_stroop,hedtsk_color", "conflict", "contrast", "a b", "congruent", "", "4", "5", "6", "MNI"],
    ]
    assert summary["peaks"] == {"left out: the record does not name the analysis": 1, "exported": 2,
                                "left out: no record for the paper": 1}
    assert summary["peaks left out by the selection"] == {"not selected": 1}
    assert summary["contrasts"] == 1 and summary["papers exported"] == 1
    assert summary["papers"] == {"with a record": 1, "no record": 1}


def test_old_rule_drops_the_unstated_paper():
    papers = [("p2", [SourceAnalysis("a4", "k4", peaks=[("1", "1", "1", "MNI")])])]
    rows = Rows()
    ExportContrasts(Peaks(papers), Features({"p2": {"k4": {"r4": f(has_healthy=None, has_patients=None)}}}), rows).run("healthy-only")
    assert rows == []


def test_feature_check_reports_each_differing_column():
    from construct_atlas.application.feature_parity import check_features
    stored = {"key": "k1", "split": None, **f(task_ids=["b", "a"])}
    papers = [{"base_study_id": "p1", "record": {}, "features": [stored, {"key": "k2", "split": None, **f()}]}]
    same = check_features(papers, lambda record, analyses: {"k1": f(task_ids=["a", "b"]), "k2": f()})
    assert same["identical"] and same["analyses compared"] == 2 and same["differences"] == {}
    off = check_features(papers, lambda record, analyses: {"k1": f(task_ids=["a", "b"], has_patients=True)})
    assert not off["identical"]
    assert off["differences"] == {"has_patients": 1} and off["analyses not computed"] == 1


def test_export_column_names_the_older_effect_kind_of_each_taken_kind():
    from construct_atlas.domain.selection import export_row
    assert export_row("a", "p", f(contrast_kind="main_effect"), ("1", "2", "3", "MNI"))[4] == "simple_effect"
    assert export_row("a", "p", f(contrast_kind="condition_vs_baseline"), ("1", "2", "3", "MNI"))[4] == "contrast"
