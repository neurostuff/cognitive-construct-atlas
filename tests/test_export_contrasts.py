"""The atlas selection and the contrast export, on hand-written analyses; expected rows are written out by hand."""
import pytest

from construct_atlas.application.export_contrasts import ExportContrasts
from construct_atlas.domain.selection import is_healthy, selected
from construct_atlas.ports.services import SourceAnalysis

BOLD = {"spatial_scope": "whole_brain", "measure_type": "bold_response", "effect_kind": "contrast",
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
    {"spatial_scope": "roi"}, {"measure_type": "connectivity_strength"}, {"effect_kind": "correlation"},
    {"is_meta_analysis": True}, {"task_ids": None}, {"task_ids": []},
])
def test_each_filter_drops(change):
    assert selected(f(), "healthy-only")
    assert not selected(f(**change), "unstated-is-healthy")


def test_simple_effect_and_unknown_meta_are_kept():
    assert selected(f(effect_kind="simple_effect", is_meta_analysis=None), "healthy-only")


class Peaks:
    def __init__(self, papers):
        self._papers = papers

    def papers(self):
        yield from self._papers


class Features:
    """the catalog's features: p1 relabelled, p2 absent from the catalog"""

    def __init__(self, by_paper):
        self.by_paper = by_paper

    def for_paper(self, paper, analyses):
        return self.by_paper.get(paper)


class Rows(list):
    def write(self, row):
        self.append(list(row))


def test_export_takes_the_sources_features_and_falls_back_to_neurostores():
    old = f(task_ids=["hedtsk_flanker"], task_family_ids=["conflict"])
    papers = [
        ("p1", [SourceAnalysis("a1", "k1", features=old, peaks=[("1", "2", "3", "MNI"), ("4", "5", "6", "MNI")]),
                SourceAnalysis("a2", "k2", features=old, peaks=[("7", "8", "9", "TAL")]),          # record dropped k2
                SourceAnalysis("a3", "k3", features=old, peaks=[("0", "0", "0", "MNI")])]),        # now patients
        ("p2", [SourceAnalysis("a4", "k4", features=f(has_healthy=None, has_patients=None, contrast_positive="a\tb"),
                               peaks=[("1", "1", "1", "MNI")])]),
    ]
    fresh = {"p1": {"k1": f(task_ids=["hedtsk_stroop", "hedtsk_color"]),
                    "k3": f(has_patients=True, task_ids=["hedtsk_flanker"])}}
    rows = Rows()
    summary = ExportContrasts(Peaks(papers), Features(fresh), rows).run("unstated-is-healthy")
    assert rows == [
        ["a1", "p1", "hedtsk_stroop,hedtsk_color", "conflict", "contrast", "incongruent", "congruent", "", "1", "2", "3", "MNI"],
        ["a1", "p1", "hedtsk_stroop,hedtsk_color", "conflict", "contrast", "incongruent", "congruent", "", "4", "5", "6", "MNI"],
        ["a4", "p2", "hedtsk_stroop", "conflict", "contrast", "a b", "congruent", "", "1", "1", "1", "MNI"],
    ]
    assert summary["peaks"] == {"left out: the record no longer names the analysis": 1, "exported": 3}
    assert summary["contrasts"] == 2 and summary["papers exported"] == 2
    assert summary["papers"] == {"features from the source": 1, "Neurostore's features (not in the source)": 1}
    # 3 peaks compared (a1 x2, a3): task_ids differ on a1 only, has_patients on a3 only
    assert summary["share of peaks whose feature equals Neurostore's"]["task_ids"] == round(1 / 3, 4)
    assert summary["share of peaks whose feature equals Neurostore's"]["has_patients"] == round(2 / 3, 4)


def test_old_rule_drops_the_unstated_paper():
    papers = [("p2", [SourceAnalysis("a4", "k4", features=f(has_healthy=None, has_patients=None), peaks=[("1", "1", "1", "MNI")])])]
    rows = Rows()
    ExportContrasts(Peaks(papers), Features({}), rows).run("healthy-only")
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
