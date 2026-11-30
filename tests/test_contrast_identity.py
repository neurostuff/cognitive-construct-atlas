"""The contrast identity on features shaped as Neurostore's analysis_features holds them (neurostuff/neurostore#1978).

The analyses are real ones from the ns-pond catalog (articles named in each case; worked through in the session notes'
contrast-representation-history.md). Their facets are written out by hand from the records' cells, and the expected
identities are written by hand too.
"""
import pytest

from construct_atlas.domain.contrast_identity import ContrastIdentity, identity, pools

STROOP = ["hedtsk_stroop_color_word"]

# c3mtvi433ngh "Incongruent vs congruent (INC/CON)": + incongruent, - congruent, both task_state
INC_CON = {"task_ids": STROOP, "contrast_kind": "condition_vs_condition",
           "contrast_positive_facets": ["congruency:incongruent"], "contrast_negative_facets": ["congruency:congruent"],
           "contrast_held_facets": ["kind:task_state"]}

# a3aup7d6e577 "(d) Proportion congruency effect: 50/50_(Inc > Con) > 25/75_(Inc > Con)": the groups are cells
# without conditions; SC_/AC_ conditions carry the colour rule on both sides
PROPORTION = {"task_ids": STROOP, "contrast_kind": "group_by_condition",
              "contrast_positive_facets": ["congruency:incongruent"],
              "contrast_negative_facets": ["congruency:congruent"],
              "contrast_held_facets": ["rule:same_color", "rule:alternate_color", "kind:task_state"]}

# nsz4foaay7xn "Motor — Pre>post": the cells carry timepoints and no conditions
PRE_POST = {"task_ids": ["tct_sentence_completion"], "contrast_kind": "condition_vs_baseline",
            "contrast_positive_facets": None, "contrast_negative_facets": None, "contrast_held_facets": None}


def test_plain_comparison():
    assert identity(INC_CON) == ContrastIdentity(
        task=frozenset(STROOP), positive=frozenset({"congruency:incongruent"}),
        negative=frozenset({"congruency:congruent"}), held=frozenset(), material=frozenset(),
        frame="condition_vs_condition")
    assert identity(INC_CON).poolable


def test_another_frame_has_the_comparison_but_is_not_pooled():
    ident = identity(PROPORTION)
    assert (ident.positive, ident.negative) == (identity(INC_CON).positive, identity(INC_CON).negative)
    assert ident.held == {"rule:same_color", "rule:alternate_color"}
    assert not ident.poolable


def test_no_condition_difference_is_not_a_comparison():
    assert not identity(PRE_POST).poolable
    assert identity(PRE_POST).positive == frozenset()


def test_kinds_are_not_compared():
    # task_state > control_state with no atoms: the sides differ only in kind
    x = {"task_ids": STROOP, "contrast_kind": "condition_vs_condition",
         "contrast_positive_facets": ["kind:task_state"], "contrast_negative_facets": ["kind:control_state"]}
    assert not identity(x).poolable


@pytest.mark.parametrize("change", [{"task_ids": None}, {"task_ids": []}, {"contrast_kind": None},
                                    {"contrast_negative_facets": ["kind:fixation"]}])
def test_each_condition_of_pooling(change):
    assert not identity({**INC_CON, **change}).poolable


def test_material_is_held_apart():
    # negative > neutral pictures (stimulus held) and negative > neutral words (stimulus held)
    pictures = {"task_ids": ["tct_stimulus_rating"], "contrast_kind": "condition_vs_condition",
                "contrast_positive_facets": ["valence:negative"], "contrast_negative_facets": ["valence:neutral"],
                "contrast_held_facets": ["stimulus:pictures", "modality:visual", "phase:presentation"]}
    words = {**pictures, "contrast_held_facets": ["stimulus:words", "modality:visual", "phase:presentation"]}
    a, b = identity(pictures), identity(words)
    assert a.held == b.held == {"phase:presentation"}
    assert a.material == {"stimulus:pictures", "modality:visual"}
    assert a.key("pool") == b.key("pool")
    assert a.key("split") != b.key("split")
    with pytest.raises(ValueError):
        a.key("ignore")


def test_held_cell_phase_separates_mid_anticipation():
    # 4d3wqbeavgch "Anticipation-£5>Anticipation£0": held cells "phase = anticipation" and "valence = loss-avoidance";
    # Neurostore's held facets carry their atoms
    x = {"task_ids": ["hedtsk_monetary_incentive_delay"], "contrast_kind": "condition_vs_condition",
         "contrast_positive_facets": ["magnitude:high"], "contrast_negative_facets": ["magnitude:low"],
         "contrast_held_facets": ["phase:anticipation", "valence:negative", "modality:visual", "stimulus:pictures"]}
    ident = identity(x)
    assert ident.held == {"phase:anticipation", "valence:negative"}
    assert ident.material == {"modality:visual", "stimulus:pictures"}
    outcome = {**x, "contrast_held_facets": ["phase:outcome", "valence:negative"]}
    assert ident.key() != identity(outcome).key()


def test_held_phase_separates():
    cue = {**INC_CON, "contrast_held_facets": ["phase:cue"]}
    outcome = {**INC_CON, "contrast_held_facets": ["phase:outcome"]}
    assert identity(cue).key() != identity(outcome).key()


def test_pools_need_two_papers():
    flanker = {**INC_CON, "task_ids": ["hedtsk_eriksen_flanker"]}   # 7ueud275jqqr: same comparison, another task
    analyses = [("a1", "paper1", INC_CON), ("a2", "paper1", INC_CON), ("a3", "paper2", INC_CON),
                ("a4", "paper3", flanker), ("a5", "paper4", PROPORTION)]
    assert pools(analyses) == {identity(INC_CON).key(): ["a1", "a2", "a3"]}
    assert pools(analyses, min_papers=3) == {}


def test_stems_join_task_variants():
    # emotional Stroop and colour-word Stroop are one stem in the inventory; the comparison tells the variants apart
    stem_of = {"hedtsk_stroop_color_word": "stroop", "hedtsk_emotional_stroop": "stroop"}.get
    emotional = {**INC_CON, "task_ids": ["hedtsk_emotional_stroop"]}
    valence = {**emotional, "contrast_positive_facets": ["valence:negative"], "contrast_negative_facets": ["valence:neutral"]}
    analyses = [("a1", "paper1", INC_CON), ("a2", "paper2", emotional), ("a3", "paper3", valence)]
    assert pools(analyses) == {}
    joined = pools(analyses, stem_of=lambda t: stem_of(t) or t)
    assert joined == {identity(INC_CON, lambda t: stem_of(t) or t).key(): ["a1", "a2"]}
    assert identity(valence, lambda t: stem_of(t) or t).task == {"stroop"}
