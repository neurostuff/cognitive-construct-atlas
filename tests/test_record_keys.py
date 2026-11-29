"""Matching current analyses to record keys through the upload's revision steps, on hand-written keys."""
from construct_atlas.domain.record_keys import RecordMatch, match, reached_through, translate

STEPS = [{"map": {"k1": ["k2"]}}, {"map": {"k2": ["k3", "k4"], "z1": ["z2"]}}]


def test_translate_applies_the_steps_in_order():
    assert translate(["k1", "k9", "z1"], STEPS) == {"k1": {"k3", "k4"}, "k9": {"k9"}, "z1": {"z2"}}


def test_a_step_that_does_not_name_the_key_leaves_it():
    assert translate(["k2"], [{"map": {"k1": ["k2"]}}, {}]) == {"k2": {"k2"}}


def test_reached_through_leaves_out_the_key_itself():
    assert reached_through(["k1", "k9"], STEPS) == {"k3": {"k1"}, "k4": {"k1"}}


def test_match_prefers_the_analyses_own_key_then_the_original_then_the_revision():
    record = {"k1", "z1"}
    via = reached_through(record, STEPS)
    assert match("k1", "", "", record, via) == RecordMatch("k1", False, "direct")
    assert match("new", "inverse", "k1", record, via) == RecordMatch("k1", True, "direct")
    assert match("k3", "", "", record, via) == RecordMatch("k1", False, "revision map")
    assert match("k5", "inverse", "k3", record, via) == RecordMatch("k1", True, "revision map")
    assert match("k5", "", "k3", record, via) is None        # only an inverse half follows its original


def test_two_record_keys_reaching_one_current_key_name_none():
    steps = [{"map": {"a": ["c"], "b": ["c"]}}]
    assert match("c", "", "", {"a", "b"}, reached_through({"a", "b"}, steps)) is None


def test_a_whole_analysis_with_an_original_named_is_not_an_inverse_half():
    assert match("new", "", "k1", {"k1"}, {}) is None
    assert match("new", "original", "k1", {"k1"}, {}) is None
