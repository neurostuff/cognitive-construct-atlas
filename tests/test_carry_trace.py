"""Tracing release analyses to current analyses, each step on its own hand-written case."""
from construct_atlas.domain.carry_trace import Analysis, Successor, rounded, trace, translate

P1 = rounded([(10.2, 20.4, 30.6), (-5, 0, 7.4)])
P2 = rounded([(1, 2, 3)])


def steps_of(paper):
    return {"p": [{"map": {"old": ["mid"]}}, {"map": {"mid": ["new"]}}]}.get(paper, [])


def test_rounding_is_to_whole_millimetres_and_sorted():
    assert P1 == ((-5, 0, 7), (10, 20, 31))


def test_each_step_in_order():
    current = [Analysis("c1", "p", "ka", P1), Analysis("c2", "p", "new", P2), Analysis("c3", "p", "kc", rounded([(9, 9, 9)])),
               Analysis("c4", "p", "kd", rounded([(7, 7, 7)]))]
    old = [Analysis("c1", "p", "whatever", ()),                      # still current: same id
           Analysis("o2", "p", "kc", rounded([(0, 0, 0)])),          # same key
           Analysis("o3", "p", "old", rounded([(0, 0, 0)])),         # old -> mid -> new, c2
           Analysis("o4", "p", "gone", rounded([(7.4, 7, 7)]))]      # same rounded peaks as c4
    assert trace(old, current, steps_of) == {
        "c1": Successor("c1", "same id"), "o2": Successor("c3", "same key"),
        "o3": Successor("c2", "revision map"), "o4": Successor("c4", "same peaks")}


def test_ambiguous_and_missing_successors():
    current = [Analysis("c1", "p", "a", P1), Analysis("c2", "p", "b", P1)]       # two analyses with the same peaks
    old = [Analysis("o1", "p", "x", P1), Analysis("o2", "p", "y", P2), Analysis("o3", "other", "a", P1)]
    assert trace(old, current, steps_of) == {"o1": Successor(None, "ambiguous peaks"), "o2": Successor(None, "no successor"),
                                              "o3": Successor(None, "no successor")}


def test_a_key_shared_by_two_current_analyses_is_not_a_match():
    current = [Analysis("c1", "p", "dup", P1), Analysis("c2", "p", "dup", P2)]
    assert trace([Analysis("o1", "p", "dup", ())], current, steps_of) == {"o1": Successor(None, "no successor")}


def test_translate_applies_the_steps_in_order_and_leaves_unnamed_keys():
    steps = [{"map": {"k1": ["k2"]}}, {"map": {"k2": ["k3", "k4"], "z1": ["z2"]}}, {}]
    assert translate(["k1", "k9", "z1"], steps) == {"k1": {"k3", "k4"}, "k9": {"k9"}, "z1": {"z2"}}
