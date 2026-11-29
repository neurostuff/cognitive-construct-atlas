"""The benchmark's rules and the pooled levels on hand-written evidence; every number is worked out beside it."""
import pytest

from construct_atlas.domain.benchmark import (ABSTAIN, Truth, chain, half, release_source, score, summarize, verdict)
from construct_atlas.domain.hierarchy import lowest_common
from construct_atlas.domain.corpus import is_concept
from construct_atlas.domain.pooling import Carried, coarse_level, gated, identity_level

# c:a and c:b are kinds of c:p; c:p of c:top; c:x stands alone
PARENTS = {"c:a": ["c:p"], "c:b": ["c:p"], "c:p": ["c:top"], "c:top": [], "c:x": [], "stroop": ["c:p"]}
A, B, P, TOP, X = (frozenset({n}) for n in ("c:a", "c:b", "c:p", "c:top", "c:x"))


@pytest.mark.parametrize("kind, sign, tier, task_has, expected", [
    (None, 1, "paper", False, "paper"),            # the hub did not normalize it: its paper reading
    (None, 1, "codex", False, "none"),             # ... and nothing else
    ("task_vs_baseline", 1, "codex", True, "task"),     # the contrast is the task
    ("task_vs_baseline", 1, "paper", False, "paper"),   # the task has none: its own
    ("simple", -1, "codex", True, "deactivation"),
    ("condition", -1, "claims", True, "claims"),   # a condition comparison, either direction: its own tier
    ("condition", 1, "task_contrast", True, "none"),
    ("condition", 1, "hierarchy_codex", True, "hierarchy_codex"),
])
def test_release_source_follows_the_release_author_rule(kind, sign, tier, task_has, expected):
    assert release_source(kind, sign, tier, task_has) == expected


def test_halves_are_fixed_by_the_paper_id():
    # first byte of sha256 (`printf p1 | sha256sum`): p1 f6 (even), p2 39, p3 43, p4 ab (odd)
    assert [half(p) for p in ("p1", "p2", "p3", "p4")] == ["tune", "held-out", "held-out", "held-out"]


def truth(analysis, paper, constructs, fallback=TOP, identity=("k",)):
    return Truth(analysis, paper, constructs, "codex", fallback, identity, "fam", "condition_vs_condition")


def test_summary_scores_abstentions_as_the_task():
    ts = [truth("t1", "p1", A), truth("t2", "p1", A), truth("t3", "p2", B, fallback=B)]
    vs = ["exact", ABSTAIN, "different"]
    s = summarize(ts, vs, PARENTS, reps=200)
    # predicted 2 of 3; where predicting (1 + 0) / 2; release: t1 exact 1, t2 abstains -> task {top} above a: 0.5,
    # t3 different 0 -> (1 + 0.5 + 0) / 3
    assert (s["coverage"], s["where predicting"], s["release"]) == (2 / 3, 0.5, 0.5)
    assert s["verdicts"] == {"abstain": 1, "different": 1, "exact": 1}
    lo, hi = s["release 95% CI"]
    assert 0 <= lo <= 0.5 <= hi <= 0.75     # resampling p1 (1.5 of 2) and p2 (0 of 1)


def test_verdict_treats_an_empty_prediction_as_abstaining():
    t = truth("t1", "p1", A)
    assert verdict(None, t, PARENTS) == verdict(frozenset(), t, PARENTS) == ABSTAIN
    assert verdict(P, t, PARENTS) == "parent_or_child"


def test_lowest_common_parent():
    assert lowest_common(PARENTS, [A, B], is_concept) == P
    assert lowest_common(PARENTS, [A, P], is_concept) == P
    assert lowest_common(PARENTS, [A, X], is_concept) == frozenset()
    assert lowest_common(PARENTS, [A | X, X], is_concept) == X


def members(rows):
    out = {}
    for i, (key, paper, c) in enumerate(rows):
        out.setdefault(key, []).append(Carried(f"a{i}", paper, c, TOP))
    return out


# one task (t) and comparison (pos > neg), three held contexts
K1, K2, K3 = (("t", "pos", "neg", h) for h in ("cue", "outcome", "none"))
EVIDENCE = members([(K1, "p1", A), (K1, "p2", A), (K2, "p3", B), (K2, "p4", B | X), (K3, "p5", X)])


def test_identity_level_leaves_papers_out_and_needs_two_papers():
    level = identity_level(EVIDENCE)
    assert level(K1, frozenset(), False) == A
    assert level(K1, frozenset({"p1"}), False) == frozenset()     # one paper left: not a pool
    assert level(K1, frozenset({"p1"}), True) == A                 # inside the gate one is enough
    assert level(K1, frozenset({"p1", "p2"}), False) is None       # no evidence at all
    assert level(("t", "pos", "neg", "new"), frozenset(), False) is None


def test_coarse_level_shared_or_lowest_common_parent():
    shared = coarse_level(EVIDENCE, PARENTS, "shared")
    # held pools: cue {a} (p1, p2), outcome {b} (p3 b, p4 b+x: b in both), none {x} (p5): nothing shared, and x has no
    # parent in common with a and b
    assert shared(K1, frozenset(), False) == frozenset()
    # without p5: cue {a}, outcome {b}: lowest common parent p
    assert shared(K1, frozenset({"p5"}), False) == P
    # only the outcome papers left: their pool, b
    assert shared(K1, frozenset({"p1", "p2", "p5"}), False) == B
    # a new held context of the same comparison is predicted from the others
    assert shared(("t", "pos", "neg", "new"), frozenset({"p5"}), False) == P


def test_coarse_level_majority_of_all_papers():
    majority = coarse_level(EVIDENCE, PARENTS, "majority")
    # papers: a, a, b, b+x, x: no construct in 3 of 5
    assert majority(K1, frozenset(), False) == frozenset()
    # without p1: a, b, b+x, x: b in 2 of 4, x in 2 of 4: not a strict majority
    assert majority(K1, frozenset({"p1"}), False) == frozenset()
    # without p1, p5: a, b, b+x: b in 2 of 3
    assert majority(K1, frozenset({"p1", "p5"}), False) == B


def test_gate_blocks_a_level_the_identitys_carried_analyses_disagree_with():
    # identity K: p1 and p2 carry a; the task gives a too. The level always says b: held out, b vs a is different (0)
    # and the task exact (1): the gate fails
    ev = {("K",): [Carried("m1", "p1", A, A), Carried("m2", "p2", A, A)]}
    says_b = lambda key, exclude, held_out: B  # noqa: E731
    assert gated(says_b, ev, PARENTS, unscored_passes=True)(("K",), frozenset(), False) == frozenset()
    says_a = lambda key, exclude, held_out: A  # noqa: E731
    # the task gives a, the level a: a tie does not pass
    assert gated(says_a, ev, PARENTS, unscored_passes=True)(("K",), frozenset(), False) == frozenset()
    ev_top = {("K",): [Carried("m1", "p1", A, TOP), Carried("m2", "p2", A, TOP)]}
    assert gated(says_a, ev_top, PARENTS, unscored_passes=True)(("K",), frozenset(), False) == A   # 1 > 0.5
    # an identity with no carried analysis outside the papers left out cannot be scored
    assert gated(says_a, ev_top, PARENTS, unscored_passes=True)(("K",), frozenset({"p1", "p2"}), False) == A
    assert gated(says_a, ev_top, PARENTS, unscored_passes=False)(("K",), frozenset({"p1", "p2"}), False) == frozenset()


def test_score_leaves_the_papers_own_evidence_out():
    # two papers carry a on identity K1; scoring p1's analysis may use only p2: one paper, no pool, the task's {top}
    ts = [truth("t1", "p1", A, identity=K1), truth("t2", "p3", B, identity=K2)]
    level = identity_level(EVIDENCE)
    pool = lambda t, ex: level(t.identity, ex, False)  # noqa: E731
    task = lambda t, ex: t.fallback  # noqa: E731
    out, per = score(ts, {"pool": pool, "pool > task": chain(pool, task)}, PARENTS, reps=0)
    assert per == {"t1": {"pool": ABSTAIN, "pool > task": "parent_or_child"},
                   "t2": {"pool": ABSTAIN, "pool > task": "parent_or_child"}}
    assert out["all"]["pool"]["coverage"] == 0 and out["all"]["pool > task"]["release"] == 0.5
