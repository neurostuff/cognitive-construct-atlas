"""Pooling and its gate on hand-written evidence; every score is worked out in the comment above it."""
from construct_atlas.domain.pooling import Carried, agreement, gate, own_source, pool, task_constructs

A, B, P, F = (frozenset({x}) for x in ("c:a", "c:b", "c:p", "c:f"))
PARENTS = {"c:a": ["c:p"], "c:b": [], "c:p": [], "c:f": [], "task": ["c:f", "family"], "family": []}


def test_pool_is_the_strict_majority_of_papers_and_needs_two():
    assert pool({"p1": A}) == frozenset()
    assert pool({"p1": A, "p2": A | B}) == A                       # b: 1 of 2 papers
    assert pool({"p1": A | B, "p2": A | B, "p3": A}) == A | B     # b: 2 of 3
    assert pool({"p1": B, "p2": A}) == frozenset()
    assert pool({"p1": B}, min_papers=1) == B


def test_agreement_uses_the_hierarchy_both_ways():
    assert agreement(A, A, PARENTS) == "exact"
    assert agreement(P, A, PARENTS) == "parent_or_child"           # p is above a
    assert agreement(A, P, PARENTS) == "parent_or_child"
    assert agreement(A | B, A, PARENTS) == "parent_or_child"       # shares a, not equal
    assert agreement(B, A, PARENTS) == "different"
    assert agreement(frozenset(), A, PARENTS) == "different"


def members(*rows):
    return [Carried(f"a{i}", paper, c, fb) for i, (paper, c, fb) in enumerate(rows)]


def test_gate_passes_where_the_pool_beats_the_fallback():
    # three papers agree on a; the task gives f. Each held-out analysis: pool {a} exact (1), fallback different (0)
    g = gate(members(("p1", A, F), ("p2", A, F), ("p3", A, F)), PARENTS)
    assert (g.scored, g.pool_score, g.fallback_score, g.passed) == (3, 1.0, 0.0, True)
    assert g.counts == {"pool": {"exact": 3}, "fallback": {"different": 3}}


def test_gate_fails_on_a_tie_and_where_the_fallback_is_better():
    # fallback = a: exact for every one, as the pool: tie
    tie = gate(members(("p1", A, A), ("p2", A, A), ("p3", A, A)), PARENTS)
    assert (tie.pool_score, tie.fallback_score, tie.passed) == (1.0, 1.0, False)
    # p1 a, p2 a, p3 b; fallback a. p1: others p2 a, p3 b -> no majority, pool empty: 0; fallback exact: 1.
    # p2 likewise. p3: others a, a -> pool a vs b: 0; fallback a vs b: 0. pool 0, fallback 2/3.
    worse = gate(members(("p1", A, A), ("p2", A, A), ("p3", B, A)), PARENTS)
    assert (worse.scored, worse.pool_score, worse.fallback_score, worse.passed) == (3, 0.0, 2 / 3, False)


def test_gate_with_two_papers_scores_one_paper_pools():
    # p1 a, p2 a, fallback p (above a): pool exact (1) vs fallback parent_or_child (0.5)
    g = gate(members(("p1", A, P), ("p2", A, P)), PARENTS)
    assert (g.scored, g.pool_score, g.fallback_score, g.passed) == (2, 1.0, 0.5, True)


def test_one_paper_cannot_be_scored():
    g = gate(members(("p1", A, F), ("p1", B, F)), PARENTS)
    assert (g.scored, g.passed) == (0, False)


def test_sources_most_specific_first():
    assert own_source(A, [("pool", B)], F) == (A, "carried")
    assert own_source(frozenset(), [("pool", B), ("coarse", P)], F) == (B, "pool")
    assert own_source(frozenset(), [("pool", frozenset()), ("coarse", P)], F) == (P, "coarse")
    assert own_source(frozenset(), [("pool", frozenset())], F) == (F, "task")
    assert own_source(frozenset(), [], frozenset()) == (frozenset(), "none")


def test_task_constructs_are_the_concepts_above_the_task_not_its_family():
    assert task_constructs(PARENTS, ["task"]) == F
    assert task_constructs(PARENTS, ["unknown"]) == frozenset()
