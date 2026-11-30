"""Constructs per exported analysis through the command: the author rule, carried evidence, gated pools, the fallback."""
import json

from construct_atlas.cli import main

CORPUS = {"docs": {}, "labels": {}, "parents": {
    "stroop": ["c:conflict", "family"], "flanker": ["c:inhibition"], "nback": [], "family": [],
    "c:conflict": [], "c:inhibition": [], "c:interference": ["c:conflict"], "c:memory": []}}


def ident(task, pos, neg, frame="condition_vs_condition"):
    return {"task": [task], "positive": [pos], "negative": [neg], "held": [], "material": [], "frame": frame}


def rec(analysis, paper, task, identity, kind="condition_vs_condition", direction="none"):
    return {"analysis": analysis, "paper": paper, "tasks": [task], "kind": kind, "direction": direction,
            "identity": identity, "poolable": identity["frame"] == "condition_vs_condition", "material": []}


INC = ident("stroop", "congruency:incongruent", "congruency:congruent")
ONEBACK = ident("nback", "load:2", "load:0")
RECORDS = [
    # three papers carry INC > CON as c:interference; the task gives c:conflict, one step above: fallback 0.5, pool 1
    rec("a1", "p1", "stroop", INC), rec("a2", "p2", "stroop", INC), rec("a3", "p3", "stroop", INC),
    rec("a4", "p4", "stroop", INC),                                   # new: takes the pool
    # new, INC > CON at the cue: no carried evidence there; the same comparison with any held: p1, p2, p3
    # interference, p6 memory: interference (3 of 4 papers), and nothing at the cue to gate it against
    rec("a6", "p7", "stroop", {**INC, "held": ["phase:cue"]}),
    # two papers carry 2-back > 0-back, disagreeing; no task constructs: the pool is empty, nothing to use
    rec("b1", "p1", "nback", ONEBACK), rec("b2", "p2", "nback", ONEBACK), rec("b3", "p5", "nback", ONEBACK),
    # a carried analysis keeps its own constructs, whatever the pool
    rec("a5", "p6", "stroop", INC),
    rec("d1", "p1", "flanker", ident("flanker", "x:y", "x:z", "condition_vs_baseline"), "condition_vs_baseline", "task>baseline"),
    rec("e2", "p1", "flanker", ident("flanker", "q:y", "q:z", "condition_vs_condition"), "condition_vs_condition", "none"),
    rec("d2", "p1", "flanker", ident("flanker", "x:y", "x:z", "condition_vs_baseline"), "condition_vs_baseline", "baseline>task"),
    rec("d3", "p1", "flanker", ident("flanker", "x:y", "x:z", "condition_vs_baseline"), "condition_vs_baseline", None),
    rec("e1", "p1", "flanker", ident("flanker", "x:y", "x:z", "condition_vs_condition"), "condition_vs_condition", "none"),
]
CARRIED = {a: {"constructs": ["c:interference"]} for a in ("a1", "a2", "a3")}
CARRIED.update({"d1": {"constructs": ["c:memory"]}, "e1": {"constructs": ["c:memory"]}, "a5": {"constructs": ["c:memory"]}, "b1": {"constructs": ["c:memory"]}, "b2": {"constructs": ["c:inhibition"]},
                "b3": {"constructs": ["c:inhibition"]}})


# literature claims about flanker q:y > q:z: memory at p 0.9 counts, conflict at p 0.4 does not (p >= 0.5); one about
# Stroop inc > con, which the pool and the coarse level come before
ITEMS = [{"id": f"i{n}", "article": f"lit{n}", "key": key, "constructs": [term], "construct_ids": {term: [node]}}
         for n, (key, term, node) in enumerate((
             ([["flanker"], ["q:y"], ["q:z"]], "memory", "c:memory"), ([["flanker"], ["q:y"], ["q:z"]], "conflict", "c:conflict"),
             ([["stroop"], ["congruency:incongruent"], ["congruency:congruent"]], "memory", "c:memory")))]
STANCE = {"i0": {"memory": {"label": "A", "p": 0.9}}, "i1": {"conflict": {"label": "A", "p": 0.4}},
          "i2": {"memory": {"label": "A", "p": 0.9}}}


def test_pool_constructs_command(tmp_path):
    (tmp_path / "corpus.json").write_text(json.dumps(CORPUS))
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ITEMS))
    (tmp_path / "stance.json").write_text(json.dumps(STANCE))
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    (tmp_path / "carried.json").write_text(json.dumps(CARRIED))
    out = tmp_path / "out"
    main(["pool-constructs", "--corpus-dir", str(tmp_path), "--corpus", "corpus.json", "--identities", str(tmp_path / "ids.jsonl"),
          "--carried", str(tmp_path / "carried.json"), "--claims", f"{tmp_path / 'items.jsonl'}:{tmp_path / 'stance.json'}",
          "--out", str(out)])
    got = json.loads((out / "analysis_constructs.json").read_text())
    view = {a: (v["rule"], v["source"] if v["rule"] else v["reason"], v["constructs"]) for a, v in got.items()}
    assert view == {
        "a1": ("own", "carried", ["c:interference"]), "a2": ("own", "carried", ["c:interference"]),
        "a3": ("own", "carried", ["c:interference"]),
        "a4": ("own", "pool", ["c:interference"]),
        "a6": ("own", "coarse", ["c:interference"]),
        "a5": ("own", "carried", ["c:memory"]),
        # 2-back > 0-back: b1 memory, b2 and b3 inhibition: pool {inhibition} (2 of 3 papers). Held out: b1 sees
        # inhibition twice (pool {inhibition} vs memory: 0), b2 sees memory and inhibition (no majority: 0), b3 likewise
        # (0). Fallback: the task has no constructs: 0. 0 is not above 0: the pool is not used.
        "b1": ("own", "carried", ["c:memory"]), "b2": ("own", "carried", ["c:inhibition"]),
        "b3": ("own", "carried", ["c:inhibition"]),
        "d1": ("task", "task", ["c:inhibition"]),   # the task's, not the carried c:memory
        "d2": ("deactivation", "deactivation", []),
        "d3": ("task", "task", ["c:inhibition"]),   # no direction stated: the task side
        "e1": ("own", "carried", ["c:memory"]),      # one paper only: carried, no pool
        "e2": ("own", "claims", ["c:memory"]),       # nothing carried, no pool or coarse level: the literature's claim
    }
    pools = json.loads((out / "pools.json").read_text())
    by_task = {tuple(p["identity"]["task"]): p for p in pools.values()}
    stroop, nback = by_task[("stroop",)], by_task[("nback",)]
    # stroop: p1, p2, p3 carry interference and p6 memory; the pool is interference (3 of 4 papers). Held out: a1, a2
    # and a3 are predicted exactly (1 each), a5 not at all (0): 3/4. The task's c:conflict has interference as a kind
    # of it for a1 to a3 (0.5 each) and misses a5: 1.5/4.
    assert (stroop["papers"], stroop["analyses"], stroop["pool"], stroop["pool score"], stroop["fallback score"],
            stroop["used"]) == (4, 4, ["c:interference"], 0.75, 0.375, True)
    assert nback["used"] is False
    assert len(pools) == 2                     # the flanker comparison has one carried paper: no pool
    summary = json.loads((out / "pool_constructs.summary.json").read_text())
    assert summary["pools used"] == 1 and summary["counts"]["task: task"] == 2
