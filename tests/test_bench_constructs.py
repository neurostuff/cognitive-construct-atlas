"""The benchmark through the command: truth chosen by the release's author rule and tier, every source leaving the
analysis's paper out, claims tuned on the tuning half. Every expectation is worked out in the comment beside it."""
import json

from construct_atlas.cli import main

LEGACY = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "legacy")

# c:interference and c:inhibition are kinds of c:conflict; the Stroop task's construct is c:conflict
PARENTS = {"stroop": ["c:conflict"], "nback": [], "c:conflict": [], "c:interference": ["c:conflict"],
           "c:inhibition": ["c:conflict"], "c:memory": []}
# release analyses r1..r6 (their papers are carried below); r5 was a task-vs-rest contrast, so its constructs were the
# task's; r6 a condition contrast whose tier was the task's (no reading of its own)
RELEASE = {"docs": {f"r{i}": {"ids": ["stroop", "c:interference"], "group": f"old{i}", "foci": []} for i in range(1, 10)},
           "parents": PARENTS, "labels": {}}
HUB = {"contrasts": {"stroop|congruency:incongruent>congruent": {"sig_json": json.dumps(["stroop", [["congruency", "incongruent", "congruent"]]])},
                     "task:stroop|@task>@base": {"sig_json": json.dumps(["stroop", [["task", "@task", "@rest"]]])}}}
ASSIGN = {f"r{i}": {"hub": "stroop|congruency:incongruent>congruent", "sign": 1} for i in (1, 2, 3, 4, 6, 7, 8, 9)}
ASSIGN["r5"] = {"hub": "task:stroop|@task>@base", "sign": 1}
TIERS = {"r1": {"tier": "codex"}, "r2": {"tier": "paper"}, "r3": {"tier": "codex"}, "r4": {"tier": "claims"},
         "r5": {"tier": "codex"}, "r6": {"tier": "task"}, "r7": {"tier": "task"}, "r8": {"tier": "task"},
         "r9": {"tier": "task"}}


def ident(held=()):
    return {"task": ["stroop"], "positive": ["congruency:incongruent"], "negative": ["congruency:congruent"],
            "held": list(held), "material": [], "frame": "condition_vs_condition"}


def rec(analysis, paper, held=()):
    return {"analysis": analysis, "neurostore_analysis": analysis, "record_analysis": "x", "paper": paper,
            "tasks": ["stroop"], "kind": "condition_vs_condition", "direction": "none", "identity": ident(held),
            "poolable": True, "material": []}


# papers: p1 f6 (tune); p2 39, p3 43, p4 ab, p5 53, p6 7d, p7 03 (held-out) by the first byte of sha256.
# Identity K (inc > con, nothing held): p1, p2, p5, p6, p7 interference, p3 inhibition. K-cue: p4 interference and
# conflict, p3 memory.
IDENTITIES = [rec("a1", "p1"), rec("a2", "p2"), rec("a3", "p3"), rec("a4", "p4", ["phase:cue"]),
              rec("a5", "p4", ["phase:cue"]), rec("a6", "p3", ["phase:cue"]), rec("a7", "p5"), rec("a8", "p6"),
              rec("a9", "p7")]
CARRIED = {"a1": {"from": "r1", "constructs": ["c:interference"]}, "a2": {"from": "r2", "constructs": ["c:interference"]},
           "a3": {"from": "r3", "constructs": ["c:inhibition"]}, "a4": {"from": "r4", "constructs": ["c:interference"]},
           "a5": {"from": "r5", "constructs": ["c:conflict"]}, "a6": {"from": "r6", "constructs": ["c:memory"]},
           **{f"a{i}": {"from": f"r{i}", "constructs": ["c:interference"]} for i in (7, 8, 9)}}
KEY = [["stroop"], ["congruency:incongruent"], ["congruency:congruent"], []]
ITEMS = [{"id": f"i{n}", "article": art, "key": KEY, "constructs": ["interference"],
          "construct_ids": {"interference": ["c:interference"]}} for n, art in enumerate(("ns_art1", "ns_art2", "lit9"))]
STANCE = {"i0": {"interference": {"label": "A", "p": 0.99}}, "i1": {"interference": {"label": "A", "p": 0.99}},
          "i2": {"interference": {"label": "A", "p": 0.6}}}


def write(tmp_path):
    (tmp_path / "corpus.json").write_text(json.dumps(RELEASE))
    (tmp_path / "hub").mkdir()
    (tmp_path / "hub" / "hub.json").write_text(json.dumps(HUB))
    (tmp_path / "hub" / "corpus_assign.json").write_text(json.dumps(ASSIGN))
    (tmp_path / "tiers.json").write_text(json.dumps(TIERS))
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in IDENTITIES))
    (tmp_path / "carried.json").write_text(json.dumps(CARRIED))
    (tmp_path / "inv.json").write_text(json.dumps({"tasks": [{"id": "stroop", "family": "interference"}]}))
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ITEMS))
    (tmp_path / "stance.json").write_text(json.dumps(STANCE))
    import sqlite3
    db = sqlite3.connect(tmp_path / "catalog.sqlite")
    db.execute("CREATE TABLE artifacts (article_id, stage, status, summary)")
    for art, paper in (("art1", "p1"), ("art2", "p9")):
        db.execute("INSERT INTO artifacts VALUES (?, 'record_upload', 'ok', ?)", (art, json.dumps({"base_study_id": paper})))
    db.commit(); db.close()


def run(tmp_path, *extra):
    main(["bench-constructs", "--corpus-dir", str(tmp_path), "--corpus", "corpus.json", "--identities", str(tmp_path / "ids.jsonl"),
          "--carried", str(tmp_path / "carried.json"), "--tiers", str(tmp_path / "tiers.json"), "--hub-dir", str(tmp_path / "hub"),
          "--legacy-root", LEGACY, "--inventory", str(tmp_path / "inv.json"), "--reps", "0", "--out", str(tmp_path / "out"), *extra])
    return json.loads((tmp_path / "out" / "bench.json").read_text()), json.loads((tmp_path / "out" / "verdicts.json").read_text())


def test_truth_is_the_carried_analyses_whose_release_constructs_were_their_own(tmp_path):
    write(tmp_path)
    bench, verdicts = run(tmp_path)
    # a5 copied its task (task-vs-rest), a6..a9's tier was the task's: they are evidence, not truth
    assert bench["carried own-rule analyses by release source"] == {"claims": 1, "codex": 2, "none": 4, "paper": 1, "task": 1}
    assert sorted(verdicts) == ["a1", "a2", "a3", "a4"]
    # a1 (interference) leaves p1 out. K: p2, p5, p6, p7 interference, p3 inhibition: interference 4 of 5. The gate,
    # on K's other analyses each leaving its own paper out too: a2, a7, a8, a9 interference 3 of 4 -> exact (1 each),
    # a3 -> different (0): 4, against the task's conflict, a parent of each: 2.5. It passes: exact.
    # The coarse level adds K-cue: p3 {inhibition, memory}, p4 {interference, conflict}: interference 5 of 6, its
    # gate as K's: exact.
    assert verdicts["a1"] == {"task": "parent_or_child", "identity pool": "exact", "coarse": "exact",
                              "coarse, gated": "exact", "identity pool > coarse, gated": "exact"}
    # a3 (inhibition) leaves p3 out: interference in every other paper of K, the gate passes (1 each against 0.5);
    # interference and inhibition are both kinds of conflict, neither above the other: different
    assert verdicts["a3"]["identity pool"] == "different"
    # a4 (K-cue, interference) leaves p4 out: K-cue has p3 only (memory): one paper, no pool. The coarse level: p1, p2,
    # p5, p6, p7 interference, p3 {inhibition, memory}: interference
    assert (verdicts["a4"]["identity pool"], verdicts["a4"]["coarse"]) == ("abstain", "exact")
    held = bench["all specific tiers"]["held-out"]
    # held-out truth: a2, a3, a4 (p2, p3, p4); the task (conflict) is a parent of each: 0.5 each
    assert (held["task"]["truth"], held["task"]["release"]) == (3, 0.5)


def test_claims_are_tuned_on_the_tuning_half_and_leave_the_papers_own_articles_out(tmp_path):
    write(tmp_path)
    bench, verdicts = run(tmp_path, "--claims", f"record={tmp_path / 'items.jsonl'}:{tmp_path / 'stance.json'}",
                          "--catalog", str(tmp_path / "catalog.sqlite"))
    tuned = bench["claims tuned"]["record, identity"]
    # three credits of interference to K: art1 (paper p1) and art2 (p9) at 0.99, lit9 (no paper) at 0.6. Tuning truth:
    # a1 alone (p1), leaving art1 out: art2 alone at p >= 0.7, or with lit9 at 0.5, predicts interference exactly. The
    # best release is 1.0; among ties the fewest articles, then the highest p, then the first `top`.
    assert (tuned["p"], tuned["min articles"], tuned["top"], tuned["credits"]) == (0.95, 1, 1, 3)
    # a3 (p3): every article counts; interference against inhibition: different
    assert verdicts["a3"]["record, identity"] == "different"
    # a4, the claims tier, is not scored where the claims sources are
    assert bench["without the claims tier"]["all"]["record, identity"]["truth"] == 3
    assert bench["all specific tiers"]["all"]["record, compared"]["truth"] == 4
