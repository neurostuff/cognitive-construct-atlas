"""The claims search through the command on a real imaging paper: eight sentences of ns_4holvfodzakh (an emotional
face-word Stroop study), its record's comparisons (`claim-targets` on the migration's records, records-v4b) and the
construct terms its sentences contain. Expected items read off the sentences by the search's rules."""
import json
from pathlib import Path

from construct_atlas.cli import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "claims"
INC_CON = [["stroop"], ["congruency:incongruent"], ["congruency:congruent"], ["language_process:semantic"]]


def test_claim_search_on_a_real_paper(tmp_path):
    out = tmp_path / "items.jsonl"
    main(["claim-search", "--papers", str(FIXTURE / "papers"), "--targets", str(FIXTURE / "targets"),
          "--inventory", str(ROOT / "legacy" / "contrast_hub" / "task_inventory_v3_9e96082b.json"), "--workers", "1",
          "--out", str(out)])
    items = [json.loads(line) for line in out.read_text().splitlines()]
    # 32 names both conditions but no construct term; 34 "conflict trials": conflict is not one of its conditions.
    # 33 "incongruent trials" and 35 "incongruent items": one side, before a condition noun. 141, 145, 180, 184 name
    # both. The record has inc > con and con > inc: one item asks about both.
    assert [(it["i"], it["kind"], it["A"], it["B"], it["constructs"], it["key"]) for it in items] == [
        (33, "single", "incongruent", "congruent", ["memory"], INC_CON),
        (35, "single", "incongruent", "congruent", ["memory"], INC_CON),
        (141, "pair", "incongruent", "congruent", ["memory"], INC_CON),
        (145, "pair", "incongruent", "congruent", ["memory"], INC_CON),
        (180, "pair", "incongruent", "congruent", ["recognition"], INC_CON),
        (184, "pair", "incongruent", "congruent", ["recognition"], INC_CON)]
    assert items[0]["text"].startswith("This study showed that processing incongruent trials")
    assert items[0]["before"].startswith("Trial-unique male and female faces")
    assert items[0]["construct_ids"] == {"memory": ["c:memory"]}
    assert json.loads((tmp_path / "items.jsonl.summary.json").read_text())["sentences"] == 8


class Records:
    """the record side of the migration's records for one article, as `RecordDirectoryConditions` yields it: Neurostore's
    features of each record analysis (values from record 222lxq5ulrmb: letter encoding vs letter recognition) and the
    record's conditions"""

    def articles(self, with_features, workers):
        f = {"task_ids": ["hedtsk_old_new_recognition_memory"], "contrast_kind": "condition_vs_condition",
             "contrast_positive": "le | letter encoding", "contrast_negative": "lr | letter recognition",
             "contrast_positive_facets": ["judgment:pleasantness", "phase:encoding"],
             "contrast_negative_facets": ["judgment:old_new", "phase:retrieval"], "contrast_held_facets": ["stimulus:letters"]}
        reading = {**f, "contrast_positive": "word encoding", "contrast_negative": "reading",
                   "contrast_negative_facets": ["operation:reading"]}
        baseline = {**f, "contrast_kind": "condition_vs_baseline"}
        yield ("art1", [{"record_analysis": "a1", "features": f}, {"record_analysis": "a2", "features": reading},
                        {"record_analysis": "a3", "features": baseline}] if "art1" in with_features else None,
               [("hedtsk_old_new_recognition_memory", "letter encoding", ["judgment:pleasantness", "phase:encoding"]),
                ("hedtsk_old_new_recognition_memory", "Letter Recognition", ["judgment:old_new", "phase:retrieval"])])
        yield ("art2", None, [("hedtsk_old_new_recognition_memory", "letter encoding", ["judgment:pleasantness", "phase:encoding"])])

    def paper(self, article):
        return {"art1": "p1", "art2": "p2"}[article]


def test_claim_targets_from_the_records():
    from construct_atlas.application.claim_search import ClaimTargets
    terms = {"reading": ["c:reading"]}
    targets, dic, counts = ClaimTargets(Records(), lambda t: "recognition", terms).run({"art1"}, 1)
    scope = targets["art1"]["scopes"]["recognition"]
    # "le" and "lr" are shorter than three characters; "reading" is a construct term, so not a name to search for, and
    # as one of the paper's conditions it may not be credited either
    assert [list(s[1:]) for s in scope["sides"]] == [[["letter encoding"], ["letter recognition"]]]
    assert {"reading", "letter encoding", "phase:encoding", "stimulus:letters"} <= set(scope["atoms"])
    assert targets["art1"]["paper"] == "p1" and "art2" not in targets
    assert counts["plain comparisons"] == 1 and counts["plain comparisons without side names"] == 1
    # "letter encoding" in two papers with one atom set: kept; "letter recognition" in one paper only
    assert dic == {"recognition": {"letter encoding": ["judgment:pleasantness", "phase:encoding"]}}
