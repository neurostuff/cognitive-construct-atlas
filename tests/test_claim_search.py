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
