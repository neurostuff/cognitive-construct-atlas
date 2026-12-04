"""pool-constructs' constructs as construct authors, through the command: left-out analyses leave the corpus, a
deactivation takes the one deactivation author, a construct that is not a node becomes one with no parent."""
import json

import pytest

from construct_atlas.cli import main

CORPUS = {
    "docs": {
        "t1": {"ids": ["hedtsk_stroop", "background", "m:resp:button_press"], "group": "p1"},
        "o1": {"ids": ["hedtsk_stroop", "background"], "group": "p1"},
        "o2#r1": {"ids": ["hedtsk_stroop", "background"], "group": "p2"},
        "d1": {"ids": ["hedtsk_stroop", "background"], "group": "p2"},
        "g1": {"ids": ["hedtsk_stroop", "background"], "group": "p3"},
    },
    "parents": {"hedtsk_stroop": ["c:cognitive control", "executive"], "executive": [], "background": [],
                "m:resp:button_press": [], "c:cognitive control": [], "c:inhibition": ["c:cognitive control"]},
    "labels": {"hedtsk_stroop": "stroop"},
    "stats": {"contrasts": 5},
}
CONSTRUCTS = {
    "t1": {"rule": "task", "reason": "", "constructs": ["c:cognitive control"], "source": "task"},
    "o1": {"rule": "own", "reason": "", "constructs": ["c:inhibition", "c:interference resolution"], "source": "carried"},
    "o2#r1": {"rule": "own", "reason": "", "constructs": [], "source": "none"},
    "d1": {"rule": "deactivation", "reason": "", "constructs": [], "source": "deactivation"},
    "g1": {"rule": None, "reason": "group comparison", "constructs": []},
    "x9": {"rule": "own", "reason": "", "constructs": ["c:inhibition"], "source": "pool"},   # not in the corpus
}


def test_apply_constructs_command(tmp_path):
    (tmp_path / "in.json").write_text(json.dumps(CORPUS))
    (tmp_path / "c.json").write_text(json.dumps(CONSTRUCTS))
    main(["apply-constructs", "--corpus-dir", str(tmp_path), "--corpus-in", "in.json", "--corpus-out", "out.json",
          "--constructs", str(tmp_path / "c.json")])
    out = json.loads((tmp_path / "out.json").read_text())
    assert {k: d["ids"] for k, d in out["docs"].items()} == {
        "t1": ["hedtsk_stroop", "background", "m:resp:button_press", "c:cognitive control"],
        "o1": ["hedtsk_stroop", "background", "c:inhibition", "c:interference resolution"],
        "o2#r1": ["hedtsk_stroop", "background"],
        "d1": ["hedtsk_stroop", "background", "deactivation"]}
    assert out["parents"]["c:interference resolution"] == [] and out["parents"]["deactivation"] == []
    assert out["parents"]["c:inhibition"] == ["c:cognitive control"]
    assert out["n_contrasts"]["c:inhibition"] == 1 and out["n_papers"]["hedtsk_stroop"] == 2
    assert out["stats"] == {"contrasts": 5}
    assert out["construct_authors"] == {
        "rule": "pool-constructs", "analyses": 4, "new construct nodes": ["c:interference resolution"],
        "counts": {"task: task": 1, "own: carried": 1, "own: none": 1, "deactivation: deactivation": 1,
                   "left out: group comparison": 1}}


def test_every_corpus_analysis_needs_constructs(tmp_path):
    (tmp_path / "in.json").write_text(json.dumps(CORPUS))
    (tmp_path / "c.json").write_text(json.dumps({k: v for k, v in CONSTRUCTS.items() if k != "o1"}))
    with pytest.raises(KeyError, match="o1"):
        main(["apply-constructs", "--corpus-dir", str(tmp_path), "--corpus-in", "in.json", "--corpus-out", "out.json",
              "--constructs", str(tmp_path / "c.json")])
