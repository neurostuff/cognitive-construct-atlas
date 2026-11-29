"""Carry-over through the real file adapters and the CLI: a corpus file, a peak file, a key list and a catalog on disk."""
import json
import sqlite3

from construct_atlas.cli import main

# the release (o4 listed before o3, so the lowest id is not the first read): o1 still current; o2 revised (key old -> new); o3 and o4 reach the same successor; o5 has no key listed
CORPUS = {"docs": {
    "o1": {"ids": ["stroop", "background", "c:conflict", "c:attention"], "group": "p1", "foci": [[1, 2, 3, "MNI"]]},
    "o2": {"ids": ["stroop", "background", "c:conflict"], "group": "p1", "foci": [[4, 5, 6, "MNI"]]},
    "o4": {"ids": ["flanker", "c:inhibition"], "group": "p2", "foci": [[7.2, 8, 9, "MNI"]]},
    "o3": {"ids": ["flanker", "deactivation"], "group": "p2", "foci": [[7, 8, 9, "MNI"]]},
    "o5": {"ids": ["flanker", "c:inhibition"], "group": "p2", "foci": [[0, 0, 0, "MNI"]]},
}, "parents": {"stroop": [], "flanker": []}, "labels": {}}
KEYS = "o1\tp1\tk1\no2\tp1\told\no3\tp2\tf1\no4\tp2\tf2\n"
PEAKS = ("o1\tp1\tk1\t\t\tsignificant_effect\tresult\t1\t2\t3\tMNI\n"
         "n2\tp1\tnew\t\t\t\tresult\t4\t5\t6\tMNI\n"
         "n3\tp2\tg1\t\t\tsignificant_effect\tresult\t7\t8\t9\tMNI\n")


def catalog(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE artifacts (article_id, stage, status, summary, blob)")
    db.execute("INSERT INTO artifacts VALUES ('art1', 'record_upload', 'ok', ?, NULL)", (json.dumps({"base_study_id": "p1"}),))
    db.execute("INSERT INTO artifacts VALUES ('art1', 'upload', 'ok', ?, NULL)", (json.dumps({"revisions": [{"map": {"old": ["new"]}}]}),))
    db.commit(); db.close()


def test_carry_over_command(tmp_path):
    (tmp_path / "corpus.json").write_text(json.dumps(CORPUS))
    (tmp_path / "keys.tsv").write_text(KEYS)
    (tmp_path / "peaks.tsv").write_text(PEAKS)
    (tmp_path / "phase.json").write_text(json.dumps({"o2": {"constructs": ["conflict"]}}))
    (tmp_path / "proposals.json").write_text(json.dumps({"wrong_construct": [{"analysis": "o1"}]}))
    catalog(tmp_path / "catalog.sqlite")
    out = tmp_path / "out"
    main(["carry-over", "--corpus-dir", str(tmp_path), "--corpus", "corpus.json", "--peaks", str(tmp_path / "peaks.tsv"),
          "--keys", str(tmp_path / "keys.tsv"), "--catalog", str(tmp_path / "catalog.sqlite"),
          "--phase", str(tmp_path / "phase.json"), "--proposals", str(tmp_path / "proposals.json"), "--out", str(out)])
    assert json.loads((out / "carried.json").read_text()) == {
        "o1": {"from": "o1", "how": "same id", "phase": False, "audited": True, "constructs": ["c:conflict", "c:attention"]},
        "n2": {"from": "o2", "how": "revision map", "phase": True, "audited": False, "constructs": ["c:conflict"]},
        "n3": {"from": "o3", "how": "same peaks", "phase": False, "audited": False, "constructs": []},
    }
    assert json.loads((out / "carry_map.json").read_text()) == {
        "o1": {"target": "o1", "how": "same id"}, "o2": {"target": "n2", "how": "revision map"},
        "o3": {"target": "n3", "how": "same peaks"}, "o4": {"target": "n3", "how": "same peaks"}}
    assert json.loads((out / "carry_over.summary.json").read_text()) == {
        "release analyses": 5, "carried": 3, "counts": {
            "carried: same id": 1, "carried: revision map": 1, "carried: same peaks": 1,
            "not carried: another analysis already carried onto the successor": 1,
            "not carried: no key in Neurostore's list": 1}}
