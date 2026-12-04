"""The export of every current analysis: outcome from the record, the identities file, the peak file and the catalog's
revision steps, through the real file adapters (the record source is the only fake: it needs Neurostore's backend)."""
import json
import sqlite3

from construct_atlas.adapters.files import JsonTaskInventory
from construct_atlas.adapters.neurostore import CatalogRevisions, JsonLines, PeakExportFile
from construct_atlas.application.export_contrasts import ExportContrasts

BASE = {"spatial_scope": "whole_brain", "measure_type": "bold_response", "is_meta_analysis": False,
        "has_healthy": True, "has_patients": False, "task_ids": ["hedtsk_emotional_stroop"], "task_family_ids": [],
        "contrast_positive": "neg", "contrast_negative": "neu", "contrast_key_ids": None,
        "contrast_kind": "condition_vs_condition", "contrast_direction": "none",
        "contrast_positive_facets": ["valence:negative"], "contrast_negative_facets": ["valence:neutral"],
        "contrast_held_facets": ["kind:task_state", "stimulus:face"], "record_outcome": "significant_effect",
        "stimulus_modalities": ["visual"], "response_modalities": ["button_press"],
        "stimuli": ["Line drawings of objects", "High-frequency words"]}
PEAKS = ("a1\tp1\tk1\t\t\tsignificant_effect\tresult\t1\t2\t3\tMNI\n"
         "a2\tp1\tk2\t\t\t\tresult\t4\t5\t6\tMNI\n"          # no outcome in Neurostore: the record's
         "a3\tp1\tk3\t\t\t\tother\t7\t8\t9\tMNI\n"           # no outcome, not a result: left out
         "a4\tp1\tk4\t\t\tnull_effect\tresult\t0\t0\t0\tMNI\n"
         "a5\tp2\tk5\t\t\tsignificant_effect\tresult\t5\t5\t5\tMNI\n"   # p2 has no record
         "a6\tp1\tk6\t\t\tsignificant_effect\tresult\t2\t2\t2\tMNI\n"   # two record analyses
         "a7\tp1\tk7\t\t\tsignificant_effect\tresult\t3\t3\t3\tMNI\n")  # features not computable


class Records:
    def for_paper(self, paper, analyses):
        if paper != "p1":
            return None
        return {"k1": {"r1": dict(BASE)}, "k2": {"r2": dict(BASE)}, "k3": {"r3": dict(BASE)}, "k4": {"r4": dict(BASE)},
                "k6": {"r6a": dict(BASE), "r6b": {**BASE, "contrast_positive_facets": ["valence:positive"]}}, "k7": {}}


class Rows(list):
    def write(self, row):
        self.append(row)


def inventory(tmp_path):
    path = tmp_path / "inv.json"
    path.write_text(json.dumps({"tasks": [{"id": "hedtsk_emotional_stroop", "stem": "stroop"}]}))
    return JsonTaskInventory(path)


def test_export_writes_rows_and_identities(tmp_path):
    (tmp_path / "peaks.tsv").write_text(PEAKS)
    rows, ids = Rows(), Rows()
    summary = ExportContrasts(PeakExportFile(tmp_path / "peaks.tsv"), Records(), rows, ids,
                              inventory(tmp_path).stem).run("unstated-is-healthy")
    assert [r[0] for r in rows] == ["a1", "a2", "a6#r6a", "a6#r6b"]
    assert [i["analysis"] for i in ids] == ["a1", "a2", "a6#r6a", "a6#r6b"]
    assert [(i["neurostore_analysis"], i["record_analysis"]) for i in ids[2:]] == [("a6", "r6a"), ("a6", "r6b")]
    assert ids[3]["identity"]["positive"] == ["valence:positive"]
    ids = ids[:2]
    assert ids == [{
        "analysis": a, "neurostore_analysis": a, "record_analysis": r, "paper": "p1", "tasks": ["hedtsk_emotional_stroop"], "kind": "condition_vs_condition", "direction": "none",
        "identity": {"task": ["stroop"], "positive": ["valence:negative"], "negative": ["valence:neutral"], "held": [],
                     "material": ["stimulus:face"], "frame": "condition_vs_condition"},
        "poolable": True, "material": ["stimulus:face"],
        "modality": {"stimulus": ["visual"], "response": ["button_press"],
                     "stimuli": ["Line drawings of objects", "High-frequency words"]}} for a, r in (("a1", "r1"), ("a2", "r2"))]
    assert summary["contrasts"] == 4
    assert summary["contrasts whose outcome is the record's"] == 1
    assert summary["peaks left out by the selection"] == {"not a significant effect": 2}
    assert summary["peaks"] == {"exported": 4, "left out: no record for the paper": 1, "left out: features not computable": 1}


def test_identities_file_is_json_lines(tmp_path):
    with JsonLines(tmp_path / "x.jsonl") as sink:
        sink.write({"b": 1, "a": [2]})
        sink.write({"c": None})
    assert (tmp_path / "x.jsonl").read_text() == '{"a": [2], "b": 1}\n{"c": null}\n'


def test_peak_file_groups_peaks_by_analysis_and_paper(tmp_path):
    (tmp_path / "peaks.tsv").write_text(PEAKS + "a1\tp1\tk1\t\t\tsignificant_effect\tresult\t9\t9\t9\tTAL\n")
    papers = dict(PeakExportFile(tmp_path / "peaks.tsv").papers())
    assert [a.analysis_id for a in papers["p1"]] == ["a1", "a2", "a3", "a4", "a6", "a7"]
    a1 = papers["p1"][0]
    assert (a1.key, a1.outcome, a1.role, a1.peaks) == ("k1", "significant_effect", "result", (("1", "2", "3", "MNI"), ("9", "9", "9", "TAL")))
    assert papers["p1"][1].outcome == ""


def test_catalog_revisions_by_paper(tmp_path):
    db = sqlite3.connect(tmp_path / "c.sqlite")
    db.execute("CREATE TABLE artifacts (article_id, stage, status, summary, blob)")
    db.execute("INSERT INTO artifacts VALUES ('art1', 'record_upload', 'ok', ?, NULL)", (json.dumps({"base_study_id": "p1"}),))
    db.execute("INSERT INTO artifacts VALUES ('art1', 'upload', 'ok', ?, NULL)", (json.dumps({"revisions": [{"map": {"a": ["b"]}}]}),))
    db.execute("INSERT INTO artifacts VALUES ('art2', 'record_upload', 'ok', ?, NULL)", (json.dumps({"base_study_id": "p2"}),))
    db.commit(); db.close()
    revisions = CatalogRevisions(tmp_path / "c.sqlite")
    assert revisions.steps("p1") == [{"map": {"a": ["b"]}}]
    assert revisions.steps("p2") == [] and revisions.steps("p3") == []


def test_task_stem_falls_back_to_the_id_for_a_task_with_none(tmp_path):
    assert inventory(tmp_path).stem("hedtsk_emotional_stroop") == "stroop"
    assert inventory(tmp_path).stem("hedtsk_unknown") == "hedtsk_unknown"


def test_record_directory_reads_the_index_and_links_papers_through_the_catalog(tmp_path):
    import gzip
    import pytest
    pytest.importorskip("neurostore")           # the adapter computes features with Neurostore's own code
    from construct_atlas.adapters.neurostore import RecordDirectory
    db = sqlite3.connect(tmp_path / "c.sqlite")
    db.execute("CREATE TABLE artifacts (article_id, stage, status, summary, blob)")
    for paper, article in (("p1", "art1"), ("p2", "art2"), ("p3", "art3")):
        db.execute("INSERT INTO artifacts VALUES (?, 'record_upload', 'ok', ?, NULL)", (article, json.dumps({"base_study_id": paper})))
    db.commit(); db.close()
    (tmp_path / "blobs" / "ab").mkdir(parents=True)
    with gzip.open(tmp_path / "blobs" / "ab" / "abcd.json.gz", "wt") as f:
        json.dump({"analyses": []}, f)
    (tmp_path / "index.jsonl").write_text(
        json.dumps({"article_id": "art1", "blob": "abcd"}) + "\n" + json.dumps({"article_id": "art2", "blob": None, "why": "x"}) + "\n")
    records = RecordDirectory(tmp_path, tmp_path / "c.sqlite", CatalogRevisions(tmp_path / "c.sqlite"))
    assert records.for_paper("p1", []) == {}     # migrated record, no analyses named
    assert records.for_paper("p2", []) is None   # not migrated
    assert records.for_paper("p3", []) is None   # no article in the index


def test_catalog_verdicts_are_the_uploaded_parses_revision_since_the_records_parse(tmp_path):
    import gzip
    db = sqlite3.connect(tmp_path / "c.sqlite")
    db.execute("CREATE TABLE artifacts (article_id, stage, status, summary, blob)")
    verdicts = [{"key": "k1", "verdict": "edit", "replaced_by": ["k2"]}, {"key": "k3", "verdict": "accept"}]

    def add(article, paper, record_parse, parse, steps, blob=None):
        db.execute("INSERT INTO artifacts VALUES (?, 'record_upload', 'ok', ?, NULL)",
                   (article, json.dumps({"base_study_id": paper, "parse_id": record_parse})))
        db.execute("INSERT INTO artifacts VALUES (?, 'upload', 'ok', ?, ?)",
                   (article, json.dumps({"parse_id": parse, "revisions": steps}), blob))
    step = {"revision_of": "P0", "parse_id": "P1", "map": {"k1": ["k2"]}}
    add("a1", "p1", "P0", "P1", [step], "abcd")          # the record read P0, the parse was revised to P1
    add("a2", "p2", "P1", "P1", [step], "abcd")          # the record read the current parse
    add("a3", "p3", "OTHER", "P1", [step], "abcd")       # the record read a parse no revision leads from
    add("a4", "p4", "P0", "P2", [step, {"revision_of": "P1", "parse_id": "P2", "map": {}}], "abcd")   # two steps
    db.commit(); db.close()
    (tmp_path / "blobs" / "ab").mkdir(parents=True)
    with gzip.open(tmp_path / "blobs" / "ab" / "abcd.json.gz", "wt") as f:
        json.dump({"revision_of": "P0", "parse_id": "P1", "verdicts": verdicts}, f)
    revisions = CatalogRevisions(tmp_path / "c.sqlite")
    assert revisions.verdicts("p1") == [{"revision_of": "P0", "parse_id": "P1", "verdicts": verdicts}]
    assert revisions.verdicts("p2") == [] and revisions.verdicts("p3") == []
    assert revisions.incomplete == []
    assert len(revisions.verdicts("p4")) == 1       # only the last step's verdicts are in the catalog
    assert revisions.incomplete == ["p4"]
