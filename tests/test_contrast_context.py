"""The contrast context through the command on a real paper: the record of article vvdt7qk332nk (records-v4b; avatars
with a face or an object, moving contingently on the participant's button press or not), its four exported analyses
that pooling leaves with their task's constructs, and an excerpt of the text its record read (its section headings and
the paragraphs naming its conditions: 62 sentences). Expected sentences are read off the excerpt by the search's rules.

The command needs the Neurostore backend (features), ns-pond's sectionizer and a DeBERTa-v3 tokenizer.json in the
Hugging Face cache; the domain tests below need only the tokenizer.
"""
import copy
import glob
import gzip
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from construct_atlas.domain.contrast_context import (CONTEXT_TOKENS, FULL_TOKENS, Cell, Condition, RecordAnalysis,
                                                     Sentence, TaskText, needs_context, orient, ranked, texts)
from construct_atlas.domain.contrast_identity import ContrastIdentity

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "contrast_context"
INVENTORY = ROOT / "legacy" / "contrast_hub" / "task_inventory_v3_9e96082b.json"
PAPER, ARTICLE = "r3KXJrzSCsWP", "vvdt7qk332nk"
TOKENIZER = sorted(p for p in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--*/snapshots/*/tokenizer.json"))
                   if "deberta-v3" in p.lower())


def tokens():
    pytest.importorskip("tokenizers")
    if not TOKENIZER:
        pytest.skip("no DeBERTa-v3 tokenizer.json in the Hugging Face cache")
    from construct_atlas.adapters.contrast_context import TokenizerFile
    return TokenizerFile(TOKENIZER[0])


def _catalog(tmp_path: Path) -> Path:
    """a catalog with the paper's upload, its record and the extraction of the text it read (the excerpt)"""
    text = (FIXTURE / "excerpt.txt").read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    path = tmp_path / "text.txt"
    path.write_text(text)
    blob = "ab" * 32
    (tmp_path / "blobs" / "ab").mkdir(parents=True)
    with gzip.open(tmp_path / "blobs" / "ab" / f"{blob}.json.gz", "wt") as f:
        json.dump({"full_text_path": str(path)}, f)
    db = sqlite3.connect(tmp_path / "catalog.sqlite")
    db.execute("CREATE TABLE artifacts (article_id, stage, source, status, blob, summary)")
    db.executemany("INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?)", [
        (ARTICLE, "record_upload", "ns-27b", "ok", None, json.dumps({"base_study_id": PAPER})),
        (ARTICLE, "record", "ns-27b", "ok", "cd" * 32, json.dumps({"text_sha256": sha})),
        (ARTICLE, "extract", "pubget", "ok", blob, json.dumps({"text_sha256": sha}))])
    db.commit()
    db.close()
    return tmp_path / "catalog.sqlite"


def _rows():
    return [json.loads(line) for line in (FIXTURE / "identities.jsonl").read_text().splitlines()]


def test_contrast_context_on_a_real_paper(tmp_path):
    pytest.importorskip("neurostore")
    pytest.importorskip("ingestion_workflow.services.coordinate_space")
    tokens()
    from construct_atlas.cli import main
    rows, pool = _rows(), json.loads((FIXTURE / "pool.json").read_text())
    # the export's inverse half of iBLMdnG7xfzW: the same record analysis, its sides swapped
    inverse = copy.deepcopy(next(r for r in rows if r["analysis"] == "iBLMdnG7xfzW"))
    inverse["analysis"] = "inverse-of-iBLMdnG7xfzW"
    inverse["identity"]["positive"], inverse["identity"]["negative"] = (inverse["identity"]["negative"],
                                                                        inverse["identity"]["positive"])
    gone = {**copy.deepcopy(rows[0]), "analysis": "gone", "record_analysis": "a_analysis_not_in_the_record"}
    carried = {**copy.deepcopy(rows[0]), "analysis": "carried"}
    pool |= {"inverse-of-iBLMdnG7xfzW": pool["iBLMdnG7xfzW"], "gone": pool["iBLMdnG7xfzW"],
             "carried": {**pool["iBLMdnG7xfzW"], "source": "carried"}}
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows + [inverse, gone, carried]))
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    out = tmp_path / "context.jsonl"
    main(["contrast-context", "--pool", str(tmp_path / "pool.json"), "--identities", str(tmp_path / "ids.jsonl"),
          "--records", str(FIXTURE / "records"), "--catalog", str(_catalog(tmp_path)), "--inventory", str(INVENTORY),
          "--terms", str(FIXTURE / "terms.json"), "--tokenizer", TOKENIZER[0], "--workers", "1", "--out", str(out)])
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    summary = json.loads((tmp_path / "context.jsonl.summary.json").read_text())
    by = {a["analysis"]: a for x in lines for a in x["analyses"]}
    got = {a: [(s["i"], s["section"], s["kind"], s["claim"], s["constructs"]) for s in x["sentences"]]
           for a, x in by.items()}
    # Every contingency analysis compares contingent with non-contingent (FC, OC vs FN, ON; the two-letter labels are
    # too short to search for). Claims first: 39 and 7 name both and a construct term outside them ("social
    # perception", "intention"), 9 both, later, with "perception" and "recognition"; 40 "These differences ..."
    # after 39, with "reward". Then the results and methods naming both (14, 20, 23, 53), then one side before a
    # condition noun ("non-contingent group", "contingent targets"). Introduction sentences are read only as claims.
    shared = [(39, "discussion", "pair", True, ["perception"]), (7, "introduction", "pair", True, ["intention"]),
              (9, "introduction", "pair", True, ["perception", "recognition"]),
              (14, "results", "pair", False, []), (20, "results", "pair", False, []), (23, "results", "pair", False, []),
              (53, "methods", "pair", False, []), (40, "discussion", "anaphor", True, ["reward"]),
              (15, "results", "single", False, []), (24, "results", "single", False, []),
              (28, "results", "single", False, [])]
    # last, the sentences containing an analysis's name: "negative contingency effect" (22, 59), "positive
    # contingency effect" (26, 59); "Main effect of negative contingency effect" is in none
    assert got == {"ATnEmmvEzQ2f": shared + [(22, "results", "name", False, []), (59, "methods", "name", False, [])],
                   "dSuQf62FxSrB": shared,
                   "iBLMdnG7xfzW": shared + [(26, "results", "name", False, []), (59, "methods", "name", False, [])],
                   "inverse-of-iBLMdnG7xfzW": got["iBLMdnG7xfzW"],
                   # face vs object: one-word names, never before a condition noun or beside each other
                   "2ha99E9fU8yX": []}
    assert {a: x["coverage"] for a, x in by.items()} == {**{a: "sentences" for a in got}, "2ha99E9fU8yX": "record only"}
    # the inverse half reads the record analysis with its sides swapped; the identities: faces > objects,
    # contingent > non-contingent, and non-contingent > contingent (its two analyses and the inverse half)
    assert [a for a, x in by.items() if x["reversed"]] == ["inverse-of-iBLMdnG7xfzW"]
    assert by["iBLMdnG7xfzW"]["compact"]["text"].splitlines()[1].startswith("Contrast: contingent: FC")
    assert by["inverse-of-iBLMdnG7xfzW"]["compact"]["text"].splitlines()[1].startswith("Contrast: non-contingent: FN")
    assert sorted(sorted(a["analysis"] for a in x["analyses"]) for x in lines) == [
        ["2ha99E9fU8yX"], ["ATnEmmvEzQ2f", "dSuQf62FxSrB", "inverse-of-iBLMdnG7xfzW"], ["iBLMdnG7xfzW"]]
    cells = by["iBLMdnG7xfzW"]["record"]["cells"]
    assert [(c["sign"], c["level"], [d["name"] for d in c["conditions"]]) for c in cells][:2] == [
        ("positive", "contingent", ["FC", "OC"]), ("negative", "non-contingent", ["FN", "ON"])]
    assert cells[0]["conditions"][0]["description"].startswith("Face-like avatar moving contingently")
    for x in by.values():
        assert x["compact"]["tokens"] <= CONTEXT_TOKENS and x["full"]["tokens"] <= FULL_TOKENS
    # the compact text takes the ranked sentences without the one before; the full one with it
    compact = by["ATnEmmvEzQ2f"]["compact"]["text"]
    assert "Paper (discussion; pair, claim): There are many differences" in compact and " >> " not in compact
    assert " >> There are many differences" in by["ATnEmmvEzQ2f"]["full"]["text"]
    assert all(x["task_constructs"] is None for x in lines) and summary["task constructs"] == "pending"
    assert summary["analyses needing context"] == 6 and summary["identities"] == 3
    assert summary["counts"]["left out: record analysis not in the record"] == 1
    assert summary["coverage"]["analyses"] == {"sentences": 4, "record only": 1}
    assert summary["coverage by family"] == {"social_cognition_and_games": {
        "identities": {"sentences": 2, "record only": 1}, "analyses": {"sentences": 4, "record only": 1}}}


def test_the_task_constructs_slot_is_filled_from_a_corpus(tmp_path):
    pytest.importorskip("neurostore")
    pytest.importorskip("ingestion_workflow.services.coordinate_space")
    tokens()
    from construct_atlas.cli import main
    corpus = {"docs": {}, "labels": {"c:theory of mind": "theory of mind"},
              "parents": {"tct_theory_of_mind": ["c:theory of mind", "social"], "c:theory of mind": [], "social": []}}
    (tmp_path / "corpus.json").write_text(json.dumps(corpus))
    out = tmp_path / "context.jsonl"
    main(["contrast-context", "--pool", str(FIXTURE / "pool.json"), "--identities", str(FIXTURE / "identities.jsonl"),
          "--records", str(FIXTURE / "records"), "--catalog", str(_catalog(tmp_path)), "--inventory", str(INVENTORY),
          "--terms", str(FIXTURE / "terms.json"), "--tokenizer", TOKENIZER[0], "--corpus-dir", str(tmp_path),
          "--task-corpus", "corpus.json", "--workers", "1", "--out", str(out)])
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [x["task_constructs"] for x in lines] == [["theory of mind"]] * 3
    assert all("\nTask constructs: theory of mind\n" in a["compact"]["text"] for x in lines for a in x["analyses"])


def test_needs_context_takes_the_own_rule_left_to_its_task():
    # one analysis of each rule and source in claims-bench/pool2/analysis_constructs.json
    pool = {"E9mQsiyythAe": {"rule": "own", "source": "carried"}, "YYM4soLWM9aS": {"rule": None},
            "evb2SBCnbMpf": {"rule": "task", "source": "task"}, "hR8YBsUp9v7r": {"rule": "own", "source": "none"},
            "vJMGarrMgQx8": {"rule": "own", "source": "claims"}, "QntqiSPkSLgC": {"rule": "own", "source": "coarse"},
            "gpbLStCxseYY": {"rule": "own", "source": "pool"}, "ZTj8oCe4ov8T": {"rule": "task", "source": "none"},
            "JBtddmACfSZE": {"rule": "own", "source": "task"},
            "ahaYKv2peWa7": {"rule": "deactivation", "source": "deactivation"}}
    assert needs_context(pool) == {"hR8YBsUp9v7r", "JBtddmACfSZE"}
    # the labeller's check set: own-rule analyses with carried constructs, not a task-rule one
    assert needs_context(pool, ["carried"]) == {"E9mQsiyythAe"}
    assert needs_context({**pool, "x": {"rule": "task", "source": "carried"}}, ["carried"]) == {"E9mQsiyythAe"}


#: the features of a_analysis_7c643d081044e732 (positive contingency effect) as Neurostore computes them
FEATURES = {"task_ids": ["tct_theory_of_mind"], "contrast_kind": "condition_vs_condition",
            "contrast_positive": "contingent | fc | oc", "contrast_negative": "non-contingent | fn | on",
            "contrast_positive_facets": ["contingency:contingent"], "contrast_negative_facets": ["contingency:noncontingent"],
            "contrast_held_facets": ["modality:visual", "stimulus:faces", "stimulus:objects"]}
CELLS = (Cell("positive", "contingency", "contingent", None, (
             Condition("FC", "Face-like avatar moving contingently in the direction of the button press.",
                       ("contingency:contingent", "stimulus:faces", "modality:visual")),
             Condition("OC", "Non-face-like avatar moving contingently in the direction of the button press.",
                       ("contingency:contingent", "stimulus:objects", "modality:visual")))),
         Cell("negative", "contingency", "non-contingent", None, (
             Condition("FN", "Face-like avatar moving randomly, regardless of the participant's choice, before or "
                             "after the button press.", ("contingency:noncontingent", "stimulus:faces", "modality:visual")),
             Condition("ON", "Non-face-like avatar moving randomly, regardless of the participant's choice, before or "
                             "after the button press.", ("contingency:noncontingent", "stimulus:objects", "modality:visual")))),
         Cell(None, "phase", "contact", None, ()))
POSITIVE = RecordAnalysis("a_analysis_7c643d081044e732", "positive contingency effect",
                          "[FC + OC] > [FN + ON] during the contact phase.", CELLS,
                          (TaskText("tct_theory_of_mind", "contact and recognition", "Participants made contact with "
                                    "avatars that moved contingently or not on their button press, then rated them."),),
                          FEATURES)


def test_orient_turns_a_record_analysis_to_the_exported_direction():
    exported = ContrastIdentity(frozenset({"tct_theory_of_mind"}), frozenset({"contingency:contingent"}),
                                frozenset({"contingency:noncontingent"}), frozenset(),
                                frozenset({"modality:visual", "stimulus:faces", "stimulus:objects"}), "condition_vs_condition")
    assert orient(POSITIVE, exported, lambda t: t) is POSITIVE
    inverse = orient(POSITIVE, ContrastIdentity(exported.task, exported.negative, exported.positive, exported.held,
                                                exported.material, exported.frame), lambda t: t)
    assert inverse.features["contrast_positive"] == "non-contingent | fn | on"
    assert inverse.features["contrast_negative_facets"] == ["contingency:contingent"]
    assert [c.sign for c in inverse.cells] == ["negative", "positive", None]
    assert orient(POSITIVE, ContrastIdentity(exported.task, exported.positive, exported.negative,
                                             frozenset({"phase:contact"}), exported.material, exported.frame),
                  lambda t: t) is None


def test_mentions_reads_an_anaphor_with_the_sentence_naming_the_conditions():
    from construct_atlas.domain.claims import RecordScope
    from construct_atlas.domain.contrast_context import Target, mentions
    # article rzbsfc2yhsid, results: constrained vs spontaneous thoughts
    units = [{"i": 258, "section": "results", "text": "This comparison was significant, t (30) = -4.77, p <.001."},
             {"i": 259, "section": "results", "text": "In addition, more spontaneous ( M = 0.61, SEM = 0.03) than "
                                                     "constrained ( M = 0.39, SEM = 0.03) thoughts were reported."},
             {"i": 260, "section": "results", "text": "This comparison was significant, t (30) = 3.38, p =.002."}]
    key = (frozenset({"attentional_cueing"}), frozenset({"constrained"}), frozenset({"spontaneous"}))
    scopes = {"attentional_cueing": RecordScope([(key, key[1], key[2])])}
    found = mentions(units, scopes, {}, [Target("a", "attentional_cueing", key[1], key[2], "")])
    assert [(s.i, s.kind, s.text[:11], s.before[:11]) for s in found["a"]] == [
        (259, "pair", "In addition", "This compar"), (260, "anaphor", "In addition", "This compar")]
    # a sentence naming a task the paper does not use is not read
    import re
    assert mentions(units, scopes, {"stroop": re.compile(r"p =\.002")}, [
        Target("a", "attentional_cueing", key[1], key[2], "")]) == {"a": [found["a"][0]]}


def test_ranked_keeps_each_sentence_once_at_its_most_specific_kind():
    s = [Sentence(24, "results", "contingent targets", "", "single"),
         Sentence(39, "discussion", "both", "", "pair", True, ("perception",)),
         Sentence(14, "results", "both", "", "pair"), Sentence(59, "methods", "name", "", "name"),
         Sentence(14, "results", "both", "", "single", True, ("intention",)),
         Sentence(53, "methods", "both", "", "pair"), Sentence(20, "results", "both", "", "pair")]
    # a claim before a plain sentence of its kind, whatever its section
    assert [(x.i, x.kind, x.claim, x.constructs) for x in ranked(s)] == [
        (14, "pair", True, ("intention",)), (39, "pair", True, ("perception",)), (20, "pair", False, ()),
        (53, "pair", False, ()),
        (24, "single", False, ()), (59, "name", False, ())]


def test_texts_fill_the_budgets_in_priority_order():
    t = tokens()
    sentences = [Sentence(i, "results", f"Sentence {i}: " + "the contingent condition was faster than the "
                          "non-contingent condition " * 4, f"before {i}", "pair") for i in range(20)]
    out = texts(POSITIVE, ["modality:visual"], "Theory of Mind Task", sentences, ["theory of mind"], t.count,
                t.truncate)
    compact, full = out["compact"], out["full"]
    assert compact["tokens"] <= CONTEXT_TOKENS < t.count("\n".join(s.text for s in sentences))
    assert not compact["complete"] and 0 < compact["sentences"] < full["sentences"] == 20
    lines = compact["text"].splitlines()
    assert lines[:4] == ["Task: Theory of Mind Task (contact and recognition)",
                         "Contrast: contingent: FC [contingency:contingent, stimulus:faces, modality:visual]; OC "
                         "[contingency:contingent, stimulus:objects, modality:visual] > non-contingent: FN "
                         "[contingency:noncontingent, stimulus:faces, modality:visual]; ON [contingency:noncontingent, "
                         "stimulus:objects, modality:visual]",
                         "Held: phase = contact; modality:visual", "Analysis: positive contingency effect"]
    assert lines[4:7] == ["Task constructs: theory of mind", "Description: [FC + OC] > [FN + ON] during the contact phase.",
                          "Condition FC: Face-like avatar moving contingently in the direction of the button press."]
    # the sentences in rank order until one does not fit; the task's description, last, still fits after them
    assert [x.split(":")[0] for x in lines if x.startswith("Paper")] == ["Paper (results; pair)"] * compact["sentences"]
    assert [int(x.split("Sentence ")[1].split(":")[0]) for x in lines if x.startswith("Paper")] == list(
        range(compact["sentences"]))
    assert lines[-1].startswith("Task description: Participants made contact")
    assert full["complete"] and full["text"].splitlines()[-1].startswith("Task description: Participants made contact")
    assert "Paper (results; pair): before 0 >> Sentence 0" in full["text"]


def test_truncate_cuts_within_n_tokens():
    t = tokens()
    # a table row: the ellipsis is one character and three tokens, so a cut after its first token re-tokenizes longer
    row = "L\t−38\t4\t−36\t38\tmiddle temporal gyrus\t…"
    n = t.count(row)
    for k in range(n + 1):
        cut = t.truncate(row, k)
        assert row.startswith(cut) and t.count(cut) <= k
    assert t.truncate(row, n) == row
    # a model's tokenizer.json cuts at its 512 tokens unless told not to
    assert t.count("word " * 600) == 600


def test_catalog_text_is_the_text_the_record_read(tmp_path):
    from construct_atlas.adapters.contrast_context import CatalogPaperText
    texts = CatalogPaperText(_catalog(tmp_path))
    assert texts.units("another_article") == (None, "the record names no text")
    (tmp_path / "text.txt").write_text((FIXTURE / "excerpt.txt").read_text() + "A sentence added since.\n")
    assert texts.units(ARTICLE) == (None, "the text file changed since the record read it")
    (tmp_path / "text.txt").unlink()
    assert texts.units(ARTICLE) == (None, "the extracted text file is missing")
