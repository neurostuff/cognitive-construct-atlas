"""The contrast labelling on real items: identities cut from the shakedown build's contrast context
(tests/fixtures/contrast_labels: eight identities of the attentional-cueing and dyadic-interaction families, three of
them from paper sqBbXELwk4vn, and two check-set identities with carried constructs), its release corpus without
documents, the claims search's terms and credits for those comparisons, and labels the codex labeller returned for
them (replies.jsonl). Expected candidates are read off the corpus by hand."""
import collections
import json
import re
from pathlib import Path

from construct_atlas.adapters.claims import read_credits
from construct_atlas.adapters.contrast_labels import LabelDirectory, read_lines
from construct_atlas.adapters.files import CognitiveAtlasDump, JsonCorpusRepository, JsonTaskInventory, read_json
from construct_atlas.adapters.neurostore import JsonLines
from construct_atlas.application.contrast_labels import LabelContrasts, LabelSample, MapProposals, ScoreLabels
from construct_atlas.cli import main
from construct_atlas.domain.contrast_labels import (CHILDREN, CREDITED, MAP_SYSTEM, SYSTEM, agreement, allocate,
                                                    check, coverage_quota, map_proposal, prompt, quoted, read_mapping,
                                                    schema, shortlist, shown, splits)
from construct_atlas.domain.hierarchy import reaches

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "contrast_labels"
INVENTORY = ROOT / "legacy" / "contrast_hub" / "task_inventory_v3_9e96082b.json"
COGAT = ROOT / "legacy" / "contrast_hub" / "cogat_concepts.json"
POSNER_SHIFT = "2c78223b33bc052a"       # Posner cueing, shift > hold: a check-set identity


def lines(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def sample(tmp_path, size=8, check_size=2, extra_checks=()):
    out = tmp_path / "items.jsonl"
    with JsonLines(out) as sink:
        summary = LabelSample(JsonCorpusRepository(FIXTURE), JsonTaskInventory(INVENTORY), CognitiveAtlasDump(COGAT),
                              sink).run("corpus.json", lines(FIXTURE / "contexts.jsonl"),
                                        lines(FIXTURE / "checks.jsonl") + list(extra_checks),
                                        read_json(FIXTURE / "pool.json"), read_json(FIXTURE / "terms.json"),
                                        read_credits(FIXTURE / "claims_items.jsonl", FIXTURE / "claims_stance.json", {}),
                                        "contrast-labels-1", size, check_size)
    return lines(out), summary


def test_sample_draws_candidates_and_the_check_set_from_real_identities(tmp_path):
    items, summary = sample(tmp_path)
    by = {it["item"]: it for it in items}
    # sqBbXELwk4vn shows in three identities; at most two are drawn, and nothing else can take the third's place
    assert summary["items"] == {"main": 7, "check": 2}
    assert sum("sqBbXELwk4vn" in {a["paper"] for a in it["analyses"]} for it in items) == 2
    assert summary["most identities shown per paper"] == 2
    # the pilot comes first: the check set, then the others
    assert [it["set"] for it in items] == ["check"] * 2 + ["main"] * 7
    # shift > hold in a Posner cueing task: the task's eight constructs; their parents (disengagement is a task
    # construct and the parent of attentional disengagement); the two children with the most papers of each
    # (attentional bias has eight children: spatial attentional bias, 24 papers, and spatial bias, 22, are judged;
    # attentional resources: attentional cost, 58, and resource sharing, 2, not attention capacity, 1)
    posner = by[POSNER_SHIFT]
    hierarchy = {c["node"][2:]: c["sources"] for c in posner["candidates"]
                 if set(c["sources"]) & {"task", "parent", "child"}}
    assert hierarchy == {
        "attentional disengagement": ["task", "child"], "attention shift": ["task"], "attentional bias": ["task"],
        "inhibition of return": ["task"], "disengagement": ["task", "parent"], "attentional engagement": ["task"],
        "spatial attention": ["task"], "attentional resources": ["task"],
        "attention shifting": ["parent"], "attention": ["parent"], "cognitive bias": ["parent"],
        "selective attention": ["parent"], "resource": ["parent"],
        "endogenous orienting": ["child"], "reflexive attentional shift": ["child"], "spatial attentional bias": ["child"],
        "spatial bias": ["child"], "spatial selective attention": ["child"], "spatial neglect": ["child"],
        "attentional cost": ["child"], "resource sharing": ["child"]}
    assert posner["gold"] == ["c:attention shifting", "c:cognitive control", "c:object based attention"]
    shift = next(c for c in posner["candidates"] if c["node"] == "c:attention shift")
    assert shift["definition"].startswith("The change that occurs when information that is currently active")
    corpus = read_json(FIXTURE / "corpus.json")["parents"]
    inventory = {t["id"]: t.get("family") for t in read_json(INVENTORY)["tasks"]}
    for it in items:
        nodes = [c["node"] for c in it["candidates"]]
        assert len(nodes) == len(set(nodes)) and [c["name"].lower() for c in it["candidates"]] == sorted(
            c["name"].lower() for c in it["candidates"])
        negatives = [c["node"] for c in it["candidates"] if c["sources"] == ["negative"]]
        family = {p for t, ps in corpus.items() if inventory.get(t) == inventory[it["tasks"][0]] for p in ps
                  if p.startswith("c:")}
        # the dyadic-interaction family has one task with constructs: its negatives come from every task's
        assert len(negatives) == 2
        assert (set(negatives) <= family) == (it["family"] == "attentional_cueing")
        for n in negatives:
            assert not any(reaches(corpus, n, x) or reaches(corpus, x, n) for x in nodes if x != n)
        children = collections.Counter(c["node"] for c in it["candidates"] if "child" in c["sources"])
        assert len(children) <= CHILDREN * sum("task" in c["sources"] for c in it["candidates"])
        assert sum("claims credit" in c["sources"] for c in it["candidates"]) <= CREDITED
    # invalid > valid cueing, eight analyses from seven papers: one analysis from each of the three papers with the
    # most sentences about it
    posner_invalid = next(it for it in items if it["key"][1] == ["cue_validity:invalid"])
    assert [a["analysis"] for a in posner_invalid["analyses"]] == ["gUZkriuHx4RY", "YGRLGqsADXvi", "3j28DXWm648u"]
    # the literature credits invalid > valid with 19 constructs; the five in the most articles are judged:
    # disengagement 7, attentional bias and orienting 6, then of the three in 3 articles the first two by name
    assert {c["node"][2:] for c in posner_invalid["candidates"] if "claims credit" in c["sources"]} == {
        "disengagement", "attentional bias", "orienting", "attentional disengagement", "inhibition"}
    papers = {}
    for it in items:
        for a in it["analyses"]:
            assert papers.setdefault(a["paper"], it["split"]) == it["split"]


def test_an_identity_in_both_sets_is_one_main_item(tmp_path):
    # the no-text identity, as if it also had analyses with carried constructs
    both = next(x for x in lines(FIXTURE / "contexts.jsonl") if x["coverage"] == "no text")
    items, summary = sample(tmp_path, check_size=3, extra_checks=[both])
    assert summary["items"] == {"main": 7, "check": 2}
    assert [it["set"] for it in items if it["key"] == both["key"]] == ["main"]


def test_shown_takes_one_analysis_per_paper_best_covered_first():
    xs = [{"analysis": "a", "paper": "p", "coverage": "no text", "sentences": []},
          {"analysis": "b", "paper": "p", "coverage": "sentences", "sentences": [1]},
          {"analysis": "c", "paper": "q", "coverage": "sentences", "sentences": [1, 2]},
          {"analysis": "d", "paper": "r", "coverage": "record only", "sentences": []},
          {"analysis": "e", "paper": "s", "coverage": "no text", "sentences": []}]
    assert [a["analysis"] for a in shown(xs)] == ["c", "b", "d"]


def test_allocate_gives_square_root_shares_above_a_minimum():
    # c has fewer than the minimum: all 5; a and b share 295 as 100 : 10 (sqrt), b above its minimum of 20:
    # scale 295 / 110 gives 268.18 and 26.82, rounded up where the remainder is largest
    assert allocate({"a": 10000, "b": 100, "c": 5}, 300, 20) == {"a": 268, "b": 27, "c": 5}
    # (a small share is lifted to the minimum: b and c take 20, a the remaining 60)
    assert allocate({"a": 10000, "b": 25, "c": 400}, 100, 20) == {"a": 60, "b": 20, "c": 20}


def test_coverage_quota_moves_a_scarce_coverage_to_the_others():
    assert coverage_quota({"sentences": 900, "record only": 90, "no text": 40}, 20) == {
        "sentences": 12, "record only": 5, "no text": 3}
    assert coverage_quota({"sentences": 100, "record only": 3}, 20) == {"sentences": 17, "record only": 3, "no text": 0}


def test_splits_keep_papers_shown_together_in_one_split():
    got = splits({"i1": ["p1"], "i2": ["p1", "p2"], "i3": ["p2"], "i4": ["p3", "p4"], "i5": ["p4"]}, "s")
    assert got["i1"] == got["i2"] == got["i3"] and got["i4"] == got["i5"]
    many = collections.Counter(splits({str(k): [f"p{k}"] for k in range(10000)}, "s").values())
    assert abs(many["train"] - 8000) < 200 and abs(many["val"] - 1000) < 150 and abs(many["test"] - 1000) < 150


def test_prompt_shows_the_context_without_the_task_constructs_and_numbers_the_candidates(tmp_path):
    items, _ = sample(tmp_path)
    it = next(x for x in items if x["item"] == POSNER_SHIFT)
    assert "Task constructs:" in it["analyses"][0]["text"]
    text = prompt(it)
    assert "Task constructs:" not in text and "Contrast: shift: shift face-to-house" in text
    assert f"\nK{len(it['candidates'])}. " in text and f"\nK{len(it['candidates']) + 1}. " not in text
    assert schema(len(it["candidates"]))["properties"]["candidates"]["items"]["properties"]["id"]["enum"][-1] == \
        f"K{len(it['candidates'])}"
    assert "too broad" in SYSTEM and "copied exactly" in SYSTEM


def test_quoted_finds_a_copied_quote_and_not_a_paraphrase(tmp_path):
    items, _ = sample(tmp_path)
    context = next(x for x in items if x["item"] == POSNER_SHIFT)["analyses"][0]["text"]
    assert quoted("Shift attention from faces to houses when a shift target appears.", context)
    assert quoted("shift  attention from faces\nto houses", context)
    assert quoted("isolates signals associated with attention shifts ... equating perceptual, memory load", context)
    assert quoted("subjects were already attending either to houses or to faces at time zero", context)   # spacing
    assert not quoted("subjects shift attention between faces and houses", context)
    assert not quoted("", context) and not quoted("...", context)


def replies():
    return {x["item"]: x["reply"] for x in lines(FIXTURE / "replies.jsonl")}


def test_check_reads_a_recorded_reply_against_its_item(tmp_path):
    items, _ = sample(tmp_path)
    it = next(x for x in items if x["item"] == POSNER_SHIFT)
    reply = replies()[POSNER_SHIFT]
    ok = check(it, reply)
    assert ok["complete"] and ok["missing"] == [] and ok["none_of_these consistent"] and ok["proposal when none fits"]
    short = {**reply, "candidates": reply["candidates"][1:] + reply["candidates"][2:3]}
    bad = check(it, short)
    assert not bad["complete"] and bad["missing"] == ["K1"] and bad["repeated"] == [reply["candidates"][2]["id"]]
    assert not check(it, {**reply, "none_of_these": True})["none_of_these consistent"]
    nothing = {"candidates": [{**c, "verdict": "no"} for c in reply["candidates"]], "proposals": [],
               "none_of_these": True}
    assert not check(it, nothing)["proposal when none fits"]
    misquoted = {**reply, "candidates": [{**reply["candidates"][0], "evidence": "a paraphrase of the task"}]
                 + reply["candidates"][1:]}
    assert check(it, misquoted)["quotes not found"] == check(it, reply)["quotes not found"] + 1


class Replayed:
    """the labeller's recorded replies; the first ask for `incomplete` answers without its first candidate, every ask
    for `broken` fails"""

    def __init__(self, items, incomplete=None, broken=None):
        self.by_prompt = {prompt(it): it["item"] for it in items}
        self.recorded, self.incomplete, self.broken, self.asked = replies(), incomplete, broken, []

    def ask(self, system, text, schema):
        item = self.by_prompt[text]
        enum = schema["properties"]["candidates"]["items"]["properties"]["id"]["enum"]
        assert system == SYSTEM and len(enum) == len(re.findall(r"\nK\d+\. ", text))
        self.asked.append(item)
        if item == self.broken:
            raise RuntimeError("codex exec: stream disconnected")
        reply = self.recorded[item]
        if item == self.incomplete and self.asked.count(item) == 1:
            return {**reply, "candidates": reply["candidates"][1:]}
        return reply


def test_label_contrasts_keeps_each_reply_and_resumes(tmp_path):
    items, _ = sample(tmp_path)
    items = [it for it in items if it["item"] in replies()]
    first, second, third = (it["item"] for it in items[:3])
    reader, slept = Replayed(items, incomplete=first, broken=second), []
    store = LabelDirectory(tmp_path / "labels")
    counts = LabelContrasts(reader, store, slept.append).run(items, {"model": "m", "effort": "low"}, pace=7)
    # first: an incomplete reply, asked again; second: a failed call, left for the next run
    assert reader.asked[:4] == [first, first, second, third]
    assert counts == {"calls": len(items) + 1, "labelled": len(items) - 1, "incomplete replies": 1, "failed calls": 1}
    assert slept == [7] * len(items)
    labels = read_lines(tmp_path / "labels" / "labels.jsonl")
    assert [x["item"] for x in labels] == [first, third] + [it["item"] for it in items[3:]]
    assert labels[0]["model"] == "m" and labels[0]["effort"] == "low" and labels[0]["check"]["complete"]
    assert [p["node"] for p in labels[0]["pairs"]] == [c["node"] for c in items[0]["candidates"]]
    fails = read_lines(tmp_path / "labels" / "failures.jsonl")
    assert [(f["item"], f["error"]) for f in fails] == [(first, "incomplete reply"),
                                                        (second, "codex exec: stream disconnected")]
    # a rerun asks only for what is missing
    again = Replayed(items)
    assert LabelContrasts(again, LabelDirectory(tmp_path / "labels"), slept.append).run(
        items, {"model": "m", "effort": "low"}) == {"already labelled": len(items) - 1, "calls": 1, "labelled": 1}
    assert again.asked == [second]


def test_label_directory_drops_a_line_cut_mid_write(tmp_path):
    store = LabelDirectory(tmp_path)
    store.write({"item": "a", "reply": {}})
    with open(tmp_path / "labels.jsonl", "a") as f:
        f.write('{"item": "b", "rep')
    assert LabelDirectory(tmp_path).done() == {"a"}
    assert (tmp_path / "labels.jsonl").read_text() == '{"item": "a", "reply": {}}\n'


class ReplayedMapping:
    """the mapping replies recorded for the fixture's proposals, in call order"""

    def __init__(self):
        self.calls = read_json(FIXTURE / "map_replies.json")
        self.asked = []

    def ask(self, system, text, schema):
        recorded = self.calls[len(self.asked)]
        self.asked.append(text)
        assert system == MAP_SYSTEM and re.findall(r'^P\d+\. "[^"]*"', text, re.MULTILINE) == re.findall(
            r'^P\d+\. "[^"]*"', recorded["prompt"], re.MULTILINE)
        return recorded["reply"]


def labelled(tmp_path):
    items, _ = sample(tmp_path)
    LabelContrasts(Replayed(items), LabelDirectory(tmp_path / "labels"), lambda s: None).run(
        [it for it in items if it["item"] in replies()], {"model": "m", "effort": "low"})
    return items, read_lines(tmp_path / "labels" / "labels.jsonl")


def test_map_proposals_by_name_then_by_the_reader(tmp_path):
    _, labels = labelled(tmp_path)
    reader, store = ReplayedMapping(), LabelDirectory(tmp_path / "labels" / "map")
    run = lambda r: MapProposals(r, JsonCorpusRepository(FIXTURE), CognitiveAtlasDump(COGAT), store).run(
        "corpus.json", labels, read_json(FIXTURE / "terms.json"), {"model": "m", "effort": "low"})
    # face perception and social perception are node names; the reader maps the other three in one call
    assert run(reader) == {"mapped by name": 2, "calls": 1, "mapped by the reader": 3}
    got = {m["item"]: (m["node"], m["match"], m["new"], m["by"]) for m in read_lines(store.labels)}
    assert got == {"face perception": ("c:face perception", "same", False, "name"),
                   "social perception": ("c:social perception", "same", False, "name"),
                   "mentalizing": ("c:mentalization", "same", False, "model"),
                   "post error behavioral adjustment": ("c:behavioral flexibility", "broader", True, "model"),
                   "temporal orienting": ("c:temporal attention", "same", False, "model")}
    assert "N1. mentalization: the ability to understand the mental state" in reader.asked[0]
    assert "one's mind" in reader.asked[0] and "&#39;" not in reader.asked[0]
    assert run(ReplayedMapping()) == {"already mapped": 5}


def test_read_mapping_refuses_an_id_off_the_list():
    batch = [{"proposal": "temporal orienting", "shortlist": [{"node": "c:orienting"}, {"node": "c:temporal attention"}]}]
    ok = {"mappings": [{"id": "P1", "node": "N2", "match": "same", "new": False}]}
    assert read_mapping(batch, ok) == [{"proposal": "temporal orienting", "node": "c:temporal attention",
                                        "match": "same", "new": False, "by": "model"}]
    assert read_mapping(batch, {"mappings": [{**ok["mappings"][0], "node": "N3"}]}) is None
    assert read_mapping(batch, {"mappings": [{**ok["mappings"][0], "match": "none"}]}) is None
    assert read_mapping(batch, {"mappings": [{"id": "P1", "node": "none", "match": "none", "new": True}]})[0][
        "node"] is None
    assert read_mapping(batch, {"mappings": []}) is None
    assert shortlist("temporal orienting", {"c:orienting": "orienting", "c:temporal attention": "temporal attention",
                                            "c:memory": "memory"}) == ["c:orienting", "c:temporal attention"]


def test_score_labels_measures_the_check_set_and_reports_proposals(tmp_path):
    items, labels = labelled(tmp_path)
    MapProposals(ReplayedMapping(), JsonCorpusRepository(FIXTURE), CognitiveAtlasDump(COGAT),
                 LabelDirectory(tmp_path / "labels" / "map")).run(
        "corpus.json", labels, read_json(FIXTURE / "terms.json"), {"model": "m", "effort": "low"})
    summary, proposals = ScoreLabels(JsonCorpusRepository(FIXTURE)).run(
        "corpus.json", items, labels, read_lines(tmp_path / "labels" / "map" / "labels.jsonl"))
    done = summary["done"]
    assert sum(v.get("identities labelled", 0) for v in done.values()) == len(labels)
    assert sum(v.get("identities labelled", 0) + v.get("identities left", 0) for v in done.values()) == len(items)
    assert summary["proposals"] == {"distinct": 5, "match: same": 4, "match: broader": 1, "new constructs": 1}
    assert proposals[0]["proposal"] == "Post-error behavioral adjustment" and proposals[0]["new"]
    # Posner shift > hold: of its three carried constructs only attention shifting is a candidate, labelled fits
    posner = next(it for it in items if it["item"] == POSNER_SHIFT)
    rows = [{"node": c["node"], "sources": c["sources"], "verdict": r["verdict"]}
            for c, r in zip(posner["candidates"], replies()[POSNER_SHIFT]["candidates"])]
    one = agreement([(posner, rows, set())], read_json(FIXTURE / "corpus.json")["parents"])
    assert one["counts"]["gold"] == 3 and one["counts"]["gold among candidates"] == 1
    assert one["recall (gold candidates labelled fits)"] == 1.0
    fits = [r["node"] for r in rows if r["verdict"] == "fits"]
    assert one["precision (fits that are gold)"] == round(1 / len(fits), 3)
    # a proposal naming a gold construct that was not a candidate counts toward the recall of all gold
    proposed = agreement([(posner, rows, {"c:object based attention", "c:attention"})],
                         read_json(FIXTURE / "corpus.json")["parents"])
    assert proposed["counts"]["gold proposed"] == 1 and proposed["recall of all gold, fits or proposed"] == 0.667


def test_map_proposal_names_an_existing_node_or_none():
    corpus = read_json(FIXTURE / "corpus.json")
    nodes = {k[2:]: k for k in corpus["parents"] if k.startswith("c:")}
    assert map_proposal("Attention shifts", nodes, {}) == "c:attention shift"
    assert map_proposal("reorienting of attention", nodes, {"reorienting of attention": ["c:attention shifting"]}) == \
        "c:attention shifting"
    assert map_proposal("reorienting of attention", nodes, {"reorienting of attention": ["c:a", "c:b"]}) is None
    assert map_proposal("cue-validity cost", nodes, {}) is None


def test_label_sample_command_writes_items_and_a_summary(tmp_path):
    out = tmp_path / "items.jsonl"
    main(["label-sample", "--contexts", str(FIXTURE / "contexts.jsonl"), "--check-contexts",
          str(FIXTURE / "checks.jsonl"), "--pool", str(FIXTURE / "pool.json"), "--corpus-dir", str(FIXTURE),
          "--corpus", "corpus.json", "--inventory", str(INVENTORY), "--terms", str(FIXTURE / "terms.json"),
          "--claims", f"{FIXTURE / 'claims_items.jsonl'}:{FIXTURE / 'claims_stance.json'}", "--cogat", str(COGAT),
          "--out", str(out)])
    summary = read_json(str(out) + ".summary.json")
    assert summary["items"] == {"main": 7, "check": 2} and len(lines(out)) == 9
