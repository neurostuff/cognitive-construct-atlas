"""The claims search's sentence rules and the pooling of stance credits; each expectation is worked out beside it."""
import re

from construct_atlas.domain.claims import (Credit, DictionaryScope, RecordScope, claims_level, conditions, credits,
                                           dictionary, fold, key_from_json, key_to_json, reverse, scan)

STROOP = frozenset({"stroop"})
INC = ("congruency:incongruent",)
KEY = (STROOP, frozenset({"congruency:incongruent"}), frozenset({"congruency:congruent"}), frozenset())
KEY_NEUTRAL = (STROOP, frozenset({"congruency:incongruent"}), frozenset({"congruency:neutral"}), frozenset())
TERMS = {"cognitive control": frozenset({"c:cognitive control"}), "conflict": frozenset({"c:conflict"}),
         "interference": frozenset({"c:interference"}), "color naming": frozenset({"c:color naming"}),
         "response inhibition": frozenset({"c:response inhibition"})}
TFIRST = {k.split()[0] for k in TERMS}
OTHERS = {"stroop": re.compile(r"\bstroop", re.I), "flanker": re.compile(r"\bflanker", re.I)}


def record_scope():
    return RecordScope([(KEY, frozenset({"incongruent", "inc"}), frozenset({"congruent", "con"})),
                        (KEY_NEUTRAL, frozenset({"incongruent", "inc"}), frozenset({"neutral"}))],
                       block=frozenset({"stroop", "color", "word", "congruency"}))


def units(*texts, section="results"):
    return [{"i": i, "text": t, "section": section} for i, t in enumerate(texts)]


def test_one_word_names_need_a_condition_noun_or_their_partner():
    s = record_scope()
    assert conditions(fold("the incongruent condition was slower").split(), s) == [(1, 2, "incongruent")]
    assert conditions(fold("an incongruent mood").split(), s) == []                      # alone, no noun
    assert [k for *_, k in conditions(fold("incongruent and congruent").split(), s)] == ["incongruent", "congruent"]
    # "neutral" is an everyday word: beside its partner it still needs a noun; "incongruent" counts beside it
    assert [k for *_, k in conditions(fold("incongruent vs neutral").split(), s)] == ["incongruent"]
    assert [k for *_, k in conditions(fold("incongruent vs neutral trials").split(), s)] == ["incongruent", "neutral"]


def test_a_sentence_naming_both_sides_names_that_identity_only():
    s = record_scope()
    items, _ = scan("ns_art", units("Incongruent relative to congruent trials recruited cognitive control."),
                    {"stroop": s}, OTHERS, TERMS, TFIRST)
    assert [(it["key"], it["kind"], it["A"], it["B"], it["constructs"]) for it in items] == [
        (KEY, "pair", "incongruent", "congruent", ["cognitive control"])]
    assert items[0]["construct_ids"] == {"cognitive control": ["c:cognitive control"]}


def test_one_side_names_every_identity_with_it():
    s = record_scope()
    items, _ = scan("ns_art", units("Incongruent trials engaged conflict monitoring regions."),
                    {"stroop": s}, OTHERS, TERMS, TFIRST)
    # incongruent is the positive side of both identities; the other side is shown by its longest name
    assert [(it["key"], it["kind"], it["A"], it["B"]) for it in items] == [
        (KEY, "single", "incongruent", "congruent"), (KEY_NEUTRAL, "single", "incongruent", "neutral")]


def test_guards_other_task_blocked_words_methods_and_sections():
    s = record_scope()
    other, n = scan("a", units("Incongruent vs congruent trials in the flanker task index interference."),
                    {"stroop": s}, OTHERS, TERMS, TFIRST)
    assert other == [] and n["other task"] == 1
    own, _ = scan("a", units("Incongruent vs congruent trials of the Stroop task index interference."),
                  {"stroop": s}, OTHERS, TERMS, TFIRST)
    assert len(own) == 1                         # its own task's name does not skip it
    named, _ = scan("a", units("Incongruent vs congruent trials differ in color naming."),
                    {"stroop": s}, OTHERS, TERMS, TFIRST)
    assert named == []                           # "color" names the task: color naming is dropped
    ref, _ = scan("a", units("Incongruent vs congruent trials index interference.", section="references"),
                  {"stroop": s}, OTHERS, TERMS, TFIRST)
    assert ref == []


def test_an_anaphor_reads_the_conditions_of_the_sentence_before():
    s = record_scope()
    items, _ = scan("a", units("We compared incongruent and congruent trials.", "This effect reflects interference."),
                    {"stroop": s}, OTHERS, TERMS, TFIRST)
    assert [(it["kind"], it["i"], it["text"], it["constructs"]) for it in items] == [
        ("anaphor", 1, "We compared incongruent and congruent trials. This effect reflects interference.",
         ["interference"])]


def test_dictionary_scope_compares_the_atoms_only_one_name_has():
    d = DictionaryScope(STROOP, {"incongruent": frozenset({"congruency:incongruent", "stimulus:words"}),
                                 "congruent": frozenset({"congruency:congruent", "stimulus:words"})})
    items, _ = scan("lit1", units("Incongruent versus congruent trials elicited conflict."), {"stroop": d}, OTHERS,
                    TERMS, TFIRST)
    # the shared stimulus atom is left out: a (stem, compared) key
    assert [(it["key"], it["A"], it["B"]) for it in items] == [
        ((STROOP, frozenset({"congruency:congruent"}), frozenset({"congruency:incongruent"})), "congruent", "incongruent")]


def test_dictionary_scope_needs_atoms_on_both_sides():
    # "faces" is a subset of "fearful faces": nothing only faces has, so no comparison
    d = DictionaryScope(frozenset({"face_perception"}), {"fearful faces": frozenset({"stimulus:face", "emotion:fear"}),
                                                       "faces": frozenset({"stimulus:face"})})
    assert d.comparisons({"fearful faces": "fearful faces", "faces": "faces"}) == []


def test_dictionary_keeps_names_one_atom_set_dominates():
    rows = [("stroop", "p1", "incongruent", frozenset({"congruency:incongruent"})),
            ("stroop", "p2", "incongruent", frozenset({"congruency:incongruent"})),
            ("stroop", "p3", "incongruent", frozenset({"congruency:conflict"})),
            ("stroop", "p1", "neutral", frozenset({"valence:neutral"})),          # 1 of 2: no majority
            ("stroop", "p2", "neutral", frozenset({"congruency:neutral"})),
            ("stroop", "p1", "xyz", frozenset({"a:b"})),                          # one paper only
            ("stroop", "p1", "xyz", frozenset({"a:b"}))]
    assert dictionary(rows, 0.5, 2) == {"stroop": {"incongruent": frozenset({"congruency:incongruent"})}}
    assert dictionary(rows, 0.5, 1)["stroop"]["xyz"] == frozenset({"a:b"})


def test_keys_round_trip_through_json_and_reverse_swaps_the_sides():
    assert key_from_json(key_to_json(KEY)) == KEY
    assert reverse(KEY) == (STROOP, KEY[2], KEY[1], frozenset())


def item(article, label_key=KEY):
    return {"id": article, "article": article, "key": label_key, "constructs": ["conflict"],
            "construct_ids": {"conflict": ["c:conflict"]}}


def test_credits_follow_the_stance_label():
    stance = {"a1": {"conflict": {"label": "A", "p": 0.95}}, "a2": {"conflict": {"label": "B", "p": 0.9}},
              "a3": {"conflict": {"label": "none", "p": 0.99}}}
    got = credits([item("a1"), item("a2"), item("a3")], stance, {"a1": "paper1"})
    assert got == [Credit(KEY, "c:conflict", "a1", "paper1", 0.95, False),
                   Credit(reverse(KEY), "c:conflict", "a2", None, 0.9, True)]


def test_claims_level_needs_articles_above_the_threshold_one_more_when_reversed():
    cs = [Credit(KEY, "c:conflict", f"a{i}", f"p{i}", p, False) for i, p in enumerate((0.95, 0.9, 0.5))]
    cs += [Credit(KEY, "c:interference", f"b{i}", f"q{i}", 0.99, True) for i in range(2)]
    level = claims_level(cs, p_min=0.9, min_articles=2, top=None)
    # conflict: a0, a1 at 0.9 or above (a2 is not): 2 articles; interference: 2 articles, all reversed, needs 3
    assert level(KEY, frozenset(), False) == frozenset({"c:conflict"})
    assert level(KEY, frozenset({"p0"}), False) == frozenset()        # one article left
    assert claims_level(cs, 0.9, 1, None)(KEY, frozenset(), False) == frozenset({"c:conflict", "c:interference"})
    assert claims_level(cs, 0.9, 1, 1)(KEY, frozenset(), False) == frozenset({"c:conflict"})   # 2 articles before 2: ties by name
    assert level(reverse(KEY), frozenset(), False) is None            # no credit at all
    assert level(KEY, frozenset({"p0", "p1", "p2", "q0", "q1"}), False) is None
