"""Construct claims about a comparison's conditions, from every sentence of a paper (docs/V4_CONTRASTS.md §5).

A paper is searched only for its own tasks' conditions (`Scope`), so "congruent" in a Simon paper is never a Stroop
condition:
- a paper with a record (`RecordScope`): the conditions its record analyses compare, by the names Neurostore's
  features give each side (`contrast_positive`, `contrast_negative`: cell labels and condition names). A sentence
  naming a condition of each side names that analysis's identity, held context included; naming one side names it too.
- a literature paper (`DictionaryScope`): its target tasks' condition names from the per-stem dictionary (`dictionary`:
  name -> atoms, read from the records). Two named conditions give the atoms only one of them has: a `(stem, compared)`
  key, with no held context.

A sentence counts when it names a condition and a construct term outside the condition names, or when it starts with
"this effect / difference / contrast ..." and names a construct, read with the sentence before it naming the
conditions. A one-word condition name counts only before a condition noun ("incongruent trials") or beside a condition
it is compared with ("congruent and incongruent"), and an everyday word (AMBIG) only before a condition noun. A
sentence naming another task is skipped; a construct term sharing a word with the task's name or its conditions, or
one that is methods vocabulary, is dropped.

Each (sentence, comparison) is an item in the stance model's shape (legacy/contrast_hub/ft_stance.py: `A`, `B`,
`before`, `text`, `constructs`), with A the key's positive side. The stance model labels each construct A (credited to
the key), B (credited to the key reversed), or neither. `claims_level` pools the credits across articles.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

from .pooling import Constructs, Level

SECTIONS = frozenset({"results", "methods", "discussion", "introduction", "abstract"})
MAX_COND, MAX_TERM, MAX_CONSTRUCTS, MAX_KEYS = 4, 6, 4, 2
COND_NOUNS = frozenset(
    "trial trials condition conditions stimuli stimulus items item block blocks words pictures images faces cues cue "
    "targets distractors sentences scenes events responses outcomes feedback runs".split())
ANAPHOR = re.compile(r"^\s*(?:this|these|such|that|the(?: observed| present| same)?)\s+(?:\w+\s+)?"
                     r"(?:effect|difference|contrast|comparison)s?\b", re.I)
AMBIG = frozenset(
    "high low fast slow consistent inconsistent same different positive negative neutral emotional social individual "
    "auditory visual word words conflict large small short long early late new old first second correct incorrect easy "
    "hard other self control target standard".split())
METHOD_TERMS = frozenset(
    "manipulation manipulations resources resource knowledge representation representations selection performance "
    "processing cognition behavior behaviour feedback".split())
STOP = frozenset("of and or the a an in on for to with by from as at is are was were be than that this these which".split())
TABLE = re.compile(r"\t|(?:\d[\d.,()±%-]*\s+){4,}")
CREDIT = ("A", "B")


def fold(s: str) -> str:
    return re.sub(r"[^a-z0-9+]+", " ", str(s).lower()).strip()


def term_ok(term: str) -> bool:
    """a construct term the search looks for: 4+ characters, up to MAX_TERM words, not starting or ending on a stop word"""
    w = term.split()
    return bool(term) and len(term) >= 4 and len(w) <= MAX_TERM and w[0] not in STOP and w[-1] not in STOP


def name_ok(name: str, terms: Mapping[str, Constructs]) -> bool:
    """a condition name the search looks for: 3+ characters, up to MAX_COND words, not itself a construct term"""
    return len(name) >= 3 and len(name.split()) <= MAX_COND and name not in terms and not name.isdigit()


def side_names(side: Optional[str], terms: Mapping[str, Constructs]) -> frozenset[str]:
    """the condition names the search looks for on a side Neurostore's features name (`contrast_positive`, "a | b")"""
    return frozenset(n for n in (fold(x) for x in (side or "").split(" | ")) if name_ok(n, terms))


def words(names: Iterable[str]) -> set[str]:
    """the folded words of names or atoms (`axis:value_x` as "axis value x")"""
    return {w for a in names for w in fold(a.replace(":", " ").replace("_", " ")).split()}


def find(words: Sequence[str], dic: Mapping[str, object], first: set[str], maxn: int) -> list[tuple[int, int, str]]:
    """longest matches, left to right: [(start, end, key)]"""
    out, i = [], 0
    while i < len(words):
        hit = None
        if words[i] in first:
            for n in range(min(maxn, len(words) - i), 0, -1):
                k = " ".join(words[i:i + n])
                if k in dic:
                    hit = (i, i + n, k)
                    break
        if hit:
            out.append(hit)
            i = hit[1]
        else:
            i += 1
    return out


@dataclass(frozen=True)
class Comparison:
    key: tuple
    a: str            # the key's positive side, as the sentence or the record names it
    b: str
    kind: str         # "pair" (both sides named) or "single"


class Scope:
    """the conditions one task of one paper is searched for"""
    names: dict[str, frozenset[str]]    # folded name -> the conditions it names
    block: frozenset[str]               # words a construct term may not share

    @property
    def first(self) -> set[str]:
        return {n.split()[0] for n in self.names}

    def partners(self, a: str, b: str) -> bool:
        """whether conditions a and b are compared with each other"""
        raise NotImplementedError

    def comparisons(self, named: Mapping[str, str]) -> list[Comparison]:
        """the comparisons a sentence names, from its conditions (condition -> the name used)"""
        raise NotImplementedError


@dataclass
class RecordScope(Scope):
    """one paper's record analyses of one task: (identity key, positive side names, negative side names)"""
    sides: Sequence[tuple[tuple, frozenset[str], frozenset[str]]]
    block: frozenset[str] = frozenset()
    names: dict[str, frozenset[str]] = field(init=False)

    def __post_init__(self) -> None:
        self.names = {n: frozenset({n}) for _, pos, neg in self.sides for n in pos | neg}
        self._partner = {(a, b) for _, pos, neg in self.sides for a in pos for b in neg}
        self._partner |= {(b, a) for a, b in self._partner}

    def partners(self, a: str, b: str) -> bool:
        return (a, b) in self._partner

    def comparisons(self, named: Mapping[str, str]) -> list[Comparison]:
        pair: dict[tuple, Comparison] = {}
        single: dict[tuple, Comparison] = {}
        for key, pos, neg in self.sides:
            p, n = [named[c] for c in sorted(pos) if c in named], [named[c] for c in sorted(neg) if c in named]
            if p and n:
                pair.setdefault(key, Comparison(key, p[0], n[0], "pair"))
            elif p or n:
                single.setdefault(key, Comparison(key, p[0] if p else max(sorted(pos), key=len),
                                                  n[0] if n else max(sorted(neg), key=len), "single"))
        chosen = pair or single
        # a comparison and its reverse are one question to the stance model, which credits either direction
        kept = [c for k, c in chosen.items() if reverse(k) not in chosen or list(chosen).index(k) < list(chosen).index(reverse(k))]
        return kept[:MAX_KEYS]


@dataclass
class DictionaryScope(Scope):
    """a literature paper's target task: its stem's condition names and their atoms"""
    task: frozenset[str]
    atoms: Mapping[str, frozenset[str]]       # folded name -> atoms
    block: frozenset[str] = frozenset()
    names: dict[str, frozenset[str]] = field(init=False)

    def __post_init__(self) -> None:
        self.names = {n: frozenset({n}) for n in self.atoms}
        self._axes = {n: {a.split(":", 1)[0] for a in at} for n, at in self.atoms.items()}

    def partners(self, a: str, b: str) -> bool:
        return self.atoms[a] != self.atoms[b] and bool(self._axes[a] & self._axes[b])

    def comparisons(self, named: Mapping[str, str]) -> list[Comparison]:
        out: dict[tuple, Comparison] = {}
        names = sorted(named)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                pos, neg = self.atoms[x] - self.atoms[y], self.atoms[y] - self.atoms[x]
                if pos and neg:
                    out.setdefault((self.task, pos, neg), Comparison((self.task, pos, neg), named[x], named[y], "pair"))
        return list(out.values())[:MAX_KEYS]


def conditions(words: Sequence[str], scope: Scope) -> list[tuple[int, int, str]]:
    """the condition names a sentence uses, by the one-word rules"""
    ms = find(words, scope.names, scope.first, MAX_COND)
    named = [k for _, _, k in ms]
    keep = []
    for s, e, k in ms:
        noun = e < len(words) and words[e] in COND_NOUNS
        beside = any(scope.partners(k, o) for o in named if o != k)
        if e - s == 1 and not noun and (k in AMBIG or not beside):
            continue
        keep.append((s, e, k))
    return keep


def construct_terms(words: Sequence[str], used: Sequence[tuple[int, int]], terms: Mapping[str, Constructs],
                    first: set[str], block: frozenset[str]) -> dict[str, Constructs]:
    out = {}
    for s, e, k in find(words, terms, first, MAX_TERM):
        if any(s < ue and us < e for us, ue in used):
            continue
        if set(k.split()) & block or k in METHOD_TERMS:
            continue
        out[k] = terms[k]
    return out


def scan(article: str, units: Sequence[Mapping], scopes: Mapping[str, Scope], others: Mapping[str, re.Pattern],
         terms: Mapping[str, Constructs], tfirst: set[str]) -> tuple[list[dict], collections.Counter]:
    """stance items for one paper: units are its sentences ({"i", "text", "section"}); scopes its tasks' conditions,
    by task stems (comma-joined); others the name patterns of every stem, of which those not searched for skip a
    sentence; tfirst the first words of the terms"""
    own = {stem for k in scopes for stem in k.split(",")}
    n: collections.Counter = collections.Counter()
    units = [u for u in units if u.get("section") in SECTIONS and not TABLE.search(u["text"])]
    out, seen = [], set()
    for j, u in enumerate(units):
        n["sentences"] += 1
        words = fold(u["text"]).split()
        for task, scope in scopes.items():
            ms, text, before, kind = conditions(words, scope), u["text"], units[j - 1]["text"] if j else "", None
            if ms:
                cs = construct_terms(words, [(s, e) for s, e, _ in ms], terms, tfirst, scope.block)
            elif j and ANAPHOR.match(u["text"]):
                ms = conditions(fold(units[j - 1]["text"]).split(), scope)
                cs = construct_terms(words, [], terms, tfirst, scope.block) if ms else {}
                text, before, kind = units[j - 1]["text"] + " " + u["text"], units[j - 2]["text"] if j > 1 else "", "anaphor"
            else:
                continue
            if not ms or not cs:
                continue
            if any(rx.search(text) for o, rx in others.items() if o not in own):
                n["other task"] += 1
                continue
            named = {}
            for _, _, k in ms:
                for c in scope.names[k]:
                    named.setdefault(c, k)
            for comp in scope.comparisons(named):
                if (u.get("i", j), comp.key) in seen:
                    continue
                seen.add((u.get("i", j), comp.key))
                constructs = dict(list(cs.items())[:MAX_CONSTRUCTS])
                out.append({"id": f"{article}:{u.get('i', j)}|{len(out)}", "article": article, "i": u.get("i", j),
                            "task": task, "key": comp.key, "kind": kind or comp.kind, "A": comp.a, "B": comp.b,
                            "before": before[-300:], "text": text, "constructs": list(constructs),
                            "construct_ids": {t: sorted(c) for t, c in constructs.items()}})
                n[f"items: {kind or comp.kind}"] += 1
    return out, n


def dictionary(conditions: Iterable[tuple[str, str, str, frozenset[str]]], dominance: float,
               min_papers: int) -> dict[str, dict[str, frozenset[str]]]:
    """per stem, the condition names one atom set dominates: (stem, paper, folded name, atoms) per record condition;
    a name is kept when its most common atom set has more than `dominance` of its uses and it is used in at least
    `min_papers` papers"""
    uses: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    papers: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for stem, paper, name, atoms in conditions:
        if atoms:
            uses[stem, name][atoms] += 1
            papers[stem, name].add(paper)
    out: dict[str, dict[str, frozenset[str]]] = collections.defaultdict(dict)
    for (stem, name), c in uses.items():
        atoms, k = c.most_common(1)[0]
        if k / sum(c.values()) > dominance and len(papers[stem, name]) >= min_papers:
            out[stem][name] = atoms
    return dict(out)


def reverse(key: tuple) -> tuple:
    """the key with its sides swapped: (task, positive, negative, ...) -> (task, negative, positive, ...)"""
    return (key[0], key[2], key[1], *key[3:])


@dataclass(frozen=True)
class Credit:
    """the stance model credited `construct` to `key` (already reversed for a B label) in a sentence of `article`"""
    key: tuple
    construct: str
    article: str
    paper: Optional[str]     # the article's Neurostore paper, when it has one: left out with it
    p: float
    reversed: bool


def credits(items: Iterable[Mapping], stance: Mapping[str, Mapping[str, Mapping]],
            paper_of: Mapping[str, str]) -> list[Credit]:
    """A and B labels as credits, to the nodes the item gives each construct term"""
    out = []
    for it in items:
        for term in it["constructs"]:
            s = stance.get(it["id"], {}).get(term)
            if s is None or s["label"] not in CREDIT:
                continue
            rev = s["label"] == "B"
            key = reverse(it["key"]) if rev else it["key"]
            for c in it["construct_ids"][term]:
                out.append(Credit(key, c, it["article"], paper_of.get(it["article"]), s["p"], rev))
    return out


def claims_level(found: Iterable[Credit], p_min: float, min_articles: int, top: Optional[int],
                 key_of=lambda key: key) -> Level:
    """the constructs credited to an identity's key (`key_of(identity key)`) at p >= p_min in at least `min_articles`
    articles, one more when credited to the reversed comparison, the `top` most credited (all when None), leaving out
    the papers asked"""
    by: dict[tuple, dict[str, list[Credit]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in found:
        if c.p >= p_min:
            by[c.key][c.construct].append(c)

    def predict(key: tuple, exclude: frozenset, held_out: bool = False) -> Optional[Constructs]:
        k = key_of(key)
        if k not in by:
            return None
        ranked = []
        for construct, cs in by[k].items():
            kept = [c for c in cs if c.paper not in exclude]
            articles = {c.article for c in kept}
            need = min_articles + (1 if all(c.reversed for c in kept) else 0)
            if kept and len(articles) >= need:
                ranked.append((-len(articles), construct))
        if not ranked and not any(c.paper not in exclude for cs in by[k].values() for c in cs):
            return None
        return frozenset(c for _, c in sorted(ranked)[:top])
    return predict


def key_to_json(key: tuple) -> list:
    return [sorted(part) for part in key]


def key_from_json(value: Sequence[Sequence[str]]) -> tuple:
    return tuple(frozenset(part) for part in value)
