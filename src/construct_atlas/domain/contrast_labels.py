"""Labels for the contrast-to-construct model: which constructs a contrast identity isolates, judged by a labeller
reading the identity's context (`contrast-context`).

Sample (`allocate`, `draw`): identities stratified by task family and text coverage. Families get a square-root share
of SAMPLE_SIZE with at least MIN_PER_FAMILY each; within a family, coverages get COVERAGE_SHARE, which oversamples the
record-only and no-text identities; no paper is shown in more than PER_PAPER identities. A check set of CHECK_SIZE,
by family alone (at least MIN_PER_FAMILY_CHECK each), is drawn from identities whose analyses carry contrast-level
constructs, to measure the labels against them. Items are split by paper (`splits`): papers shown together share a
split.

The labeller reads the full text (`contrast-context`'s `full`) of up to SHOWN analyses of the identity, from different
papers (`shown`), and judges candidates (`candidates`): the task's constructs, the concepts one kind-of step above and
below them, the constructs its claim sentences name, the constructs the literature claims credit to its comparison,
and NEGATIVES constructs of other tasks in its family (of any task when the family has too few) unrelated to every
other candidate (`candidates` caps the children and the credited constructs).

Each candidate gets a verdict (VERDICTS) with a short quote from the context; the labeller may propose constructs no
candidate names (`check` reads a reply against its item). Proposals are mapped onto existing nodes: by name
(`map_proposal`), else by a reader choosing among the nodes with the most similar names (`shortlist`, `map_prompt`).
`agreement` scores labels against carried constructs.
"""
from __future__ import annotations

import collections
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .claims import STOP, fold
from .corpus import is_concept
from .hierarchy import Parents, reaches

SAMPLE_SIZE, CHECK_SIZE = 2000, 150
MIN_PER_FAMILY, MIN_PER_FAMILY_CHECK = 20, 3
#: within a family; record-only and no-text identities are about 11% and 5% of all
COVERAGE_SHARE = {"sentences": 0.6, "record only": 0.25, "no text": 0.15}
COVERAGES = tuple(COVERAGE_SHARE)
PER_PAPER, SHOWN, NEGATIVES = 2, 3, 2
#: a broad task construct has dozens of children, and a common comparison ("incongruent > congruent") is credited
#: with dozens of constructs across the literature: the labeller judges the CHILDREN children per task construct and
#: the CREDITED constructs with the most papers or articles
CHILDREN, CREDITED = 2, 5
SPLITS = (("train", 0.8), ("val", 0.9), ("test", 1.0))     # cumulative
MIXED = "mixed"
VERDICTS = ("fits", "too broad", "too narrow", "no")
SOURCE_ORDER = ("task", "parent", "child", "claim sentence", "claims credit", "negative")
DEFINITION_WORDS = 40
PROMPT_VERSION = 1
#: proposals are mapped MAP_BATCH at a time, each against its MAP_SHORTLIST nearest node names
MAP_SHORTLIST, MAP_BATCH = 15, 25
MATCHES = ("same", "broader", "none")
TASK_CONSTRUCTS_LINE = "Task constructs: "


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def identity_id(key: Sequence[Sequence[str]]) -> str:
    """a stable id for a pool key ([task, positive, negative, held])"""
    return digest(*("|".join(part) for part in key))[:16]


def stratum(family: str) -> str:
    """the sampling family: an identity spanning several families is "mixed\""""
    return MIXED if "," in family else family


def apportion(weights: Mapping[str, float], low: Mapping[str, int], high: Mapping[str, int], total: int) -> dict[str, int]:
    """integers between low and high, summing to total (or to sum(high) when that is less), proportional to the
    weights where the bounds allow: a common scale found by bisection, then the largest remainders"""
    total = min(total, sum(high.values()))
    lo = {k: min(low.get(k, 0), high[k]) for k in high}

    def at(scale: float) -> dict[str, float]:
        return {k: min(high[k], max(lo[k], scale * weights[k])) for k in high}
    a, b = 0.0, float(total) / max(min((w for w in weights.values() if w > 0), default=1.0), 1e-9) + 1.0
    for _ in range(200):
        mid = (a + b) / 2
        a, b = (mid, b) if sum(at(mid).values()) < total else (a, mid)
    share = at(b)
    out = {k: math.floor(v) for k, v in share.items()}
    for k in sorted(share, key=lambda k: (-(share[k] - out[k]), k)):
        if sum(out.values()) >= total:
            break
        if out[k] < high[k]:
            out[k] += 1
    return out


def allocate(sizes: Mapping[str, int], total: int, minimum: int) -> dict[str, int]:
    """identities per family: a square-root share of total, at least `minimum` (all of a smaller family)"""
    return apportion({f: math.sqrt(n) for f, n in sizes.items()}, {f: minimum for f in sizes}, dict(sizes), total)


def coverage_quota(available: Mapping[str, int], n: int) -> dict[str, int]:
    """a family's n identities by coverage: COVERAGE_SHARE, the shortfall of a scarce coverage moved to the others"""
    return apportion(COVERAGE_SHARE, {}, {c: available.get(c, 0) for c in COVERAGES}, n)


def shown(analyses: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """up to SHOWN analyses of an identity, each from a different paper: the best covered (most sentences) first"""
    ranked = sorted(analyses, key=lambda a: (COVERAGES.index(a["coverage"]), -len(a["sentences"]),
                                             digest(a["analysis"])))
    out, papers = [], set()
    for a in ranked:
        if a["paper"] not in papers:
            out.append(a)
            papers.add(a["paper"])
        if len(out) == SHOWN:
            break
    return out


def draw(identities: Sequence[Mapping[str, Any]], size: int, minimum: int, by_coverage: bool,
         used: collections.Counter, seed: str) -> list[Mapping[str, Any]]:
    """identities stratified by family (square-root shares) and, when `by_coverage`, by coverage (COVERAGE_SHARE), in
    a seeded order; an identity is skipped when a paper it shows is already shown PER_PAPER times (`used`, updated),
    and a family's shortfall is filled from its other identities"""
    families: dict[str, list] = collections.defaultdict(list)
    for x in identities:
        families[stratum(x["family"])].append(x)
    quota = allocate({f: len(xs) for f, xs in families.items()}, size, minimum)
    out: list[Mapping[str, Any]] = []
    for family in sorted(families):
        xs = sorted(families[family], key=lambda x: digest(seed, identity_id(x["key"])))
        taken: dict[str, Mapping[str, Any]] = {}
        if by_coverage:
            cov = coverage_quota(collections.Counter(x["coverage"] for x in xs), quota[family])
            for c in COVERAGES:
                _take([x for x in xs if x["coverage"] == c], cov[c], taken, used)
        _take(xs, quota[family] - len(taken), taken, used)
        out += taken.values()
    return out


def _take(pool: Sequence[Mapping[str, Any]], n: int, taken: dict[str, Mapping[str, Any]],
          used: collections.Counter) -> None:
    """up to n identities of the pool, in order, not yet taken and showing no paper shown PER_PAPER times"""
    k = 0
    for x in pool:
        if k >= n:
            return
        papers = {a["paper"] for a in shown(x["analyses"])}
        if identity_id(x["key"]) in taken or any(used[p] >= PER_PAPER for p in papers):
            continue
        used.update(papers)
        taken[identity_id(x["key"])] = x
        k += 1


def splits(items: Mapping[str, Sequence[str]], seed: str) -> dict[str, str]:
    """item -> split, from the papers each item shows: items sharing a paper (directly or through others) share a
    split, drawn for the group's first paper"""
    root: dict[str, str] = {}

    def find(p: str) -> str:
        while root.setdefault(p, p) != p:
            root[p] = root[root[p]]
            p = root[p]
        return p
    for papers in items.values():
        ps = sorted(papers)
        for p in ps[1:]:
            a, b = find(ps[0]), find(p)
            if a != b:
                root[max(a, b)] = min(a, b)
    out = {}
    for item, papers in items.items():
        u = int(digest(seed, find(min(papers)))[:8], 16) / 16 ** 8
        out[item] = next(name for name, upto in SPLITS if u < upto)
    return out


@dataclass(frozen=True)
class Candidate:
    node: str
    name: str
    definition: str
    sources: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"node": self.node, "name": self.name, "definition": self.definition, "sources": list(self.sources)}


def _related(a: str, b: str, parents: Parents) -> bool:
    return reaches(parents, a, b) or reaches(parents, b, a)


def candidates(tasks: Sequence[str], parents: Parents, children: Mapping[str, Sequence[str]],
               papers: Mapping[str, int], claim_nodes: Iterable[str], credited: Mapping[str, int],
               negatives_from: Sequence[Iterable[str]], name: Callable[[str], str],
               definition: Callable[[str], str], seed: str) -> list[Candidate]:
    """the constructs a labeller judges for an identity of these tasks, with where each came from (SOURCE_ORDER):
    every task construct and its kind-of parents; its CHILDREN kind-of children with the most papers (`papers`); the
    claim sentences' constructs; the CREDITED constructs credited in the most articles (`credited`: construct ->
    articles); NEGATIVES constructs unrelated (no kind-of path either way) to every other candidate, from the first
    of `negatives_from` that has them (the family's tasks' constructs, then every task's: some families have one
    task). Nodes outside the corpus are dropped."""
    found: dict[str, set[str]] = collections.defaultdict(set)
    task = {p for t in tasks for p in parents.get(t, ()) if is_concept(p)}
    for c in task:
        found[c].add("task")
        for p in parents.get(c, ()):
            if is_concept(p):
                found[p].add("parent")
        below = sorted((k for k in children.get(c, ()) if is_concept(k)), key=lambda k: (-papers.get(k, 0), k))
        for k in below[:CHILDREN]:
            found[k].add("child")
    for c in claim_nodes:
        found[c].add("claim sentence")
    for c in sorted((c for c in credited if c in parents), key=lambda c: (-credited[c], c))[:CREDITED]:
        found[c].add("claims credit")
    found = {c: s for c, s in found.items() if c in parents}
    related = list(found)
    for pool in negatives_from:
        ranked = sorted({c for c in pool if c in parents and c not in found
                         and not any(_related(c, x, parents) for x in related)}, key=lambda c: digest(seed, c))
        for c in ranked[:NEGATIVES - sum(v == {"negative"} for v in found.values())]:
            found[c] = {"negative"}
    out = [Candidate(c, name(c), definition(c), tuple(s for s in SOURCE_ORDER if s in v)) for c, v in found.items()]
    return sorted(out, key=lambda x: (fold(x.name), x.node))


def short(text: str, words: int = DEFINITION_WORDS) -> str:
    w = (text or "").split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def labeller_text(full: str) -> str:
    """an analysis's full context without its task-constructs line: the candidates are judged, not given"""
    return "\n".join(line for line in full.split("\n") if not line.startswith(TASK_CONSTRUCTS_LINE))


SYSTEM = """You label neuroimaging contrasts with the cognitive constructs they isolate.

A contrast "A > B" compares conditions of one task. It isolates what A engages more than B: the process left after
subtracting B. It does not isolate what both conditions share, even if the task as a whole is famous for it. Example: in
an n-back task, "2-back > 0-back" isolates working memory (maintenance and updating), not visual perception, which both
conditions engage; "0-back > fixation" isolates visual processing and simple responding, not working memory.

You get one contrast identity: the same comparison of conditions within one task, as reported by up to three papers.
For each paper you see what its record says of the analysis (task, the conditions compared, what is held fixed, the
analysis name and description, the conditions' descriptions) and the paper's own sentences about it, when there are any.
The papers report the same comparison; read them together.

Judge every candidate construct, by itself, against the contrast:
- "fits": the contrast isolates this construct, at about this level of specificity.
- "too broad": the contrast isolates a more specific part or kind of this construct (correct direction, but this
  candidate is a broader umbrella than what the comparison singles out).
- "too narrow": the contrast isolates something broader than this candidate, and this candidate is only one part or
  kind of it, or a specific reading the conditions do not pin down.
- "no": the contrast does not isolate it: both conditions engage it about equally, it is the reverse direction (B > A),
  or it is unrelated.
Judge from the conditions and the paper's sentences, not from the candidate list: candidates come from the task's usual
constructs, their neighbours in a hierarchy, and some unrelated ones, so several or none may fit. A paper's sentence
saying what the contrast measures is strong evidence; the task's general purpose is weak evidence.

For every candidate give "evidence": a short quote (at most 25 words) copied exactly, character for character, from the
context: the words that support your verdict (the conditions compared, or the paper's statement). Do not paraphrase in
the quote and do not quote the candidate list.

Then "proposals": up to three constructs the contrast isolates that no candidate names at the right level (for example
when every candidate is too broad, too narrow or no). Use the usual name of a cognitive construct (as in the Cognitive
Atlas), not a description of the conditions, each with its quote. Leave it empty when a candidate fits and nothing is
missing. "none_of_these" is true exactly when no candidate fits; then give at least one proposal."""


def prompt(item: Mapping[str, Any]) -> str:
    """the labeller's user turn for a sample item"""
    papers = len({a["paper"] for a in item["analyses"]})
    out = [f"Contrast identity: {len(item['analyses'])} analysis(es) from {papers} paper(s).", ""]
    for k, a in enumerate(item["analyses"], 1):
        out += [f"=== Analysis {k} ===", labeller_text(a["text"]), ""]
    out.append("=== Candidate constructs ===")
    for k, c in enumerate(item["candidates"], 1):
        out.append(f"K{k}. {c['name']}" + (f": {c['definition']}" if c["definition"] else ""))
    return "\n".join(out)


def schema(n: int) -> dict[str, Any]:
    """the reply: one verdict per candidate (K1..Kn), proposals, and whether none fits"""
    quote = {"type": "string"}
    return {"type": "object", "additionalProperties": False, "required": ["candidates", "proposals", "none_of_these"],
            "properties": {
                "candidates": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["id", "verdict", "evidence"],
                    "properties": {"id": {"type": "string", "enum": [f"K{k}" for k in range(1, n + 1)]},
                                   "verdict": {"type": "string", "enum": list(VERDICTS)}, "evidence": quote}}},
                "proposals": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["construct", "evidence"],
                    "properties": {"construct": {"type": "string"}, "evidence": quote}}},
                "none_of_these": {"type": "boolean"}}}


_SPACE = re.compile(r"\s+")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text.translate(_QUOTES)).strip().lower()


def quoted(evidence: str, context: str) -> bool:
    """whether a quote is copied from the context: each piece between ellipses found in it, spacing, case and curly
    quotes aside"""
    pieces = [_norm(p).strip(" \"'") for p in re.split(r"\.\.\.|…", evidence)]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(p in _norm(context) for p in pieces)


def check(item: Mapping[str, Any], reply: Mapping[str, Any]) -> dict[str, Any]:
    """a reply read against its item: the candidates it answered (each once), the quotes not in the context, and
    whether none_of_these and the proposals agree with the verdicts"""
    n = len(item["candidates"])
    ids = [c["id"] for c in reply.get("candidates", [])]
    want = [f"K{k}" for k in range(1, n + 1)]
    context = "\n".join(labeller_text(a["text"]) for a in item["analyses"])
    fits = any(c["verdict"] == "fits" for c in reply.get("candidates", []))
    return {"complete": sorted(ids) == sorted(want) and len(set(ids)) == len(ids),
            "missing": [k for k in want if k not in ids], "repeated": sorted({k for k in ids if ids.count(k) > 1}),
            "quotes not found": sum(not quoted(c["evidence"], context) for c in reply.get("candidates", []))
                                + sum(not quoted(p["evidence"], context) for p in reply.get("proposals", [])),
            "none_of_these consistent": bool(reply.get("none_of_these")) == (not fits),
            "proposal when none fits": fits or bool(reply.get("proposals"))}


def pairs(item: Mapping[str, Any], reply: Mapping[str, Any]) -> list[dict[str, Any]]:
    """one row per candidate: its node, sources, verdict and quote (and whether the quote is in the context)"""
    context = "\n".join(labeller_text(a["text"]) for a in item["analyses"])
    by_id = {c["id"]: c for c in reply["candidates"]}
    out = []
    for k, c in enumerate(item["candidates"], 1):
        r = by_id[f"K{k}"]
        out.append({"item": item["item"], "node": c["node"], "sources": c["sources"], "verdict": r["verdict"],
                    "evidence": r["evidence"], "quoted": quoted(r["evidence"], context)})
    return out


def map_proposal(name: str, nodes: Mapping[str, str], terms: Mapping[str, Sequence[str]]) -> Optional[str]:
    """the node a proposal names outright: a node's name (folded, a final plural "s" aside) or a construct term naming
    one node; None when none does"""
    k = fold(name)
    for key in (k, k[:-1] if k.endswith("s") else k + "s"):
        if key in nodes:
            return nodes[key]
        hits = set(terms.get(key, ()))
        if len(hits) == 1:
            return hits.pop()
    return None


def _stems(text: str) -> set[str]:
    return {w[:5] for w in fold(text).split() if len(w) >= 3 and w not in STOP}


def shortlist(proposal: str, names: Mapping[str, str], n: int = MAP_SHORTLIST) -> list[str]:
    """the n nodes whose names share the most word stems (first five letters) with the proposal, by overlap"""
    p = _stems(proposal)
    scored = [(-len(p & _stems(v)) / len(p | _stems(v)), fold(v), k) for k, v in names.items() if p & _stems(v)]
    return [k for *_, k in sorted(scored)[:n]]


MAP_SYSTEM = """You map construct names a labeller proposed onto an existing hierarchy of cognitive constructs.

For each proposal you get the quote it was proposed from and a short list of existing constructs with similar words.
Answer with one of the listed ids, or none:
- "same": the listed construct is this construct (a synonym, a spelling or plural variant, the same thing named a
  little differently, or the same construct with its task or stimulus spelled out, e.g. "phonemic verbal fluency" is
  "verbal fluency").
- "broader": no listed construct is this one, but the listed one is the closest construct that contains it.
- "none": no listed construct is this one or contains it.
Then "new": true only when the proposal names a recognised cognitive construct in its own right (one a cognitive
ontology such as the Cognitive Atlas would list) that the hierarchy lacks; false when it is a variant, a task-specific
description, or a property of the stimuli rather than a construct."""


def map_prompt(batch: Sequence[Mapping[str, Any]]) -> str:
    """the mapping turn: each proposal ({"proposal", "evidence", "shortlist": [{"node", "name", "definition"}]})"""
    out = []
    for k, p in enumerate(batch, 1):
        out.append(f'P{k}. "{p["proposal"]}" (from: "{p["evidence"]}")')
        for j, c in enumerate(p["shortlist"], 1):
            out.append(f"   N{j}. {c['name']}" + (f": {c['definition']}" if c["definition"] else ""))
        out.append("")
    return "\n".join(out)


def map_schema(n: int) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": ["mappings"], "properties": {
        "mappings": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "node", "match", "new"],
            "properties": {"id": {"type": "string", "enum": [f"P{k}" for k in range(1, n + 1)]},
                           "node": {"type": "string", "description": "a listed id (N1, N2, ...) or none"},
                           "match": {"type": "string", "enum": list(MATCHES)}, "new": {"type": "boolean"}}}}}}


def read_mapping(batch: Sequence[Mapping[str, Any]], reply: Mapping[str, Any]) -> Optional[list[dict[str, Any]]]:
    """each proposal's node, match and new flag from a mapping reply; None when the reply misses a proposal or names
    an id not on its list (or one with "none")"""
    by = {m["id"]: m for m in reply.get("mappings", [])}
    out = []
    for k, p in enumerate(batch, 1):
        m = by.get(f"P{k}")
        if m is None:
            return None
        ids = {f"N{j}": c["node"] for j, c in enumerate(p["shortlist"], 1)}
        node = ids.get(m["node"])
        if (m["match"] == "none") != (node is None):
            return None
        out.append({"proposal": p["proposal"], "node": node, "match": m["match"], "new": m["new"], "by": "model"})
    return out


def agreement(items: Iterable[tuple[Mapping[str, Any], Sequence[Mapping[str, Any]], Iterable[str]]],
              parents: Parents) -> dict[str, Any]:
    """labels against carried constructs (item["gold"]): per (item, candidate) pair, how many gold constructs were
    candidates; of those, the share labelled fits (recall), and of the fits, the share gold (precision), strictly and
    with a fit to a gold construct's kind-of parent or child counted; the gold constructs the labeller proposed (its
    proposals mapped onto nodes); the same for taking every task construct"""
    n: collections.Counter = collections.Counter()
    for item, rows, proposed in items:
        gold, proposed = set(item["gold"]), set(proposed)
        nodes = {r["node"] for r in rows}
        n["items"] += 1
        n["gold"] += len(gold)
        n["gold among candidates"] += len(gold & nodes)
        n["gold proposed"] += len((gold - nodes) & proposed)
        hit = False
        for r in rows:
            near = r["node"] in gold or any(_related(r["node"], g, parents) for g in gold)
            fit, task = r["verdict"] == "fits", "task" in r["sources"]
            hit |= fit and near
            n["fits"] += fit
            n["fits gold"] += fit and r["node"] in gold
            n["fits near gold"] += fit and near
            n["gold not no"] += r["node"] in gold and r["verdict"] != "no"
            n["task"] += task
            n["task gold"] += task and r["node"] in gold
            n[f"verdict: {r['verdict']}"] += 1
            if "negative" in r["sources"]:
                n["negatives"] += 1
                n["negatives fit"] += fit
        n["items with a fit at or near gold, or gold proposed"] += hit or bool((gold - nodes) & proposed)
    ratio = (lambda a, b: round(n[a] / n[b], 3) if n[b] else None)
    n["fits gold or proposed"] = n["fits gold"] + n["gold proposed"]
    return {"counts": dict(n),
            "gold among candidates": ratio("gold among candidates", "gold"),
            "recall (gold candidates labelled fits)": ratio("fits gold", "gold among candidates"),
            "recall, any verdict but no": ratio("gold not no", "gold among candidates"),
            "recall of all gold, fits or proposed": ratio("fits gold or proposed", "gold"),
            "precision (fits that are gold)": ratio("fits gold", "fits"),
            "precision, a gold parent or child counted": ratio("fits near gold", "fits"),
            "items with a fit at or near gold, or gold proposed": ratio(
                "items with a fit at or near gold, or gold proposed", "items"),
            "task constructs: precision": ratio("task gold", "task"),
            "task constructs: recall": ratio("task gold", "gold among candidates"),
            "negatives labelled fits": ratio("negatives fit", "negatives")}
