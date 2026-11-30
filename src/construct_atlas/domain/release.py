"""The release tables: tasks, contrasts, concepts, their relations, and every analysis linked to Neurostore.

Pure: everything it needs arrives as arguments (the corpus, each analysis's export identity record and its constructs
from pool-constructs, and two lookups given as ports). No text from the papers is put in the tables.

A contrast is an analysis's task (its first) and its identity (docs/V4_CONTRASTS.md §2): the conditions each side
has and the other lacks, and those held fixed. An analysis whose sides compare no condition atoms has none.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..ports.catalogs import ConceptRegistry, TaskInventory
from .corpus import CONCEPT, Corpus, is_concept, is_task

NS_ANALYSIS = "https://neurostore.org/api/analyses/{}"
NS_STUDY = "https://neurostore.org/api/base-studies/{}"
CA_CONCEPT = "https://www.cognitiveatlas.org/concept/id/{}"
#: pool-constructs' source of an analysis's constructs
SOURCE = {"carried": "previous release", "pool": "identity pool", "coarse": "compared-conditions pool",
          "claims": "literature claims", "task": "task", "deactivation": "deactivation", "none": ""}
KIND = {"condition_vs_condition": "condition comparison", "condition_vs_baseline": "task vs baseline",
        "main_effect": "simple effect"}
ADDED = "added 2026-11 (model-proposed, add-only pass)"


@dataclass
class Release:
    tables: dict[str, tuple[list[str], list[list]]] = field(default_factory=dict)   # name -> (header, rows)
    records: dict[str, Any] = field(default_factory=dict)                            # cognitive_atlas/<name> -> JSON
    summary: dict[str, Any] = field(default_factory=dict)


def contrast_of(identity: Mapping[str, Any]) -> tuple[str, str]:
    """(key, label) of an identity: `pos+atoms>neg+atoms[|held+atoms]`, `pos, atoms > neg, atoms (held: ...)`; empty
    when neither side has an atom of its own; a side with none reads `baseline`"""
    pos, neg, held = (sorted(identity[k]) for k in ("positive", "negative", "held"))
    if not pos and not neg:
        return "", ""
    key = "+".join(pos) + ">" + "+".join(neg) + ("|" + "+".join(held) if held else "")
    label = f"{', '.join(pos) or 'baseline'} > {', '.join(neg) or 'baseline'}" + (f" (held: {', '.join(held)})" if held else "")
    return key, label


def build_release(corpus: Corpus, identities: Mapping[str, Mapping], constructs: Mapping[str, Mapping],
                  concepts: ConceptRegistry, inventory: TaskInventory, added_edges: Iterable[tuple[str, str]] = (),
                  removed_edges: Iterable[Mapping[str, str]] = (), corpus_name: str = "") -> Release:
    """identities: analysis -> export-contrasts' identity record; constructs: analysis -> pool-constructs' entry;
    added_edges: (child node, parent node) pairs added by the add-only pass; removed_edges: {"child", "parent", "reason"}
    the audit removed."""
    P, lab = corpus.parents, corpus.labels
    added = set(added_edges)
    fams = corpus.families()
    rows = []
    c_docs: collections.Counter[str] = collections.Counter()
    t_docs: collections.Counter[str] = collections.Counter()
    c_pap: dict[str, set] = collections.defaultdict(set)
    t_pap: dict[str, set] = collections.defaultdict(set)
    con: dict[str, dict] = {}
    cc: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for aid, d in sorted(corpus.docs.items()):
        tasks = corpus.tasks_of(d)
        cs = [i[2:] for i in corpus.concepts_of(d)]
        t = tasks[0] if tasks else ""
        r = identities[aid]
        key, label = contrast_of(r["identity"])
        cid = f"{t}|{key}" if key else ""
        if cid:
            if cid not in con:
                con[cid] = {"task": t, "label": label, "kind": KIND[r["kind"]], "direction": r["direction"], "n": 0,
                            "papers": set()}
            con[cid]["n"] += 1
            con[cid]["papers"].add(d["group"])
            cc[cid].update(cs)
        rows.append([aid, NS_ANALYSIS.format(r["neurostore_analysis"]), d["group"], NS_STUDY.format(d["group"]), t,
                     ";".join(tasks[1:]), cid, r["direction"], ";".join(cs), SOURCE[constructs[aid]["source"]]])
        for c in cs:
            c_docs[c] += 1
            c_pap[c].add(d["group"])
        for x in tasks:
            t_docs[x] += 1
            t_pap[x].add(d["group"])
    R = Release()
    R.tables["analyses"] = (["neurostore_analysis_id", "neurostore_analysis_url", "neurostore_base_study_id",
                             "neurostore_base_study_url", "task", "other_tasks", "contrast", "direction", "concepts",
                             "concept_source"], rows)
    cnodes = sorted(n[2:] for n in P if is_concept(n))
    ca = concepts.cognitive_atlas_id
    R.tables["concepts"] = (["id", "name", "cognitive_atlas_id", "cognitive_atlas_url", "status", "analyses", "papers"],
                            [[n.replace(" ", "-"), n, ca(n), CA_CONCEPT.format(ca(n)) if ca(n) else "",
                              "cognitive atlas" if ca(n) else "proposed", c_docs[n], len(c_pap[n])] for n in cnodes])
    partof = corpus.extra.get("partof", {})
    rel = [[n[2:], p[2:], "kind_of", ADDED if (n, p) in added else "cognitive atlas or literature"]
           for n in sorted(P) if is_concept(n) for p in P[n] if is_concept(p)]
    rel += [[n[2:], p[2:], "part_of", "cognitive atlas"] for n, ps in sorted(partof.items()) for p in ps
            if is_concept(n) and is_concept(p)]
    R.tables["concept_relations"] = (["child", "parent", "relation", "source"], rel)
    removed = [[e["child"], e["parent"], "kind_of", e["reason"]] for e in removed_edges]
    R.tables["removed_relations"] = (["child", "parent", "relation", "reason"], removed)
    trows, tcon = [], []
    for t in sorted(x for x in P if is_task(x)):
        if not t_docs[t] and t not in fams:
            continue
        x = inventory.get(t) or {}
        xw = (x.get("crosswalk") or {}).get("cognitive_atlas") or []
        ca_ids = [c if isinstance(c, str) else (c.get("id") or "") for c in xw]
        status = "family" if t in fams else "inventory" if inventory.get(t) else "provisional"
        trows.append([t, x.get("name") or lab.get(t, t), "" if t in fams else next((p for p in P[t] if p in fams), ""), status,
                      ";".join(i for i in ca_ids if i), (x.get("definition") or "").replace("\n", " ").replace("\t", " "),
                      t_docs[t], len(t_pap[t])])
        tcon += [[t, p[2:]] for p in P[t] if is_concept(p)]
    R.tables["tasks"] = (["id", "name", "family", "status", "cognitive_atlas_task_ids", "definition", "analyses", "papers"], trows)
    R.tables["task_concepts"] = (["task", "concept"], tcon)
    R.tables["contrasts"] = (["id", "task", "label", "kind", "direction", "analyses", "papers"],
                             [[k, v["task"], v["label"], v["kind"], v["direction"], v["n"], len(v["papers"])]
                              for k, v in sorted(con.items())])
    R.tables["contrast_concepts"] = (["contrast", "concept", "analyses", "share"],
                                     [[k, c, n, round(n / con[k]["n"], 3)] for k in sorted(cc) for c, n in cc[k].most_common()])
    R.records["concepts"] = [
        {"id": ca(n) or None, "name": n, "proposed": not ca(n),
         "is_a": [{"id": ca(p[2:]) or None, "name": p[2:]} for p in P[CONCEPT + n] if is_concept(p)],
         "part_of": [{"id": ca(p[2:]) or None, "name": p[2:]} for p in partof.get(CONCEPT + n, []) if is_concept(p)]}
        for n in cnodes]
    by_task: dict[str, list] = collections.defaultdict(list)
    for k, v in sorted(con.items()):
        by_task[v["task"]].append({"id": None, "name": v["label"], "key": k, "kind": v["kind"], "direction": v["direction"],
                                   "proposed": True})
    R.records["tasks"] = [
        {"id": (r[4].split(";")[0] or None), "cognitive_atlas_ids": [i for i in r[4].split(";") if i], "name": r[1], "key": r[0],
         "status": r[3], "proposed": not r[4], "definition_text": r[5], "contrasts": by_task.get(r[0], [])} for r in trows]
    R.records["assertions"] = [
        {"relation": "measured_by", "concept": {"id": ca(c) or None, "name": c}, "contrast_key": k, "task_key": con[k]["task"],
         "analyses": n, "share_of_contrast": round(n / con[k]["n"], 3)} for k in sorted(cc) for c, n in cc[k].most_common()]
    R.summary = {
        "analyses": len(rows), "papers": len({r[2] for r in rows}), "analyses_with_a_contrast": sum(bool(r[6]) for r in rows),
        "contrasts": len(con), "tasks": sum(r[3] != "family" for r in trows),
        "provisional_tasks": sum(r[3] == "provisional" for r in trows),
        "tasks_with_cognitive_atlas_id": sum(bool(r[4]) for r in trows), "families": sum(r[3] == "family" for r in trows),
        "concepts": len(cnodes), "concepts_in_cognitive_atlas": sum(bool(ca(n)) for n in cnodes),
        "concepts_proposed": sum(not ca(n) for n in cnodes), "kind_of_relations": sum(r[2] == "kind_of" for r in rel),
        "part_of_relations": sum(r[2] == "part_of" for r in rel), "removed_relations": len(removed),
        "contrast_concept_assertions": sum(len(v) for v in cc.values()), "corpus": corpus_name}
    return R
