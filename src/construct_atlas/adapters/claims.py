"""Adapters for the claims search: the construct-claims catalog's paper files, the migration's records, the construct
terms.

- `PaperDirectories`: `<dir>/<article>.json` files with `article`, `targets` and `units` (pilot-results'
  `imaging_papers/`, whose articles are `ns_<catalog article id>`, and `corpus_papers/`).
- `RecordDirectoryConditions`: the migration's records (`index.jsonl`, `blobs/`): each record analysis's features by
  Neurostore's own `record_features` (needs the Neurostore backend, as `export-contrasts`), each condition's atoms from
  its name's `condition_atom` normalizations, leaving out those stated of every condition of its task. Articles are
  linked to papers by the catalog's uploads (read-only).
- `construct_terms`: folded construct strings -> the release corpus's concept nodes, through the vocabulary's
  string -> entry map, the taxonomy's construct ids and labels, and the Cognitive Atlas normalization.
"""
from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from ..domain.claims import fold, term_ok
from ..domain.normalization import resolution, resolve

TASK_WIDE = "true of every condition of its task"


class PaperDirectories:
    def __init__(self, directories: Sequence[str | Path]):
        self.files = sorted(Path(d) / f for d in directories for f in os.listdir(d) if f.endswith(".json"))

    def refs(self) -> Sequence[Path]:
        return self.files

    def load(self, ref: Path) -> Mapping[str, Any]:
        with open(ref) as f:
            return json.load(f)


def _value(slot: Any) -> Any:
    return slot.get("value") if isinstance(slot, dict) else slot


def _normalized(slot: Any, vocabulary: str) -> list[Mapping[str, Any]]:
    return [n for n in (slot.get("normalized") or [] if isinstance(slot, dict) else [])
            if n.get("vocabulary") == vocabulary and n.get("status") == "mapped"]


def record_conditions(record: Mapping[str, Any]) -> list[tuple[str, str, list[str]]]:
    """(canonical task, condition name, its own atoms) for every condition of every task of a record"""
    out = []
    for task in record.get("tasks") or []:
        canonical = [n["value"] for n in _normalized(task.get("name"), "canonical_task")]
        for c in task.get("conditions") or []:
            name = _value(c.get("name"))
            atoms = sorted({n["value"] for n in _normalized(c.get("name"), "condition_atom")
                            if TASK_WIDE not in (n.get("method") or "")})
            if name and canonical:
                out.append((canonical[0], str(name), atoms))
    return out


def _features(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    os.environ.setdefault("CACHE_REDIS_URL", "redis://unused")   # Neurostore's config requires it at import
    from neurostore.ingest.analysis_features import record_features
    seen: dict[str, dict[str, Any]] = {}
    for (_, local_id), f in record_features(record).items():
        seen.setdefault(local_id, {"record_analysis": local_id, "features": f})
    return list(seen.values())


def _read(task: tuple[str, str, bool]) -> tuple[str, Optional[list], list]:
    article, path, with_features = task
    with gzip.open(path) as f:
        record = json.load(f)
    return article, _features(record) if with_features else None, record_conditions(record)


class RecordDirectoryConditions:
    def __init__(self, directory: str | Path, catalog: str | Path):
        directory = Path(directory)
        with open(directory / "index.jsonl") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.paths = {x["article_id"]: str(directory / "blobs" / x["blob"][:2] / f"{x['blob']}.json.gz")
                      for x in lines if x["blob"]}
        db = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
        self._paper = {a: p for a, p in db.execute(
            "SELECT article_id, json_extract(summary, '$.base_study_id') FROM artifacts "
            "WHERE stage = 'record_upload' AND status = 'ok' ORDER BY article_id DESC") if p}
        db.close()

    def paper(self, article: str) -> Optional[str]:
        return self._paper.get(article)

    def articles(self, with_features: set[str], workers: int) -> Iterator[tuple[str, Optional[list], list]]:
        """(article, its record analyses' features when it is in `with_features`, its conditions) per record"""
        tasks = [(a, p, a in with_features) for a, p in sorted(self.paths.items())]
        with mp.get_context("fork").Pool(workers) as pool:
            yield from pool.imap_unordered(_read, tasks, chunksize=16)


def construct_terms(string_to_entries: Mapping[str, Sequence[str]], taxonomy: Mapping[str, Any],
                    normalize: Mapping[str, Mapping], overrides: Mapping[str, Any], nodes: set[str]) -> dict[str, frozenset[str]]:
    """folded construct string -> the concept nodes it names (only nodes the corpus has)"""
    by_key: dict[str, str] = {}
    for c in taxonomy["constructs"]:
        by_key[c["id"].replace("-", " ")] = c["id"]
        by_key[c["label"].lower()] = c["id"]
        if c.get("cogat_name"):
            by_key.setdefault(c["cogat_name"].lower(), c["id"])
    res = resolution(normalize, overrides)
    out: dict[str, set[str]] = {}
    for s, entries in string_to_entries.items():
        k = fold(s)
        if not term_ok(k):
            continue
        for e in entries or [s.lower()]:
            if e in by_key:
                node = resolve(res, by_key[e].replace("-", " "))
                if node in nodes:
                    out.setdefault(k, set()).add(node)
    return {k: frozenset(v) for k, v in out.items()}


def catalog_papers(catalog: str | Path) -> dict[str, str]:
    """article -> its Neurostore paper (base study id), from the catalog's uploads (read-only); an imaging paper file's
    `ns_<article>` too"""
    db = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
    out = {a: p for a, p in db.execute(
        "SELECT article_id, json_extract(summary, '$.base_study_id') FROM artifacts "
        "WHERE stage = 'record_upload' AND status = 'ok' ORDER BY article_id DESC") if p}
    db.close()
    return out | {"ns_" + a: p for a, p in out.items()}


def read_credits(items: str | Path, stance: str | Path, paper_of: Mapping[str, str]) -> list:
    """the stance model's credits on a claims search's items (`claim-search` output, `ft_stance.py apply` output)"""
    from ..domain.claims import credits, key_from_json
    with open(stance) as f:
        labels = json.load(f)
    with open(items) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["key"] = key_from_json(r["key"])
    return credits(rows, labels, paper_of)
