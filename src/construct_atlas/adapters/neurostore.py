"""Neurostore and ns-pond adapters for the contrast export and the carry-over.

- `PeakExportFile`: every analysis with peaks in each paper's current study, as sql/peaks.sql writes them (one row per
  peak, 11 tab-separated columns, no header), grouped by paper in file order.
- `CatalogFeatures`, `RecordDirectory`: the features of a paper's analyses from its current record, computed by
  Neurostore's own `record_features` and matched to analyses as `sync_analysis_features` matches them, through the
  uploaded revisions' verdicts (an inverse half whose original's contrast key Neurostore cannot reverse has no features). The catalog's records are the ns-pond catalog's current `normalize`
  records; the directory's are the migration's records (`index.jsonl` and `blobs/`). Both need an environment with the Neurostore backend installed (docs/REBUILD.md).
- `CatalogRevisions`: the upload's revision steps per paper, from the catalog (opened read-only).
- `AnalysisKeysFile`: the record keys of the previous release's analyses (sql/analysis_keys.sql).
- `TsvRows`, `JsonLines`: export rows as a headerless TSV file; records as a JSON-lines file.
"""
from __future__ import annotations

import gzip
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from ..domain.selection import FEATURE_COLUMNS, IDENTITY_COLUMNS, MODALITY_COLUMNS
from ..ports.services import RevisionSource, SourceAnalysis

#: sql/peaks.sql's columns, in order
PEAK_COLUMNS = ("analysis_id", "base_study_id", "key", "half", "original", "outcome", "role", "x", "y", "z", "space")


class PeakExportFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def papers(self) -> Iterator[tuple[str, Sequence[SourceAnalysis]]]:
        papers: dict[str, dict[str, dict[str, Any]]] = {}
        with open(self.path) as f:
            for line in f:
                cells = line.rstrip("\n").split("\t")
                if len(cells) != len(PEAK_COLUMNS):
                    raise ValueError(f"{self.path}: a row with {len(cells)} columns, expected {len(PEAK_COLUMNS)}")
                r = dict(zip(PEAK_COLUMNS, cells))
                a = papers.setdefault(r["base_study_id"], {}).setdefault(r["analysis_id"], {"row": r, "peaks": []})
                a["peaks"].append((r["x"], r["y"], r["z"], r["space"]))
        for paper, analyses in papers.items():
            yield paper, [SourceAnalysis(i, a["row"]["key"], a["row"]["half"], a["row"]["original"], tuple(a["peaks"]),
                                         a["row"]["outcome"], a["row"]["role"]) for i, a in analyses.items()]


def _articles(db: sqlite3.Connection) -> dict[str, str]:
    """base study id -> the article of its latest uploaded record"""
    article: dict[str, str] = {}
    for a, paper in db.execute("SELECT article_id, json_extract(summary, '$.base_study_id') FROM artifacts "
                               "WHERE stage = 'record_upload' AND status = 'ok' ORDER BY article_id"):
        if paper:
            article.setdefault(paper, a)
    return article


def _open(catalog: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)


class CatalogRevisions:
    """The upload's revisions of each paper, from the catalog (opened read-only; one `upload` artifact per article).

    - `steps`: the summary's revision steps, `{revision_of, parse_id, map: {old key: [new keys]}, ...}`, oldest first.
    - `verdicts`: the revisions since the parse the paper's record read, in the shape Neurostore's `record_features`
      takes (`[{"revision_of", "parse_id", "verdicts": [{"key", "verdict", "replaced_by", ...}]}]`, oldest first). The
      uploaded coordinate parse, which the artifact's blob keeps, carries its revision's verdicts. Empty when the
      record read the current parse, or a parse the revisions do not lead from (Neurostore reads that as a re-parse).
      The blob holds only the last step's verdicts: a paper whose chain has an earlier step is listed in `incomplete`.
    """

    def __init__(self, catalog: str | Path):
        self.blobs = Path(catalog).parent / "blobs"
        db = _open(catalog)
        self.article = _articles(db)
        self.record_parse = {a: json.loads(s or "{}").get("parse_id") for a, s in db.execute(
            "SELECT article_id, summary FROM artifacts WHERE stage = 'record_upload' AND status = 'ok'")}
        self.upload = {a: (json.loads(s or "{}"), blob) for a, s, blob in db.execute(
            "SELECT article_id, summary, blob FROM artifacts WHERE stage = 'upload' AND status = 'ok'")}
        db.close()
        self.incomplete: list[str] = []

    def steps(self, paper: str) -> Sequence[Mapping[str, Any]]:
        return self.upload.get(self.article.get(paper, ""), ({}, None))[0].get("revisions") or []

    def verdicts(self, paper: str) -> Sequence[Mapping[str, Any]]:
        article = self.article.get(paper, "")
        summary, blob = self.upload.get(article, ({}, None))
        by_parse = {s["parse_id"]: s for s in summary.get("revisions") or []}
        chain, parse = [], summary.get("parse_id")
        while parse != self.record_parse.get(article) and parse in by_parse:
            chain.append(by_parse[parse])
            parse = by_parse[parse]["revision_of"]
        if parse != self.record_parse.get(article) or not chain:
            return []
        if len(chain) > 1:
            self.incomplete.append(paper)
        with gzip.open(self.blobs / blob[:2] / f"{blob}.json.gz") as f:
            uploaded = json.load(f)
        return [{"revision_of": uploaded["revision_of"], "parse_id": uploaded["parse_id"], "verdicts": uploaded["verdicts"]}]


class _RecordFeatures:
    """features of a paper's analyses from the record at PATHS[ARTICLES[paper]], None when there is none"""

    def __init__(self, articles: Mapping[str, str], paths: Mapping[str, Path], revisions: RevisionSource):
        record_features_for({}, ())   # fail here, not mid-export, when the Neurostore backend is not installed
        self.articles, self.paths, self.revisions = articles, paths, revisions

    def for_paper(self, paper: str, analyses: Sequence[SourceAnalysis]) -> Optional[Mapping[str, Mapping[str, Any]]]:
        path = self.paths.get(self.articles.get(paper, ""))
        if path is None:
            return None
        with gzip.open(path) as f:
            return record_features_for(json.load(f), analyses, self.revisions.verdicts(paper))


class CatalogFeatures(_RecordFeatures):
    """CATALOG is the ns-pond catalog.sqlite; its blobs are beside it. SOURCE is the record source (ns-27b)."""

    def __init__(self, catalog: str | Path, revisions: RevisionSource, source: str = "ns-27b"):
        db = _open(catalog)
        blobs = Path(catalog).parent / "blobs"
        paths = {a: blobs / blob[:2] / f"{blob}.json.gz" for a, blob in db.execute(
            "SELECT article_id, blob FROM artifacts WHERE stage = 'normalize' AND status = 'ok' AND source = ?",
            (source,)) if blob}
        articles = _articles(db)
        db.close()
        super().__init__(articles, paths, revisions)


class RecordDirectory(_RecordFeatures):
    """DIRECTORY is the migration's output: `index.jsonl` (one line per article, with its `blob`, null when the article
    was not migrated) and `blobs/<first two characters>/<blob>.json.gz`. Papers are linked to articles by the catalog."""

    def __init__(self, directory: str | Path, catalog: str | Path, revisions: RevisionSource):
        directory = Path(directory)
        with open(directory / "index.jsonl") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        paths = {x["article_id"]: directory / "blobs" / x["blob"][:2] / f"{x['blob']}.json.gz" for x in lines if x["blob"]}
        db = _open(catalog)
        articles = _articles(db)
        db.close()
        super().__init__(articles, paths, revisions)


def record_features_for(record: Mapping[str, Any], analyses: Sequence[SourceAnalysis],
                        revisions: Sequence[Mapping[str, Any]] = ()) -> dict[str, dict[str, dict[str, Any]]]:
    """Neurostore's features of ``analyses`` from ``record``: `{analysis key: {record analysis id: features}}`, one
    entry per record analysis of each analysis, matched as `sync_analysis_features` matches them (the analysis's key,
    through ``revisions``, else the original of an inverse half of a sign split)."""
    os.environ.setdefault("CACHE_REDIS_URL", "redis://unused")   # Neurostore's config requires it at import
    from neurostore.ingest.analysis_features import _reversed, record_features
    from neurostore.study_schema_tools import reported_value
    described: dict[str, dict[str, Any]] = {}
    outcome: dict[str, Optional[str]] = {}
    for (key, local_id), features in record_features(record, revisions).items():
        described.setdefault(key, {})[local_id] = features
    for x in record.get("analyses") or []:
        if isinstance(x, dict):
            outcome[x.get("local_id")] = reported_value(x.get("outcome"))
    out = {}
    for a in analyses:
        if a.key in described:
            found = described[a.key]
        elif a.half == "inverse" and a.original in described:
            try:
                found = {i: _reversed(f) for i, f in described[a.original].items()}
            except KeyError:   # a contrast key with no direction in its last part: Neurostore cannot swap its sides
                out[a.key] = {}
                continue
        else:
            continue
        out[a.key] = {i: {**{c: f.get(c) for c in FEATURE_COLUMNS + IDENTITY_COLUMNS + MODALITY_COLUMNS},
                          "stimuli": f["display"].get("tasks.stimuli"), "record_outcome": outcome.get(i)}
                      for i, f in found.items()}
    return out


class AnalysisKeysFile:
    """sql/analysis_keys.sql's output: analysis id, base study id, record key; no header"""

    def __init__(self, path: str | Path):
        with open(path) as f:
            rows = [line.rstrip("\n").split("\t") for line in f]
        self.keys = {r[0]: (r[1], r[2]) for r in rows}

    def key(self, analysis_id: str) -> Optional[tuple[str, str]]:
        """(base study id, record key) of an analysis, None when Neurostore has no such analysis"""
        return self.keys.get(analysis_id)


class TsvRows:
    """a context manager: `with TsvRows(path) as sink: ...`"""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def __enter__(self) -> TsvRows:
        self.f = open(self.path, "w")
        return self

    def __exit__(self, *exc) -> None:
        self.f.close()

    def write(self, row: Sequence[str]) -> None:
        self.f.write("\t".join(row) + "\n")


class JsonLines:
    """a context manager: `with JsonLines(path) as sink: ...`"""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def __enter__(self) -> JsonLines:
        self.f = open(self.path, "w")
        return self

    def __exit__(self, *exc) -> None:
        self.f.close()

    def write(self, record: Mapping[str, Any]) -> None:
        self.f.write(json.dumps(record, sort_keys=True) + "\n")
