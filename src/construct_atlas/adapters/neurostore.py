"""Neurostore and ns-pond adapters for the contrast export and the carry-over.

- `PeakExportFile`: every analysis with peaks in each paper's current study, as sql/peaks.sql writes them (one row per
  peak, 11 tab-separated columns, no header), grouped by paper in file order.
- `CatalogFeatures`, `RecordDirectory`: the features of a paper's analyses from its current record, computed by
  Neurostore's own `record_features` and matched to analyses as `sync_analysis_features` matches them, then through the
  upload's revision maps (`domain/record_keys.py`). The catalog's records are the ns-pond catalog's current `normalize`
  records; the directory's are migrated records, `<article>.json.gz` files with an `index.json` of {base study id:
  article id}. Both need an environment with the Neurostore backend installed (docs/REBUILD.md).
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

from ..domain.record_keys import match, reached_through
from ..domain.selection import FEATURE_COLUMNS, IDENTITY_COLUMNS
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
            yield paper, [SourceAnalysis(i, a["row"]["key"], a["row"]["half"], a["row"]["original"], {}, tuple(a["peaks"]),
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
    def __init__(self, catalog: str | Path):
        db = _open(catalog)
        article = _articles(db)
        by_article = {a: json.loads(s or "[]") for a, s in db.execute(
            "SELECT article_id, json_extract(summary, '$.revisions') FROM artifacts "
            "WHERE stage = 'upload' AND status = 'ok'")}
        db.close()
        self._steps = {paper: by_article.get(a, []) for paper, a in article.items()}

    def steps(self, paper: str) -> Sequence[Mapping[str, Any]]:
        return self._steps.get(paper, [])


class CatalogFeatures:
    """CATALOG is the ns-pond catalog.sqlite; its blobs are beside it. SOURCE is the record source (ns-27b)."""

    def __init__(self, catalog: str | Path, revisions: RevisionSource, source: str = "ns-27b"):
        record_features_for({}, ())   # fail here, not mid-export, when the Neurostore backend is not installed
        self.blobs = Path(catalog).parent / "blobs"
        self.revisions = revisions
        db = _open(catalog)
        self.article = _articles(db)
        self.record = {a: blob for a, blob in db.execute(
            "SELECT article_id, blob FROM artifacts WHERE stage = 'normalize' AND status = 'ok' AND source = ?",
            (source,)) if blob}
        db.close()

    def for_paper(self, paper: str, analyses: Sequence[SourceAnalysis]) -> Optional[Mapping[str, Mapping[str, Any]]]:
        article = self.article.get(paper)
        blob = self.record.get(article) if article else None
        if blob is None:
            return None
        with gzip.open(self.blobs / blob[:2] / f"{blob}.json.gz") as f:
            return record_features_for(json.load(f), analyses, self.revisions.steps(paper))


class RecordDirectory:
    """DIRECTORY holds `<article>.json.gz` records and `index.json`, {base study id: article id}"""

    def __init__(self, directory: str | Path, revisions: RevisionSource):
        record_features_for({}, ())
        self.dir = Path(directory)
        self.revisions = revisions
        with open(self.dir / "index.json") as f:
            self.article = json.load(f)

    def for_paper(self, paper: str, analyses: Sequence[SourceAnalysis]) -> Optional[Mapping[str, Mapping[str, Any]]]:
        article = self.article.get(paper)
        if article is None:
            return None
        with gzip.open(self.dir / f"{article}.json.gz") as f:
            return record_features_for(json.load(f), analyses, self.revisions.steps(paper))


def record_features_for(record: Mapping[str, Any], analyses: Sequence[SourceAnalysis],
                        revisions: Sequence[Mapping[str, Any]] = ()) -> dict[str, dict[str, Any]]:
    """Neurostore's features of ``analyses`` from ``record``, matched as `sync_analysis_features` matches them and
    then through ``revisions``"""
    os.environ.setdefault("CACHE_REDIS_URL", "redis://unused")   # Neurostore's config requires it at import
    from neurostore.ingest.analysis_features import _reversed, record_features
    from neurostore.study_schema_tools import record_analysis_key, reported_value
    by_key = record_features(record)
    outcome = {record_analysis_key(x): reported_value(x.get("outcome")) for x in record.get("analyses") or []
               if isinstance(x, dict)}
    via = reached_through(by_key, revisions)
    out = {}
    for a in analyses:
        m = match(a.key, a.half, a.original, by_key, via)
        if m is None:
            continue
        features = _reversed(by_key[m.record_key]) if m.inverse else by_key[m.record_key]
        out[a.key] = {**{c: features.get(c) for c in FEATURE_COLUMNS + IDENTITY_COLUMNS},
                      "record_outcome": outcome.get(m.record_key), "matched": m.how}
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
