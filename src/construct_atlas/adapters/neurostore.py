"""Neurostore and ns-pond adapters for the contrast export.

- `PeakExportFile`: production's significant analyses with peaks, as sql/peaks.sql writes them (one row per peak,
  20 tab-separated columns, no header), grouped by paper in file order.
- `CatalogFeatures`: the features of a paper's analyses from the ns-pond catalog's current `normalize` record, computed
  by Neurostore's own `record_features` and matched to analyses as `sync_analysis_features` matches them (the record
  key, else the inverse half of a sign split whose original the record names). It needs an environment with the
  Neurostore backend installed (docs/REBUILD.md); the catalog is opened read-only.
- `TsvRows`: export rows as a headerless TSV file.
"""
from __future__ import annotations

import gzip
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from ..domain.selection import FEATURE_COLUMNS
from ..ports.services import SourceAnalysis

#: sql/peaks.sql's columns, in order
PEAK_COLUMNS = ("analysis_id", "base_study_id", "key", "half", "original", "has_healthy", "has_patients",
                "spatial_scope", "measure_type", "effect_kind", "is_meta_analysis", "task_ids", "task_family_ids",
                "contrast_positive", "contrast_negative", "contrast_key_ids", "x", "y", "z", "space")


def _list(s: str) -> Optional[list[str]]:
    return [x for x in s.split(",") if x] or None


def _bool(s: str) -> Optional[bool]:
    return None if s == "" else s == "true"


def _features(r: Mapping[str, str]) -> dict[str, Any]:
    """Neurostore's current features of one peak row, typed as record_features returns them"""
    return {
        "task_ids": _list(r["task_ids"]), "task_family_ids": _list(r["task_family_ids"]),
        "has_healthy": _bool(r["has_healthy"]), "has_patients": _bool(r["has_patients"]),
        "spatial_scope": r["spatial_scope"] or None, "measure_type": r["measure_type"] or None,
        "effect_kind": r["effect_kind"] or None, "is_meta_analysis": _bool(r["is_meta_analysis"]),
        "contrast_positive": r["contrast_positive"] or None, "contrast_negative": r["contrast_negative"] or None,
        "contrast_key_ids": _list(r["contrast_key_ids"]),
    }


class PeakExportFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def papers(self) -> Iterator[tuple[str, Sequence[SourceAnalysis]]]:
        papers: dict[str, dict[str, dict[str, Any]]] = {}
        with open(self.path) as f:
            for line in f:
                r = dict(zip(PEAK_COLUMNS, line.rstrip("\n").split("\t")))
                if len(r) != len(PEAK_COLUMNS):
                    raise ValueError(f"{self.path}: a row with {len(r)} columns, expected {len(PEAK_COLUMNS)}")
                a = papers.setdefault(r["base_study_id"], {}).setdefault(r["analysis_id"], {"row": r, "peaks": []})
                a["peaks"].append((r["x"], r["y"], r["z"], r["space"]))
        for paper, analyses in papers.items():
            yield paper, [SourceAnalysis(i, a["row"]["key"], a["row"]["half"], a["row"]["original"],
                                         _features(a["row"]), tuple(a["peaks"])) for i, a in analyses.items()]


class CatalogFeatures:
    """CATALOG is the ns-pond catalog.sqlite; its blobs are beside it. SOURCE is the record source (ns-27b)."""

    def __init__(self, catalog: str | Path, source: str = "ns-27b"):
        record_features_for({}, ())   # fail here, not mid-export, when the Neurostore backend is not installed
        self.blobs = Path(catalog).parent / "blobs"
        db = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
        self.article: dict[str, str] = {}
        for article, paper in db.execute("SELECT article_id, json_extract(summary, '$.base_study_id') FROM artifacts "
                                         "WHERE stage = 'record_upload' AND status = 'ok' ORDER BY article_id"):
            if paper:
                self.article.setdefault(paper, article)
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
            return record_features_for(json.load(f), analyses)


def record_features_for(record: Mapping[str, Any], analyses: Sequence[SourceAnalysis]) -> dict[str, dict[str, Any]]:
    """Neurostore's features of ``analyses`` from ``record``, matched as `sync_analysis_features` matches them"""
    os.environ.setdefault("CACHE_REDIS_URL", "redis://unused")   # Neurostore's config requires it at import
    from neurostore.ingest.analysis_features import _reversed, record_features
    by_key = record_features(record)
    out = {}
    for a in analyses:
        if a.key in by_key:
            features = by_key[a.key]
        elif a.half == "inverse" and a.original in by_key:
            features = _reversed(by_key[a.original])
        else:
            continue
        out[a.key] = {c: features.get(c) for c in FEATURE_COLUMNS}
    return out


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
