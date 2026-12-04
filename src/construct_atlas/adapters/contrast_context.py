"""Adapters for the contrast context.

- `RecordDirectoryAnalyses`: the migration's records (`index.jsonl`, `blobs/`), linked to papers by the catalog's
  uploads as the export links them; each analysis's features by Neurostore's own `record_features` and its cells as
  Neurostore resolves them (`_Record`), with each condition's description from the record. Needs the Neurostore backend.
- `CatalogPaperText`: the text the article's record read (the extraction whose text hash its record names, checked
  against the file), cut into sentences as the claims search's imaging papers were (legacy/contrast_hub/imaging_prep.py:
  legacy/build_pilot.py's split, ns-pond's sectionizer). The catalog is opened read-only. Needs ns-pond's
  `ingestion_workflow` importable.
- `TokenizerFile`: the cross-encoder's tokenizer, a Hugging Face `tokenizer.json` (DeBERTa-v3's).
- `CorpusTaskConstructs`: a task's constructs as a corpus holds them (the concept nodes above the task), by label.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ..domain.contrast_context import Cell, Condition, RecordAnalysis, TaskText
from ..domain.corpus import Corpus
from ..domain.pooling import task_constructs
from .claims import _normalized
from .neurostore import _articles, _open


class RecordDirectoryAnalyses:
    def __init__(self, directory: str | Path, catalog: str | Path):
        directory = Path(directory)
        with open(directory / "index.jsonl") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.paths = {x["article_id"]: directory / "blobs" / x["blob"][:2] / f"{x['blob']}.json.gz"
                      for x in lines if x["blob"]}
        db = _open(catalog)
        self._article = _articles(db)
        db.close()

    def article(self, paper: str) -> Optional[str]:
        a = self._article.get(paper)
        return a if a in self.paths else None

    def analyses(self, paper: str) -> Optional[list[RecordAnalysis]]:
        article = self.article(paper)
        if article is None:
            return None
        with gzip.open(self.paths[article]) as f:
            return record_analyses(json.load(f))


def record_analyses(record: Mapping[str, Any]) -> list[RecordAnalysis]:
    """every analysis Neurostore computes features for (those its coordinate sets list), with its cells"""
    os.environ.setdefault("CACHE_REDIS_URL", "redis://unused")   # Neurostore's config requires it at import
    from neurostore.ingest.analysis_features import _Record, record_features
    from neurostore.study_schema_tools import reported_value
    features = {local_id: f for (_, local_id), f in record_features(record).items()}
    lookups = _Record(record)
    tasks = {t.get("local_id"): t for t in record.get("tasks") or [] if isinstance(t, dict)}
    out = []
    for a in record.get("analyses") or []:
        if not isinstance(a, dict) or a.get("local_id") not in features:
            continue
        cells = []
        for item in lookups._resolved(a.get("effect") or {}):
            shown = lookups._cell(*item)
            ids = [i for i in item[2].get("conditions") or [] if i in lookups.conditions]
            cells.append(Cell(shown["sign"], shown["term"], shown["level"], shown["label"], tuple(
                Condition(c["name"], reported_value(lookups.conditions[i].get("description")), tuple(c["atoms"]))
                for c, i in zip(shown["conditions"], ids))))
        texts = []
        for task_id in a.get("tasks") or []:
            t = tasks.get(task_id) or {}
            canonical = [n["value"] for n in _normalized(t.get("name"), "canonical_task")]
            texts.append(TaskText(canonical[0] if canonical else None, reported_value(t.get("name")),
                                  reported_value(t.get("description"))))
        out.append(RecordAnalysis(a["local_id"], reported_value(a.get("name")), reported_value(a.get("definition")),
                                  tuple(cells), tuple(texts), features[a["local_id"]]))
    return out


# legacy/build_pilot.py's split (from astra-distill's evidence units), so these texts are cut as the imaging papers are
ABBR = r"(?<!\bet al)(?<!\be\.g)(?<!\bi\.e)(?<!\bFig)(?<!\bFigs)(?<!\bvs)(?<!\bcf)(?<!\bapprox)(?<!\bNo)(?<!\bEq)(?<!\bRef)"
CUT = re.compile(ABBR + r"[.!?](?=\s+[A-Z0-9(\[])")
SHORT = 200
#: the sectionizer's labels as the imaging papers name them (legacy/build_silver.py SECTION)
SECTION = {"intro": "introduction", "back": "back", "data_availability": "back", "unknown": "front"}


def split_units(text: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    for line in text.split("\n"):
        s, e = pos, pos + len(line)
        pos = e + 1
        if not line.strip():
            continue
        if "\t" in line or len(line) <= SHORT:
            out.append((s, e))
            continue
        a = s
        for m in CUT.finditer(line):
            out.append((a, s + m.end()))
            a = s + m.end()
        if a < e:
            out.append((a, e))
    return [(a + len(text[a:b]) - len(text[a:b].lstrip()), b) for a, b in out if text[a:b].strip()]


def text_units(text: str) -> list[dict[str, Any]]:
    from ingestion_workflow.services.coordinate_space import sectionize
    spans = sectionize(text)
    out = []
    for k, (x, y) in enumerate(split_units(text)):
        label = next((lab for s, e, lab in spans if s <= x < e), "unknown")
        out.append({"i": k, "text": text[x:y], "section": SECTION.get(label, label)})
    return out


#: the record source the migration's records come from
RECORD_SOURCE = "ns-27b"


class CatalogPaperText:
    def __init__(self, catalog: str | Path):
        self.catalog, self.blobs = catalog, Path(catalog).parent / "blobs"
        self._db: Optional[tuple[int, Any]] = None

    def _query(self, sql: str, *args: Any) -> list:
        if self._db is None or self._db[0] != os.getpid():    # one connection per worker process
            self._db = (os.getpid(), _open(self.catalog))
        return self._db[1].execute(sql, args).fetchall()

    def units(self, article: str) -> tuple[Optional[list[dict[str, Any]]], str]:
        record = self._query("SELECT summary FROM artifacts WHERE article_id = ? AND stage = 'record' AND status = 'ok' "
                             "AND source = ?", article, RECORD_SOURCE)
        sha = json.loads(record[0][0] or "{}").get("text_sha256") if record else None
        if not sha:
            return None, "the record names no text"
        blobs = [b for m, b in self._query("SELECT summary, blob FROM artifacts WHERE article_id = ? AND stage = "
                                           "'extract' AND status = 'ok'", article)
                 if b and json.loads(m or "{}").get("text_sha256") == sha]
        if not blobs:
            return None, "no extraction of the text the record read"
        with gzip.open(self.blobs / blobs[0][:2] / f"{blobs[0]}.json.gz") as f:
            path = json.load(f).get("full_text_path")
        if not path or not Path(path).exists():
            return None, "the extracted text file is missing"
        text = Path(path).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != sha:
            return None, "the text file changed since the record read it"
        return text_units(text), ""


class TokenizerFile:
    """a Hugging Face `tokenizer.json`, as the cross-encoder's trainer loads it"""

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_truncation()      # a model's tokenizer.json may cut every text at its 512 tokens
        self.tokenizer.no_padding()

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def truncate(self, text: str, n: int) -> str:
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        if len(offsets) <= n:
            return text
        # a cut inside a word can tokenize to more pieces than it had in the whole text
        for k in range(n, 0, -1):
            cut = text[:offsets[k - 1][1]]
            if self.count(cut) <= n:
                return cut
        return ""


class CorpusTaskConstructs:
    def __init__(self, corpus: Corpus):
        self.parents, self.labels = corpus.parents, corpus.labels

    def constructs(self, tasks: Sequence[str]) -> list[str]:
        return sorted(self.labels.get(c, c) for c in task_constructs(self.parents, tasks))
