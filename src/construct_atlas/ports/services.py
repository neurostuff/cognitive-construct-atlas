"""Ports of the pipeline stages not yet ported from legacy/ (see docs/ARCHITECTURE.md for the script behind each).

They are declared so new code is written against them; their adapters are the next steps of the migration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional, Protocol, Sequence


@dataclass(frozen=True)
class SourceAnalysis:
    """One Neurostore analysis with peaks: its id, its record key (`source_id`), its sign split (`half`,
    `original_analysis`, both empty when it is not one), its peaks as (x, y, z, space) strings as Neurostore stores
    them, and its outcome and role. The outcome defaults to a significant effect, which a source that only reads
    significant analyses need not state."""

    analysis_id: str
    key: str
    half: str = ""
    original: str = ""
    peaks: Sequence[Sequence[str]] = ()
    outcome: str = "significant_effect"
    role: str = ""


class PaperTextSource(Protocol):
    """A paper's own text (legacy: the ns-pond catalog, read-only, in paper_attribute.py prep)."""

    def text(self, paper_id: str) -> Optional[str]: ...

    def tables(self, paper_id: str) -> Sequence[Mapping[str, Any]]: ...


class Reader(Protocol):
    """A language model that answers a prompt with JSON matching a schema (legacy: claude_extract.py, codex_extract.py)."""

    def ask(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]: ...


class AnalysisSource(Protocol):
    """Analyses and their studies (legacy: the Neurostore API and exports)."""

    def name(self, analysis_id: str) -> str: ...


class TopicModel(Protocol):
    """The author-topic model (legacy: task_networks, gibbs_init.py, cv_abs.py, zeroshot_tasks.py)."""

    def fit(self, corpus_name: str, k: int, seed: int, out_prefix: str) -> Mapping[str, Any]: ...

    def cross_validate(self, corpus_name: str, k: int, out: str) -> Mapping[str, Any]: ...


class MapStore(Protocol):
    """Brain maps of concepts and tasks (legacy: construct_maps_ensemble.py, export_taxonomy.py; planned: a Hugging Face dataset)."""

    def put(self, kind: str, key: str, volume: str, path: str) -> str: ...


class PeakSource(Protocol):
    """Every analysis with peaks in each paper's current pipeline study, grouped by paper (adapter: a read-only export
    of production, sql/peaks.sql). Each carries its record key, its sign split, its outcome and role."""

    def papers(self) -> Iterator[tuple[str, Sequence[SourceAnalysis]]]: ...


class FeatureSource(Protocol):
    """Analysis features computed from a paper's current extraction record, by Neurostore's own `record_features`
    (adapters: the ns-pond catalog's normalize records; the migration's records directory). `{analysis key: {record
    analysis id: features}}`: an analysis has one entry for each record analysis its coordinate sets belong to. Besides
    the feature columns each carries `record_outcome` (the record's outcome for that record analysis). None when the
    source has no record for the paper. An analysis whose features cannot be computed maps to {}."""

    def for_paper(self, paper: str,
                  analyses: Sequence[SourceAnalysis]) -> Optional[Mapping[str, Mapping[str, Mapping[str, Any]]]]: ...


class RowSink(Protocol):
    """Where export rows go (adapter: a headerless TSV file)."""

    def write(self, row: Sequence[str]) -> None: ...


class RecordSink(Protocol):
    """Where structured records go (adapter: a JSON-lines file)."""

    def write(self, record: Mapping[str, Any]) -> None: ...


class RevisionSource(Protocol):
    """The upload's revisions of a paper's coordinate parse (adapter: the ns-pond catalog's upload artifacts)."""

    def steps(self, paper: str) -> Sequence[Mapping[str, Any]]:
        """the revision steps, oldest first: each is {"map": {old key: [new keys]}, ...}"""

    def verdicts(self, paper: str) -> Sequence[Mapping[str, Any]]:
        """the revisions since the parse the paper's record read, oldest first, as Neurostore's `record_features`
        takes them: each is {"verdicts": [{"key", "verdict", "replaced_by"}, ...], ...}"""
