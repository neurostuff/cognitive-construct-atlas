"""Ports of the pipeline stages not yet ported from legacy/ (see docs/ARCHITECTURE.md for the script behind each).

They are declared so new code is written against them; their adapters are the next steps of the migration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Optional, Protocol, Sequence


@dataclass(frozen=True)
class SourceAnalysis:
    """One Neurostore analysis with peaks: its id, its record key (`source_id`), its sign split (`half`,
    `original_analysis`, both empty when it is not one), the features Neurostore holds for it now, and its peaks as
    (x, y, z, space) strings as Neurostore stores them."""

    analysis_id: str
    key: str
    half: str = ""
    original: str = ""
    features: Mapping[str, Any] = field(default_factory=dict)
    peaks: Sequence[Sequence[str]] = ()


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
    """Neurostore's significant analyses with their peaks, grouped by paper (adapter: a read-only export of
    production, sql/peaks.sql). Each analysis carries its record key, its sign split and the features Neurostore holds
    for it now, used when no other source has the paper."""

    def papers(self) -> Iterator[tuple[str, Sequence[SourceAnalysis]]]: ...


class FeatureSource(Protocol):
    """Analysis features computed from a paper's current extraction record (adapter: the ns-pond catalog's normalize
    records read by Neurostore's own `record_features`). None when the source has no record for the paper."""

    def for_paper(self, paper: str, analyses: Sequence[SourceAnalysis]) -> Optional[Mapping[str, Mapping[str, Any]]]: ...


class RowSink(Protocol):
    """Where export rows go (adapter: a headerless TSV file)."""

    def write(self, row: Sequence[str]) -> None: ...
