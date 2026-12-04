"""Use case: write the release tables of a corpus."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..domain.release import Release, build_release
from ..ports.catalogs import ConceptRegistry, TaskInventory
from ..ports.stores import CorpusRepository, TableSink


@dataclass
class ExportRelease:
    corpora: CorpusRepository
    concepts: ConceptRegistry
    inventory: TaskInventory
    sink: TableSink

    def run(self, corpus_name: str, identities: Mapping[str, Mapping], constructs: Mapping[str, Mapping],
            added_edges: Iterable[tuple[str, str]] = (), removed_edges: Iterable[Mapping[str, str]] = ()) -> Release:
        release = build_release(self.corpora.load(corpus_name), identities, constructs, self.concepts, self.inventory,
                                added_edges, removed_edges, corpus_name)
        for name, (header, rows) in release.tables.items():
            self.sink.write_table(name, header, rows)
        for name, obj in release.records.items():
            self.sink.write_json(f"cognitive_atlas/{name}", obj)
        self.sink.write_json("summary", release.summary)
        return release
