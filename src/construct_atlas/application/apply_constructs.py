"""Use case: put pool-constructs' constructs on a corpus's analyses as construct authors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..domain.construct_authors import apply_constructs
from ..ports.stores import CorpusRepository


@dataclass
class ApplyConstructs:
    corpora: CorpusRepository

    def run(self, corpus_in: str, corpus_out: str, constructs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        corpus = self.corpora.load(corpus_in)
        summary = apply_constructs(corpus, constructs)
        self.corpora.save(corpus, corpus_out)
        return summary
