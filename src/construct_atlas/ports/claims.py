"""What the claims search reads: each paper's sentences, its record's comparisons and conditions, and the construct terms."""
from __future__ import annotations

from typing import Any, Iterator, Mapping, Optional, Protocol, Sequence


class PaperTexts(Protocol):
    """Papers as sentences (adapter: the construct-claims catalog's paper files): `{"article", "targets", "units":
    [{"i", "text", "section"}]}`; `targets` are the task ids a literature paper was found for."""

    def refs(self) -> Sequence[Any]:
        """one reference per paper, cheap to pass to a worker process"""

    def load(self, ref: Any) -> Mapping[str, Any]: ...


class RecordConditions(Protocol):
    """The records (adapter: the migration's records directory, features by Neurostore's own code)."""

    def articles(self, with_features: set[str], workers: int) -> Iterator[tuple[str, Optional[Sequence], Sequence]]:
        """per record: (article, each record analysis's `features` when the article is in `with_features`, else None,
        and every condition as (canonical task, name, its own atoms, leaving out those stated of the whole task))"""

    def paper(self, article: str) -> Optional[str]:
        """the article's Neurostore paper (base study id)"""
