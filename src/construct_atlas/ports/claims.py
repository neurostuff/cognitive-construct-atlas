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
    """Per article with a record (adapter: the migration's records directory, features by Neurostore's own code)."""

    def comparisons(self, article: str) -> Optional[Sequence[Mapping[str, Any]]]:
        """each record analysis: its `features` (Neurostore's analysis features); None when the article has no record"""

    def conditions(self) -> Iterator[tuple[str, str, str, Sequence[str]]]:
        """every condition of every record: (article, canonical task, condition name, its own atoms, leaving out
        those the record states of the whole task)"""

    def paper(self, article: str) -> Optional[str]:
        """the article's Neurostore paper (base study id)"""
