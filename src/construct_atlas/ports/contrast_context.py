"""What the contrast context reads: each paper's record analyses, its sentences, a tokenizer, and the tasks' constructs."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol, Sequence

from ..domain.contrast_context import RecordAnalysis


class RecordAnalyses(Protocol):
    """The records (adapter: the migration's records directory, features by Neurostore's own code)."""

    def article(self, paper: str) -> Optional[str]:
        """the article of the paper's record, None when it has none"""

    def analyses(self, paper: str) -> Optional[Sequence[RecordAnalysis]]:
        """every analysis of the paper's record, None when it has none"""


class PaperText(Protocol):
    """An article's full text as sentences (adapter: the ns-pond catalog's passages text, read-only)."""

    def units(self, article: str) -> tuple[Optional[Sequence[Mapping[str, Any]]], str]:
        """(sentences, "") or (None, why there are none)"""


class Tokens(Protocol):
    """The cross-encoder's tokenizer (adapter: a Hugging Face tokenizer.json)."""

    def count(self, text: str) -> int:
        """tokens in text, without the special tokens"""

    def truncate(self, text: str, n: int) -> str:
        """text cut to at most n tokens"""


class TaskConstructs(Protocol):
    """The constructs of each task (adapter: a corpus's concept parents of task nodes)."""

    def constructs(self, tasks: Sequence[str]) -> list[str]:
        """the display names of the tasks' constructs"""
