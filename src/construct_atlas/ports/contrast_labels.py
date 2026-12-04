"""What the contrast labelling writes to: the labels, appended one item at a time so a stopped run resumes."""
from __future__ import annotations

from typing import Any, Mapping, Protocol


class LabelStore(Protocol):
    """The labels (adapter: JSON lines, one line per labelled item, and one per failed call)."""

    def done(self) -> set[str]:
        """the items already labelled"""

    def write(self, record: Mapping[str, Any]) -> None:
        """one labelled item, kept even if the run stops right after"""

    def fail(self, record: Mapping[str, Any]) -> None:
        """one call that gave no usable reply"""
