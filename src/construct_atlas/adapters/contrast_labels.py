"""Adapters for the contrast labelling.

- `LabelDirectory`: a directory with `labels.jsonl` (one line per labelled item) and `failures.jsonl`. Each line is
  written with one `write` on a file opened for appending, so a run killed between items loses nothing; a last line
  cut by a kill mid-write is removed when the directory is opened again, and its item labelled again.
- `CodexReader`: pondie's `CodexCaller` (`codex exec` on the `codex login` account, the schema as `--output-schema`,
  API keys stripped from the environment). It waits out a spent usage limit, printing "codex usage limit; waiting
  until ..." to stderr; `scripts/label_contrasts.sh` stops the run there instead. Needs pondie importable.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping


class LabelDirectory:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.labels, self.failures = self.dir / "labels.jsonl", self.dir / "failures.jsonl"
        for path in (self.labels, self.failures):
            if path.exists():
                _drop_cut_line(path)

    def done(self) -> set[str]:
        return {x["item"] for x in read_lines(self.labels)}

    def write(self, record: Mapping[str, Any]) -> None:
        _append(self.labels, record)

    def fail(self, record: Mapping[str, Any]) -> None:
        _append(self.failures, record)


def read_lines(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path: Path, record: Mapping[str, Any]) -> None:
    data = (json.dumps(record, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _drop_cut_line(path: Path) -> None:
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1
        print(f"{path}: removed a line cut mid-write ({len(data) - keep} bytes)", file=sys.stderr)
        with open(path, "r+b") as f:
            f.truncate(keep)


class CodexReader:
    def __init__(self, model: str, effort: str, attempts: int = 3):
        from pondie.extraction import llm
        from pondie.extraction.models import ModelCall
        self._codex, self._call = llm.CodexCaller(), ModelCall
        self.model, self.effort, self.attempts = model, effort, attempts

    def ask(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        reply = self._codex(self._call(model=self.model, prompt=prompt, system=system, effort=self.effort,
                                       attempts=self.attempts, json_schema=dict(schema)),
                            paper="contrast-labels", stage="contrast-labels")
        return reply.payload
