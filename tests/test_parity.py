"""Parity with the legacy scripts on the full corpus: the package must reproduce their output byte for byte.

Needs CCA_PARITY_DIR, the working directory the scripts ran in (pilot-results/atm on beast: corpus_w_B.json,
corpus_w_B_audit1.json, audit/, cogat_*.json, ../contrast_hub/v7). Skipped elsewhere.
"""
import filecmp
import os
from pathlib import Path

import pytest

ATM = os.environ.get("CCA_PARITY_DIR")
REPO = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.parity, pytest.mark.skipif(not ATM, reason="set CCA_PARITY_DIR to the scripts' working directory")]


def test_apply_audit_round_two_matches_the_corpus_in_use(tmp_path):
    """audit_apply.py made corpus_w_B.json from corpus_w_B_audit1.json and round two; the package makes the same file"""
    from construct_atlas.cli import main
    atm = Path(ATM)
    out = tmp_path / "out.json"
    cwd = os.getcwd()
    os.chdir(atm)   # the provenance recorded in the corpus is the paths as the script was given them
    try:
        main(["apply-audit", "--corpus-in", "corpus_w_B_audit1.json", "--corpus-out", str(out),
              "--proposals", "audit/proposals2.json", "--moves", "audit/task_moves2.json",
              "--normalize", "cogat_normalize.json", "--overrides", "cogat_overrides.json", "--concepts"])
    finally:
        os.chdir(cwd)
    assert filecmp.cmp(out, atm / "corpus_w_B.json", shallow=False)
