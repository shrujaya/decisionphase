"""Tests for loading Compiler-R1's test programs (no CompilerGym needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r1_programs  # noqa: E402
from r1_programs import SUITES, action_name  # noqa: E402

HAVE_CSVS = all(r1_programs.csv_path(s).is_file() for s in SUITES)
TRAJECTORIES = r1_programs.REPO_ROOT / "data" / "compiler_r1" / "trajectories.jsonl"


def test_action_name_keeps_the_authors_flag():
    assert action_name("--sroa") == "-sroa"
    assert action_name("-loop-reduce") == "-loop-reduce"
    # The four passes LLVM 17 removed stay as they are: no to_llvm17() here.
    assert action_name("--prune-eh") == "-prune-eh"
    assert action_name("--early-cse-memssa") == "-early-cse-memssa"


def test_suite_counts_add_up():
    assert sum(SUITES.values()) == 335


def test_load_rejects_a_wrong_count(tmp_path):
    (tmp_path / "val-cbench.csv").write_text(
        "Filename,PassSequence,OverOz\n"
        "test/cbench-v1/cbench-v1_sha.ll,\"['--sroa']\",0.5\n")
    with pytest.raises(ValueError, match="expected 11"):
        r1_programs.load(tmp_path, ["cbench"])
    [program] = r1_programs.load(tmp_path, ["cbench"], check_counts=False)
    assert program == {"suite": "cbench", "filename": "test/cbench-v1/cbench-v1_sha.ll",
                       "program": "benchmark://cbench-v1/sha", "flags": ["--sroa"],
                       "over_oz_authors": 0.5}


@pytest.mark.skipif(not HAVE_CSVS, reason="val-<suite>.csv files not downloaded")
def test_real_files_have_335_programs_none_in_training():
    programs = r1_programs.load()
    assert len(programs) == 335
    assert len({p["filename"] for p in programs}) == 335
    if TRAJECTORIES.is_file():
        with TRAJECTORIES.open(encoding="utf-8") as f:
            seen = set()
            for line in f:
                record = json.loads(line)
                seen.update((record["source_file"], record["program"]))
        assert not [p for p in programs if p["filename"] in seen or p["program"] in seen]
