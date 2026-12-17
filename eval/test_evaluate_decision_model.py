"""Tests for held-out decision-model evaluation summaries and input loading."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "dataset"))
sys.path.insert(0, str(EVAL_DIR))

from evaluate_decision_model import load_programs, parse_args, summarize  # noqa: E402


def test_load_programs_deduplicates_benchmark_rows_and_honors_limit(tmp_path):
    source = tmp_path / "test.jsonl"
    source.write_text(
        "\n".join(json.dumps({"program": program}) for program in (
            "benchmark://blas-v0/1",
            "benchmark://blas-v0/1",
            "benchmark://npb-v0/2",
        )) + "\n",
        encoding="utf-8",
    )

    assert load_programs(source) == ["benchmark://blas-v0/1", "benchmark://npb-v0/2"]
    assert load_programs(source, limit=1) == ["benchmark://blas-v0/1"]


def test_load_programs_rejects_bad_program_rows(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text('{"program":"not-a-benchmark"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid CompilerGym program"):
        load_programs(source)


def test_summary_reports_equal_program_and_dataset_averages():
    summary = summarize({
        "benchmark://blas-v0/1": {
            "program": "benchmark://blas-v0/1",
            "over_oz": 0.1,
            "passes_applied": 3,
            "stop_reason": "model_stop",
        },
        "benchmark://blas-v0/2": {
            "program": "benchmark://blas-v0/2",
            "over_oz": -0.1,
            "passes_applied": 5,
            "stop_reason": "max_passes",
        },
        "benchmark://npb-v0/3": {
            "program": "benchmark://npb-v0/3",
            "over_oz": 0.2,
            "passes_applied": 2,
            "stop_reason": "model_stop",
        },
        "benchmark://npb-v0/4": {
            "program": "benchmark://npb-v0/4",
            "error": "failed",
        },
    })

    assert summary["successfully_scored"] == 3
    assert summary["failed_programs"] == 1
    assert summary["mean_over_oz_percent"] == pytest.approx(20 / 3)
    assert summary["mean_over_oz_percent_equal_dataset"] == pytest.approx(10)
    assert summary["over_oz_outcomes"] == {
        "beats_oz": 2,
        "ties_oz": 0,
        "worse_than_oz": 1,
    }
    assert summary["programs_with_zero_passes"] == 0
    assert summary["datasets"]["blas-v0"]["mean_over_oz_percent"] == pytest.approx(0)
    assert summary["datasets"]["npb-v0"]["programs"] == 1
    assert summary["datasets"]["npb-v0"]["stopped_by_model"] == 1


def test_parse_args_stop_and_max_passes(tmp_path, monkeypatch):
    programs = tmp_path / "test.jsonl"
    programs.write_text('{"program":"benchmark://blas-v0/1"}\n', encoding="utf-8")
    out = tmp_path / "out.jsonl"

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_decision_model.py", "--programs", str(programs), "--out", str(out)],
    )
    default_args = parse_args()
    assert default_args.allow_stop is None
    assert default_args.max_passes == 30
    assert default_args.no_repeat is False
    assert default_args.retry_no_effect is False
    assert default_args.min_stop_confidence is None

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_decision_model.py",
            "--programs",
            str(programs),
            "--out",
            str(out),
            "--no-stop",
            "--no-repeat",
            "--retry-no-effect",
            "--min-stop-confidence",
            "0.55",
            "--max-passes",
            "15",
        ],
    )
    custom_args = parse_args()
    assert custom_args.allow_stop is False
    assert custom_args.max_passes == 15
    assert custom_args.no_repeat is True
    assert custom_args.retry_no_effect is True
    assert custom_args.min_stop_confidence == pytest.approx(0.55)
