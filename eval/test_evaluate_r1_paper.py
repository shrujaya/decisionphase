"""Tests for evaluating decision models on Compiler-R1's 335 paper programs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "dataset"))
sys.path.insert(0, str(EVAL_DIR))

import evaluate_r1_paper  # noqa: E402
from evaluate_r1_paper import parse_args, score_entry, summarize  # noqa: E402
from r1_programs import SUITES  # noqa: E402


def test_summarize_counts_errors_as_zero_and_averages_suites(monkeypatch):
    monkeypatch.setitem(SUITES, "blas", 2)
    monkeypatch.setitem(SUITES, "cbench", 1)
    summary = summarize(
        {
            "test/blas-v0/blas-v0_1.ll": {
                "suite": "blas",
                "filename": "test/blas-v0/blas-v0_1.ll",
                "program": "benchmark://blas-v0/1",
                "over_oz": 0.10,
                "over_oz_authors": 0.20,
                "passes_applied": 4,
                "stop_reason": "model_stop",
                "r1_method_over_oz": 0.12,
            },
            "test/blas-v0/blas-v0_2.ll": {
                "suite": "blas",
                "filename": "test/blas-v0/blas-v0_2.ll",
                "program": "benchmark://blas-v0/2",
                "over_oz_authors": 0.00,
                "error": "RuntimeError: failed to load",
            },
            "test/cbench-v1/cbench-v1_qsort.ll": {
                "suite": "cbench",
                "filename": "test/cbench-v1/cbench-v1_qsort.ll",
                "program": "benchmark://cbench-v1/qsort",
                "over_oz": 0.20,
                "over_oz_authors": 0.30,
                "passes_applied": 30,
                "stop_reason": "max_passes",
                "r1_method_over_oz": 0.22,
            },
        },
        ["blas", "cbench"],
    )

    assert summary["programs_total"] == 3
    assert summary["successfully_scored"] == 2
    assert summary["failed_programs"] == 1
    assert summary["suites"]["blas"]["mean_over_oz_with_failures_as_zero_percent"] == pytest.approx(5.0)
    assert summary["suites"]["blas"]["mean_over_oz_successful_percent"] == pytest.approx(10.0)
    assert summary["suites"]["cbench"]["mean_over_oz_with_failures_as_zero_percent"] == pytest.approx(20.0)
    assert summary["mean_of_suite_means_percent"] == pytest.approx(12.5)
    assert summary["authors_mean_of_suite_means_percent"] == pytest.approx(20.0)
    assert summary["r1_method_mean_of_suite_means_percent"] == pytest.approx(14.0)


def test_score_entry_falls_back_to_compilergym_when_enabled(tmp_path, monkeypatch):
    ll_path = tmp_path / "toy.ll"
    ll_path.write_text("; empty", encoding="utf-8")
    calls = []

    class FakeEnv:
        class _Datasets:
            def __getitem__(self, name):
                return self

            def install(self):
                pass

        datasets = _Datasets()

    def fake_run_inference(env, decide, benchmark=None, ir_file=None, max_passes=30, allow_stop=None, **kwargs):
        calls.append((benchmark, ir_file))
        if ir_file is not None:
            raise RuntimeError("clang crashed")
        return {
            "program": benchmark,
            "stop_reason": "max_passes",
            "passes_applied": 2,
            "passes": ["mem2reg", "instcombine"],
            "over_oz": 0.05,
            "over_oz_percent": 5.0,
        }

    monkeypatch.setattr(evaluate_r1_paper, "run_inference", fake_run_inference)
    entry = {
        "suite": "opencv",
        "filename": "test/opencv-v0/opencv-v0_371.ll",
        "program": "benchmark://opencv-v0/371",
        "source": "llvmir",
        "path": str(ll_path),
        "over_oz_authors": 0.0,
    }
    no_fallback = score_entry(FakeEnv(), entry, lambda s: "mem2reg", 30, False, False)
    assert "error" in no_fallback

    with_fallback = score_entry(FakeEnv(), entry, lambda s: "mem2reg", 30, False, True)
    assert with_fallback["source_fallback"] == "compilergym"
    assert with_fallback["over_oz"] == 0.05
    assert calls[-1][0] == "benchmark://opencv-v0/371"


def test_parse_args_r1_paper_flags(tmp_path, monkeypatch):
    out = tmp_path / "r1.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_r1_paper.py",
            "--out",
            str(out),
            "--no-stop",
            "--no-repeat",
            "--retry-no-effect",
            "--min-stop-confidence",
            "0.6",
            "--max-passes",
            "20",
            "--source",
            "compilergym",
        ],
    )
    args = parse_args()
    assert args.allow_stop is False
    assert args.no_repeat is True
    assert args.retry_no_effect is True
    assert args.min_stop_confidence == pytest.approx(0.6)
    assert args.max_passes == 20
    assert args.source == "compilergym"
