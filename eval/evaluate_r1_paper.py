#!/usr/bin/env python3
"""Evaluate a decision checkpoint on Compiler-R1's 335 paper test programs."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
import urllib.error
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "dataset"))
sys.path.insert(0, str(SCRIPT_DIR))

import r1_programs  # noqa: E402
from evaluate_decision_model import append_result, write_results  # noqa: E402
from pass_map import compilergym_action  # noqa: E402
from r1_programs import COMPILERGYM_DATASET, SUITES  # noqa: E402
from run_decision_model import (  # noqa: E402
    MAX_INFERENCE_PASSES,
    add_inference_options,
    request_decision,
    request_decision_details,
    run_inference,
    validate_inference_options,
)
from score_r1_method import DEFAULT_OPT, r1_over_oz  # noqa: E402
from score_sequences import (  # noqa: E402
    DEFAULT_LLVMIR_DIR,
    SOURCE_COMPILERGYM,
    SOURCE_LLVMIR,
    SOURCES,
    read_records,
    with_source,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=r1_programs.DEFAULT_DIR,
                        help="Folder with val-<suite>.csv files (downloaded if missing)")
    parser.add_argument("--llvmir-dir", type=Path, default=DEFAULT_LLVMIR_DIR,
                        help="Unzipped llvmir_datasets folder (holds test/<dataset>/<file>.ll)")
    parser.add_argument("--source", choices=SOURCES, default=SOURCE_LLVMIR,
                        help="Starting IR: authors' .ll files (llvmir) or CompilerGym's copies")
    parser.add_argument("--fallback-compilergym", action="store_true",
                        help="When --source llvmir fails to load a .ll file, retry CompilerGym's copy")
    parser.add_argument("--suites", nargs="*", choices=list(SUITES), default=list(SUITES))
    parser.add_argument("--out", type=Path, required=True,
                        help="Per-program results JSONL; completed programs are resumed")
    parser.add_argument("--summary", type=Path,
                        help="Summary JSON (default: same path as --out with .summary.json)")
    parser.add_argument("--decision-url", default="http://127.0.0.1:8765/predict")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-programs", type=int,
                        help="Optional limit for a smoke run; default evaluates all selected suites")
    parser.add_argument("--score-r1-method", action="store_true",
                        help="Also compute Compiler-R1's single-opt OverOz (counting debug calls) on .ll files")
    parser.add_argument("--r1-opt", type=Path, default=DEFAULT_OPT,
                        help="LLVM 10 opt binary used with --score-r1-method")
    parser.add_argument("--overwrite", action="store_true",
                        help="Start over instead of resuming an existing --out")
    add_inference_options(parser)
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.llvmir_dir = args.llvmir_dir.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    args.r1_opt = args.r1_opt.expanduser().resolve()
    if args.summary is None:
        args.summary = args.out.with_suffix(".summary.json")
    else:
        args.summary = args.summary.expanduser().resolve()
    validate_inference_options(parser, args)
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.max_programs is not None and args.max_programs < 1:
        parser.error("--max-programs must be at least 1")
    if args.score_r1_method and args.source != SOURCE_LLVMIR:
        parser.error("--score-r1-method requires --source llvmir")
    if args.score_r1_method and not args.r1_opt.is_file():
        parser.error(f"--r1-opt binary not found: {args.r1_opt}")
    return args


def install_suite_datasets(env, entries: list) -> None:
    datasets = sorted({COMPILERGYM_DATASET[entry["suite"]] for entry in entries})
    for name in datasets:
        print(f"Installing CompilerGym dataset {name}", flush=True)
        env.datasets[name].install()


def score_entry(
    env,
    entry: dict,
    decide,
    max_passes: int,
    allow_stop: Optional[bool],
    fallback_compilergym: bool = False,
    r1_opt: Optional[Path] = None,
    no_repeat: bool = False,
    retry_no_effect: bool = False,
    min_stop_confidence: Optional[float] = None,
) -> dict:
    """Run inference on one 335-program entry, catching per-program errors."""
    meta = {
        "suite": entry["suite"],
        "filename": entry["filename"],
        "program": entry["program"],
        "source": entry["source"],
        "over_oz_authors": entry["over_oz_authors"],
    }
    if "path" in entry:
        meta["ir_path"] = entry["path"]

    try:
        if entry["source"] == SOURCE_LLVMIR:
            try:
                result = run_inference(
                    env,
                    decide,
                    ir_file=Path(entry["path"]),
                    max_passes=max_passes,
                    allow_stop=allow_stop,
                    no_repeat=no_repeat,
                    retry_no_effect=retry_no_effect,
                    min_stop_confidence=min_stop_confidence,
                )
            except (RuntimeError, ValueError, OSError) as error:
                if not fallback_compilergym:
                    raise
                env.datasets[COMPILERGYM_DATASET[entry["suite"]]].install()
                result = run_inference(
                    env,
                    decide,
                    benchmark=entry["program"],
                    max_passes=max_passes,
                    allow_stop=allow_stop,
                    no_repeat=no_repeat,
                    retry_no_effect=retry_no_effect,
                    min_stop_confidence=min_stop_confidence,
                )
                meta["source_fallback"] = SOURCE_COMPILERGYM
                meta["llvmir_error"] = f"{type(error).__name__}: {error}"
        else:
            result = run_inference(
                env,
                decide,
                benchmark=entry["program"],
                max_passes=max_passes,
                allow_stop=allow_stop,
                no_repeat=no_repeat,
                retry_no_effect=retry_no_effect,
                min_stop_confidence=min_stop_confidence,
            )
    except (RuntimeError, ValueError, OSError, urllib.error.URLError) as error:
        return {**meta, "error": f"{type(error).__name__}: {error}"}

    record = {**result, **meta}
    if r1_opt is not None and entry["source"] == SOURCE_LLVMIR:
        ll_text = Path(entry["path"]).read_text(encoding="utf-8")
        flags = [compilergym_action(p) for p in record["passes"]]
        r1_score = r1_over_oz(r1_opt, ll_text, flags)
        record["r1_method_over_oz"] = r1_score["over_oz"]
        record["r1_method_over_oz_percent"] = 100.0 * r1_score["over_oz"]
        record["r1_method_has_debug_info"] = r1_score["has_debug_info"]
        if r1_score["opt_errors"]:
            record["r1_method_opt_errors"] = r1_score["opt_errors"]
    return record


def summarize(results: dict, suites: list) -> dict:
    """Summarize per-program results using Compiler-R1's suite-mean convention."""
    all_rows = list(results.values())
    successful = [r for r in all_rows if "error" not in r]
    errors = [r for r in all_rows if "error" in r]
    if not successful:
        raise RuntimeError(f"No programs were scored successfully; {len(errors)} failed.")

    by_suite = collections.defaultdict(list)
    for r in all_rows:
        by_suite[r["suite"]].append(r)

    suite_summaries = {}
    suite_means_zero_err = []
    suite_means_authors = []
    suite_means_r1_method = []

    for suite in suites:
        rows = by_suite.get(suite, [])
        if not rows:
            continue
        ok = [r for r in rows if "error" not in r]
        errs = [r for r in rows if "error" in r]
        # Failed programs count as 0.0 (equivalent to falling back to -Oz), matching score_sequences.py.
        zero_err_scores = [r["over_oz"] if "error" not in r else 0.0 for r in rows]
        mean_zero_err = statistics.mean(zero_err_scores)
        mean_authors = statistics.mean(r["over_oz_authors"] for r in rows)
        if len(rows) == SUITES[suite]:
            suite_means_zero_err.append(mean_zero_err)
            suite_means_authors.append(mean_authors)

        entry = {
            "programs": len(rows),
            "successfully_scored": len(ok),
            "failed_programs": len(errs),
            "mean_over_oz_with_failures_as_zero": mean_zero_err,
            "mean_over_oz_with_failures_as_zero_percent": 100.0 * mean_zero_err,
            "authors_over_oz_percent": 100.0 * mean_authors,
            "mean_over_oz_successful_percent": (
                100.0 * statistics.mean(r["over_oz"] for r in ok) if ok else None
            ),
            "median_over_oz_successful_percent": (
                100.0 * statistics.median(r["over_oz"] for r in ok) if ok else None
            ),
            "mean_passes_applied": (
                statistics.mean(r["passes_applied"] for r in ok) if ok else 0.0
            ),
            "stopped_by_model": sum(r["stop_reason"] == "model_stop" for r in ok),
            "reached_pass_limit": sum(r["stop_reason"] == "max_passes" for r in ok),
        }
        r1_vals = [r["r1_method_over_oz"] for r in ok if "r1_method_over_oz" in r]
        if r1_vals:
            r1_with_zero = [r.get("r1_method_over_oz", 0.0) if "error" not in r else 0.0 for r in rows]
            mean_r1 = statistics.mean(r1_with_zero)
            entry["r1_method_over_oz_percent"] = 100.0 * mean_r1
            if len(rows) == SUITES[suite]:
                suite_means_r1_method.append(mean_r1)
        suite_summaries[suite] = entry

    scores_ok = [r["over_oz"] for r in successful]
    zero_err_all = [r["over_oz"] if "error" not in r else 0.0 for r in all_rows]
    summary = {
        "compiler": "CompilerGym llvm-v0 (LLVM 10)",
        "scoring": "OverOz = (IrInstructionCountOz - final IrInstructionCount) / "
                   "IrInstructionCountOz",
        "programs_total": len(all_rows),
        "successfully_scored": len(successful),
        "failed_programs": len(errors),
        "mean_over_oz_with_failures_as_zero_percent": 100.0 * statistics.mean(zero_err_all),
        "mean_over_oz_successful_percent": 100.0 * statistics.mean(scores_ok),
        "mean_of_suite_means_percent": (
            100.0 * statistics.mean(suite_means_zero_err) if suite_means_zero_err else None
        ),
        "authors_mean_of_suite_means_percent": (
            100.0 * statistics.mean(suite_means_authors) if suite_means_authors else None
        ),
        "mean_passes_applied": statistics.mean(r["passes_applied"] for r in successful),
        "programs_with_zero_passes": sum(r["passes_applied"] == 0 for r in successful),
        "over_oz_outcomes": {
            "beats_oz": sum(s > 0 for s in scores_ok),
            "ties_oz": sum(s == 0 for s in scores_ok),
            "worse_than_oz": sum(s < 0 for s in scores_ok),
        },
        "suites": suite_summaries,
        "errors": errors,
    }
    if suite_means_r1_method and len(suite_means_r1_method) == len(suite_means_zero_err):
        summary["r1_method_mean_of_suite_means_percent"] = 100.0 * statistics.mean(
            suite_means_r1_method
        )
    return summary


def main() -> int:
    args = parse_args()
    r1_programs.download(args.data_dir, args.suites)
    programs = with_source(
        r1_programs.load(args.data_dir, args.suites),
        args.source,
        args.llvmir_dir,
    )
    if args.max_programs is not None:
        programs = programs[:args.max_programs]

    if args.overwrite:
        args.out.unlink(missing_ok=True)
    previous = {
        r["filename"]: r for r in read_records(args.out) if isinstance(r, dict) and "filename" in r
    }
    results = {e["filename"]: previous[e["filename"]] for e in programs if e["filename"] in previous}
    todo = [
        e for e in programs
        if e["filename"] not in results or "error" in results[e["filename"]]
    ]
    completed = sum(
        e["filename"] in results and "error" not in results[e["filename"]] for e in programs
    )
    print(f"{len(programs)} R1 paper programs ({args.source}); {completed} already complete; "
          f"{len(todo)} to score", flush=True)

    if todo:
        import compiler_gym

        r1_opt = args.r1_opt if args.score_r1_method else None
        requester = (
            request_decision_details
            if (args.no_repeat or args.retry_no_effect or args.min_stop_confidence is not None)
            else request_decision
        )
        decide = lambda state: requester(
            args.decision_url, state, args.request_timeout, allow_stop=args.allow_stop
        )
        with compiler_gym.make("llvm-v0") as env:
            if args.source == SOURCE_COMPILERGYM or args.fallback_compilergym:
                install_suite_datasets(env, todo)
            for index, entry in enumerate(todo, start=1):
                started = time.perf_counter()
                record = score_entry(
                    env,
                    entry,
                    decide,
                    max_passes=args.max_passes,
                    allow_stop=args.allow_stop,
                    fallback_compilergym=args.fallback_compilergym,
                    r1_opt=r1_opt,
                    no_repeat=args.no_repeat,
                    retry_no_effect=args.retry_no_effect,
                    min_stop_confidence=args.min_stop_confidence,
                )
                results[entry["filename"]] = record
                append_result(args.out, record)
                if "error" in record:
                    print(f"[{index}/{len(todo)}] {entry['filename']}: ERROR {record['error']}",
                          file=sys.stderr, flush=True)
                else:
                    print(
                        f"[{index}/{len(todo)}] {entry['filename']}: "
                        f"{record['passes_applied']} passes, "
                        f"OverOz {record['over_oz_percent']:+.2f}% "
                        f"(authors {100.0 * entry['over_oz_authors']:+.2f}%, "
                        f"{time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )

    write_results(args.out, results)
    summary = summarize(results, args.suites)
    summary.update({
        "source": args.source,
        "fallback_compilergym": args.fallback_compilergym,
        "programs_requested": len(programs),
        "results_jsonl": str(args.out),
        "max_passes": args.max_passes,
        "no_repeat": args.no_repeat,
        "retry_no_effect": args.retry_no_effect,
        **({"min_stop_confidence": args.min_stop_confidence}
           if args.min_stop_confidence is not None else {}),
        **({"allow_stop": args.allow_stop} if args.allow_stop is not None else {}),
    })
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
