#!/usr/bin/env python3
"""Evaluate a decision checkpoint on every unique program in a JSONL split."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "dataset"))
sys.path.insert(0, str(SCRIPT_DIR))

from run_decision_model import (  # noqa: E402
    MAX_INFERENCE_PASSES,
    add_inference_options,
    request_decision,
    request_decision_details,
    run_inference,
    validate_inference_options,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--programs", type=Path, required=True,
                        help="Held-out split JSONL containing a 'program' field")
    parser.add_argument("--out", type=Path, required=True,
                        help="Per-program results JSONL; completed programs are resumed")
    parser.add_argument("--summary", type=Path,
                        help="Summary JSON (default: same path as --out with .summary.json)")
    parser.add_argument("--decision-url", default="http://127.0.0.1:8765/predict")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-programs", type=int,
                        help="Optional limit for a smoke run; default evaluates the full split")
    add_inference_options(parser)
    args = parser.parse_args()
    args.programs = args.programs.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if args.summary is None:
        args.summary = args.out.with_suffix(".summary.json")
    else:
        args.summary = args.summary.expanduser().resolve()
    if not args.programs.is_file():
        parser.error(f"Programs split not found: {args.programs}")
    validate_inference_options(parser, args)
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.max_programs is not None and args.max_programs < 1:
        parser.error("--max-programs must be at least 1")
    return args


def load_programs(path: Path, limit: Optional[int] = None) -> list:
    programs = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                program = row["program"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: expected JSON with a 'program' field") \
                    from error
            if not isinstance(program, str) or not program.startswith("benchmark://"):
                raise ValueError(f"{path}:{line_number}: invalid CompilerGym program {program!r}")
            if program not in seen:
                seen.add(program)
                programs.append(program)
                if limit is not None and len(programs) >= limit:
                    break
    if not programs:
        raise ValueError(f"No program benchmarks found in {path}")
    return programs


def read_previous_results(path: Path) -> dict:
    previous = {}
    if not path.is_file():
        return previous
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
                program = result["program"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: invalid prior result") from error
            previous[program] = result
    return previous


def summarize(results: dict) -> dict:
    successful = [result for result in results.values() if "error" not in result]
    errors = [result for result in results.values() if "error" in result]
    if not successful:
        raise RuntimeError(f"No programs were scored successfully; {len(errors)} failed.")

    by_dataset = collections.defaultdict(list)
    for result in successful:
        dataset = result["program"].split("://", 1)[1].split("/", 1)[0]
        by_dataset[dataset].append(result)
    scores = [result["over_oz"] for result in successful]
    outcome_counts = {
        "beats_oz": sum(score > 0 for score in scores),
        "ties_oz": sum(score == 0 for score in scores),
        "worse_than_oz": sum(score < 0 for score in scores),
    }

    def metrics(rows: list) -> dict:
        scores = [row["over_oz"] for row in rows]
        return {
            "programs": len(rows),
            "mean_over_oz": statistics.mean(scores),
            "mean_over_oz_percent": 100.0 * statistics.mean(scores),
            "median_over_oz_percent": 100.0 * statistics.median(scores),
            "mean_passes_applied": statistics.mean(row["passes_applied"] for row in rows),
            "stopped_by_model": sum(row["stop_reason"] == "model_stop" for row in rows),
            "reached_pass_limit": sum(row["stop_reason"] == "max_passes" for row in rows),
        }

    return {
        "compiler": "CompilerGym llvm-v0 (LLVM 10)",
        "scoring": "OverOz = (IrInstructionCountOz - final IrInstructionCount) / "
                   "IrInstructionCountOz",
        "successfully_scored": len(successful),
        "failed_programs": len(errors),
        "mean_over_oz": statistics.mean(scores),
        "mean_over_oz_percent": 100.0 * statistics.mean(scores),
        "mean_over_oz_percent_equal_dataset": 100.0 * statistics.mean(
            statistics.mean(result["over_oz"] for result in rows)
            for rows in by_dataset.values()
        ),
        "mean_passes_applied": statistics.mean(
            result["passes_applied"] for result in successful
        ),
        "programs_with_zero_passes": sum(
            result["passes_applied"] == 0 for result in successful
        ),
        "over_oz_outcomes": outcome_counts,
        "datasets": {name: metrics(rows) for name, rows in sorted(by_dataset.items())},
        "errors": errors,
    }


def append_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(result) + "\n")
        output.flush()


def write_results(path: Path, results: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for result in results.values():
            output.write(json.dumps(result) + "\n")
    temporary.replace(path)


def install_datasets(env, programs: list) -> None:
    datasets = sorted({
        program.split("://", 1)[1].split("/", 1)[0]
        for program in programs
    })
    for name in datasets:
        print(f"Installing CompilerGym dataset {name}", flush=True)
        env.datasets[name].install()


def main() -> int:
    args = parse_args()
    programs = load_programs(args.programs, args.max_programs)
    results = read_previous_results(args.out)
    results = {program: results[program] for program in programs if program in results}
    todo = [program for program in programs
            if program not in results or "error" in results[program]]
    completed = sum(program in results and "error" not in results[program]
                    for program in programs)
    print(f"{len(programs)} unique programs; {completed} already complete; "
          f"{len(todo)} to score", flush=True)
    if todo:
        import compiler_gym

        requester = (
            request_decision_details
            if (args.no_repeat or args.retry_no_effect or args.min_stop_confidence is not None)
            else request_decision
        )
        with compiler_gym.make("llvm-v0") as env:
            install_datasets(env, todo)
            for index, program in enumerate(todo, start=1):
                started = time.perf_counter()
                try:
                    result = run_inference(
                        env,
                        lambda state: requester(
                            args.decision_url,
                            state,
                            args.request_timeout,
                            allow_stop=args.allow_stop,
                        ),
                        benchmark=program,
                        max_passes=args.max_passes,
                        allow_stop=args.allow_stop,
                        no_repeat=args.no_repeat,
                        retry_no_effect=args.retry_no_effect,
                        min_stop_confidence=args.min_stop_confidence,
                    )
                except (RuntimeError, ValueError, OSError, urllib.error.URLError) as error:
                    result = {"program": program, "error": f"{type(error).__name__}: {error}"}
                results[program] = result
                append_result(args.out, result)
                if "error" in result:
                    print(f"[{index}/{len(todo)}] {program}: ERROR {result['error']}",
                          file=sys.stderr, flush=True)
                else:
                    print(
                        f"[{index}/{len(todo)}] {program}: "
                        f"{result['passes_applied']} passes, "
                        f"OverOz {result['over_oz_percent']:+.2f}% "
                        f"({time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )

    write_results(args.out, results)
    summary = summarize(results)
    summary.update({
        "checkpoint_split": str(args.programs),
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
    return 0 if not summary["failed_programs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
