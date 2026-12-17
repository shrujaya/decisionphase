#!/usr/bin/env python3
"""Score pass sequences the way Compiler-R1's own code does, for side-by-side comparison with
the numbers in their paper. This is NOT our main score; eval/score_sequences.py is.

Compiler-R1's get_overOz (agent_r1/tool/tools/comiler_autotuning/raw_tool/get_instrcount.py at
commit 89f2059, used by vllm_infer/chat.py to score the model):
  * runs the whole sequence in ONE standalone `opt <flags> -S` call on the textual IR, and
    `opt -Oz -S` for the baseline, with their own LLVM 10.0.0 opt;
  * counts TotalInsts with a compiled counter that includes debug-info intrinsic calls
    (llvm.dbg.*), which CompilerGym's counts leave out;
  * silently keeps the unoptimized IR if opt fails.
We do the same with CompilerGym's own LLVM 10 opt and count instructions in the opt -S text,
so debug calls are counted. Their opt and counter binaries are not run.

This matters most for npb, the only suite whose test programs carry debug info: -Oz keeps the
debug calls, while sequences that drop them look smaller.

Run in the data image, on the authors' .ll files:
    docker compose run --rm data python eval/score_r1_method.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

import r1_programs  # noqa: E402
from r1_programs import SUITES  # noqa: E402
from score_sequences import (DEFAULT_LLVMIR_DIR, DEFAULT_OUT_DIR, SOURCE_LLVMIR,  # noqa: E402
                             read_records, summarize, with_source)

DEFAULT_OPT = Path.home() / ".local" / "share" / "compiler_gym" / "llvm-v0" / "bin" / "opt"
METHOD = "compiler-r1"


def text_count(ll_text: str) -> int:
    """Instructions in textual LLVM IR, debug intrinsic calls included.

    Counts the lines indented by exactly two spaces inside function bodies. Labels are not
    indented; switch cases and landingpad clauses continue on deeper-indented lines; a
    switch's closing ']' is indented by two but is not an instruction.
    """
    count, inside = 0, False
    for line in ll_text.splitlines():
        if line.startswith("define "):
            inside = True
        elif line.startswith("}"):
            inside = False
        elif inside and line.startswith("  ") and not line.startswith("   "):
            if not line.lstrip().startswith((";", "]")):
                count += 1
    return count


def run_opt(opt: Path, ll_text: str, flags: list) -> tuple:
    """(output IR text, error or None). Like Compiler-R1: on failure, return the input."""
    result = subprocess.run([str(opt)] + list(flags) + ["-S"], input=ll_text,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode != 0:
        return ll_text, (result.stderr.strip().splitlines() or ["opt failed"])[-1][:300]
    return result.stdout, None


def r1_over_oz(opt: Path, ll_text: str, flags: list) -> dict:
    """OverOz of one sequence by Compiler-R1's method, with the counts behind it."""
    oz_text, oz_error = run_opt(opt, ll_text, ["-Oz"])
    final_text, final_error = run_opt(opt, ll_text, flags)
    oz_count, final_count = text_count(oz_text), text_count(final_text)
    return {
        "start_count": text_count(ll_text),
        "oz_count": oz_count,
        "final_count": final_count,
        "over_oz": (oz_count - final_count) / oz_count,
        "has_debug_info": "llvm.dbg." in ll_text,
        # Compiler-R1 ignores these and scores the unoptimized IR; we keep them visible.
        "opt_errors": [e for e in (oz_error, final_error) if e],
    }


def score(program: dict, opt: Path) -> dict:
    record = {"suite": program["suite"], "filename": program["filename"],
              "program": program["program"], "source": program["source"], "method": METHOD,
              "n_passes": len(program["flags"]), "over_oz_authors": program["over_oz_authors"],
              "error": None}
    started = time.perf_counter()
    try:
        ll_text = Path(program["path"]).read_text(encoding="utf-8")
        record.update(r1_over_oz(opt, ll_text, program["flags"]))
    except Exception as error:  # noqa: BLE001 - record and keep going
        record["error"] = f"{type(error).__name__}: {error}"[:500]
    record["seconds"] = {"total": time.perf_counter() - started}
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=r1_programs.DEFAULT_DIR,
                        help="folder with the val-<suite>.csv files (downloaded if missing)")
    parser.add_argument("--llvmir-dir", type=Path, default=DEFAULT_LLVMIR_DIR,
                        help="unzipped llvmir_datasets folder (holds test/<dataset>/<file>.ll)")
    parser.add_argument("--suites", nargs="*", choices=list(SUITES), default=list(SUITES))
    parser.add_argument("--opt", type=Path, default=DEFAULT_OPT,
                        help="LLVM 10 opt (default: the one CompilerGym installs)")
    parser.add_argument("--out", type=Path,
                        default=DEFAULT_OUT_DIR / "authors_sequences.compiler-r1-method.jsonl")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.opt.is_file():
        parser.error(f"{args.opt} not found; create a CompilerGym environment once to install it")
    return args


def main() -> int:
    args = parse_args()
    r1_programs.download(args.data_dir, args.suites)
    programs = with_source(r1_programs.load(args.data_dir, args.suites),
                           SOURCE_LLVMIR, args.llvmir_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.out.is_file():
        args.out.unlink()
    done = {r["filename"] for r in read_records(args.out)}
    todo = [p for p in programs if p["filename"] not in done]
    print(f"{len(programs)} programs, {len(programs) - len(todo)} already in {args.out}, "
          f"{len(todo)} to run", flush=True)

    started = time.perf_counter()
    with args.out.open("a", encoding="utf-8") as out, \
            concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for record in pool.map(lambda p: score(p, args.opt), todo):
            out.write(json.dumps(record) + "\n")
            out.flush()
    print(f"wall time {time.perf_counter() - started:.1f}s")

    wanted = {p["filename"] for p in programs}
    records = [r for r in read_records(args.out) if r["filename"] in wanted]
    mismatches = summarize(records, args.suites, args.tolerance)
    with args.out.with_name(args.out.stem + ".mismatches.jsonl").open("w", encoding="utf-8") as f:
        for r in mismatches:
            f.write(json.dumps(r) + "\n")
    opt_failures = [r for r in records if r.get("opt_errors")]
    print(f"{len(mismatches)} mismatches or errors; {len(opt_failures)} programs where opt failed "
          f"and the unoptimized IR was scored (as Compiler-R1 does)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
