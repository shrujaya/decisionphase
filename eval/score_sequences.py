#!/usr/bin/env python3
"""Step 2 of the eval: apply the Compiler-R1 authors' own pass sequences in CompilerGym
(LLVM 10) and compare our OverOz with theirs. This checks the scorer before it scores a model.

OverOz = (Oz count - final count) / Oz count, with LLVM IR instruction counts.
Every program's result is appended to --out as soon as it finishes, and programs already in
--out are skipped, so a cut-off run can be restarted. Mismatches go to <out>.mismatches.jsonl.

--source picks where each program's starting IR comes from: CompilerGym's own copy of the
dataset (compilergym), or the authors' .ll files from llvmir_datasets.zip on the Compiler-R1
releases page (llvmir), loaded with env.make_benchmark().

Run in the data image (CompilerGym needs Python 3.8):
    docker compose run --rm data python eval/score_sequences.py --suites cbench
    docker compose run --rm data python eval/score_sequences.py --source llvmir
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import multiprocessing.util
import statistics
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

import r1_programs  # noqa: E402
from r1_programs import COMPILERGYM_DATASET, SUITES, action_name  # noqa: E402

DEFAULT_OUT_DIR = r1_programs.REPO_ROOT / "data" / "eval"
DEFAULT_LLVMIR_DIR = r1_programs.REPO_ROOT / "data" / "compiler_r1" / "r1_llvmir" / "llvmir_datasets"
SOURCE_COMPILERGYM = "compilergym"
SOURCE_LLVMIR = "llvmir"
SOURCES = (SOURCE_COMPILERGYM, SOURCE_LLVMIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=r1_programs.DEFAULT_DIR,
                        help="folder with the val-<suite>.csv files (downloaded if missing)")
    parser.add_argument("--suites", nargs="*", choices=list(SUITES), default=list(SUITES))
    parser.add_argument("--source", choices=SOURCES, default=SOURCE_COMPILERGYM,
                        help="starting IR: CompilerGym's dataset or the authors' .ll files")
    parser.add_argument("--llvmir-dir", type=Path, default=DEFAULT_LLVMIR_DIR,
                        help="unzipped llvmir_datasets folder (holds test/<dataset>/<file>.ll)")
    parser.add_argument("--out", type=Path,
                        help="per-program results (.jsonl); default "
                             "data/eval/authors_sequences.<source>.jsonl")
    parser.add_argument("--workers", type=int, default=min(8, multiprocessing.cpu_count()),
                        help="parallel CompilerGym environments")
    parser.add_argument("--tolerance", type=float, default=1e-9,
                        help="largest |ours - theirs| that still counts as an exact match")
    parser.add_argument("--overwrite", action="store_true",
                        help="start over instead of resuming an existing --out")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.out is None:
        args.out = DEFAULT_OUT_DIR / f"authors_sequences.{args.source}.jsonl"
    return args


def with_source(programs: list, source: str, llvmir_dir: Path) -> list:
    """Add "source" (and for llvmir the .ll "path") to each program; fail if a file is missing."""
    result = []
    for p in programs:
        p = dict(p, source=source)
        if source == SOURCE_LLVMIR:
            path = llvmir_dir / p["filename"]
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found; unzip llvmir_datasets.zip first")
            p["path"] = str(path)
        result.append(p)
    return result


# ---- worker process -------------------------------------------------------

_env = None
_actions = None


def _get_env():
    global _env, _actions
    if _env is None:
        import compiler_gym

        _env = compiler_gym.make("llvm-v0")  # no observation or reward space: steps stay cheap
        _actions = {name: i for i, name in enumerate(_env.action_space.names)}
    return _env


def _drop_env():
    global _env
    if _env is not None:
        try:
            _env.close()
        except Exception:  # noqa: BLE001 - a crashed service may fail to close
            pass
    _env = None


def _worker_init():
    multiprocessing.util.Finalize(None, _drop_env, exitpriority=10)


def score(program: dict) -> dict:
    """Apply one program's authors' sequence. Never raises: failures go in "error"."""
    record = {
        "suite": program["suite"],
        "filename": program["filename"],
        "program": program["program"],
        "source": program["source"],
        "n_passes": len(program["flags"]),
        "over_oz_authors": program["over_oz_authors"],
        "error": None,
    }
    t0 = time.perf_counter()
    try:
        env = _get_env()
        if program["source"] == SOURCE_LLVMIR:
            env.reset(benchmark=env.make_benchmark(program["path"]))
        else:
            env.reset(benchmark=program["program"])
        t_reset = time.perf_counter()
        start_count = int(env.observation["IrInstructionCount"])
        oz_count = int(env.observation["IrInstructionCountOz"])
        t_oz = time.perf_counter()
        for flag in program["flags"]:
            name = action_name(flag)
            if name not in _actions:
                raise ValueError(f"{flag!r} is not a CompilerGym action")
            _, _, done, info = env.step(_actions[name])
            if done:
                raise RuntimeError(f"CompilerGym ended the episode at {flag!r}: {info}")
        final_count = int(env.observation["IrInstructionCount"])
        t_end = time.perf_counter()
    except Exception as error:  # noqa: BLE001 - record and keep going
        _drop_env()
        record["error"] = f"{type(error).__name__}: {error}"[:500]
        record["seconds"] = {"total": time.perf_counter() - t0}
        return record

    record.update({
        "start_count": start_count,
        "oz_count": oz_count,
        "final_count": final_count,
        "over_oz": (oz_count - final_count) / oz_count,
        "seconds": {"reset": t_reset - t0, "oz": t_oz - t_reset,
                    "passes": t_end - t_oz, "total": t_end - t0},
    })
    return record


# ---- main -----------------------------------------------------------------

def read_records(path: Path) -> list:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def install_datasets(suites: list) -> dict:
    """Download each CompilerGym dataset once, before the workers start, so they don't race."""
    import compiler_gym

    seconds = {}
    with compiler_gym.make("llvm-v0") as env:
        for suite in suites:
            started = time.perf_counter()
            env.datasets[COMPILERGYM_DATASET[suite]].install()
            seconds[suite] = time.perf_counter() - started
            print(f"dataset {COMPILERGYM_DATASET[suite]} ready in {seconds[suite]:.1f}s", flush=True)
    return seconds


def summarize(records: list, suites: list, tolerance: float) -> list:
    """Print a per-suite comparison with the authors' scores; return the mismatched records."""
    by_suite = collections.defaultdict(list)
    for r in records:
        by_suite[r["suite"]].append(r)

    mismatches = []
    print(f"\n{'suite':<11}{'n':>4}{'ok':>4}{'err':>4}{'exact':>6}{'ours':>9}{'theirs':>9}"
          f"{'diff':>8}{'sec/prog':>9}{'max sec':>8}")
    ours_means, theirs_means = [], []
    for suite in suites:
        rows = by_suite.get(suite, [])
        ok = [r for r in rows if r["error"] is None]
        errors = [r for r in rows if r["error"] is not None]
        exact = [r for r in ok if abs(r["over_oz"] - r["over_oz_authors"]) <= tolerance]
        mismatches += [r for r in ok if r not in exact] + errors
        if not rows:
            continue
        # A failed program counts as 0, the same as falling back to -Oz.
        ours = statistics.mean([r["over_oz"] if r["error"] is None else 0.0 for r in rows])
        theirs = statistics.mean(r["over_oz_authors"] for r in rows)
        secs = [r["seconds"]["total"] for r in rows]
        if len(rows) == SUITES[suite]:
            ours_means.append(ours)
            theirs_means.append(theirs)
        print(f"{suite:<11}{len(rows):>4}{len(ok):>4}{len(errors):>4}{len(exact):>6}"
              f"{100 * ours:>8.2f}%{100 * theirs:>8.2f}%{100 * (ours - theirs):>+7.2f}"
              f"{statistics.mean(secs):>9.2f}{max(secs):>8.1f}")
    if len(ours_means) == len(SUITES):
        print(f"{'mean of 7':<27}{100 * statistics.mean(ours_means):>8.2f}%"
              f"{100 * statistics.mean(theirs_means):>8.2f}%")
    return mismatches


def main() -> int:
    args = parse_args()
    r1_programs.download(args.data_dir, args.suites)
    programs = with_source(r1_programs.load(args.data_dir, args.suites),
                           args.source, args.llvmir_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        args.out.unlink(missing_ok=True)
    done = {r["filename"] for r in read_records(args.out)}
    todo = [p for p in programs if p["filename"] not in done]
    print(f"{len(programs)} programs in {', '.join(args.suites)}: {len(programs) - len(todo)} "
          f"already in {args.out}, {len(todo)} to run with {args.workers} worker(s)", flush=True)

    started = time.perf_counter()
    if todo:
        if args.source == SOURCE_COMPILERGYM:
            install_datasets(sorted({p["suite"] for p in todo}, key=list(SUITES).index))
        scoring_started = time.perf_counter()
        ctx = multiprocessing.get_context("spawn")
        pool = ctx.Pool(min(args.workers, len(todo)), initializer=_worker_init)
        with args.out.open("a", encoding="utf-8") as out:
            for i, record in enumerate(pool.imap_unordered(score, todo, chunksize=1), start=1):
                out.write(json.dumps(record) + "\n")
                out.flush()
                status = record["error"] or (f"ours {record['over_oz']:+.4f} "
                                             f"theirs {record['over_oz_authors']:+.4f}")
                print(f"[{i}/{len(todo)}] {record['filename']} "
                      f"{record['seconds']['total']:.1f}s {status}", flush=True)
        pool.close()
        pool.join()
        print(f"\nscoring wall time {time.perf_counter() - scoring_started:.1f}s, "
              f"total including dataset setup {time.perf_counter() - started:.1f}s")

    wanted = {p["filename"] for p in programs}
    records = [r for r in read_records(args.out) if r["filename"] in wanted]
    mismatches = summarize(records, args.suites, args.tolerance)
    mismatch_path = args.out.with_name(args.out.stem + ".mismatches.jsonl")
    with mismatch_path.open("w", encoding="utf-8") as f:
        for r in mismatches:
            f.write(json.dumps(r) + "\n")
    print(f"\n{len(mismatches)} mismatches or errors written to {mismatch_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
