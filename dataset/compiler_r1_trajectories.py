#!/usr/bin/env python3
"""Replay Compiler-R1 pass sequences in CompilerGym and record AutoPhase features after every pass.

Each output line is one program, in the format dataset/build_rows.py reads:
    {"program": URI, "passes": [30 LLVM 17 names], "features": [31 lists of 56 ints], ...}
features[0] describes the unoptimized program and features[i] the program after passes[:i].
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import multiprocessing
import multiprocessing.util
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_rows import FEATURE_NAMES  # noqa: E402
from pass_map import benchmark_uri, compilergym_action, to_llvm17  # noqa: E402

COMPILER_R1_COMMIT = "89f205966d0c155a7b238c5f760df9243b4c650d"
CSV_URL = (
    "https://raw.githubusercontent.com/Mind4Compiler/Compiler-R1/"
    f"{COMPILER_R1_COMMIT}/examples/data_preprocess/Experiment_1_2.csv"
)
DEFAULT_CSV = REPO_ROOT / "data" / "compiler_r1" / "Experiment_1_2.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "compiler_r1" / "trajectories.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="Compiler-R1 Experiment_1_2.csv (downloaded if missing)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output .jsonl")
    parser.add_argument("--datasets", nargs="*",
                        help="only these CompilerGym datasets, e.g. blas-v0 opencv-v0")
    parser.add_argument("--limit", type=int, help="process at most this many CSV rows")
    parser.add_argument("--seed", type=int, default=0,
                        help="shuffle seed used with --limit (default: 0)")
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() // 2),
                        help="parallel CompilerGym environments")
    parser.add_argument("--overwrite", action="store_true",
                        help="start over instead of resuming an existing --out file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def read_csv(path: Path) -> list:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CSV_URL} -> {path}", flush=True)
        urllib.request.urlretrieve(CSV_URL, path)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_rows(rows: list, datasets: Optional[list], limit: Optional[int], seed: int) -> list:
    if datasets:
        wanted = set(datasets)
        rows = [r for r in rows if r["Filename"].split("/")[-2] in wanted]
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


# ---- worker process -------------------------------------------------------

_env = None
_action_index = None


def _get_env():
    global _env, _action_index
    if _env is None:
        import compiler_gym

        _env = compiler_gym.make("llvm-v0")
        _action_index = {name: i for i, name in enumerate(_env.action_space.names)}
    return _env


def _drop_env():
    global _env
    if _env is not None:
        try:
            _env.close()
        except Exception:  # noqa: BLE001 - a crashed service may fail to close
            pass
    _env = None


def _features(env) -> list:
    values = [int(v) for v in env.observation["Autophase"].tolist()]
    if len(values) != len(FEATURE_NAMES):
        raise RuntimeError(f"expected {len(FEATURE_NAMES)} AutoPhase features, got {len(values)}")
    return values


def replay(row: dict) -> dict:
    """Run one CSV row. Returns a trajectory record, or {"error": ...}."""
    filename = row["Filename"]
    uri = benchmark_uri(filename)
    try:
        original = ast.literal_eval(row["PassSequence"])
        passes = [to_llvm17(flag) for flag in original]
        env = _get_env()
        env.reset(benchmark=uri)
        oz_count = int(env.observation["IrInstructionCountOz"])
        features = [_features(env)]
        for name in passes:
            env.step(_action_index[compilergym_action(name)])
            features.append(_features(env))
        final_count = int(env.observation["IrInstructionCount"])
    except Exception as error:  # noqa: BLE001 - record and keep going
        _drop_env()  # the service may be in a bad state; start fresh next time
        return {"program": uri, "source_file": filename,
                "error": f"{type(error).__name__}: {error}"[:500]}

    return {
        "program": uri,
        "source_file": filename,
        "passes": passes,
        "features": features,
        "original_passes": [flag.lstrip("-") for flag in original],
        "inst_count_start": features[0][FEATURE_NAMES.index("TotalInsts")],
        "inst_count_final": final_count,
        "inst_count_oz": oz_count,
        # Same definition as Compiler-R1's OverOz: positive means fewer instructions than -Oz.
        "over_oz": (oz_count - final_count) / oz_count if oz_count else 0.0,
        "over_oz_compiler_r1": float(row["OverOz"]),
    }


def _worker_init():
    # Runs when the pool closes normally, so each worker shuts down its CompilerGym service.
    multiprocessing.util.Finalize(None, _drop_env, exitpriority=10)


# ---- main -----------------------------------------------------------------

def already_done(out: Path, errors: Path) -> set:
    done = set()
    for path in (out, errors):
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done.add(json.loads(line)["source_file"])
    return done


def main() -> int:
    args = parse_args()
    errors_path = args.out.with_name(args.out.stem + ".errors.jsonl")
    try:
        rows = select_rows(read_csv(args.csv), args.datasets, args.limit, args.seed)
    except (OSError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for path in (args.out, errors_path):
            path.unlink(missing_ok=True)
    done = already_done(args.out, errors_path)
    todo = [r for r in rows if r["Filename"] not in done]
    print(f"{len(rows)} selected rows, {len(rows) - len(todo)} already done, "
          f"{len(todo)} to run with {args.workers} worker(s)", flush=True)
    if not todo:
        return 0

    ok = failed = 0
    started = time.time()
    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(args.workers, initializer=_worker_init)
    with args.out.open("a", encoding="utf-8") as out, \
            errors_path.open("a", encoding="utf-8") as errors:
        for i, record in enumerate(pool.imap_unordered(replay, todo, chunksize=1), start=1):
            if "error" in record:
                errors.write(json.dumps(record) + "\n")
                errors.flush()
                failed += 1
            else:
                out.write(json.dumps(record) + "\n")
                out.flush()
                ok += 1
            if i % 25 == 0 or i == len(todo):
                rate = i / max(time.time() - started, 1e-9)
                print(f"[{i}/{len(todo)}] ok={ok} failed={failed} "
                      f"({rate:.2f} programs/s)", flush=True)
    pool.close()
    pool.join()

    print(f"Wrote {ok} trajectories to {args.out}; {failed} failures in {errors_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
