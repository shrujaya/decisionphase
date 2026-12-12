#!/usr/bin/env python3
"""Turn trajectories into decision-model train / validation / test JSONL files.

Programs (not rows) are split, separately within each source dataset, so every
decision for a program lands in the same split and each split gets the same
mix of datasets. Rows come from build_rows.build_rows, in Unsloth's
state / questions / gold format that training/train_decision.py reads.

--score-llvm picks the compiler that decides which programs to keep. With 17 (the
default) OverOz comes from the CSV that scripts/export_compilergym.py writes with
opt-17. With 10 it is the trajectories' own over_oz, measured in CompilerGym's
LLVM 10, the same environment the features come from.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_rows import STATE_FORMATS, build_rows, read_programs  # noqa: E402
from pass_map import to_llvm17  # noqa: E402

DEFAULT_DATA = SCRIPT_DIR.parent / "data" / "compiler_r1"
DEFAULT_LLVM17_CSV = SCRIPT_DIR.parent / "compiler-r1" / "Experiment_1_2_llvm17.csv"
SPLITS = ("train", "validation", "test")
DROP_NO_EFFECT = ("none", "end", "all")
SCORE_LLVM = ("17", "10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_DATA / "trajectories.jsonl")
    parser.add_argument("--score-llvm", choices=SCORE_LLVM, default="17",
                        help="LLVM version whose OverOz decides which programs to keep (default 17)")
    parser.add_argument("--llvm17-csv", type=Path, default=DEFAULT_LLVM17_CSV,
                        help="CSV with each sequence's OverOz measured by opt-17 "
                             "(only read with --score-llvm 17)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA / "decision")
    parser.add_argument("--state-format", choices=STATE_FORMATS, default="text")
    parser.add_argument("--min-over-oz", type=float, default=0.0,
                        help="drop programs whose OverOz is below this "
                             "(default 0.0: keep only sequences at least as good as -Oz)")
    parser.add_argument("--drop-no-effect", choices=DROP_NO_EFFECT, default="none",
                        help="cut passes that change no AutoPhase feature: only those after the "
                             "last pass that changes one (end), or all of them (all)")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if not 0 <= args.validation_fraction < 1 or not 0 <= args.test_fraction < 1 \
            or args.validation_fraction + args.test_fraction >= 1:
        parser.error("fractions must be in [0, 1) and leave room for a training split")
    return args


def source_dataset(program: str) -> str:
    """'benchmark://poj104-v1/50/62' -> 'poj104-v1'."""
    return program.split("://", 1)[-1].split("/", 1)[0]


def read_llvm17(path: Path) -> dict:
    """Map 'train/<dataset>/<name>.ll' to (passes that ran under opt-17, OverOz)."""
    with path.open(newline="", encoding="utf-8") as f:
        return {
            row["Filename"].split("llvm-ir/", 1)[-1]: (
                [to_llvm17(name) for name in ast.literal_eval(row["PassSequence"])],
                float(row["OverOz"]),
            )
            for row in csv.DictReader(f)
        }


def select_programs(programs: list, llvm17: dict, min_over_oz: float) -> tuple:
    """Return (kept programs, number below min_over_oz, number whose passes differ on LLVM 17).

    The passes differ when opt-17 failed on one and it was skipped, so that OverOz
    does not describe the sequence in the trajectory.
    """
    kept, worse, changed = [], 0, 0
    for p in programs:
        if p["source_file"] not in llvm17:
            raise ValueError(f"{p['source_file']} is not in the LLVM 17 CSV")
        passes, over_oz = llvm17[p["source_file"]]
        if passes != p["passes"]:
            changed += 1
        elif over_oz < min_over_oz:
            worse += 1
        else:
            kept.append(p)
    return kept, worse, changed


def select_programs_llvm10(programs: list, min_over_oz: float) -> tuple:
    """Return (kept programs, number below min_over_oz), using the trajectories' LLVM 10 over_oz."""
    kept = [p for p in programs if p["over_oz"] >= min_over_oz]
    return kept, len(programs) - len(kept)


def drop_no_effect(program: dict, where: str) -> dict:
    """Copy of a trajectory without the passes that left all 56 AutoPhase features the same.

    "end" cuts only the passes after the last one that changed a feature, "all" also cuts
    the ones in between. Cut passes disappear from the labels and from the pass history.
    """
    passes, features = program["passes"], program["features"]
    changed = [i for i in range(len(passes)) if features[i] != features[i + 1]]
    if where == "none":
        keep = range(len(passes))
    elif where == "end":
        keep = range(changed[-1] + 1 if changed else 0)
    elif where == "all":
        keep = changed
    else:
        raise ValueError(f"where must be one of {DROP_NO_EFFECT}, got {where!r}")
    return {**program,
            "passes": [passes[i] for i in keep],
            "features": [features[0]] + [features[i + 1] for i in keep]}


def split_programs(programs: list, validation_fraction: float, test_fraction: float,
                   seed: int) -> dict:
    """Assign each program to a split, shuffling separately within each source dataset."""
    by_dataset = collections.defaultdict(list)
    for p in programs:
        by_dataset[source_dataset(p["program"])].append(p)

    rng = random.Random(seed)
    splits = {name: [] for name in SPLITS}
    for dataset in sorted(by_dataset):
        group = sorted(by_dataset[dataset], key=lambda p: p["program"])
        rng.shuffle(group)
        n_test = round(len(group) * test_fraction)
        n_val = round(len(group) * validation_fraction)
        splits["test"] += group[:n_test]
        splits["validation"] += group[n_test:n_test + n_val]
        splits["train"] += group[n_test + n_val:]
    return splits


def main() -> int:
    args = parse_args()
    try:
        programs = read_programs(args.trajectories)
        if args.score_llvm == "10":
            kept, worse = select_programs_llvm10(programs, args.min_over_oz)
            changed = 0
        else:
            kept, worse, changed = select_programs(
                programs, read_llvm17(args.llvm17_csv), args.min_over_oz)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"{len(programs)} trajectories, {len(kept)} kept: dropped {worse} with "
          f"LLVM {args.score_llvm} OverOz < {args.min_over_oz}"
          + (f" and {changed} with a pass opt-17 could not run" if args.score_llvm == "17" else ""))
    if not kept:
        print("error: no trajectories left to split", file=sys.stderr)
        return 1

    # Split first, so every --drop-no-effect setting puts the same programs in each split.
    splits = split_programs(kept, args.validation_fraction, args.test_fraction, args.seed)
    splits = {name: [drop_no_effect(p, args.drop_no_effect) for p in programs]
              for name, programs in splits.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    over_oz_source = args.llvm17_csv if args.score_llvm == "17" else args.trajectories
    stats = {"source": args.trajectories.name, "over_oz_source": over_oz_source.name,
             "score_llvm": args.score_llvm,
             "state_format": args.state_format,
             "min_over_oz": args.min_over_oz, "drop_no_effect": args.drop_no_effect,
             "seed": args.seed, "splits": {}}
    try:
        for name in SPLITS:
            labels = collections.Counter()
            rows = 0
            with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as out:
                for p in splits[name]:
                    for row in build_rows(p["program"], p["passes"], p["features"],
                                          args.state_format):
                        out.write(json.dumps(row) + "\n")
                        labels[row["gold"]["next_pass"]] += 1
                        rows += 1
            stats["splits"][name] = {
                "programs": len(splits[name]),
                "rows": rows,
                "datasets": dict(collections.Counter(
                    source_dataset(p["program"]) for p in splits[name])),
                "labels": dict(labels.most_common()),
            }
            print(f"{name}: {len(splits[name])} programs -> {rows} rows")
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    with (args.out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {', '.join(f'{s}.jsonl' for s in SPLITS)} and stats.json to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
