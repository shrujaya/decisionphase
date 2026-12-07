#!/usr/bin/env python3
"""Turn trajectories into decision-model train / validation / test JSONL files.

Programs (not rows) are split, separately within each source dataset, so every
decision for a program lands in the same split and each split gets the same
mix of datasets. Rows come from build_rows.build_rows, in Unsloth's
state / questions / gold format that training/train_decision.py reads.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_rows import STATE_FORMATS, build_rows, read_programs  # noqa: E402

DEFAULT_DATA = SCRIPT_DIR.parent / "data" / "compiler_r1"
SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_DATA / "trajectories.jsonl")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA / "decision")
    parser.add_argument("--state-format", choices=STATE_FORMATS, default="text")
    parser.add_argument("--min-over-oz", type=float, default=0.0,
                        help="drop programs whose sequence ends with more instructions than -Oz "
                             "by this margin (default 0.0: keep only sequences at least as good as -Oz)")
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
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    kept = [p for p in programs if p.get("over_oz", 0.0) >= args.min_over_oz]
    print(f"{len(programs)} trajectories, {len(kept)} kept with over_oz >= {args.min_over_oz}")
    if not kept:
        print("error: no trajectories left to split", file=sys.stderr)
        return 1

    splits = split_programs(kept, args.validation_fraction, args.test_fraction, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"source": str(args.trajectories), "state_format": args.state_format,
             "min_over_oz": args.min_over_oz, "seed": args.seed, "splits": {}}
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
