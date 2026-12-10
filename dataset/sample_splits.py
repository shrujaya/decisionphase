#!/usr/bin/env python3
"""Create deterministic, program-level samples of existing decision splits."""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from make_splits import SPLITS, source_dataset


def sample_split(input_path: Path, output_path: Path, fraction: float, seed: int) -> dict:
    programs_by_dataset = collections.defaultdict(set)
    with input_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            program = row.get("program")
            if not isinstance(program, str) or not program:
                raise ValueError(f"{input_path}: each row must have a non-empty program")
            programs_by_dataset[source_dataset(program)].add(program)

    rng = random.Random(seed)
    selected_by_dataset = {}
    for dataset, programs in sorted(programs_by_dataset.items()):
        candidates = sorted(programs)
        rng.shuffle(candidates)
        count = min(len(candidates), max(1, round(len(candidates) * fraction)))
        selected_by_dataset[dataset] = set(candidates[:count])

    selected = set().union(*selected_by_dataset.values())
    rows_by_dataset = collections.Counter()
    selected_rows = 0
    with input_path.open(encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as output:
        for line in source:
            row = json.loads(line)
            program = row["program"]
            if program in selected:
                output.write(line)
                rows_by_dataset[source_dataset(program)] += 1
                selected_rows += 1

    return {
        "input_programs": sum(map(len, programs_by_dataset.values())),
        "selected_programs": len(selected),
        "input_programs_by_dataset": {
            dataset: len(programs)
            for dataset, programs in sorted(programs_by_dataset.items())
        },
        "selected_programs_by_dataset": {
            dataset: len(programs)
            for dataset, programs in sorted(selected_by_dataset.items())
        },
        "selected_rows": selected_rows,
        "selected_rows_by_dataset": dict(sorted(rows_by_dataset.items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be greater than 0 and at most 1")
    return args


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "source_dir": str(args.input_dir),
        "fraction": args.fraction,
        "seed": args.seed,
        "splits": {},
    }
    for index, split in enumerate(SPLITS):
        stats["splits"][split] = sample_split(
            args.input_dir / f"{split}.jsonl",
            args.output_dir / f"{split}.jsonl",
            args.fraction,
            args.seed + index,
        )
        result = stats["splits"][split]
        print(
            f"{split}: {result['selected_programs']} / {result['input_programs']} programs, "
            f"{result['selected_rows']} rows"
        )

    with (args.output_dir / "stats.json").open("w", encoding="utf-8") as output:
        json.dump(stats, output, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
