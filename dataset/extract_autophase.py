#!/usr/bin/env python3
"""Export CompilerGym LLVM IR and write AutoPhase feature vectors as JSONL."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import quote

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import export_compilergym
from build_rows import to_feature_dict


DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "compiler_gym"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="all",
        help="CompilerGym dataset name (default: all finite datasets)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"CompilerGym data root (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--features-out",
        type=Path,
        default=None,
        help="JSONL output path (default: OUTPUT_DIR/autophase.jsonl)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum benchmarks per dataset; required for unbounded datasets",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Use existing LLVM IR files instead of exporting and converting bitcode",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing bitcode and LLVM IR files during export",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.features_out is None:
        args.features_out = args.output_dir / "autophase.jsonl"
    return args


def benchmark_path(root: Path, dataset_name: str, benchmark_uri: str, suffix: str) -> Path:
    prefix = "benchmark://"
    dataset = (
        dataset_name[len(prefix) :]
        if dataset_name.startswith(prefix)
        else dataset_name
    )
    safe_dataset = quote(dataset, safe="-_.")
    safe_uri = quote(benchmark_uri, safe="")
    return root / safe_dataset / f"{safe_uri}.{suffix}"


def select_datasets(env, dataset_name: str, limit: Optional[int]):
    if dataset_name in {"all", "*"}:
        datasets = list(env.datasets)
        if limit is None:
            unbounded = [dataset for dataset in datasets if dataset.size == 0]
            datasets = [dataset for dataset in datasets if dataset.size != 0]
            if unbounded:
                skipped_names = ", ".join(dataset.name for dataset in unbounded)
                print(
                    f"Skipping unbounded or unknown-size datasets "
                    f"({skipped_names}); "
                    "select one explicitly and pass --limit to export a sample.",
                    file=sys.stderr,
                )
        return datasets

    lookup_name = (
        dataset_name if "://" in dataset_name else f"benchmark://{dataset_name}"
    )
    try:
        datasets = [env.datasets[lookup_name]]
    except LookupError as error:
        available = ", ".join(dataset.name for dataset in env.datasets)
        raise RuntimeError(
            f"Unknown dataset {dataset_name!r}. Available datasets: {available}"
        ) from error
    if datasets[0].size == 0 and limit is None:
        raise RuntimeError(
            f"Dataset {datasets[0].name} has unknown or unbounded size; "
            "pass --limit to export a finite sample."
        )
    return datasets


def extract_dataset(
    dataset_name: str,
    output_dir: Path,
    limit: Optional[int],
    force: bool,
) -> int:
    compiler_gym = export_compilergym.load_compiler_gym()

    with compiler_gym.make("llvm-v0") as env:
        datasets = select_datasets(env, dataset_name, limit)
        exported = 0
        for dataset in datasets:
            dataset_count = 0
            for benchmark in dataset.benchmarks():
                if limit is not None and dataset_count >= limit:
                    break

                uri = str(benchmark.uri)
                destination = benchmark_path(
                    output_dir / "bitcode", dataset.name, uri, "bc"
                )
                if destination.exists() and not force:
                    print(f"Skipping existing {destination}")
                    dataset_count += 1
                    continue

                contents = benchmark.proto.program.contents
                if not contents:
                    raise RuntimeError(f"Benchmark has no embedded program data: {uri}")
                if not contents.startswith(export_compilergym.BITCODE_MAGIC):
                    raise RuntimeError(
                        f"Benchmark is not LLVM bitcode and cannot be saved as .bc: {uri}"
                    )

                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(contents)
                print(f"Extracted {uri} -> {destination}")
                dataset_count += 1
                exported += 1

            print(f"{dataset.name}: {dataset_count} benchmark(s) processed")

    return exported


def feature_record(benchmark_uri: str, ir_path: Path, raw_features) -> dict:
    if hasattr(raw_features, "tolist"):
        raw_features = raw_features.tolist()
    features = to_feature_dict(raw_features)
    return {
        "program": benchmark_uri,
        "ir_path": str(ir_path),
        "features": features,
    }


def extract_features(
    dataset_name: str,
    output_dir: Path,
    limit: Optional[int],
    output_path: Path,
) -> int:
    compiler_gym = export_compilergym.load_compiler_gym()
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with compiler_gym.make("llvm-v0") as env, output_path.open("w") as output:
        datasets = select_datasets(env, dataset_name, limit)
        for dataset in datasets:
            dataset_count = 0
            for benchmark in dataset.benchmarks():
                if limit is not None and dataset_count >= limit:
                    break

                uri = str(benchmark.uri)
                ir_path = benchmark_path(
                    output_dir / "llvm-ir", dataset.name, uri, "ll"
                )
                if not ir_path.is_file():
                    raise RuntimeError(
                        f"LLVM IR file not found for {uri}: {ir_path}. "
                        "Run without --skip-export to create it."
                    )

                env.reset(benchmark=uri)
                record = feature_record(uri, ir_path, env.observation["Autophase"])
                output.write(json.dumps(record) + "\n")
                dataset_count += 1
                count += 1

            print(f"{dataset.name}: {dataset_count} benchmark(s) processed")

    return count


def main() -> int:
    args = parse_args()
    try:
        if not args.skip_export:
            extract_dataset(args.dataset, args.output_dir, args.limit, args.force)
            llvm_dis = export_compilergym.require_llvm_dis()
            export_compilergym.convert_bitcode(args.output_dir, llvm_dis, args.force)

        count = extract_features(
            args.dataset, args.output_dir, args.limit, args.features_out
        )
        if count == 0:
            raise RuntimeError("No benchmarks were processed")
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {count} benchmark feature vectors to {args.features_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
