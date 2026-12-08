#!/usr/bin/env python3
"""Export CompilerGym LLVM benchmarks as bitcode and LLVM 17 textual IR."""

from __future__ import annotations

import argparse
import ast
import csv
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pathlib import PurePosixPath
from tempfile import TemporaryDirectory
from typing import Iterator


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "compiler-r1" / "Experiment_1_2.csv"
BITCODE_MAGIC = (b"BC\xc0\xde", b"\xde\xc0\x17\x0b")
LLVM17_PASS_RENAMES = {
    "die": "dce",
    "early-cse-memssa": "early-cse<memssa>",
    "functionattrs": "function-attrs",
    "ipconstprop": "ipsccp",
    "licm": "loop-mssa(licm)",
    "loop-guard-widening": "guard-widening",
    "loop-unswitch": "simple-loop-unswitch",
    "prune-eh": "function-attrs",
}
LLVM17_MODULE_PASSES = {
    "deadargelim",
    "elim-avail-extern",
    "globaldce",
    "globalopt",
    "hotcoldsplit",
    "inferattrs",
    "ipsccp",
    "mergefunc",
    "strip",
    "strip-nondebug",
}
LLVM17_CGSCC_PASSES = {"function-attrs", "inline"}
LLVM17_LOOP_PASSES = {
    "guard-widening",
    "indvars",
    "loop-deletion",
    "loop-idiom",
    "loop-instsimplify",
    "loop-interchange",
    "loop-predication",
    "loop-reduce",
    "loop-reroll",
    "loop-rotate",
    "loop-simplifycfg",
    "loop-unroll-and-jam",
    "loop-versioning-licm",
    "simple-loop-unswitch",
}


class OptExecutionError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"CSV containing a Filename column (default: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help=(
            "Path for the translated CSV (default: beside --csv with "
            "_llvm17 appended to its name)"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Number of parallel opt-17 jobs when recomputing labels (default: 4)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output root (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List datasets available in CompilerGym and exit",
    )
    parser.add_argument(
        "--convert-only",
        action="store_true",
        help="Convert existing .bc files under OUTPUT_DIR without starting CompilerGym",
    )
    parser.add_argument(
        "--no-convert",
        action="store_true",
        help="Only extract .bc files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files",
    )
    args = parser.parse_args()
    if args.output_csv is None:
        args.output_csv = args.csv.with_name(f"{args.csv.stem}_llvm17.csv")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.convert_only and args.no_convert:
        parser.error("--convert-only and --no-convert cannot be used together")
    return args


def benchmark_from_filename(filename: str) -> tuple[Path, str]:
    """Translate a CSV Filename path to its CompilerGym benchmark URI."""
    relative_path = PurePosixPath(filename)
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or len(relative_path.parts) != 3
        or relative_path.parts[0] != "train"
    ):
        raise ValueError(
            f"Filename must match 'train/<dataset>/<dataset>_<id>.ll': {filename!r}"
        )

    dataset_name = relative_path.parts[1]
    prefix = f"{dataset_name}_"
    if relative_path.suffix != ".ll" or not relative_path.stem.startswith(prefix):
        raise ValueError(
            f"Filename must match 'train/<dataset>/<dataset>_<id>.ll': {filename!r}"
        )

    benchmark_id = relative_path.stem[len(prefix) :]
    if not benchmark_id or any(not part for part in benchmark_id.split("_")):
        raise ValueError(f"Filename has no benchmark ID: {filename!r}")

    benchmark_path = "/".join(benchmark_id.split("_"))
    benchmark_uri = f"benchmark://{dataset_name}/{benchmark_path}"
    return Path(*relative_path.parts), benchmark_uri


def csv_benchmarks(csv_path: Path) -> Iterator[tuple[Path, str, int]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "Filename" not in reader.fieldnames:
            raise RuntimeError(f"CSV must contain a 'Filename' column: {csv_path}")

        for row_number, row in enumerate(reader, start=2):
            filename = (row.get("Filename") or "").strip()
            if not filename:
                raise RuntimeError(
                    f"Missing Filename at row {row_number} of {csv_path}"
                )
            try:
                relative_path, benchmark_uri = benchmark_from_filename(filename)
            except ValueError as error:
                raise RuntimeError(
                    f"Invalid Filename at row {row_number} of {csv_path}: {error}"
                ) from error
            yield relative_path, benchmark_uri, row_number


def translate_pass_sequence(value: str, row_number: int) -> str:
    try:
        passes = ast.literal_eval(value)
    except (SyntaxError, ValueError) as error:
        raise RuntimeError(
            f"Invalid PassSequence at row {row_number}: {error}"
        ) from error

    if not isinstance(passes, list) or not all(
        isinstance(pass_name, str) for pass_name in passes
    ):
        raise RuntimeError(
            f"PassSequence at row {row_number} must be a list of pass names"
        )

    translated = []
    for pass_name in passes:
        if pass_name.startswith("--"):
            pass_name = pass_name[2:]
        elif pass_name.startswith("-"):
            pass_name = pass_name[1:]
        translated.append(LLVM17_PASS_RENAMES.get(pass_name, pass_name))
    return repr(translated)


def llvm17_pass_pipeline(pass_names: list[str]) -> str:
    pipeline = []
    for pass_name in pass_names:
        if pass_name in LLVM17_MODULE_PASSES:
            pipeline.append(pass_name)
        elif pass_name in LLVM17_CGSCC_PASSES:
            pipeline.append(f"cgscc({pass_name})")
        elif pass_name == "loop-mssa(licm)":
            pipeline.append(f"function({pass_name})")
        elif pass_name in LLVM17_LOOP_PASSES:
            pipeline.append(f"function(loop({pass_name}))")
        else:
            pipeline.append(f"function({pass_name})")
    return ",".join(pipeline)


def count_ir_instructions(ir_text: str) -> int:
    count = 0
    in_function = False
    for line in ir_text.splitlines():
        if line.startswith("define "):
            in_function = True
            continue
        if not in_function:
            continue
        if line.strip() == "}":
            in_function = False
            continue
        if not line.startswith("  ") or line.startswith("   "):
            continue

        statement = line[2:].split(";", 1)[0].strip()
        if statement and not statement.startswith("]") and not statement.endswith(":"):
            count += 1
    return count


def run_opt_and_count(
    opt: str,
    ir_path: Path,
    row_number: int,
    pipeline: str | None,
) -> int:
    command = [opt]
    if pipeline is None:
        command.append("-Oz")
    elif pipeline:
        command.append(f"-passes={pipeline},verify")
    else:
        command.append("-passes=verify")
    command.extend(["-S", "-o", "-", str(ir_path)])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        operation = "opt -Oz" if pipeline is None else f"opt -passes={pipeline}"
        detail = (result.stderr or result.stdout).strip()
        raise OptExecutionError(
            f"{operation} failed for CSV row {row_number} ({ir_path}): {detail}"
        )
    return count_ir_instructions(result.stdout)


def run_sequence_individually(
    opt: str,
    ir_path: Path,
    row_number: int,
    pass_names: list[str],
) -> tuple[int, list[str]]:
    current_ir = ir_path
    executed_passes = []
    with TemporaryDirectory(prefix="llvm17-pass-sequence-") as directory:
        for index, pass_name in enumerate(pass_names):
            output_ir = Path(directory) / f"pass-{index}.ll"
            pipeline = llvm17_pass_pipeline([pass_name])
            command = [
                opt,
                f"-passes={pipeline},verify",
                "-S",
                "-o",
                str(output_ir),
                str(current_ir),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                detail = " | ".join(
                    (result.stderr or result.stdout).strip().splitlines()[:3]
                )
                print(
                    f"warning: skipping LLVM 17 pass {pass_name!r} at CSV row "
                    f"{row_number}: {detail[:500]}",
                    file=sys.stderr,
                )
                continue
            current_ir = output_ir
            executed_passes.append(pass_name)

        return count_ir_instructions(current_ir.read_text()), executed_passes


def over_oz(sequence_count: int, oz_count: int, row_number: int) -> float:
    if oz_count == 0:
        raise RuntimeError(f"opt -Oz produced zero instructions at CSV row {row_number}")
    return (oz_count - sequence_count) / oz_count


def write_llvm17_csv(
    source_csv: Path,
    output_csv: Path,
    output_dir: Path,
    opt: str,
    jobs: int = 1,
) -> int:
    if source_csv.resolve() == output_csv.resolve():
        raise RuntimeError("The translated CSV cannot overwrite the input CSV")

    with source_csv.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = {"Filename", "PassSequence", "OverOz"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise RuntimeError(
                f"CSV must contain 'Filename', 'PassSequence', and 'OverOz' "
                f"columns: {source_csv}"
            )

        tasks = []
        for row_number, row in enumerate(reader, start=2):
            filename = (row.get("Filename") or "").strip()
            if not filename:
                raise RuntimeError(
                    f"Missing Filename at row {row_number} of {source_csv}"
                )
            try:
                relative_path, _ = benchmark_from_filename(filename)
            except ValueError as error:
                raise RuntimeError(
                    f"Invalid Filename at row {row_number} of {source_csv}: {error}"
                ) from error

            ir_relative_path = Path("llvm-ir") / relative_path
            ir_path = output_dir / ir_relative_path
            if not ir_path.is_file():
                raise RuntimeError(
                    f"Converted IR is missing for CSV row {row_number}: {ir_path}"
                )

            row["Filename"] = ir_relative_path.as_posix()
            sequence = translate_pass_sequence(
                row.get("PassSequence") or "", row_number
            )
            pass_names = ast.literal_eval(sequence)
            row["PassSequence"] = sequence
            tasks.append((row_number, row, ir_path, pass_names))

        fieldnames = reader.fieldnames
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        results = executor.map(
            lambda task: _recompute_row(opt, task),
            tasks,
        )
        for index, row in enumerate(results, start=1):
            rows.append(row)
            if index % 500 == 0:
                print(f"Recomputed OverOz for {index}/{len(tasks)} rows")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} translated rows to {output_csv}")
    return len(rows)


def _recompute_row(opt: str, task: tuple[int, dict, Path, list[str]]) -> dict:
    row_number, row, ir_path, pass_names = task
    pipeline = llvm17_pass_pipeline(pass_names)
    try:
        sequence_count = run_opt_and_count(opt, ir_path, row_number, pipeline)
    except OptExecutionError:
        sequence_count, executed_passes = run_sequence_individually(
            opt, ir_path, row_number, pass_names
        )
        row["PassSequence"] = repr(executed_passes)

    oz_count = run_opt_and_count(opt, ir_path, row_number, None)
    row["OverOz"] = str(over_oz(sequence_count, oz_count, row_number))
    return row


def require_llvm_opt() -> str:
    executable = shutil.which("opt-17")
    if executable is None:
        raise RuntimeError("opt-17 was not found on PATH. Install LLVM 17 and retry.")

    result = subprocess.run(
        [executable, "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"\bLLVM version\s+(\d+)", result.stdout + result.stderr)
    if not match or match.group(1) != "17":
        version_output = (result.stdout + result.stderr).strip()
        raise RuntimeError(
            f"Expected opt-17 to report LLVM version 17; got: {version_output}"
        )
    return executable


def require_llvm_dis() -> str:
    executable = shutil.which("llvm-dis-17")
    if executable is None:
        raise RuntimeError(
            "llvm-dis-17 was not found on PATH. Install LLVM 17 and retry."
        )

    result = subprocess.run(
        [executable, "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"\bLLVM version\s+(\d+)", result.stdout + result.stderr)
    if not match or match.group(1) != "17":
        version_output = (result.stdout + result.stderr).strip()
        raise RuntimeError(
            f"Expected llvm-dis-17 to report LLVM version 17; got: {version_output}"
        )
    return executable


def load_compiler_gym():
    try:
        import compiler_gym
    except ImportError as error:
        raise RuntimeError(
            f"Unable to import CompilerGym ({error}). Run scripts/setup.sh first."
        ) from error
    return compiler_gym


def extract_csv(
    csv_path: Path,
    output_dir: Path,
    force: bool,
) -> int:
    compiler_gym = load_compiler_gym()

    with compiler_gym.make("llvm-v0") as env:
        datasets = {}
        processed = 0
        exported = 0
        for relative_path, uri, row_number in csv_benchmarks(csv_path):
            destination = (
                output_dir / "bitcode" / relative_path.with_suffix(".bc")
            )
            if destination.exists() and not force:
                print(f"Skipping existing {destination}")
                processed += 1
                continue

            dataset_name = relative_path.parts[1]
            lookup_name = f"benchmark://{dataset_name}"
            if lookup_name not in datasets:
                try:
                    datasets[lookup_name] = env.datasets[lookup_name]
                except LookupError as error:
                    raise RuntimeError(
                        f"Unknown dataset {dataset_name!r} at CSV row {row_number}"
                    ) from error

            try:
                benchmark = datasets[lookup_name].benchmark(uri)
            except LookupError as error:
                raise RuntimeError(
                    f"Unable to find benchmark {uri!r} from CSV row {row_number}"
                ) from error

            contents = benchmark.proto.program.contents
            if not contents:
                raise RuntimeError(f"Benchmark has no embedded program data: {uri}")
            if not contents.startswith(BITCODE_MAGIC):
                raise RuntimeError(
                    f"Benchmark is not LLVM bitcode and cannot be saved as .bc: {uri}"
                )

            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(contents)
            print(f"Extracted {uri} -> {destination}")
            processed += 1
            exported += 1

        print(f"{processed} benchmark(s) processed; {exported} extracted")

    return exported


def convert_bitcode(output_dir: Path, llvm_dis: str, force: bool) -> int:
    bitcode_dir = output_dir / "bitcode"
    if not bitcode_dir.is_dir():
        raise RuntimeError(f"No bitcode directory found: {bitcode_dir}")

    converted = 0
    for source in sorted(bitcode_dir.rglob("*.bc")):
        destination = output_dir / "llvm-ir" / source.relative_to(bitcode_dir)
        destination = destination.with_suffix(".ll")
        if destination.exists() and not force:
            print(f"Skipping existing {destination}")
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [llvm_dis, "-o", str(destination), str(source)],
            check=True,
        )
        print(f"Converted {source} -> {destination}")
        converted += 1

    return converted


def main() -> int:
    args = parse_args()
    try:
        if args.list_datasets:
            compiler_gym = load_compiler_gym()
            with compiler_gym.make("llvm-v0") as env:
                for dataset in env.datasets:
                    print(dataset.name)
            return 0

        if not args.convert_only:
            extract_csv(args.csv, args.output_dir, args.force)

        if not args.no_convert:
            llvm_dis = require_llvm_dis()
            llvm_opt = require_llvm_opt()
            convert_bitcode(args.output_dir, llvm_dis, args.force)
            write_llvm17_csv(
                args.csv, args.output_csv, args.output_dir, llvm_opt, args.jobs
            )
    except (OSError, RuntimeError, LookupError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
