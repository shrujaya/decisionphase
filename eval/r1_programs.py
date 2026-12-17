"""Compiler-R1's 335 test programs: download, read and check the seven val-<suite>.csv files.

Each row has the program (Filename), the authors' pass sequence (PassSequence, a Python
list written as text) and the OverOz they measured for it (a fraction, not a percent).
"""

from __future__ import annotations

import ast
import csv
import sys
import urllib.request
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "dataset"))

from pass_map import benchmark_uri  # noqa: E402

COMPILER_R1_COMMIT = "89f205966d0c155a7b238c5f760df9243b4c650d"
BASE_URL = ("https://raw.githubusercontent.com/Mind4Compiler/Compiler-R1/"
            f"{COMPILER_R1_COMMIT}/examples/data_preprocess/")
DEFAULT_DIR = REPO_ROOT / "data" / "compiler_r1" / "r1_test"

# Suite -> number of programs, in the order of Table 1 of the Compiler-R1 paper.
SUITES = {
    "blas": 29,
    "cbench": 11,
    "chstone": 12,
    "mibench": 40,
    "npb": 121,
    "opencv": 32,
    "tensorflow": 90,
}
# The CompilerGym dataset each suite's programs come from.
COMPILERGYM_DATASET = {
    "blas": "blas-v0",
    "cbench": "cbench-v1",
    "chstone": "chstone-v0",
    "mibench": "mibench-v1",
    "npb": "npb-v0",
    "opencv": "opencv-v0",
    "tensorflow": "tensorflow-v0",
}


def csv_path(suite: str, directory: Path = DEFAULT_DIR) -> Path:
    return directory / f"val-{suite}.csv"


def download(directory: Path = DEFAULT_DIR, suites=None) -> None:
    """Fetch any missing val-<suite>.csv from the pinned Compiler-R1 commit."""
    directory.mkdir(parents=True, exist_ok=True)
    for suite in suites or SUITES:
        path = csv_path(suite, directory)
        if not path.is_file():
            print(f"Downloading val-{suite}.csv -> {path}", flush=True)
            urllib.request.urlretrieve(BASE_URL + path.name, path)


def load(directory: Path = DEFAULT_DIR, suites=None, check_counts: bool = True) -> list:
    """All programs of the given suites, in file order.

    Each entry: {"suite", "filename", "program" (CompilerGym URI), "flags" (the authors'
    sequence, as written), "over_oz_authors"}.
    """
    programs = []
    for suite in suites or SUITES:
        if suite not in SUITES:
            raise ValueError(f"unknown suite {suite!r}; expected one of {list(SUITES)}")
        with csv_path(suite, directory).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if check_counts and len(rows) != SUITES[suite]:
            raise ValueError(f"val-{suite}.csv has {len(rows)} programs, expected {SUITES[suite]}")
        for row in rows:
            flags = ast.literal_eval(row["PassSequence"])
            if not isinstance(flags, list) or not all(isinstance(x, str) for x in flags):
                raise ValueError(f"{row['Filename']}: PassSequence is not a list of strings")
            programs.append({
                "suite": suite,
                "filename": row["Filename"],
                "program": benchmark_uri(row["Filename"]),
                "flags": flags,
                "over_oz_authors": float(row["OverOz"]),
            })
    return programs


def action_name(flag: str) -> str:
    """The authors' own flag as a CompilerGym action: '--sroa' or '-sroa' -> '-sroa'.

    No to_llvm17(): the scorer check must run exactly what the authors ran.
    """
    return "-" + flag.lstrip("-")
