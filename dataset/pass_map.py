"""Translate Compiler-R1 / CompilerGym (LLVM 10) pass flags to the LLVM 17 names in build_rows.PASSES.

Every LLVM 17 name below was checked with `opt-17 -passes=<name>`, and every
CompilerGym action with `env.action_space.names` (CompilerGym 0.2.5).
"""

from __future__ import annotations

from build_rows import PASSES

# LLVM 10 flag (without dashes) -> LLVM 17 name, where the two differ.
RENAMED = {
    "functionattrs": "function-attrs",
    "early-cse-memssa": "early-cse<memssa>",
    "loop-guard-widening": "guard-widening",
}

# LLVM 10 passes that LLVM 17 removed -> the LLVM 17 pass that replaces them.
# The replacement is also what gets applied in CompilerGym, so the recorded
# AutoPhase features describe the pass named in the label.
REPLACED = {
    "prune-eh": "function-attrs",
    "ipconstprop": "ipsccp",
    "loop-unswitch": "simple-loop-unswitch",
    "die": "dce",
}

# scripts/export_compilergym.py writes licm as an opt-17 pipeline; the label is plain "licm".
PIPELINE_NAMES = {"loop-mssa(licm)": "licm"}

# LLVM 17 names that CompilerGym (LLVM 10) spells differently.
COMPILERGYM_ACTION = {
    "function-attrs": "functionattrs",
    "early-cse<memssa>": "early-cse-memssa",
    "guard-widening": "loop-guard-widening",
}


def to_llvm17(flag: str) -> str:
    """'--functionattrs', '-loop-reduce' or 'loop-mssa(licm)' -> the LLVM 17 name used as a label."""
    name = flag.lstrip("-")
    name = PIPELINE_NAMES.get(name, name)
    name = REPLACED.get(name, RENAMED.get(name, name))
    if name not in PASSES:
        raise ValueError(f"pass flag {flag!r} has no LLVM 17 equivalent in PASSES")
    return name


def compilergym_action(llvm17_name: str) -> str:
    """LLVM 17 label -> CompilerGym action name, e.g. 'function-attrs' -> '-functionattrs'."""
    if llvm17_name not in PASSES:
        raise ValueError(f"unknown LLVM 17 pass {llvm17_name!r}")
    return "-" + COMPILERGYM_ACTION.get(llvm17_name, llvm17_name)


def benchmark_uri(filename: str) -> str:
    """'train/poj104-v1/poj104-v1_50_62.ll' -> 'benchmark://poj104-v1/50/62'."""
    stem = filename.rsplit("/", 1)[-1]
    if stem.endswith(".ll"):
        stem = stem[: -len(".ll")]
    return "benchmark://" + stem.replace("_", "/")
