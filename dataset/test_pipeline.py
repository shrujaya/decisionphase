"""Tests for pass_map.py and make_splits.py. Run with: python -m pytest dataset"""

import pytest

from build_rows import PASSES
from make_splits import source_dataset, split_programs
from pass_map import REPLACED, benchmark_uri, compilergym_action, to_llvm17

# The 79 distinct flags in Compiler-R1's Experiment_1_2.csv.
COMPILER_R1_FLAGS = [
    "--adce", "--aggressive-instcombine", "--bdce", "--break-crit-edges",
    "--correlated-propagation", "--dce", "--deadargelim", "--die", "--dse", "--early-cse",
    "--early-cse-memssa", "--elim-avail-extern", "--flattencfg", "--float2int",
    "--functionattrs", "--globaldce", "--globalopt", "--gvn", "--gvn-hoist", "--hotcoldsplit",
    "--indvars", "--inferattrs", "--inline", "--instcombine", "--instsimplify", "--ipconstprop",
    "--ipsccp", "--irce", "--jump-threading", "--licm", "--load-store-vectorizer",
    "--loop-deletion", "--loop-fusion", "--loop-guard-widening", "--loop-idiom",
    "--loop-instsimplify", "--loop-interchange", "--loop-load-elim", "--loop-predication",
    "--loop-reroll", "--loop-rotate", "--loop-simplify", "--loop-simplifycfg", "--loop-sink",
    "--loop-unroll", "--loop-unroll-and-jam", "--loop-unswitch", "--loop-vectorize",
    "--loop-versioning-licm", "--lower-constant-intrinsics", "--lower-expect", "--loweratomic",
    "--lowerinvoke", "--lowerswitch", "--mem2reg", "--memcpyopt", "--mergefunc", "--mergereturn",
    "--mldst-motion", "--nary-reassociate", "--newgvn", "--partially-inline-libcalls",
    "--prune-eh", "--reassociate", "--reg2mem", "--scalarizer", "--sccp",
    "--separate-const-offset-from-gep", "--simple-loop-unswitch", "--simplifycfg", "--sink",
    "--slp-vectorizer", "--slsr", "--speculative-execution", "--sroa", "--strip",
    "--strip-nondebug", "--tailcallelim", "-loop-reduce",
]


def test_every_compiler_r1_flag_maps_onto_all_75_passes():
    mapped = {to_llvm17(flag) for flag in COMPILER_R1_FLAGS}
    assert mapped == set(PASSES)


def test_renames_and_replacements():
    assert to_llvm17("--functionattrs") == "function-attrs"
    assert to_llvm17("--early-cse-memssa") == "early-cse<memssa>"
    assert to_llvm17("-loop-reduce") == "loop-reduce"
    assert to_llvm17("--prune-eh") == "function-attrs"
    for old, new in REPLACED.items():
        assert to_llvm17("--" + old) == new
    with pytest.raises(ValueError):
        to_llvm17("--not-a-pass")


def test_compilergym_actions_use_llvm10_spelling():
    assert compilergym_action("function-attrs") == "-functionattrs"
    assert compilergym_action("early-cse<memssa>") == "-early-cse-memssa"
    assert compilergym_action("gvn") == "-gvn"
    with pytest.raises(ValueError):
        compilergym_action("prune-eh")


def test_benchmark_uri():
    assert benchmark_uri("train/poj104-v1/poj104-v1_50_62.ll") == "benchmark://poj104-v1/50/62"
    assert benchmark_uri("train/github-v0/github-v0_41947.ll") == "benchmark://github-v0/41947"
    assert source_dataset("benchmark://poj104-v1/50/62") == "poj104-v1"


def test_split_is_by_program_and_stratified():
    programs = [{"program": f"benchmark://a-v0/{i}"} for i in range(50)] + \
               [{"program": f"benchmark://b-v0/{i}"} for i in range(10)]
    splits = split_programs(programs, 0.1, 0.2, seed=1)
    names = [p["program"] for s in splits.values() for p in s]
    assert sorted(names) == sorted(p["program"] for p in programs)  # each program exactly once
    assert len(splits["test"]) == 10 + 2 and len(splits["validation"]) == 5 + 1
    assert splits == split_programs(list(reversed(programs)), 0.1, 0.2, seed=1)  # deterministic
