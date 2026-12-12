"""Tests for pass_map.py and make_splits.py. Run with: python -m pytest dataset"""

import json

import pytest

from build_rows import FEATURE_NAMES, PASSES, build_rows
from make_splits import (
    drop_no_effect, read_llvm17, select_programs, select_programs_llvm10, source_dataset,
    split_programs)
from pass_map import REPLACED, benchmark_uri, compilergym_action, to_llvm17
from sample_splits import sample_split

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
    assert to_llvm17("loop-mssa(licm)") == to_llvm17("--licm") == "licm"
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


def test_programs_are_selected_by_llvm17_over_oz(tmp_path):
    path = tmp_path / "llvm17.csv"
    path.write_text(
        "Filename,PassSequence,OverOz\n"
        "llvm-ir/train/a-v0/a-v0_1.ll,\"['loop-mssa(licm)', 'dce']\",0.0\n"
        "llvm-ir/train/a-v0/a-v0_2.ll,\"['licm', 'dce']\",-0.1\n"
        "llvm-ir/train/a-v0/a-v0_3.ll,\"['dce']\",0.5\n"  # opt-17 skipped licm
    )
    llvm17 = read_llvm17(path)
    # over_oz (LLVM 10) must be ignored
    programs = [{"source_file": f"train/a-v0/a-v0_{i}.ll", "passes": ["licm", "dce"],
                 "over_oz": -1.0 if i == 1 else 1.0} for i in (1, 2, 3)]
    assert select_programs(programs, llvm17, 0.0) == (programs[:1], 1, 1)
    with pytest.raises(ValueError):
        select_programs([{"source_file": "train/a-v0/a-v0_4.ll", "passes": []}], llvm17, 0.0)


def test_programs_can_be_selected_by_llvm10_over_oz():
    programs = [{"program": str(i), "over_oz": score} for i, score in enumerate((0.1, 0.0, -0.1))]
    assert select_programs_llvm10(programs, 0.0) == (programs[:2], 1)  # a tie with -Oz is kept


def test_split_is_by_program_and_stratified():
    programs = [{"program": f"benchmark://a-v0/{i}"} for i in range(50)] + \
               [{"program": f"benchmark://b-v0/{i}"} for i in range(10)]
    splits = split_programs(programs, 0.1, 0.2, seed=1)
    names = [p["program"] for s in splits.values() for p in s]
    assert sorted(names) == sorted(p["program"] for p in programs)  # each program exactly once
    assert len(splits["test"]) == 10 + 2 and len(splits["validation"]) == 5 + 1
    assert splits == split_programs(list(reversed(programs)), 0.1, 0.2, seed=1)  # deterministic


def test_drop_no_effect_passes():
    def features(total):
        return [total if name == "TotalInsts" else 1 for name in FEATURE_NAMES]

    # dce and adce do nothing, gvn and sroa do
    program = {"program": "benchmark://a-v0/1", "passes": ["dce", "gvn", "adce", "sroa", "dce"],
               "features": [features(n) for n in (90, 90, 80, 80, 70, 70)]}
    assert drop_no_effect(program, "none") == program
    assert drop_no_effect(program, "end")["passes"] == ["dce", "gvn", "adce", "sroa"]
    cut = drop_no_effect(program, "all")
    assert cut["passes"] == ["gvn", "sroa"]
    assert cut["features"] == [features(n) for n in (90, 80, 70)]

    rows = build_rows(cut["program"], cut["passes"], cut["features"])
    assert [row["gold"]["next_pass"] for row in rows] == ["gvn", "sroa", "stop"]
    assert "adce" not in rows[-1]["state"] and "90 -> 70" in rows[-1]["state"]

    nothing = {**program, "passes": ["dce"], "features": [features(90)] * 2}
    for where in ("end", "all"):
        assert drop_no_effect(nothing, where)["passes"] == []
        assert drop_no_effect(nothing, where)["features"] == [features(90)]


def test_sample_splits_keeps_program_rows_together_and_is_deterministic(tmp_path):
    source = tmp_path / "train.jsonl"
    rows = [
        {"program": f"benchmark://{dataset}/{program}", "step": step}
        for dataset in ("a-v0", "b-v0")
        for program in range(10)
        for step in range(3)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    first = tmp_path / "sample-a.jsonl"
    second = tmp_path / "sample-b.jsonl"
    stats = sample_split(source, first, 0.5, seed=17)
    sample_split(source, second, 0.5, seed=17)

    selected = [json.loads(line) for line in first.read_text().splitlines()]
    selected_programs = {row["program"] for row in selected}
    assert first.read_bytes() == second.read_bytes()
    assert stats["selected_programs"] == 10
    assert stats["selected_rows"] == 30
    assert all(
        sum(row["program"] == program for row in selected) == 3
        for program in selected_programs
    )
    assert {program.split("://", 1)[1].split("/", 1)[0] for program in selected_programs} == {
        "a-v0",
        "b-v0",
    }
