"""Tests for build_rows.py. Run with: python -m pytest dataset"""

import json
from pathlib import Path

import pytest

from build_rows import (
    FEATURE_NAMES, PASSES, TASK_LINE, build_questions, build_rows, describe_history,
    describe_program, to_feature_dict,
)
from extract_autophase import feature_record


def fake(**counts):
    """All 56 features set to 0 except the ones given."""
    return {name: counts.get(name, 0) for name in FEATURE_NAMES}


def test_76_options():
    options = list(build_questions()["next_pass"]["criteria"])
    assert len(PASSES) == 75 and len(options) == 76 and options[-1] == "stop"


def test_questions_without_stop():
    question = build_questions(allow_stop=False)["next_pass"]
    options = list(question["criteria"])
    assert len(options) == 75
    assert "stop" not in question["criteria"]
    assert "stop" not in question["instructions"].lower()


def test_feature_adapter():
    as_list = list(range(56))
    as_dict = dict(zip(FEATURE_NAMES, as_list))
    for raw in (as_dict, as_list, json.dumps(as_dict), json.dumps(as_list)):
        assert to_feature_dict(raw) == as_dict
    for bad in (as_list[:-1], {**as_dict, "Extra": 1}, as_list[:-1] + [1.5], as_list[:-1] + [-1]):
        with pytest.raises(ValueError):
            to_feature_dict(bad)


def test_autophase_record():
    class Observation:
        def tolist(self):
            return list(range(56))

    record = feature_record("benchmark://test/program", Path("test.ll"), Observation())
    assert record["program"] == "benchmark://test/program"
    assert record["ir_path"] == "test.ll"
    assert record["features"] == dict(zip(FEATURE_NAMES, range(56)))


def test_program_summary():
    now = fake(TotalInsts=10, TotalBlocks=4, TotalFuncs=1, TotalMemInst=2, NumLoadInst=1,
               NumGetElementPtrInst=1, NumAddInst=2, NumBrInst=3, NumICmpInst=1, NumRetInst=1)
    lines = describe_program(now, fake(TotalInsts=15, TotalBlocks=4, TotalFuncs=1)).splitlines()
    assert lines[0] == "Size: 10 instructions (was 15, -5), 4 basic blocks, 1 function."
    assert "Memory: 1 load, 1 getelementptr." in lines
    assert "Memory instructions are 20% of all instructions." in lines
    assert "Other instructions (not listed above): 1." in lines
    assert any(line.startswith("Not present: alloca,") for line in lines)


def test_history_summary():
    assert describe_history([]) == "No optimization passes have been applied yet."
    assert describe_history([("mem2reg", 15, 10)]).splitlines() == [
        "1 pass applied so far. Instruction count 15 -> 10 (-33%).",
        "Biggest reductions: mem2reg -5 (step 1).",
        "Most recent passes (oldest first):",
        "1. mem2reg: 15 -> 10 (-5)",
    ]
    long = [(f"p{i}", 100 - i, 99 - i) for i in range(1, 31)]
    long[9] = ("inline", 90, 110)
    lines = describe_history(long).splitlines()
    assert "Biggest increases: inline +20 (step 10)." in lines
    assert lines[-9].startswith("23. ")  # only the last 8 passes in detail
    assert lines[-1].startswith("Earlier passes: p1 -1,") and "p23" not in lines[-1]


def test_rows():
    feats = [fake(TotalInsts=15), fake(TotalInsts=10), fake(TotalInsts=9)]
    text = build_rows("toy", ["mem2reg", "instcombine"], feats, "text")
    raw = build_rows("toy", ["mem2reg", "instcombine"], feats, "raw")
    assert [r["gold"]["next_pass"] for r in text] == ["mem2reg", "instcombine", "stop"]
    assert "No optimization passes" in text[0]["state"]
    assert "2 passes applied so far" in text[2]["state"]
    for t, r in zip(text, raw):  # the two formats differ only in the state
        assert {**t, "state": ""} == {**r, "state": ""}
    task, payload = raw[2]["state"].split("\n")
    assert task == TASK_LINE
    assert json.loads(payload)["history"] == [["instcombine", 10, 9], ["mem2reg", 15, 10]]
    with pytest.raises(ValueError):
        build_rows("toy", ["not-a-pass"], feats[:2])
    with pytest.raises(ValueError):
        build_rows("toy", ["gvn"], feats)
