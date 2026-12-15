"""Tests for iterative decision-model inference with a fake CompilerGym environment."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "dataset"))
sys.path.insert(0, str(EVAL_DIR))

from build_rows import FEATURE_NAMES
from pass_map import compilergym_action
from run_decision_model import MAX_INFERENCE_PASSES, run_inference


class FeatureObservation(list):
    def tolist(self):
        return list(self)


class FakeEnv:
    def __init__(self):
        self.count = 5
        self.oz_count = 3
        self.action_space = type("ActionSpace", (), {
            "names": [compilergym_action("mem2reg"), compilergym_action("instcombine")]
        })()
        self.observation = self._observation()
        self.actions_applied = []

    def _observation(self):
        features = [0] * len(FEATURE_NAMES)
        features[FEATURE_NAMES.index("TotalInsts")] = self.count
        return {
            "IrInstructionCount": self.count,
            "IrInstructionCountOz": self.oz_count,
            "Autophase": FeatureObservation(features),
        }

    def reset(self, benchmark=None):
        self.observation = self._observation()

    def make_benchmark(self, path):
        return path

    def step(self, action):
        self.actions_applied.append(action)
        self.count = max(0, self.count - 1)
        self.observation = self._observation()
        return None, None, False, {}


def test_stops_on_model_stop_and_reports_final_overoz():
    env = FakeEnv()
    answers = iter(("mem2reg", "stop"))
    states = []

    def decide(state):
        states.append(state)
        return next(answers)

    result = run_inference(env, decide, benchmark="benchmark://toy-v0/program")

    assert result["stop_reason"] == "model_stop"
    assert result["passes"] == ["mem2reg"]
    assert result["start_instruction_count"] == 5
    assert result["oz_instruction_count"] == 3
    assert result["final_instruction_count"] == 4
    assert abs(result["over_oz"] + 1 / 3) < 1e-9
    assert "No optimization passes have been applied yet." in states[0]
    assert "mem2reg" in states[1]


def test_caps_inference_at_30_passes():
    env = FakeEnv()
    result = run_inference(
        env,
        lambda state: "mem2reg",
        benchmark="benchmark://toy-v0/program",
    )

    assert MAX_INFERENCE_PASSES == 30
    assert result["passes_applied"] == 30
    assert result["stop_reason"] == "max_passes"


def test_requires_exactly_one_program_source():
    with pytest.raises(ValueError, match="exactly one"):
        run_inference(FakeEnv(), lambda state: "stop")
    with pytest.raises(ValueError, match="exactly one"):
        run_inference(
            FakeEnv(),
            lambda state: "stop",
            benchmark="benchmark://toy-v0/program",
            ir_file=Path("toy.ll"),
        )
