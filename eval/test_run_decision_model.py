"""Tests for iterative decision-model inference with a fake CompilerGym environment."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "dataset"))
sys.path.insert(0, str(EVAL_DIR))

from build_rows import FEATURE_NAMES
from pass_map import compilergym_action
from run_decision_model import (
    MAX_INFERENCE_PASSES,
    parse_args,
    request_decision,
    request_decision_details,
    request_decision_ranked,
    run_inference,
)


class FeatureObservation(list):
    def tolist(self):
        return list(self)


class FakeEnv:
    def __init__(self, no_effect_passes=()):
        self.count = 5
        self.oz_count = 3
        self.action_space = type("ActionSpace", (), {
            "names": [
                compilergym_action("mem2reg"),
                compilergym_action("instcombine"),
                compilergym_action("dce"),
                compilergym_action("gvn"),
            ]
        })()
        self.no_effect_actions = {
            self.action_space.names.index(compilergym_action(name))
            for name in no_effect_passes
        }
        self.observation = self._observation()
        self.actions_applied = []

    def _observation(self):
        features = [0] * len(FEATURE_NAMES)
        features[FEATURE_NAMES.index("TotalInsts")] = self.count
        return {
            "IrInstructionCount": self.count,
            "IrInstructionCountOz": self.oz_count,
            "Autophase": FeatureObservation(features),
            "Ir": f"define i32 @f() {{\n  ; insts={self.count}\n  ret i32 0\n}}\n",
        }

    def reset(self, benchmark=None):
        self.observation = self._observation()

    def make_benchmark(self, path):
        return path

    def fork(self):
        return copy.deepcopy(self)

    def close(self):
        pass

    def step(self, action):
        self.actions_applied.append(action)
        if action not in self.no_effect_actions:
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


def test_disallows_stop_when_allow_stop_is_false():
    with pytest.raises(ValueError, match="allow_stop is disabled"):
        run_inference(
            FakeEnv(),
            lambda state: "stop",
            benchmark="benchmark://toy-v0/program",
            allow_stop=False,
        )


def test_request_decision_includes_allow_stop_only_when_specified():
    captured = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"answer": "mem2reg"}'

    def fake_urlopen(req, timeout):
        captured.append(json.loads(req.data.decode("utf-8")))
        return FakeResponse()

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert request_decision("http://127.0.0.1:8765/predict", "state", 10.0) == "mem2reg"
        assert (
            request_decision("http://127.0.0.1:8765/predict", "state", 10.0, allow_stop=False)
            == "mem2reg"
        )
        assert (
            request_decision("http://127.0.0.1:8765/predict", "state", 10.0, allow_stop=True)
            == "mem2reg"
        )

    assert captured == [
        {"state": "state"},
        {"state": "state", "allow_stop": False},
        {"state": "state", "allow_stop": True},
    ]


def test_parse_args_stop_flags(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_decision_model.py", "--benchmark", "benchmark://npb-v0/1"])
    assert parse_args().allow_stop is None
    monkeypatch.setattr(
        sys, "argv", ["run_decision_model.py", "--benchmark", "benchmark://npb-v0/1", "--no-stop"]
    )
    assert parse_args().allow_stop is False
    monkeypatch.setattr(
        sys, "argv", ["run_decision_model.py", "--benchmark", "benchmark://npb-v0/1", "--allow-stop"]
    )
    assert parse_args().allow_stop is True
    assert parse_args().no_repeat is False
    assert parse_args().retry_no_effect is False
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_decision_model.py",
            "--benchmark",
            "benchmark://npb-v0/1",
            "--no-repeat",
            "--retry-no-effect",
        ],
    )
    args = parse_args()
    assert args.no_repeat is True
    assert args.retry_no_effect is True


def test_no_repeat_picks_second_choice_including_stop():
    env = FakeEnv()
    rankings = iter((
        ["mem2reg", "instcombine"],
        ["mem2reg", "instcombine"],
        ["instcombine", "stop"],
    ))
    result = run_inference(
        env,
        lambda state: next(rankings),
        benchmark="benchmark://toy-v0/program",
        no_repeat=True,
    )

    assert result["passes"] == ["mem2reg", "instcombine"]
    assert result["stop_reason"] == "model_stop"
    assert result["steps"][1]["reranked_no_repeat"] is True


def test_retry_no_effect_rolls_back_and_applies_second_choice():
    env = FakeEnv(no_effect_passes=("dce",))
    rankings = iter((
        ["dce", "mem2reg"],
        ["dce", "stop"],
    ))
    result = run_inference(
        env,
        lambda state: next(rankings),
        benchmark="benchmark://toy-v0/program",
        retry_no_effect=True,
    )

    assert result["passes"] == ["mem2reg"]
    assert result["stop_reason"] == "model_stop"
    assert result["steps"][0]["retried_no_effect_from"] == "dce"
    assert env.actions_applied == [0]  # only mem2reg was committed to env


def test_retry_no_effect_keeps_second_choice_if_both_have_no_effect():
    env = FakeEnv(no_effect_passes=("dce", "gvn"))
    result = run_inference(
        env,
        lambda state: ["dce", "gvn"],
        benchmark="benchmark://toy-v0/program",
        max_passes=1,
        retry_no_effect=True,
    )

    assert result["passes"] == ["gvn"]
    assert result["steps"][0]["retried_no_effect_from"] == "dce"
    assert env.actions_applied == [3]  # dce rolled back, gvn kept


def test_no_repeat_and_retry_no_effect_combine():
    env = FakeEnv(no_effect_passes=("dce",))
    rankings = iter((
        ["mem2reg", "instcombine"],
        ["mem2reg", "dce", "instcombine"],
    ))
    result = run_inference(
        env,
        lambda state: next(rankings),
        benchmark="benchmark://toy-v0/program",
        max_passes=2,
        no_repeat=True,
        retry_no_effect=True,
    )

    assert result["passes"] == ["mem2reg", "instcombine"]
    assert result["steps"][1]["reranked_no_repeat"] is True
    assert result["steps"][1]["retried_no_effect_from"] == "dce"


def test_request_decision_ranked_reads_ranking_and_falls_back():
    responses = iter((
        b'{"answer": "mem2reg", "ranked": ["mem2reg", "instcombine", "stop"]}',
        b'{"answer": "mem2reg"}',
    ))

    class FakeResponse:
        def __init__(self, body):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._body

    with patch("urllib.request.urlopen", side_effect=lambda req, timeout: FakeResponse(next(responses))):
        assert request_decision_ranked("http://127.0.0.1:8765/predict", "s", 10.0) == [
            "mem2reg", "instcombine", "stop"
        ]
        assert request_decision_ranked("http://127.0.0.1:8765/predict", "s", 10.0) == ["mem2reg"]


def test_min_stop_confidence_rejects_low_confidence_stop_and_accepts_high():
    env = FakeEnv()
    decisions = iter((
        {"ranked": ["stop", "mem2reg"], "probabilities": {"stop": 0.35, "mem2reg": 0.25}},
        {"ranked": ["stop", "instcombine"], "probabilities": {"stop": 0.65, "instcombine": 0.10}},
    ))
    result = run_inference(
        env,
        lambda state: next(decisions),
        benchmark="benchmark://toy-v0/program",
        min_stop_confidence=0.50,
    )

    assert result["passes"] == ["mem2reg"]
    assert result["stop_reason"] == "model_stop"
    assert result["steps"][0]["rejected_stop_confidence"] == pytest.approx(0.35)


def test_min_stop_confidence_skips_low_confidence_stop_after_retry_no_effect():
    env = FakeEnv(no_effect_passes=("dce",))
    decisions = iter((
        {
            "ranked": ["dce", "stop", "mem2reg"],
            "probabilities": {"dce": 0.40, "stop": 0.30, "mem2reg": 0.20},
        },
        {
            "ranked": ["stop", "instcombine"],
            "probabilities": {"stop": 0.70, "instcombine": 0.15},
        },
    ))
    result = run_inference(
        env,
        lambda state: next(decisions),
        benchmark="benchmark://toy-v0/program",
        retry_no_effect=True,
        min_stop_confidence=0.50,
    )

    assert result["passes"] == ["mem2reg"]
    assert result["stop_reason"] == "model_stop"
    assert result["steps"][0]["retried_no_effect_from"] == "dce"
    assert result["steps"][0]["rejected_stop_confidence"] == pytest.approx(0.30)


def test_request_decision_details_and_min_stop_confidence_flag(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"answer": "stop", "ranked": ["stop", "mem2reg"], "probabilities": {"stop": 0.4, "mem2reg": 0.3}}'

    with patch("urllib.request.urlopen", return_value=FakeResponse()):
        details = request_decision_details("http://127.0.0.1:8765/predict", "s", 10.0)
        assert details["ranked"] == ["stop", "mem2reg"]
        assert details["probabilities"] == {"stop": 0.4, "mem2reg": 0.3}

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_decision_model.py",
            "--benchmark",
            "benchmark://npb-v0/1",
            "--min-stop-confidence",
            "0.45",
        ],
    )
    assert parse_args().min_stop_confidence == pytest.approx(0.45)


def test_capture_ir_records_start_and_final_ir():
    env = FakeEnv()
    answers = iter(("mem2reg", "instcombine", "stop"))
    result = run_inference(
        env,
        lambda state: next(answers),
        benchmark="benchmark://toy-v0/program",
        capture_ir=True,
    )

    assert "insts=5" in result["start_ir"]
    assert "insts=3" in result["final_ir"]
    assert result["start_ir"] != result["final_ir"]
