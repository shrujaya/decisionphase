#!/usr/bin/env python3
"""Run the trained decision model on one CompilerGym LLVM benchmark or .ll file."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "dataset"))

from build_rows import (PASSES, STOP, build_state, to_feature_dict)  # noqa: E402
from pass_map import compilergym_action  # noqa: E402

MAX_INFERENCE_PASSES = 30


def read_features(observation) -> dict:
    raw = observation["Autophase"]
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    return to_feature_dict(raw)


def add_stop_arguments(parser: argparse.ArgumentParser) -> None:
    """Add mutually exclusive --no-stop / --allow-stop flags (default: server setting)."""
    stop_group = parser.add_mutually_exclusive_group()
    stop_group.add_argument(
        "--no-stop",
        dest="allow_stop",
        action="store_false",
        default=None,
        help="Disallow the 'stop' option so the model picks an optimization pass",
    )
    stop_group.add_argument(
        "--allow-stop",
        dest="allow_stop",
        action="store_true",
        default=None,
        help="Allow the 'stop' option (overrides a server started with --no-stop)",
    )


def add_inference_options(parser: argparse.ArgumentParser) -> None:
    """Add shared pass-budget, stop, repeat, and no-effect fallback options."""
    parser.add_argument("--max-passes", type=int, default=MAX_INFERENCE_PASSES,
                        help=f"Stop after this many passes (maximum {MAX_INFERENCE_PASSES})")
    parser.add_argument(
        "--no-repeat",
        action="store_true",
        help="If the top choice repeats the previous step's pass, pick the 2nd choice instead",
    )
    parser.add_argument(
        "--retry-no-effect",
        action="store_true",
        help="If a pass leaves all 56 AutoPhase features unchanged, roll back and try the 2nd choice",
    )
    parser.add_argument(
        "--min-stop-confidence",
        type=float,
        default=None,
        help="Minimum probability in (0, 1] required to accept 'stop'; below it, pick the 2nd choice",
    )
    add_stop_arguments(parser)


def validate_inference_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 1 <= args.max_passes <= MAX_INFERENCE_PASSES:
        parser.error(f"--max-passes must be between 1 and {MAX_INFERENCE_PASSES}")
    if args.min_stop_confidence is not None and not 0.0 < args.min_stop_confidence <= 1.0:
        parser.error("--min-stop-confidence must be in (0, 1]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark", help="CompilerGym URI, e.g. benchmark://npb-v0/1")
    source.add_argument("--ir-file", type=Path, help="Local LLVM .ll file to load in CompilerGym")
    parser.add_argument("--decision-url", default="http://127.0.0.1:8765/predict",
                        help="Model server endpoint")
    parser.add_argument("--request-timeout", type=float, default=300.0,
                        help="Seconds to wait for each model decision")
    add_inference_options(parser)
    args = parser.parse_args()
    validate_inference_options(parser, args)
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.ir_file is not None:
        args.ir_file = args.ir_file.expanduser().resolve()
        if not args.ir_file.is_file():
            parser.error(f"LLVM IR file not found: {args.ir_file}")
    return args


def _post_predict(
    url: str,
    state: str,
    timeout: float,
    allow_stop: Optional[bool] = None,
) -> dict:
    payload_dict: dict = {"state": state}
    if allow_stop is not None:
        payload_dict["allow_stop"] = allow_stop
    body = json.dumps(payload_dict).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Decision server returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach decision server at {url}: {error.reason}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
        raise RuntimeError(f"Decision server returned an invalid response: {payload!r}")
    return payload


def request_decision(
    url: str,
    state: str,
    timeout: float,
    allow_stop: Optional[bool] = None,
) -> str:
    return _post_predict(url, state, timeout, allow_stop=allow_stop)["answer"]


def request_decision_ranked(
    url: str,
    state: str,
    timeout: float,
    allow_stop: Optional[bool] = None,
) -> List[str]:
    return request_decision_details(url, state, timeout, allow_stop=allow_stop)["ranked"]


def request_decision_details(
    url: str,
    state: str,
    timeout: float,
    allow_stop: Optional[bool] = None,
) -> dict:
    payload = _post_predict(url, state, timeout, allow_stop=allow_stop)
    ranked = payload.get("ranked")
    if ranked is None:
        ranked = [payload["answer"]]
    elif not isinstance(ranked, list) or not ranked or not all(isinstance(x, str) for x in ranked):
        raise RuntimeError(f"Decision server returned invalid ranked choices: {ranked!r}")
    probabilities = payload.get("probabilities")
    if probabilities is not None and (
        not isinstance(probabilities, dict)
        or not all(isinstance(k, str) and isinstance(v, (int, float)) for k, v in probabilities.items())
    ):
        raise RuntimeError(f"Decision server returned invalid probabilities: {probabilities!r}")
    return {"answer": payload["answer"], "ranked": ranked, "probabilities": probabilities}


def _unpack_decision(
    decision: Union[str, Sequence[str], Mapping[str, object]],
) -> Tuple[List[str], Optional[Dict[str, float]]]:
    if isinstance(decision, str):
        return [decision], None
    if isinstance(decision, Mapping):
        ranked = list(decision["ranked"])  # type: ignore[arg-type]
        raw_probs = decision.get("probabilities")
        probs = {str(k): float(v) for k, v in raw_probs.items()} if isinstance(raw_probs, Mapping) else None
        return ranked, probs
    return list(decision), None


def _stop_meets_threshold(
    probabilities: Optional[Dict[str, float]],
    min_stop_confidence: Optional[float],
) -> Tuple[bool, Optional[float]]:
    if min_stop_confidence is None:
        return True, None
    if probabilities is None or STOP not in probabilities:
        raise ValueError("min_stop_confidence requires 'stop' probability from decision server")
    confidence = float(probabilities[STOP])
    return confidence >= min_stop_confidence, confidence


def _validate_choice(choice: str, allow_stop: Optional[bool]) -> None:
    if choice == STOP:
        if allow_stop is False:
            raise ValueError("Model selected 'stop' when allow_stop is disabled")
        return
    if choice not in PASSES:
        raise ValueError(f"Model selected unknown pass {choice!r}")


def _apply_pass(env, actions: dict, pass_name: str) -> dict:
    action = compilergym_action(pass_name)
    if action not in actions:
        raise ValueError(
            f"Model selected {pass_name!r}, but CompilerGym has no action {action!r}"
        )
    _, _, done, info = env.step(actions[action])
    if done:
        raise RuntimeError(
            f"CompilerGym ended the episode after {pass_name!r}: {info}"
        )
    return read_features(env.observation)


def _try_pass_on_fork(env, actions: dict, pass_name: str) -> dict:
    trial_env = env.fork()
    try:
        return _apply_pass(trial_env, actions, pass_name)
    finally:
        trial_env.close()


def run_inference(
    env,
    decide: Callable[[str], Union[str, Sequence[str], Mapping[str, object]]],
    benchmark: Optional[str] = None,
    ir_file: Optional[Path] = None,
    max_passes: int = MAX_INFERENCE_PASSES,
    allow_stop: Optional[bool] = None,
    no_repeat: bool = False,
    retry_no_effect: bool = False,
    min_stop_confidence: Optional[float] = None,
    capture_ir: bool = False,
) -> dict:
    if (benchmark is None) == (ir_file is None):
        raise ValueError("provide exactly one of benchmark or ir_file")
    if not 1 <= max_passes <= MAX_INFERENCE_PASSES:
        raise ValueError(f"max_passes must be between 1 and {MAX_INFERENCE_PASSES}")
    if min_stop_confidence is not None and not 0.0 < min_stop_confidence <= 1.0:
        raise ValueError("min_stop_confidence must be in (0, 1]")

    if benchmark is not None:
        program = benchmark
        env.reset(benchmark=benchmark)
    else:
        ir_file = Path(ir_file).expanduser().resolve()
        if not ir_file.is_file():
            raise FileNotFoundError(f"LLVM IR file not found: {ir_file}")
        program = str(ir_file)
        env.reset(benchmark=env.make_benchmark(program))

    start_count = int(env.observation["IrInstructionCount"])
    oz_count = int(env.observation["IrInstructionCountOz"])
    if oz_count <= 0:
        raise ValueError(f"CompilerGym returned invalid -Oz instruction count {oz_count}")
    start_features = read_features(env.observation)
    start_ir = str(env.observation["Ir"]) if capture_ir else None
    current_features = start_features
    actions = {name: index for index, name in enumerate(env.action_space.names)}
    history = []
    steps = []
    started = time.perf_counter()
    stop_reason = "max_passes"

    for step_number in range(max_passes):
        state = build_state(current_features, start_features, history, "text")
        ranked, probabilities = _unpack_decision(decide(state))
        if not ranked:
            raise ValueError("Model returned no choices")

        index = 0
        previous_pass = history[-1][0] if history else None
        reranked_no_repeat = False
        if no_repeat and previous_pass is not None and ranked[0] == previous_pass and len(ranked) > 1:
            index = 1
            reranked_no_repeat = True

        rejected_stop_confidence = None
        if ranked[index] == STOP and min_stop_confidence is not None:
            _validate_choice(STOP, allow_stop)
            meets, stop_conf = _stop_meets_threshold(probabilities, min_stop_confidence)
            if not meets and index + 1 < len(ranked):
                index += 1
                rejected_stop_confidence = stop_conf

        next_pass = ranked[index]
        _validate_choice(next_pass, allow_stop)
        if next_pass == STOP:
            stop_reason = "model_stop"
            print(f"Model chose stop after {len(steps)} pass(es).", file=sys.stderr, flush=True)
            break

        before_count = current_features["TotalInsts"]
        retried_from = None
        if retry_no_effect and index + 1 < len(ranked):
            trial_features = _try_pass_on_fork(env, actions, next_pass)
            if trial_features == current_features:
                retried_from = next_pass
                fallback_index = index + 1
                if ranked[fallback_index] == STOP and min_stop_confidence is not None:
                    _validate_choice(STOP, allow_stop)
                    meets, stop_conf = _stop_meets_threshold(probabilities, min_stop_confidence)
                    if not meets and fallback_index + 1 < len(ranked):
                        fallback_index += 1
                        rejected_stop_confidence = stop_conf
                next_pass = ranked[fallback_index]
                _validate_choice(next_pass, allow_stop)
                if next_pass == STOP:
                    stop_reason = "model_stop"
                    print(
                        f"Pass {retried_from!r} had no AutoPhase effect; "
                        f"model chose 2nd choice stop after {len(steps)} pass(es).",
                        file=sys.stderr,
                        flush=True,
                    )
                    break

        current_features = _apply_pass(env, actions, next_pass)
        after_count = current_features["TotalInsts"]
        history.append((next_pass, before_count, after_count))
        step_entry = {
            "step": step_number + 1,
            "pass": next_pass,
            "instruction_count_before": before_count,
            "instruction_count_after": after_count,
            "instruction_delta": after_count - before_count,
        }
        if reranked_no_repeat:
            step_entry["reranked_no_repeat"] = True
        if rejected_stop_confidence is not None:
            step_entry["rejected_stop_confidence"] = rejected_stop_confidence
        if retried_from is not None:
            step_entry["retried_no_effect_from"] = retried_from
        steps.append(step_entry)
        print(
            f"[{step_number + 1}/{max_passes}] {next_pass}: "
            f"{before_count} -> {after_count} instructions",
            file=sys.stderr,
            flush=True,
        )

    final_count = int(env.observation["IrInstructionCount"])
    result = {
        "program": program,
        "compiler": "CompilerGym llvm-v0 (LLVM 10)",
        "stop_reason": stop_reason,
        "passes_applied": len(steps),
        "passes": [step["pass"] for step in steps],
        "start_instruction_count": start_count,
        "oz_instruction_count": oz_count,
        "final_instruction_count": final_count,
        "instruction_reduction_from_start": start_count - final_count,
        "instruction_reduction_from_start_percent": (
            100.0 * (start_count - final_count) / start_count if start_count else None
        ),
        "over_oz": (oz_count - final_count) / oz_count,
        "over_oz_percent": 100.0 * (oz_count - final_count) / oz_count,
        "steps": steps,
        "inference_seconds": time.perf_counter() - started,
    }
    if capture_ir:
        result["start_ir"] = start_ir
        result["final_ir"] = str(env.observation["Ir"])
    return result


def main() -> int:
    args = parse_args()
    import compiler_gym

    requester = (
        request_decision_details
        if (args.no_repeat or args.retry_no_effect or args.min_stop_confidence is not None)
        else request_decision
    )
    decide = lambda state: requester(
        args.decision_url, state, args.request_timeout, allow_stop=args.allow_stop
    )
    with compiler_gym.make("llvm-v0") as env:
        result = run_inference(
            env,
            decide,
            benchmark=args.benchmark,
            ir_file=args.ir_file,
            max_passes=args.max_passes,
            allow_stop=args.allow_stop,
            no_repeat=args.no_repeat,
            retry_no_effect=args.retry_no_effect,
            min_stop_confidence=args.min_stop_confidence,
        )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
