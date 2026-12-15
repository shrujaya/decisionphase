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
from typing import Callable, Optional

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark", help="CompilerGym URI, e.g. benchmark://npb-v0/1")
    source.add_argument("--ir-file", type=Path, help="Local LLVM .ll file to load in CompilerGym")
    parser.add_argument("--decision-url", default="http://127.0.0.1:8765/predict",
                        help="Model server endpoint")
    parser.add_argument("--max-passes", type=int, default=MAX_INFERENCE_PASSES,
                        help=f"Stop after this many passes (maximum {MAX_INFERENCE_PASSES})")
    parser.add_argument("--request-timeout", type=float, default=300.0,
                        help="Seconds to wait for each model decision")
    add_stop_arguments(parser)
    args = parser.parse_args()
    if not 1 <= args.max_passes <= MAX_INFERENCE_PASSES:
        parser.error(f"--max-passes must be between 1 and {MAX_INFERENCE_PASSES}")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.ir_file is not None:
        args.ir_file = args.ir_file.expanduser().resolve()
        if not args.ir_file.is_file():
            parser.error(f"LLVM IR file not found: {args.ir_file}")
    return args


def request_decision(
    url: str,
    state: str,
    timeout: float,
    allow_stop: Optional[bool] = None,
) -> str:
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
    try:
        answer = payload["answer"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(f"Decision server returned an invalid response: {payload!r}") from error
    if not isinstance(answer, str):
        raise RuntimeError(f"Decision server returned a non-string answer: {answer!r}")
    return answer


def run_inference(
    env,
    decide: Callable[[str], str],
    benchmark: Optional[str] = None,
    ir_file: Optional[Path] = None,
    max_passes: int = MAX_INFERENCE_PASSES,
    allow_stop: Optional[bool] = None,
) -> dict:
    if (benchmark is None) == (ir_file is None):
        raise ValueError("provide exactly one of benchmark or ir_file")
    if not 1 <= max_passes <= MAX_INFERENCE_PASSES:
        raise ValueError(f"max_passes must be between 1 and {MAX_INFERENCE_PASSES}")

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
    current_features = start_features
    actions = {name: index for index, name in enumerate(env.action_space.names)}
    history = []
    steps = []
    started = time.perf_counter()
    stop_reason = "max_passes"

    for step_number in range(max_passes):
        state = build_state(current_features, start_features, history, "text")
        next_pass = decide(state)
        if next_pass == STOP:
            if allow_stop is False:
                raise ValueError("Model selected 'stop' when allow_stop is disabled")
            stop_reason = "model_stop"
            print(f"Model chose stop after {len(steps)} pass(es).", file=sys.stderr, flush=True)
            break
        if next_pass not in PASSES:
            raise ValueError(f"Model selected unknown pass {next_pass!r}")

        action = compilergym_action(next_pass)
        if action not in actions:
            raise ValueError(
                f"Model selected {next_pass!r}, but CompilerGym has no action {action!r}"
            )
        before_count = current_features["TotalInsts"]
        _, _, done, info = env.step(actions[action])
        if done:
            raise RuntimeError(
                f"CompilerGym ended the episode after {next_pass!r}: {info}"
            )
        current_features = read_features(env.observation)
        after_count = current_features["TotalInsts"]
        history.append((next_pass, before_count, after_count))
        steps.append({
            "step": step_number + 1,
            "pass": next_pass,
            "instruction_count_before": before_count,
            "instruction_count_after": after_count,
            "instruction_delta": after_count - before_count,
        })
        print(
            f"[{step_number + 1}/{max_passes}] {next_pass}: "
            f"{before_count} -> {after_count} instructions",
            file=sys.stderr,
            flush=True,
        )

    final_count = int(env.observation["IrInstructionCount"])
    return {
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


def main() -> int:
    args = parse_args()
    import compiler_gym

    decide = lambda state: request_decision(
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
        )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
