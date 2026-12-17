#!/usr/bin/env python3
"""Interactive and one-shot demo for decisionphase: C/C++/IR -> model passes -> IR diff."""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
EXAMPLES_DIR = SCRIPT_DIR / "demo_examples"
DEFAULT_COMPILERGYM_CLANG = (
    Path.home() / ".local" / "share" / "compiler_gym" / "llvm-v0" / "bin" / "clang"
)
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "llm-compiler-7b-llvm10-50pct" / "decision_model"
DEFAULT_MODEL_PYTHON = Path(f"/home/{os.environ.get('USER', 'mgawthro')}/venvs/decisionphase/bin/python")
C_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx"}
IR_EXTENSIONS = {".ll", ".bc"}

sys.path.insert(0, str(REPO_ROOT / "dataset"))
sys.path.insert(0, str(SCRIPT_DIR))

from run_decision_model import (  # noqa: E402
    MAX_INFERENCE_PASSES,
    add_inference_options,
    request_decision,
    request_decision_details,
    run_inference,
    validate_inference_options,
)


@dataclasses.dataclass(frozen=True)
class Preset:
    key: str
    name: str
    allow_stop: bool
    no_repeat: bool
    retry_no_effect: bool
    min_stop_confidence: Optional[float]
    max_passes: int = MAX_INFERENCE_PASSES

    def describe(self) -> str:
        parts = ["no-stop" if not self.allow_stop else "allow-stop"]
        if self.no_repeat:
            parts.append("no-repeat")
        if self.retry_no_effect:
            parts.append("retry-no-effect")
        if self.min_stop_confidence is not None:
            parts.append(f"min-stop-conf={self.min_stop_confidence:.2f}")
        if self.max_passes != MAX_INFERENCE_PASSES:
            parts.append(f"max-passes={self.max_passes}")
        return f"{self.name} ({', '.join(parts)})"


PRESETS: List[Preset] = [
    Preset(
        key="1",
        name="No-Stop + Retry-No-Effect (best OverOz)",
        allow_stop=False,
        no_repeat=False,
        retry_no_effect=True,
        min_stop_confidence=None,
    ),
    Preset(
        key="2",
        name="Confident Stop 0.70 + Retry-No-Effect (fast)",
        allow_stop=True,
        no_repeat=False,
        retry_no_effect=True,
        min_stop_confidence=0.70,
    ),
    Preset(
        key="3",
        name="No-Stop + No-Repeat + Retry-No-Effect",
        allow_stop=False,
        no_repeat=True,
        retry_no_effect=True,
        min_stop_confidence=None,
    ),
    Preset(
        key="4",
        name="Baseline With-Stop (default trained policy)",
        allow_stop=True,
        no_repeat=False,
        retry_no_effect=False,
        min_stop_confidence=None,
    ),
]


def discover_examples(examples_dir: Path = EXAMPLES_DIR) -> List[Path]:
    if not examples_dir.is_dir():
        return []
    return sorted(
        path for path in examples_dir.iterdir()
        if path.is_file() and path.suffix.lower() in (C_EXTENSIONS | {".ll"})
    )


def normalize_executable_path(path: Path) -> Path:
    """Make an executable path absolute without dereferencing venv python symlinks."""
    return Path(os.path.abspath(str(path.expanduser())))


def find_clang(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        resolved = normalize_executable_path(explicit)
        if not resolved.is_file():
            raise FileNotFoundError(f"clang binary not found: {resolved}")
        return resolved
    if DEFAULT_COMPILERGYM_CLANG.is_file():
        return DEFAULT_COMPILERGYM_CLANG
    for candidate in ("clang", "clang-10"):
        found = shutil.which(candidate)
        if found:
            return Path(found)
    raise FileNotFoundError(
        "Could not find clang (checked CompilerGym llvm-v0 bin and PATH). "
        "Pass --clang PATH or start from an .ll IR file."
    )


def find_gcc_stddef_include_dirs() -> List[str]:
    matches = sorted(glob.glob("/usr/lib/gcc/*/*/include/stddef.h"))
    return [str(Path(matches[-1]).parent)] if matches else []


def build_compile_command(
    clang_bin: Path,
    source_path: Path,
    out_ll: Path,
    include_dirs: Optional[Sequence[str]] = None,
) -> List[str]:
    cmd: List[str] = [str(clang_bin)]
    for inc in (find_gcc_stddef_include_dirs() if include_dirs is None else include_dirs):
        cmd.extend(["-isystem", inc])
    if source_path.suffix.lower() in {".cc", ".cpp", ".cxx"}:
        cmd.extend(["-x", "c++"])
    # -disable-O0-optnone keeps LLVM passes enabled on unoptimized -O0 IR.
    cmd.extend(["-O0", "-Xclang", "-disable-O0-optnone", "-S", "-emit-llvm", str(source_path), "-o", str(out_ll)])
    return cmd


def compile_source_to_ir(source_path: Path, out_ll: Path, clang_bin: Optional[Path] = None) -> List[str]:
    clang = find_clang(clang_bin)
    cmd = build_compile_command(clang, source_path, out_ll)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to compile {source_path.name} to LLVM IR (exit {proc.returncode}):\n"
            f"{proc.stderr.strip()}"
        )
    return cmd


def format_unified_diff(
    before_ir: str,
    after_ir: str,
    fromfile: str = "before.ll (unoptimized)",
    tofile: str = "after.ll (model-optimized)",
    context_lines: int = 3,
    color: bool = False,
) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before_ir.splitlines(keepends=True),
            after_ir.splitlines(keepends=True),
            fromfile=fromfile,
            tofile=tofile,
            n=context_lines,
        )
    )
    if not diff_lines:
        return "(no IR changes)\n"
    if not color:
        return "".join(diff_lines)

    colored: List[str] = []
    for line in diff_lines:
        if line.startswith(("---", "+++")):
            colored.append(f"\033[1m{line}\033[0m")
        elif line.startswith("@@"):
            colored.append(f"\033[36m{line}\033[0m")
        elif line.startswith("+"):
            colored.append(f"\033[32m{line}\033[0m")
        elif line.startswith("-"):
            colored.append(f"\033[31m{line}\033[0m")
        else:
            colored.append(line)
    return "".join(colored)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def check_server_health(url: str, timeout: float = 2.0) -> dict:
    health_url = url.rsplit("/predict", 1)[0] + "/health"
    req = urllib.request.Request(health_url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ManagedModelServer:
    """Starts training/serve_decision.py locally for the duration of a demo session."""

    def __init__(
        self,
        model_python: Path,
        checkpoint: Path,
        port: Optional[int] = None,
        timeout: float = 240.0,
        log_path: Optional[Path] = None,
    ) -> None:
        self.model_python = model_python
        self.checkpoint = checkpoint
        self.port = port or _find_free_port()
        self.timeout = timeout
        self.log_path = log_path
        self._temp_dir: Optional[tempfile.TemporaryDirectory] = None
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None

    @property
    def predict_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/predict"

    def __enter__(self) -> "ManagedModelServer":
        if not self.model_python.is_file():
            raise FileNotFoundError(f"Model Python not found: {self.model_python}")
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint}")

        if self.log_path is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="decision-demo-server-")
            self.log_path = Path(self._temp_dir.name) / "server.log"
        else:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self._log_file = open(self.log_path, "w", encoding="utf-8")
        cmd = [
            str(self.model_python),
            "-u",
            str(REPO_ROOT / "training" / "serve_decision.py"),
            "--checkpoint",
            str(self.checkpoint),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        print(f"Starting decision server on port {self.port} using {self.checkpoint.parent.name}...", flush=True)
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )

        deadline = time.monotonic() + self.timeout
        last_dot = 0.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = self._read_log_tail()
                raise RuntimeError(
                    f"Decision server exited early with code {self._proc.returncode}.\n"
                    f"Log ({self.log_path}):\n{tail}"
                )
            try:
                check_server_health(self.predict_url, timeout=1.5)
                print("\nDecision model ready!", flush=True)
                return self
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                now = time.monotonic()
                if now - last_dot >= 3.0:
                    print(".", end="", flush=True)
                    last_dot = now
                time.sleep(1.0)

        tail = self._read_log_tail()
        raise TimeoutError(
            f"Timed out after {self.timeout:.0f}s waiting for decision server.\n"
            f"Log ({self.log_path}):\n{tail}"
        )

    def _read_log_tail(self, max_lines: int = 25) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        if self._log_file is not None:
            self._log_file.close()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()


def make_decide_fn(decision_url: str, timeout: float, preset: Preset) -> Callable[[str], object]:
    needs_details = preset.no_repeat or preset.retry_no_effect or preset.min_stop_confidence is not None
    requester = request_decision_details if needs_details else request_decision
    return lambda state: requester(decision_url, state, timeout, allow_stop=preset.allow_stop)


def check_optnone_warning(ll_path: Path) -> Optional[str]:
    try:
        text = ll_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if "optnone" in text:
        return (
            f"Warning: {ll_path.name} contains 'optnone', which causes LLVM passes to skip functions. "
            "Recompile C/C++ with -O0 -Xclang -disable-O0-optnone."
        )
    return None


def save_run_outputs(
    save_dir: Path,
    result: dict,
    diff_text: str,
    source_path: Optional[Path] = None,
    compiled_ll_path: Optional[Path] = None,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    if source_path is not None and source_path.is_file():
        target = save_dir / source_path.name
        if source_path.resolve() != target.resolve():
            shutil.copy2(source_path, target)
    start_ir = result.get("start_ir")
    if isinstance(start_ir, str):
        (save_dir / "before.ll").write_text(start_ir, encoding="utf-8")
    elif compiled_ll_path is not None and compiled_ll_path.is_file():
        shutil.copy2(compiled_ll_path, save_dir / "before.ll")
    final_ir = result.get("final_ir")
    if isinstance(final_ir, str):
        (save_dir / "after.ll").write_text(final_ir, encoding="utf-8")
    (save_dir / "ir.diff").write_text(diff_text, encoding="utf-8")
    summary_payload = {k: v for k, v in result.items() if k not in {"start_ir", "final_ir"}}
    (save_dir / "result.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")


def print_result_summary(result: dict, preset: Preset) -> None:
    start_c = result["start_instruction_count"]
    final_c = result["final_instruction_count"]
    oz_c = result["oz_instruction_count"]
    red_pct = result.get("instruction_reduction_from_start_percent")
    red_str = f"{red_pct:+.2f}%" if red_pct is not None else "n/a"
    fallback_over_oz = max(result["over_oz_percent"], 0.0)

    print("\n" + "=" * 72)
    print(f"Strategy      : {preset.describe()}")
    print(f"Program       : {result['program']}")
    print(f"Stop reason   : {result['stop_reason']} ({result['passes_applied']} pass(es))")
    print(f"Pass sequence : {' -> '.join(result['passes']) if result['passes'] else '(none / stop)'}")
    print(
        f"Instructions  : {start_c} (start) -> {final_c} (model)  "
        f"[reduction: {start_c - final_c} / {red_str}]"
    )
    print(
        f"vs -Oz ({oz_c}) : OverOz = {result['over_oz_percent']:+.2f}%  "
        f"(with -Oz fallback: {fallback_over_oz:+.2f}%)"
    )
    print(f"Inference time: {result['inference_seconds']:.2f}s")
    print("=" * 72)


def run_once_on_input(
    env,
    decide_url: str,
    request_timeout: float,
    preset: Preset,
    source_path: Optional[Path] = None,
    ir_file: Optional[Path] = None,
    benchmark: Optional[str] = None,
    clang_bin: Optional[Path] = None,
    context_lines: int = 3,
    use_color: bool = False,
    show_source: bool = True,
    show_full_ir: bool = False,
    save_dir: Optional[Path] = None,
) -> Tuple[dict, str, Optional[Path]]:
    with tempfile.TemporaryDirectory(prefix="decision-demo-ir-") as td:
        tmp_dir = Path(td)
        compiled_ll: Optional[Path] = None
        effective_ir = ir_file
        if source_path is not None:
            if source_path.suffix.lower() in IR_EXTENSIONS:
                effective_ir = source_path
                source_path = None
            else:
                if show_source:
                    print(f"\n--- Source ({source_path.name}) ---")
                    print(source_path.read_text(encoding="utf-8", errors="replace").rstrip())
                compiled_ll = tmp_dir / f"{source_path.stem}.ll"
                cmd = compile_source_to_ir(source_path, compiled_ll, clang_bin=clang_bin)
                print(f"\nCompiled to LLVM IR with:\n  {' '.join(cmd)}")
                effective_ir = compiled_ll
        elif effective_ir is not None:
            warning = check_optnone_warning(effective_ir)
            if warning:
                print(f"\n{warning}", file=sys.stderr)

        print(f"\nRunning model ({preset.describe()})...", flush=True)
        decide = make_decide_fn(decide_url, request_timeout, preset)
        result = run_inference(
            env,
            decide,
            benchmark=benchmark,
            ir_file=effective_ir,
            max_passes=preset.max_passes,
            allow_stop=preset.allow_stop,
            no_repeat=preset.no_repeat,
            retry_no_effect=preset.retry_no_effect,
            min_stop_confidence=preset.min_stop_confidence,
            capture_ir=True,
        )

        print_result_summary(result, preset)
        start_ir = result.get("start_ir") or ""
        final_ir = result.get("final_ir") or ""
        plain_diff = format_unified_diff(start_ir, final_ir, context_lines=context_lines, color=False)
        shown_diff = (
            format_unified_diff(start_ir, final_ir, context_lines=context_lines, color=True)
            if use_color
            else plain_diff
        )

        if show_full_ir:
            print("\n--- Start IR ---")
            print(start_ir.rstrip())
            print("\n--- Model-Optimized IR ---")
            print(final_ir.rstrip())

        print("\n--- LLVM IR Diff (before -> after) ---")
        print(shown_diff.rstrip())

        if save_dir is not None:
            save_run_outputs(save_dir, result, plain_diff, source_path=source_path, compiled_ll_path=effective_ir)
            print(f"\nSaved before.ll, after.ll, ir.diff, and result.json to {save_dir}")

        return result, plain_diff, source_path


def _prompt_preset(current: Preset, input_fn=input) -> Preset:
    print("\nSelect inference strategy:")
    for p in PRESETS:
        marker = " (current)" if p == current else ""
        print(f"  [{p.key}] {p.describe()}{marker}")
    choice = input_fn("Preset [1-4, Enter to keep current]: ").strip()
    if not choice:
        return current
    for p in PRESETS:
        if choice == p.key:
            return p
    print(f"Unknown preset {choice!r}; keeping {current.name}.")
    return current


def _read_pasted_c(input_fn=input) -> str:
    print("Paste C code below. Enter a single line containing EOF when finished:")
    lines: List[str] = []
    while True:
        try:
            line = input_fn("")
        except EOFError:
            break
        if line.strip() == "EOF":
            break
        lines.append(line)
    return "\n".join(lines) + "\n"


def interactive_loop(
    env,
    decide_url: str,
    request_timeout: float,
    initial_preset: Preset,
    clang_bin: Optional[Path] = None,
    context_lines: int = 3,
    use_color: bool = False,
    input_fn=input,
) -> int:
    examples = discover_examples()
    preset = initial_preset

    while True:
        print("\n" + "-" * 72)
        print(f"Active strategy: {preset.describe()}")
        print("Choose an input:")
        for idx, ex in enumerate(examples, start=1):
            print(f"  [{idx}] Example: {ex.name}")
        path_idx = len(examples) + 1
        paste_idx = len(examples) + 2
        bench_idx = len(examples) + 3
        print(f"  [{path_idx}] Local file (.c, .cpp, .ll, .bc)")
        print(f"  [{paste_idx}] Type / paste C code inline")
        print(f"  [{paste_idx + 1}] CompilerGym benchmark URI (e.g. benchmark://cbench-v1/crc32)")
        print("  [p] Change inference strategy preset")
        print("  [q] Quit")

        try:
            choice = input_fn("Selection: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not choice:
            continue
        if choice.lower() in {"q", "quit", "exit"}:
            return 0
        if choice.lower() == "p":
            preset = _prompt_preset(preset, input_fn=input_fn)
            continue

        selected: Dict[str, Optional[Path]] = {"source": None, "ir": None, "benchmark": None}  # type: ignore[dict-item]
        temp_paste_dir: Optional[tempfile.TemporaryDirectory] = None
        try:
            if choice.isdigit() and 1 <= int(choice) <= len(examples):
                selected["source"] = examples[int(choice) - 1]
            elif choice == str(path_idx):
                raw_path = input_fn("Path to .c / .cpp / .ll / .bc file: ").strip()
                if not raw_path:
                    continue
                resolved = Path(raw_path).expanduser().resolve()
                if not resolved.is_file():
                    print(f"File not found: {resolved}")
                    continue
                if resolved.suffix.lower() in IR_EXTENSIONS:
                    selected["ir"] = resolved
                else:
                    selected["source"] = resolved
            elif choice == str(paste_idx):
                code = _read_pasted_c(input_fn=input_fn)
                if not code.strip():
                    print("No code entered.")
                    continue
                temp_paste_dir = tempfile.TemporaryDirectory(prefix="decision-demo-paste-")
                pasted = Path(temp_paste_dir.name) / "snippet.c"
                pasted.write_text(code, encoding="utf-8")
                selected["source"] = pasted
            elif choice == str(bench_idx):
                uri = input_fn("Benchmark URI: ").strip()
                if not uri:
                    continue
                selected["benchmark"] = uri  # type: ignore[assignment]
            else:
                print(f"Unrecognized choice: {choice!r}")
                continue

            while True:
                try:
                    result, plain_diff, _ = run_once_on_input(
                        env,
                        decide_url=decide_url,
                        request_timeout=request_timeout,
                        preset=preset,
                        source_path=selected["source"],
                        ir_file=selected["ir"],
                        benchmark=selected["benchmark"],
                        clang_bin=clang_bin,
                        context_lines=context_lines,
                        use_color=use_color,
                    )
                except Exception as error:  # noqa: BLE001 - keep interactive loop alive on bad user input
                    print(f"\nError: {error}")
                    break

                while True:
                    follow = input_fn(
                        "\nNext? [Enter=another program, r=re-run w/ other strategy, "
                        "b=view full IR, s=save files, q=quit]: "
                    ).strip().lower()
                    if not follow:
                        break
                    if follow == "q":
                        return 0
                    if follow == "b":
                        print("\n--- Start IR ---")
                        print((result.get("start_ir") or "").rstrip())
                        print("\n--- Model-Optimized IR ---")
                        print((result.get("final_ir") or "").rstrip())
                        continue
                    if follow == "s":
                        out_raw = input_fn("Save directory [./demo_out]: ").strip() or "./demo_out"
                        out_dir = Path(out_raw).expanduser().resolve()
                        save_run_outputs(
                            out_dir,
                            result,
                            plain_diff,
                            source_path=selected["source"],
                        )
                        print(f"Saved before.ll, after.ll, ir.diff, result.json in {out_dir}")
                        continue
                    if follow == "r":
                        preset = _prompt_preset(preset, input_fn=input_fn)
                        break
                    print(f"Unknown option: {follow!r}")

                if follow != "r":
                    break
        finally:
            if temp_paste_dir is not None:
                temp_paste_dir.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--source", type=Path, help="C, C++, or LLVM IR file (.c, .cpp, .ll, .bc)")
    target.add_argument("--ir-file", type=Path, help="Local LLVM .ll or .bc file")
    target.add_argument("--benchmark", help="CompilerGym URI, e.g. benchmark://cbench-v1/crc32")
    target.add_argument(
        "--example",
        help="Built-in example filename or stem from eval/demo_examples/",
    )

    parser.add_argument("--interactive", action="store_true",
                        help="Force interactive menu mode (default when no target flag is set)")
    parser.add_argument("--decision-url", default=None,
                        help="Existing model server /predict URL (skips auto-starting server)")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Decision checkpoint directory when auto-starting local server")
    parser.add_argument("--model-python", type=Path, default=DEFAULT_MODEL_PYTHON,
                        help="Python executable with Unsloth + CUDA to launch serve_decision.py")
    parser.add_argument("--server-port", type=int, default=None,
                        help="Port for auto-started serve_decision.py (default: free local port)")
    parser.add_argument("--server-timeout", type=float, default=240.0,
                        help="Seconds to wait for auto-started model server")
    parser.add_argument("--server-log", type=Path, default=None,
                        help="Optional log path for auto-started serve_decision.py")
    parser.add_argument("--request-timeout", type=float, default=300.0,
                        help="Seconds to wait per model /predict request")
    parser.add_argument("--clang", type=Path, default=None,
                        help="clang binary for compiling C/C++ to LLVM 10 IR")
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="Directory to write before.ll, after.ll, ir.diff, and result.json")
    parser.add_argument("--context-lines", type=int, default=3,
                        help="Context lines in unified IR diff (default: 3)")
    parser.add_argument("--show-ir", action="store_true",
                        help="Print full before/after LLVM IR in addition to the unified diff")
    parser.add_argument("--no-color", action="store_true",
                        help="Disable ANSI colors in unified IR diff")
    add_inference_options(parser)
    args = parser.parse_args()
    validate_inference_options(parser, args)
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.server_timeout <= 0:
        parser.error("--server-timeout must be positive")
    if args.context_lines < 0:
        parser.error("--context-lines must be non-negative")
    return args


def resolve_example(spec: str) -> Path:
    examples = discover_examples()
    for ex in examples:
        if spec in (ex.name, ex.stem):
            return ex
    names = ", ".join(ex.name for ex in examples) or "(none)"
    raise FileNotFoundError(f"Unknown example {spec!r}. Available: {names}")


def build_preset_from_args(args: argparse.Namespace) -> Preset:
    # Default demo behavior uses --no-stop + --retry-no-effect unless the user picks flags.
    allow_stop = args.allow_stop if args.allow_stop is not None else False
    custom_flags = any(
        [
            args.allow_stop is not None,
            args.no_repeat,
            args.retry_no_effect,
            args.min_stop_confidence is not None,
            args.max_passes != MAX_INFERENCE_PASSES,
        ]
    )
    if not custom_flags:
        return PRESETS[0]
    return Preset(
        key="custom",
        name="CLI Flags",
        allow_stop=allow_stop,
        no_repeat=args.no_repeat,
        retry_no_effect=args.retry_no_effect,
        min_stop_confidence=args.min_stop_confidence,
        max_passes=args.max_passes,
    )


def main() -> int:
    args = parse_args()
    import compiler_gym

    use_color = (not args.no_color) and sys.stdout.isatty()
    preset = build_preset_from_args(args)
    source_path: Optional[Path] = None
    ir_file: Optional[Path] = None
    if args.example is not None:
        source_path = resolve_example(args.example)
    elif args.source is not None:
        source_path = args.source.expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Input file not found: {source_path}")
    elif args.ir_file is not None:
        ir_file = args.ir_file.expanduser().resolve()
        if not ir_file.is_file():
            raise FileNotFoundError(f"LLVM IR file not found: {ir_file}")

    one_shot = any(x is not None for x in (source_path, ir_file, args.benchmark)) and not args.interactive

    def run_with_url(predict_url: str) -> int:
        with compiler_gym.make("llvm-v0") as env:
            if one_shot:
                run_once_on_input(
                    env,
                    decide_url=predict_url,
                    request_timeout=args.request_timeout,
                    preset=preset,
                    source_path=source_path,
                    ir_file=ir_file,
                    benchmark=args.benchmark,
                    clang_bin=args.clang,
                    context_lines=args.context_lines,
                    use_color=use_color,
                    show_full_ir=args.show_ir,
                    save_dir=args.save_dir.expanduser().resolve() if args.save_dir else None,
                )
                return 0
            return interactive_loop(
                env,
                decide_url=predict_url,
                request_timeout=args.request_timeout,
                initial_preset=preset,
                clang_bin=args.clang,
                context_lines=args.context_lines,
                use_color=use_color,
            )

    if args.decision_url is not None:
        check_server_health(args.decision_url, timeout=5.0)
        return run_with_url(args.decision_url)

    with ManagedModelServer(
        model_python=normalize_executable_path(args.model_python),
        checkpoint=args.checkpoint.expanduser().resolve(),
        port=args.server_port,
        timeout=args.server_timeout,
        log_path=args.server_log.expanduser().resolve() if args.server_log else None,
    ) as server:
        return run_with_url(server.predict_url)


if __name__ == "__main__":
    raise SystemExit(main())
