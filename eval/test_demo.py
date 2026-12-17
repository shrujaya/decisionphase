"""Tests for eval/demo.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "dataset"))
sys.path.insert(0, str(EVAL_DIR))

from demo import (  # noqa: E402
    PRESETS,
    build_compile_command,
    build_preset_from_args,
    check_optnone_warning,
    discover_examples,
    format_unified_diff,
    interactive_loop,
    normalize_executable_path,
    parse_args,
    resolve_example,
    run_once_on_input,
    save_run_outputs,
)
from test_run_decision_model import FakeEnv  # noqa: E402


def test_discover_and_resolve_examples():
    examples = discover_examples()
    stems = {ex.stem for ex in examples}
    assert {"loop_cleanup", "branch_fold", "dot_product"} <= stems
    assert resolve_example("loop_cleanup").name == "loop_cleanup.c"
    assert resolve_example("loop_cleanup.c").name == "loop_cleanup.c"
    with pytest.raises(FileNotFoundError):
        resolve_example("does_not_exist")


def test_build_compile_command_c_and_cpp(tmp_path):
    clang = Path("/usr/bin/clang")
    c_src = tmp_path / "prog.c"
    cpp_src = tmp_path / "prog.cpp"
    out_ll = tmp_path / "prog.ll"

    c_cmd = build_compile_command(clang, c_src, out_ll, include_dirs=["/inc"])
    assert c_cmd == [
        "/usr/bin/clang",
        "-isystem",
        "/inc",
        "-O0",
        "-Xclang",
        "-disable-O0-optnone",
        "-S",
        "-emit-llvm",
        str(c_src),
        "-o",
        str(out_ll),
    ]

    cpp_cmd = build_compile_command(clang, cpp_src, out_ll, include_dirs=[])
    assert "-x" in cpp_cmd and "c++" in cpp_cmd
    assert "-disable-O0-optnone" in cpp_cmd


def test_format_unified_diff_plain_color_and_empty():
    before = "define i32 @f() {\n  ret i32 1\n}\n"
    after = "define i32 @f() {\n  ret i32 2\n}\n"

    assert format_unified_diff(before, before) == "(no IR changes)\n"

    plain = format_unified_diff(before, after, color=False)
    assert "-  ret i32 1" in plain
    assert "+  ret i32 2" in plain
    assert "\033[" not in plain

    colored = format_unified_diff(before, after, color=True)
    assert "\033[31m-  ret i32 1" in colored
    assert "\033[32m+  ret i32 2" in colored


def test_check_optnone_warning(tmp_path):
    with_optnone = tmp_path / "bad.ll"
    with_optnone.write_text("attributes #0 = { noinline optnone }", encoding="utf-8")
    without_optnone = tmp_path / "good.ll"
    without_optnone.write_text("attributes #0 = { noinline }", encoding="utf-8")

    assert "optnone" in (check_optnone_warning(with_optnone) or "")
    assert check_optnone_warning(without_optnone) is None


def test_build_preset_from_args_defaults_and_custom(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["demo.py"])
    assert build_preset_from_args(parse_args()) == PRESETS[0]

    monkeypatch.setattr(
        sys,
        "argv",
        ["demo.py", "--allow-stop", "--retry-no-effect", "--min-stop-confidence", "0.70"],
    )
    custom = build_preset_from_args(parse_args())
    assert custom.allow_stop is True
    assert custom.retry_no_effect is True
    assert custom.min_stop_confidence == pytest.approx(0.70)


def test_run_once_on_source_saves_outputs(tmp_path):
    c_file = tmp_path / "toy.c"
    c_file.write_text("int f(void) { return 1 + 2; }\n", encoding="utf-8")
    save_dir = tmp_path / "out"
    env = FakeEnv()

    def fake_compile(source_path, out_ll, clang_bin=None):
        out_ll.write_text("; compiled IR\n", encoding="utf-8")
        return ["clang", "-O0", "-Xclang", "-disable-O0-optnone", str(source_path), "-o", str(out_ll)]

    preset = PRESETS[3]  # allow_stop=True, no details needed
    answers = iter(("mem2reg", "stop"))

    with patch("demo.compile_source_to_ir", side_effect=fake_compile), patch(
        "demo.request_decision", side_effect=lambda *args, **kwargs: next(answers)
    ):
        result, diff_text, kept_source = run_once_on_input(
            env,
            decide_url="http://127.0.0.1:9999/predict",
            request_timeout=10.0,
            preset=preset,
            source_path=c_file,
            save_dir=save_dir,
        )

    assert kept_source == c_file
    assert result["passes"] == ["mem2reg"]
    assert "-  ; insts=5" in diff_text
    assert "+  ; insts=4" in diff_text
    assert (save_dir / "toy.c").is_file()
    assert "insts=5" in (save_dir / "before.ll").read_text(encoding="utf-8")
    assert "insts=4" in (save_dir / "after.ll").read_text(encoding="utf-8")
    assert (save_dir / "ir.diff").read_text(encoding="utf-8") == diff_text
    saved_json = json.loads((save_dir / "result.json").read_text(encoding="utf-8"))
    assert "start_ir" not in saved_json
    assert saved_json["passes"] == ["mem2reg"]


def test_interactive_loop_runs_example_and_quits():
    env = FakeEnv()
    inputs = iter(["1", "q"])
    answers = iter(("mem2reg", "stop"))

    def fake_compile(source_path, out_ll, clang_bin=None):
        out_ll.write_text("; ir\n", encoding="utf-8")
        return ["clang", str(source_path), "-o", str(out_ll)]

    with patch("demo.compile_source_to_ir", side_effect=fake_compile), patch(
        "demo.request_decision", side_effect=lambda *args, **kwargs: next(answers)
    ):
        rc = interactive_loop(
            env,
            decide_url="http://127.0.0.1:9999/predict",
            request_timeout=10.0,
            initial_preset=PRESETS[3],
            input_fn=lambda prompt="": next(inputs),
        )

    assert rc == 0


def test_save_run_outputs_without_captured_ir(tmp_path):
    save_dir = tmp_path / "saved"
    ll_file = tmp_path / "raw.ll"
    ll_file.write_text("define void @g() { ret void }\n", encoding="utf-8")
    save_run_outputs(
        save_dir,
        {"passes": [], "over_oz_percent": 0.0},
        "(no IR changes)\n",
        compiled_ll_path=ll_file,
    )
    assert (save_dir / "before.ll").read_text(encoding="utf-8") == "define void @g() { ret void }\n"


def test_normalize_executable_path_preserves_venv_symlink(tmp_path):
    target = tmp_path / "real_python"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    symlink = tmp_path / "venv" / "bin" / "python"
    symlink.parent.mkdir(parents=True)
    symlink.symlink_to(target)

    normalized = normalize_executable_path(symlink.parent / "." / "python")
    assert normalized == symlink
