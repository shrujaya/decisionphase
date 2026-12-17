"""Tests for the Compiler-R1-method instruction count and the scorer's program sources."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_r1_method import DEFAULT_OPT, text_count  # noqa: E402
from score_sequences import SOURCE_COMPILERGYM, SOURCE_LLVMIR, with_source  # noqa: E402

# 6 instructions without debug info: alloca, store, switch (its case lines and ']' are not
# instructions), 2 x br, ret.
# Plus one llvm.dbg.declare call, which Compiler-R1 counts and CompilerGym does not.
IR = """\
; ModuleID = 'test'
source_filename = "test.c"

define i32 @f(i32 %x) !dbg !4 {
entry:
  %a = alloca i32, align 4
  store i32 %x, i32* %a, align 4
  call void @llvm.dbg.declare(metadata i32* %a, metadata !9, metadata !DIExpression()), !dbg !10
  switch i32 %x, label %done [
    i32 0, label %zero
    i32 1, label %zero
  ]
; a comment line
zero:                                             ; preds = %entry, %entry
  br label %done

done:                                             ; preds = %zero, %entry
  br label %exit

exit:
  ret i32 %x
}

declare void @llvm.dbg.declare(metadata, metadata, metadata)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, enums: !2)
!1 = !DIFile(filename: "test.c", directory: "/tmp")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !2)
!5 = !DISubroutineType(types: !6)
!6 = !{!7, !7}
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!8 = !{}
!9 = !DILocalVariable(name: "a", scope: !4, file: !1, line: 1, type: !7)
!10 = !DILocation(line: 1, column: 1, scope: !4)
"""


def test_text_count_includes_debug_calls_and_skips_labels_cases_and_comments():
    assert text_count(IR) == 7


def test_text_count_ignores_declarations_and_metadata():
    assert text_count("declare void @g()\n!0 = !{}\n") == 0


def test_with_source_adds_paths_and_checks_files(tmp_path):
    program = {"filename": "test/cbench-v1/cbench-v1_sha.ll"}
    assert with_source([program], SOURCE_COMPILERGYM, tmp_path) == [
        dict(program, source=SOURCE_COMPILERGYM)]
    with pytest.raises(FileNotFoundError):
        with_source([program], SOURCE_LLVMIR, tmp_path)
    path = tmp_path / program["filename"]
    path.parent.mkdir(parents=True)
    path.write_text(IR)
    [result] = with_source([program], SOURCE_LLVMIR, tmp_path)
    assert result["path"] == str(path)


def test_text_count_agrees_with_compilergym_apart_from_debug_calls(tmp_path):
    compiler_gym = pytest.importorskip("compiler_gym")
    if not DEFAULT_OPT.is_file():
        pytest.skip("CompilerGym's opt is not installed")
    path = tmp_path / "f.ll"
    path.write_text(IR)
    with compiler_gym.make("llvm-v0") as env:
        env.reset(benchmark=env.make_benchmark(str(path)))
        assert int(env.observation["IrInstructionCount"]) == text_count(IR) - 1
