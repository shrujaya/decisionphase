import ast
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.export_compilergym import (
    _recompute_row,
    benchmark_from_filename,
    count_ir_instructions,
    llvm17_pass_pipeline,
    over_oz,
    translate_pass_sequence,
    write_llvm17_csv,
)


class TestBenchmarkFromFilename(unittest.TestCase):
    def test_translates_csv_names_to_benchmark_uris(self):
        examples = (
            (
                "train/poj104-v1/poj104-v1_50_62.ll",
                "benchmark://poj104-v1/50/62",
            ),
            (
                "train/github-v0/github-v0_41947.ll",
                "benchmark://github-v0/41947",
            ),
            (
                "train/tensorflow-v0/tensorflow-v0_1417.ll",
                "benchmark://tensorflow-v0/1417",
            ),
        )
        for filename, benchmark_uri in examples:
            with self.subTest(filename=filename):
                relative_path, actual_uri = benchmark_from_filename(filename)

                self.assertEqual(relative_path.as_posix(), filename)
                self.assertEqual(actual_uri, benchmark_uri)

    def test_rejects_invalid_paths(self):
        filenames = (
            "../train/poj104-v1/poj104-v1_50_62.ll",
            "train/poj104-v1/other-name.ll",
            "train/poj104-v1/poj104-v1_50_62.bc",
        )
        for filename in filenames:
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError):
                    benchmark_from_filename(filename)

    def test_translates_pass_names(self):
        source = (
            "['--functionattrs', '--early-cse-memssa', '--prune-eh', "
            "'--ipconstprop', '--loop-unswitch', '--licm', '--die', "
            "'-loop-reroll', '--loweratomic']"
        )

        translated = ast.literal_eval(translate_pass_sequence(source, 2))

        self.assertEqual(
            translated,
            [
                "function-attrs",
                "early-cse<memssa>",
                "function-attrs",
                "ipsccp",
                "simple-loop-unswitch",
                "loop-mssa(licm)",
                "dce",
                "loop-reroll",
                "loweratomic",
            ],
        )

    def test_builds_pipeline_with_explicit_pass_managers(self):
        self.assertEqual(
            llvm17_pass_pipeline(
                ["function-attrs", "mergefunc", "loop-mssa(licm)", "instcombine"]
            ),
            "cgscc(function-attrs),mergefunc,function(loop-mssa(licm)),"
            "function(instcombine)",
        )

    def test_counts_multiline_instructions_and_ignores_labels(self):
        ir = """define i32 @f(i32 %x) {
entry:
  switch i32 %x, label %default [
    i32 0, label %case
  ]
case: ; preds = %entry
  %lp = landingpad { ptr, i32 }
          cleanup
  ret i32 0
default:
  ret i32 1
}
"""
        self.assertEqual(count_ir_instructions(ir), 4)

    def test_over_oz_is_fractional_excess_clamped_at_zero(self):
        self.assertEqual(over_oz(15, 10, 2), -0.5)
        self.assertEqual(over_oz(10, 10, 2), -0.0)
        self.assertEqual(over_oz(8, 10, 2), 0.2)

    def test_empty_pass_sequence_does_not_run_oz(self):
        with patch(
            "scripts.export_compilergym.run_opt_and_count",
            side_effect=[15, 10],
        ) as run_count:
            row = _recompute_row(
                "opt-17",
                (2, {"OverOz": ""}, Path("unused.ll"), []),
            )

        self.assertEqual(row["OverOz"], "0.5")
        self.assertEqual(run_count.call_args_list[0].args[3], "")
        self.assertIsNone(run_count.call_args_list[1].args[3])

    def test_writes_csv_with_converted_ir_path_and_preserved_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_csv = root / "input.csv"
            output_csv = root / "output.csv"
            filename = "train/poj104-v1/poj104-v1_50_62.ll"
            ir_path = root / "llvm-ir" / filename
            ir_path.parent.mkdir(parents=True)
            ir_path.write_text("; test IR\n")
            with source_csv.open("w", newline="") as file:
                writer = csv.DictWriter(
                    file, fieldnames=["Filename", "PassSequence", "OverOz"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "Filename": filename,
                        "PassSequence": "['--functionattrs']",
                        "OverOz": "True",
                    }
                )

            with patch(
                "scripts.export_compilergym.run_opt_and_count",
                side_effect=[15, 10],
            ) as run_count:
                self.assertEqual(
                    write_llvm17_csv(source_csv, output_csv, root, "opt-17"),
                    1,
                )
            self.assertEqual(run_count.call_args_list[0].args[3], "cgscc(function-attrs)")
            self.assertIsNone(run_count.call_args_list[1].args[3])

            with output_csv.open(newline="") as file:
                row = next(csv.DictReader(file))
            self.assertNotIn(b"\r\n", output_csv.read_bytes())
            self.assertEqual(row["Filename"], f"llvm-ir/{filename}")
            self.assertEqual(row["PassSequence"], "['function-attrs']")
            self.assertEqual(row["OverOz"], "0.5")
