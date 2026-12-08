import unittest
import ast
import csv
import tempfile
from pathlib import Path

from scripts.export_compilergym import (
    benchmark_from_filename,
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

            self.assertEqual(
                write_llvm17_csv(source_csv, output_csv, root),
                1,
            )

            with output_csv.open(newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["Filename"], f"llvm-ir/{filename}")
            self.assertEqual(row["PassSequence"], "['function-attrs']")
            self.assertEqual(row["OverOz"], "True")
