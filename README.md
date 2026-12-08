# decisionphase

## Exporting CompilerGym LLVM datasets

The exporter writes CompilerGym LLVM benchmark bitcode to `bitcode/` and the
LLVM 17 textual IR produced from it to `llvm-ir/`, under the selected output
directory (the repository root by default).

### Prerequisites

- Python 3.8, as used by CompilerGym's installation guide.
- LLVM 17 with the `llvm-dis-17` executable available on `PATH` (see the
  [LLVM 17 releases](https://github.com/llvm/llvm-project/releases/tag/llvmorg-17.0.6)).
- CompilerGym 0.2.5, installed in the virtual environment by the setup script.

The pinned CompilerGym package supplies the LLVM service used by this workflow.
When building CompilerGym from source instead, upstream requires exactly LLVM
10.0.0.
Follow the [CompilerGym installation guide](https://github.com/facebookresearch/CompilerGym/blob/development/INSTALL.md)
for that version and the platform-specific build dependencies. The Python
requirements file does not install system LLVM tools.
The setup script pins legacy pip, setuptools, and wheel versions and installs
Gym 0.21 separately because that upstream release has invalid package metadata
for current build tools.

### Setup and run

Install Python 3.8 and LLVM 17 for your platform, making sure `llvm-dis-17` is
on `PATH`. On Ubuntu, LLVM 17 is available with:

```sh
sudo apt-get install llvm-17 llvm-17-tools
```

If Python 3.8 is not named `python3.8`, pass its executable path through
`PYTHON`. Then run:

```sh
./scripts/setup.sh
source .venv/bin/activate
python scripts/export_compilergym.py
```

For example: `PYTHON=/path/to/python3.8 ./scripts/setup.sh`.

To inspect the CompilerGym datasets available in the environment, run:

```sh
python scripts/export_compilergym.py --list-datasets
```

The exporter reads every `Filename` entry from
`compiler-r1/Experiment_1_2.csv` by default. Supply another CSV with `--csv`;
the input must contain paths in the form
`train/<dataset>/<dataset>_<id>.ll`. These names are translated to CompilerGym
benchmark URIs, including multi-part IDs such as `poj104-v1_50_62` becoming
`benchmark://poj104-v1/50/62`. Output paths preserve the CSV hierarchy under
`bitcode/` and `llvm-ir/`.

After conversion, the exporter writes
`compiler-r1/Experiment_1_2_llvm17.csv` by default. Its `Filename` values point
to the converted files relative to the output directory (for example,
`llvm-ir/train/poj104-v1/poj104-v1_50_62.ll`), and its `PassSequence` values
use LLVM 17 pass-pipeline names instead of LLVM 10 flags. Override the new
CSV's location with `--output-csv`. The script runs each translated sequence
and `opt-17 -Oz`, counts instructions in their output, then sets `OverOz` to
the fractional excess over `-Oz`, floored at zero. Four rows are processed in
parallel by default; change this with `--jobs`. `--no-convert` only extracts
bitcode and does not write this translated CSV. To convert previously
extracted bitcode and recompute the CSV without starting CompilerGym, use:

If a combined pass sequence fails LLVM verification, the script retries its
passes individually, warns about any failed pass, and records only successful
passes in that row's `PassSequence`.

```sh
python scripts/export_compilergym.py --convert-only
```

Existing files are left untouched by default. Pass `--force` to overwrite
them. The exporter rejects benchmark payloads that are empty or are not LLVM
bitcode rather than writing incorrectly named files.