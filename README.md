# decisionphase

A fine-tuned decision model that picks LLVM optimization passes from a
program's AutoPhase features and the passes already applied.

New to the repository? Start with
[docs/pipeline-notes.md](docs/pipeline-notes.md). It has a quick start, a map
of the code, test results, open issues and suggested next steps. The fastest
setup is Docker (see [Docker](#docker-gpu-and-cpu) below).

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
`(Oz instructions - sequence instructions) / Oz instructions`: positive means
the sequence beats `-Oz`, negative means it is worse. Four rows are processed
in parallel by default; change this with `--jobs`. `--no-convert` only extracts
bitcode and does not write this translated CSV.

If a combined pass sequence fails LLVM verification, the script retries its
passes individually, warns about any failed pass, and records only successful
passes in that row's `PassSequence`.

To convert previously extracted bitcode and recompute the CSV without starting
CompilerGym, use:

```sh
python scripts/export_compilergym.py --convert-only
```

Existing files are left untouched by default. Pass `--force` to overwrite
them. The exporter rejects benchmark payloads that are empty or are not LLVM
bitcode rather than writing incorrectly named files.

## Docker (GPU and CPU)

CompilerGym needs Python 3.8 and Unsloth needs a current Python, so the
Dockerfile builds two images, run as two Compose services:

- `data` (`decisionphase:data`): Python 3.8, CompilerGym 0.2.5, `g++`,
  `libtinfo5` and LLVM 17.0.6 tools (`llvm-dis-17`, `opt-17`, `llvm-as-17`,
  `llvm-link-17`). It runs everything under `scripts/` and `dataset/`, on CPU.
- `train` (`decisionphase:train`): Python 3.12, Unsloth and CUDA PyTorch
  (`training/requirements.txt`). It runs `training/train_decision.py` with the
  GPU.

Both mount the repository at `/workspace`, so generated data, models and code
edits are shared with the host. You need Docker with the NVIDIA container
runtime: Docker Desktop with the WSL 2 backend on Windows, or the NVIDIA
Container Toolkit on Linux.

```sh
docker compose build
# 1. Decision-model data (CPU)
docker compose run --rm data python dataset/compiler_r1_trajectories.py --workers 8
docker compose run --rm data python dataset/make_splits.py
docker compose run --rm data python -m pytest dataset
# 2. Training (GPU); facebook/llm-compiler-7b is gated, so export HF_TOKEN first
docker compose run --rm train nvidia-smi
docker compose run --rm train python training/train_decision.py \
    --train data/compiler_r1/decision/train.jsonl \
    --validation data/compiler_r1/decision/validation.jsonl \
    --test data/compiler_r1/decision/test.jsonl \
    --output data/models/decision
```

`docker compose run --rm data` or `train` with no command opens a shell. All
host CPUs are available by default; set `cpus` on a service in `compose.yaml`
to cap them. CompilerGym datasets and Hugging Face models are cached in named
volumes, so they download once. On a GPU with less than about 16 GB, try
`--model unsloth/Qwen3.5-0.8B` first. Great Lakes has Apptainer instead of
Docker: build there with
`apptainer build train.sif docker-daemon://decisionphase:train`, or push the
image to a registry and pull it.

## Running decision-model inference

Inference uses both environments above: the GPU-side server loads the saved
decision checkpoint with Unsloth, while the Python 3.8 driver applies passes
and reads CompilerGym's LLVM 10 AutoPhase features. Start the server in one
terminal, substituting the path to the saved `decision_model` directory:

```sh
docker compose run --rm --service-ports train \
    python training/serve_decision.py \
    --checkpoint /workspace/data/models/decision/decision_model
```

In another terminal, with the Python 3.8 environment from `scripts/setup.sh`
active, run on either a CompilerGym benchmark or a local LLVM `.ll` file:

```sh
source .venv/bin/activate
python eval/run_decision_model.py --benchmark benchmark://npb-v0/1
# Or disallow "stop" so the model picks a pass at every step:
python eval/run_decision_model.py --benchmark benchmark://npb-v0/1 --no-stop
# Or: python eval/run_decision_model.py --ir-file /path/to/program.ll
```

The driver builds each prompt with the same state formatter used for training,
asks the model for its next pass, applies it in CompilerGym, and refreshes the
features. It stops when the model chooses `stop` or after 30 passes. Pass
`--no-stop` (or start `training/serve_decision.py` with `--no-stop`) to remove
`stop` from the candidate options so inference runs up to `--max-passes` passes,
`--no-repeat` to pick the 2nd highest-rated choice when the top choice repeats
the previous pass, `--retry-no-effect` to roll back via `env.fork()` and
try the 2nd choice when a pass leaves all 56 AutoPhase features unchanged, and
`--min-stop-confidence <p>` to fall back to the 2nd choice unless `stop`'s
predicted probability meets `<p>`.
The JSON result includes the applied sequence, starting/`-Oz`/final instruction
counts, and CompilerGym OverOz. The inference endpoint is published on localhost
port 8765; keep it running while the driver runs. Set `HF_TOKEN` if the
checkpoint's base model requires Hugging Face access.

For a held-out split, `eval/evaluate_decision_model.py` runs each unique program
once, writes resumable per-program JSONL results, and reports mean OverOz by
dataset. On Great Lakes, create a Python 3.8 environment for CompilerGym and
submit the GPU job:

```sh
MODEL_VENV=/home/$USER/venvs/decisionphase
SETUP=/scratch/engin_root/$USER/decisionphase/uv-bootstrap
$MODEL_VENV/bin/python -m venv "$SETUP"
"$SETUP/bin/python" -m pip install uv==0.13.12
"$SETUP/bin/uv" python install 3.8
"$SETUP/bin/uv" venv --python 3.8 /scratch/engin_root/$USER/decisionphase/compiler-gym-venv
"$SETUP/bin/uv" pip install \
    --python /scratch/engin_root/$USER/decisionphase/compiler-gym-venv/bin/python \
    "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
/scratch/engin_root/$USER/decisionphase/compiler-gym-venv/bin/python -m pip install \
    --no-build-isolation --no-use-pep517 "gym==0.21.0"
/scratch/engin_root/$USER/decisionphase/compiler-gym-venv/bin/python -m pip install \
    "compiler_gym==0.2.5"

curl -fL -o /scratch/engin_root/$USER/decisionphase/eval-data.zip \
    https://github.com/shrujaya/decisionphase/releases/download/data-v3/decisionphase-fe4ef04-decision-splits-llvm10.zip
mkdir -p /scratch/engin_root/$USER/decisionphase/eval-data
unzip -p /scratch/engin_root/$USER/decisionphase/eval-data.zip \
    decision-llvm10/test.jsonl \
    > /scratch/engin_root/$USER/decisionphase/eval-data/test.jsonl
sbatch --export=ALL,\
EVAL_PROGRAMS=/scratch/engin_root/$USER/decisionphase/eval-data/test.jsonl,\
EVAL_COMPILER_GYM_VENV=/scratch/engin_root/$USER/decisionphase/compiler-gym-venv,\
EVAL_OUTPUT=/scratch/engin_root/$USER/decisionphase/eval-data/decision-model-results.jsonl \
    eval/evaluate_decision_model.sbatch
```

The job defaults to the checkpoint at
`models/llm-compiler-7b-llvm10-50pct/decision_model`; override it with
`EVAL_CHECKPOINT` if needed. Set `EVAL_OUTPUT` to place the results elsewhere,
`EVAL_NO_STOP=1` to run without the `stop` option (`EVAL_MAX_PASSES` overrides
the 30-pass cap), `EVAL_NO_REPEAT=1` / `EVAL_RETRY_NO_EFFECT=1` to enable
those inference fallbacks, and `EVAL_MIN_STOP_CONFIDENCE=<p>` to require a
minimum `stop` probability.

## Extracting AutoPhase features

Run the combined exporter and feature extractor with:

```sh
python dataset/extract_autophase.py --dataset npb-v0 --limit 5
```

The script writes textual LLVM IR under `data/compiler_gym/llvm-ir/` and
AutoPhase feature records to `data/compiler_gym/autophase.jsonl`. Each JSONL
record contains the benchmark URI, its IR path, and the 56 named features from
CompilerGym's `Autophase` observation. The feature vector uses the same feature
order expected by `dataset/build_rows.py`. Omit `--dataset` to process all
finite datasets; use `--skip-export` if the IR files have already been created.

## Decision-model training data from Compiler-R1

Two scripts turn Compiler-R1's 19,600 pass sequences
(`examples/data_preprocess/Experiment_1_2.csv`, 30 passes each) into the
`state` / `questions` / `gold` rows that `training/train_decision.py` reads.

### Prebuilt data

The full output is in the [Training dataset release](https://github.com/shrujaya/decisionphase/releases/tag/data-v1); the
links below download the zips directly. The trajectories come from commit
`a2a61bf` and the splits from commit **`68f8f81`**, which chooses programs by
their LLVM 17 `OverOz`. Do not train on the older `a2a61bf` splits, which used
LLVM 10. If `dataset/` changes after `68f8f81`, regenerate the data.

A smaller version of the splits is in the
[data-v2 release](https://github.com/shrujaya/decisionphase/releases/tag/data-v2), from commit **`4e4ad85`**. It has the same
programs in each split, without the passes that change no AutoPhase feature
(see [Regenerating the data](#regenerating-the-data)).

The newest splits are in the
[data-v3 release](https://github.com/shrujaya/decisionphase/releases/tag/data-v3), from commit **`fe4ef04`**. They also leave out
the no-effect passes, but choose programs by their LLVM 10 `OverOz`, so the
scores and the AutoPhase features come from the same LLVM version. The programs
in each split differ from data-v1 and data-v2, so do not use this test split on a
model trained on those, or the other way around.

| File | Size | Contents |
|---|---|---|
| [`decisionphase-a2a61bf-trajectories.zip`](https://github.com/shrujaya/decisionphase/releases/download/data-v1/decisionphase-a2a61bf-trajectories.zip) | 6.8 MB (139 MB unzipped) | `trajectories.jsonl`: 19,600 programs |
| [`decisionphase-68f8f81-decision-splits.zip`](https://github.com/shrujaya/decisionphase/releases/download/data-v1/decisionphase-68f8f81-decision-splits.zip) | 40.9 MB (3.1 GB unzipped) | `decision/train.jsonl`, `validation.jsonl`, `test.jsonl`, `stats.json`: 417,973 / 52,204 / 52,204 rows |
| [`decisionphase-4e4ad85-decision-splits-no-effect-dropped.zip`](https://github.com/shrujaya/decisionphase/releases/download/data-v2/decisionphase-4e4ad85-decision-splits-no-effect-dropped.zip) | 10.4 MB (435 MB unzipped) | `decision-no-effect-dropped/` with the same four files: 61,083 / 7,584 / 7,569 rows |
| [`decisionphase-fe4ef04-decision-splits-llvm10.zip`](https://github.com/shrujaya/decisionphase/releases/download/data-v3/decisionphase-fe4ef04-decision-splits-llvm10.zip) | 11.2 MB (469 MB unzipped) | `decision-llvm10/` with the same four files: 65,689 / 8,119 / 8,352 rows |
| [`decisionphase-fe4ef04-decision-splits-llvm10-50pct.zip`](https://github.com/shrujaya/decisionphase/releases/download/data-v3/decisionphase-fe4ef04-decision-splits-llvm10-50pct.zip) | 6.6 MB (281 MB unzipped) | `decision-llvm10-50pct/` with half of the training programs and the full validation and test splits: 32,731 / 8,119 / 8,352 rows |

Unzip them into `data/compiler_r1/`. The scripts and the training command find
the first two at their default paths:

```sh
unzip decisionphase-a2a61bf-trajectories.zip -d data/compiler_r1/
unzip decisionphase-68f8f81-decision-splits.zip -d data/compiler_r1/
unzip decisionphase-4e4ad85-decision-splits-no-effect-dropped.zip -d data/compiler_r1/
unzip decisionphase-fe4ef04-decision-splits-llvm10.zip -d data/compiler_r1/
```

SHA-256 checksums:
`8341c2f2eb480a403f70e17041655c198347df3f06d42ecfa40a0305a24fd465` (trajectories),
`1f5fe1518211caf278b3b284a8e139504ca953a016d05c87f6e6b64bd9064009` (decision splits),
`5bb6d360f02f02d05a7fb0f2fe6fe614b1568379dd7e9daa6710e850a7300bf6` (splits without no-effect passes),
`5de2c2aa2dba3781be8aea5c2fad178977f23f1f90a97826fe8add14295ac60b` (LLVM 10 splits),
`4493f038b44c1b5584b5829058881c5fddf1a2e3030d8a9008ba165e459da92d` (LLVM 10 splits, 50% of train).

### Submit on Slurm

The generated decision splits are ignored by Git; the source CSVs in this
repository are not the JSONL files used for training. On Great Lakes, put the
50% data-v3 splits in shared scratch, where the batch script looks for them:

```sh
SCRATCH=/scratch/cse583f26_class_root/cse583f26_class/$USER
# If you have a /scratch/engin_root/$USER directory, use that instead:
# SCRATCH=/scratch/engin_root/$USER
mkdir -p $SCRATCH/decisionphase
curl -L -O https://github.com/shrujaya/decisionphase/releases/download/data-v3/decisionphase-fe4ef04-decision-splits-llvm10-50pct.zip
unzip decisionphase-fe4ef04-decision-splits-llvm10-50pct.zip -d $SCRATCH/decisionphase/
```

The batch script uses `/scratch/engin_root/$USER` if it exists and the class
scratch directory otherwise.

Then install `training/requirements.txt` in a Python 3.12 environment with a
CUDA-compatible PyTorch build and submit from the repository root:

```sh
sbatch --export=ALL,TRAIN_VENV=/absolute/path/to/venv training/train.sbatch
```

`TRAIN_VENV` must name the environment directory (containing `bin/activate`).
The batch script checks that the environment and all three non-empty split
files exist before starting. It also adds the Python 3.12 module's headers to
`CPATH` so Triton can compile its kernels. By default it trains
`facebook/llm-compiler-7b` for one epoch on the 50% data-v3 splits, with 64 GB of
host RAM and an 8-hour limit, the most the class account allows. It starts on
either a 40 GB A100 slice (`gpu_mig40`) or an RTX PRO 6000 (`gpu-rtx6000`),
whichever opens first. That is about 4,100 optimizer steps. An earlier run on an
RTX 6000 took about 4.4 seconds per step, so expect roughly 5 hours of training
and an hour of evaluation there. The A100 slice has not been timed yet and should
be slower, so a run may take two or three jobs (see [below](#resuming-a-run)).
To train on all of the data, set `TRAIN_DATA_DIR` to the full `decision-llvm10`
splits. Adjust the account, partition, GPU, memory and time directives for other
clusters; the `gpu` partition assigned a V100 in testing, which the installed
PyTorch 2.11 CUDA 12.8 build does not support.

Add these to `--export` to change a run:

| Variable | Default | What it does |
|---|---|---|
| `TRAIN_MODEL` | `facebook/llm-compiler-7b` | Base model to fine-tune |
| `TRAIN_DATA_DIR` | `decision-llvm10-50pct` in scratch | Directory with the three split files |
| `TRAIN_OUTPUT_DIR` | `models/<model name>-<data name>` in scratch, such as `llm-compiler-7b-llvm10-50pct` | Where checkpoints, the model and `metrics.json` go |
| `TRAIN_EPOCHS` | 1 | Number of epochs |
| `TRAIN_EVAL_EVERY` | off | Check accuracy on 200 validation rows every this many steps |
| `TRAIN_WANDB_PROJECT` | off | Log to this Weights & Biases project |
| `TRAIN_RESUME_FROM_CHECKPOINT` | newest complete one in the output directory | Checkpoint directory to resume from |

To compare base models, keep the data, epochs and other settings the same and
only change `TRAIN_MODEL`.

The published split files are already split by program, 80/10/10 within each
source dataset. Keep those boundaries if creating a smaller sample; do not
randomly split individual JSONL rows. The 50% set was made with
`dataset/sample_splits.py --fraction 0.5 --seed 3407`, then its validation and
test files were replaced with the full ones. For a quick trial, download the full
LLVM 10 splits and take a deterministic 10% program sample of each one, which
keeps every row for a program together and samples within each source dataset:

```sh
python dataset/sample_splits.py \
    --input-dir $SCRATCH/decisionphase/decision-llvm10 \
    --output-dir $SCRATCH/decisionphase/decision-llvm10-10pct \
    --fraction 0.1 --seed 3407
```

#### Resuming a run

The trainer saves a checkpoint every 500 optimizer steps and keeps the two
newest. Slurm also sends `SIGTERM` five minutes before the job limit, and
Transformers' JIT checkpoint handler then saves at the next training step and
stops. To continue, submit the same command again: the batch script picks up the
newest complete checkpoint in the output directory. You can queue the second job
right away, and it will start when the first one ends:

```sh
sbatch --dependency=afterany:<first job id> \
    --export=ALL,TRAIN_VENV=/absolute/path/to/venv training/train.sbatch
```

Keep `TRAIN_MODEL`, `TRAIN_DATA_DIR` and `TRAIN_EPOCHS` the same in both jobs.
Calibration, test evaluation, `metrics.json` and the final `decision_model` only
happen in the job that finishes training. To start over instead of resuming, set
a new `TRAIN_OUTPUT_DIR`.

### Regenerating the data

```sh
python dataset/compiler_r1_trajectories.py --workers 8
python dataset/make_splits.py
```

`compiler_r1_trajectories.py` reads `compiler-r1/Experiment_1_2.csv`, replays
every sequence in CompilerGym and records the 56 AutoPhase
features before the first pass and after each pass. It writes one program per
line to `data/compiler_r1/trajectories.jsonl`, with failures in
`trajectories.errors.jsonl`. Reruns resume where they stopped; pass
`--overwrite` to start over, or `--datasets blas-v0 --limit 50` for a sample.
Each record also stores `over_oz`, recomputed on LLVM 10 as
`(Oz instructions - final instructions) / Oz instructions`.

`make_splits.py` drops programs that end worse than `-Oz` on LLVM 17
(`--min-over-oz`), using `OverOz` from `compiler-r1/Experiment_1_2_llvm17.csv`
rather than the LLVM 10 `over_oz`. It also drops any program with a pass that
`opt-17` could not run. It splits the rest 80/10/10 by program within each
source dataset, and writes
`train.jsonl`, `validation.jsonl`, `test.jsonl` and `stats.json` to
`data/compiler_r1/decision/`. Each program gives 31 rows: one per pass, then a
`stop` row. Use `--state-format raw` for JSON states instead of sentences.

About 88% of the passes change none of the 56 AutoPhase features.
`--drop-no-effect all` cuts them from the labels and the pass history, which
leaves 61,083 / 7,584 / 7,569 rows for the same programs in each split:

```sh
python dataset/make_splits.py --drop-no-effect all \
    --out-dir data/compiler_r1/decision-no-effect-dropped
```

`--drop-no-effect end` only cuts the passes after the last one that changes a
feature. The default, `none`, gives the data-v1 splits. Scores are only
comparable between models tested on the same setting.

`--score-llvm 10` keeps programs that are at least as good as `-Oz` on LLVM 10
instead of LLVM 17, using the `over_oz` in `trajectories.jsonl`. It keeps 17,450
programs, and gives the data-v3 splits:

```sh
python dataset/make_splits.py --score-llvm 10 --drop-no-effect all \
    --out-dir data/compiler_r1/decision-llvm10
```

Pass names follow `dataset/pass_map.py`. The 79 LLVM 10 flags in Compiler-R1
map onto the 75 LLVM 17 names in `build_rows.PASSES`, all checked with
`opt-17 -passes=<name>`. Three are renamed (`functionattrs` to
`function-attrs`, `early-cse-memssa` to `early-cse<memssa>`,
`loop-guard-widening` to `guard-widening`). Four that LLVM 17 removed are
replaced, and the replacement is also the pass that is run: `prune-eh` by
`function-attrs`, `ipconstprop` by `ipsccp`, `loop-unswitch` by
`simple-loop-unswitch`, and `die` by `dce`. The features come from
CompilerGym's LLVM 10 environment, the same source as `extract_autophase.py`.
