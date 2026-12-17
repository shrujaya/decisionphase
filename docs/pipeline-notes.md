# DecisionPhase: integration, data pipeline and Docker notes

> These are notes from December 8, when we first put the pipeline together. They
> describe the data-v1 dataset, which picked programs by their LLVM 17 score, and
> the branches and next steps from that time. Since then we moved the scoring to
> LLVM 10, dropped passes with no effect, trained two models and evaluated them.
> For how things work now, see the [README](../README.md) and
> [usage.md](usage.md).

This branch (`combined`) brings everyone's work together and finishes two
to-do items from the project doc:

1. With the AutoPhase feature vector, generate the JSON features for the
   decision model.
2. Dockerize everything.

The [README](../README.md) has the commands. This file records what was built,
why, how it was tested, and what is still open, for whoever works on it next.

## Quick start for developers

You need Docker with NVIDIA GPU support: Docker Desktop with WSL 2 on Windows,
or the NVIDIA Container Toolkit on Linux. Generated data is not in Git. Either
download the prebuilt data (see "Prebuilt data" in the
[usage.md](usage.md#prebuilt-data)) and unzip it into
`data/compiler_r1/`, or rebuild it, which takes about 35 minutes on 8 CPU
cores:

```sh
docker compose build                                     # data and train images
docker compose run --rm data python -m pytest dataset    # 12 tests should pass
docker compose run --rm data python dataset/compiler_r1_trajectories.py --workers 8
docker compose run --rm data python dataset/make_splits.py
```

For a quick trial, use `--limit 40` on the trajectory step (with
`--out data/compiler_r1/sample/trajectories.jsonl`), and then
`make_splits.py --trajectories ... --out-dir ...` to match. Then train a small
model on that sample with the GPU, which takes about 6 minutes on a 6 GB laptop
GPU:

```sh
docker compose run --rm train python training/train_decision.py \
    --model unsloth/Qwen3.5-0.8B --epochs 0.05 \
    --train data/compiler_r1/sample/decision/train.jsonl \
    --validation data/compiler_r1/sample/decision/validation.jsonl \
    --test data/compiler_r1/sample/decision/test.jsonl \
    --output data/compiler_r1/sample/model
```

`docker compose run --rm data` or `train` with no command opens a shell.

### Where things are

| Path | What it does |
|---|---|
| `scripts/export_compilergym.py` | CompilerGym bitcode to LLVM 17 `.ll` files |
| `dataset/extract_autophase.py` | AutoPhase features for exported benchmarks |
| `dataset/pass_map.py` | LLVM 10 (Compiler-R1) to LLVM 17 pass names; CompilerGym action names |
| `dataset/compiler_r1_trajectories.py` | Compiler-R1 sequences to per-step AutoPhase trajectories |
| `dataset/build_rows.py` | One trajectory to Unsloth `state` / `questions` / `gold` rows |
| `dataset/make_splits.py` | Trajectories to `train` / `validation` / `test.jsonl` and `stats.json` |
| `dataset/test_*.py` | Unit tests (`python -m pytest dataset`) |
| `training/train_decision.py` | Unsloth decision-model fine-tuning and evaluation |
| `training/requirements.txt` | Pinned training environment |
| `Dockerfile`, `compose.yaml` | `data` and `train` images and services |
| `data/compiler_r1/` | Generated files (Git ignores them) |

### Suggested next steps

These follow the remaining to-dos in the project doc:

1. **Train on the full data** on Great Lakes or Colab with
   `facebook/llm-compiler-7b`, and test it on a small Qwen model first.
   `training/train.sbatch` still needs the environment path and realistic
   time and memory limits (see section 5).
2. **Compute AutoPhase on LLVM 17 IR.** `OverOz` is already measured with
   `opt-17`, but the features still come from LLVM 10 (see section 5).
3. **Add context beyond AutoPhase** to the state in `build_rows.py`, keeping
   inputs under the `--max-seq-length` budget (see section 4).
4. **Evaluate against `-Oz`** on cBench and MiBench by applying the model's
   choices with `opt-17`.

## 1. Branches

| Branch | Contents |
|---|---|
| `phase-1` | `scripts/export_compilergym.py`, `scripts/setup.sh`: CompilerGym LLVM 10 bitcode to LLVM 17 `.ll` |
| `decision-train` | `dataset/build_rows.py`: AutoPhase features and pass history to Unsloth `state` / `questions` / `gold` rows (75 LLVM 17 passes plus `stop`) |
| `autophase-features` | `dataset/extract_autophase.py`: the 56 AutoPhase features per benchmark; it already contains `main`, `phase-1` and `decision-train` |
| `training` | `training/train_decision.py` and `train.sbatch`: Unsloth `FastDecisionModel` / `DecisionTrainer` fine-tuning |

`combined` is `autophase-features` with `training` merged in (no conflicts),
then `phase-1` again for the CSV-driven exporter and the LLVM 17 `OverOz`.

## 2. Decision-model data from Compiler-R1 (to-do 1)

### Approach

The project doc says to take gold labels from Compiler-R1
(`examples/data_preprocess/Experiment_1_2.csv`, pinned to commit
`89f2059`). That file has 19,600 programs from six CompilerGym datasets, each
with a 30-pass sequence and its `OverOz`, the instruction-count gain over
`-Oz`. `build_rows.py` needs each program's trajectory: the passes, plus the
AutoPhase features before the first pass and after each one. The pipeline
builds those trajectories and then the rows:

```
Experiment_1_2.csv --compiler_r1_trajectories.py--> trajectories.jsonl
                   --make_splits.py (build_rows)--> train / validation / test .jsonl
```

### Pass-name translation (`dataset/pass_map.py`)

Compiler-R1 uses 79 LLVM 10 flags; `build_rows.PASSES` has 75 LLVM 17 names.
All 75 names were run through `opt-17 -passes=<name>` on a small module, and
all 79 flags were checked against CompilerGym's action list.

| Kind | LLVM 10 (Compiler-R1) | LLVM 17 label |
|---|---|---|
| Renamed | `functionattrs` | `function-attrs` |
| Renamed | `early-cse-memssa` | `early-cse<memssa>` |
| Renamed | `loop-guard-widening` | `guard-widening` |
| Removed in 17, replaced | `prune-eh` | `function-attrs` |
| Removed in 17, replaced | `ipconstprop` | `ipsccp` |
| Removed in 17, replaced | `loop-unswitch` | `simple-loop-unswitch` |
| Removed in 17, replaced | `die` | `dce` |

For the replaced passes, the replacement is also the pass that is applied, so
the features in each row describe the pass named in its label. The renames
suggested in the project doc (`lower-switch`, `lower-atomic`, `lower-invoke`)
are not valid opt-17 names; the existing `lowerswitch`, `loweratomic` and
`lowerinvoke` are. `licm` also works as `loop-mssa(licm)`.

### Trajectories (`dataset/compiler_r1_trajectories.py`)

- Maps `train/poj104-v1/poj104-v1_50_62.ll` to `benchmark://poj104-v1/50/62`.
- Replays the 30 passes in CompilerGym's `llvm-v0` environment and records the
  56 AutoPhase values 31 times: before the first pass and after each pass.
- Also stores the original flags, start, final and `-Oz` instruction counts,
  the recomputed `over_oz`, and Compiler-R1's `OverOz`.
- Runs one CompilerGym environment per worker process. It resumes from an
  existing output file and logs failures to `trajectories.errors.jsonl`
  instead of stopping.

### Rows and splits (`dataset/make_splits.py`)

- Keeps programs whose sequence is at least as good as `opt-17 -Oz`
  (`--min-over-oz 0.0`), using `compiler-r1/Experiment_1_2_llvm17.csv`, and
  drops the one program where `opt-17` could not run every pass.
- Splits by program, not by row, 80/10/10 within each source dataset, so no
  program appears in two splits and every split has the same dataset mix.
- Each program gives 31 rows through `build_rows.build_rows`: one per pass,
  then `stop`. The state is plain text by default (`--state-format raw` for
  JSON).
- Writes `stats.json` with program, row, dataset and label counts per split.

### Results (full run)

| Measure | Value |
|---|---|
| Programs replayed | 19,600, with 0 failures, in about 33 minutes (8 workers) |
| Final AutoPhase `TotalInsts` equal to CompilerGym's instruction count | 19,600 / 19,600 |
| Recomputed `over_oz` vs Compiler-R1 `OverOz` (6,190 programs with no replaced passes) | identical for 5,516 (89%); median difference 0 |
| Programs at least as good as `-Oz` on LLVM 10 | 17,450 (Compiler-R1's own count: 17,458) |
| Programs kept (at least as good as `opt-17 -Oz`) | 16,851, of which 5,371 beat it |
| Train / validation / test programs | 13,483 / 1,684 / 1,684 |
| Train / validation / test rows | 417,973 / 52,204 / 52,204 (train.jsonl is 2.5 GB) |
| Label balance (train) | all 76 choices present; most common `dce` 4.1%; `stop` 3.2% |
| `trajectories.jsonl` | 139 MB |

Generated files live under `data/compiler_r1/`, which Git ignores.

### Tests

`dataset/test_pipeline.py` adds 6 tests: all 79 flags map onto exactly the 75
passes, the renames and replacements, CompilerGym action spelling, benchmark
URIs, and a deterministic, stratified, by-program split. With the existing
`test_build_rows.py`, 12 tests pass (`python -m pytest dataset`).

## 3. Docker (to-do 2)

CompilerGym 0.2.5 needs Python 3.8 and ships x86_64-only Linux builds.
Unsloth needs a current Python. So one `Dockerfile` builds two images, run as
two Compose services:

| Service / image | Contents | Hardware |
|---|---|---|
| `data` / `decisionphase:data` (3.7 GB) | Python 3.8, CompilerGym 0.2.5 with the `setup.sh` pins, `g++`, `libtinfo5`, LLVM 17.0.6 `llvm-dis`/`opt`/`llvm-as`/`llvm-link` (also as `*-17`), pytest | all CPUs |
| `train` / `decisionphase:train` (12.9 GB) | Python 3.12, Unsloth 2026.12.4, PyTorch 2.11.0+cu128, transformers 5.17.0, TRL 1.15.0, datasets 4.8.5, bitsandbytes 0.50.2 (`training/requirements.txt`) | NVIDIA GPU, 8 GB shm |

Both mount the repository at `/workspace`. CompilerGym datasets and Hugging
Face models are kept in the named volumes `compiler-gym-data` and `hf-cache`.

Things the images handle that plain installs did not:

- CompilerGym runs `c++` at import time to find system headers, so `g++` is
  required.
- CompilerGym's prebuilt LLVM 10 service links against `libtinfo.so.5`, which
  Ubuntu 22.04 does not install by default (exit code 127 without it).
- LLVM 17 tools come from the official 17.0.6 release because Ubuntu's
  current repositories no longer carry `llvm-17`.
- CompilerGym's service files are downloaded at build time.

### Tests

- `data`: the 11 unit tests; a 40-program sample and the full 19,600-program
  run; an `extract_autophase.py --dataset npb-v0 --limit 2` run that writes
  LLVM 17 `.ll` files and feature records.
- `train`: `nvidia-smi` and a CUDA matrix multiply on the RTX 3060 Laptop
  GPU, and a full `train_decision.py` run with `--model unsloth/Qwen3.5-0.8B`
  on the 40-program sample (961 / 93 / 93 rows, `--epochs 0.05`). Every stage
  ran: baseline evaluation, LoRA training (7 steps, 191 s), calibration on
  validation, test evaluation, and saving the adapter, decision head and
  `metrics.json`. The accuracy from 7 steps says nothing about the model; this
  run only shows the pipeline works.

## 4. Changes to existing files

- `training/train_decision.py`
  - `warmup_ratio=0.05` became `warmup_steps=0.05`. transformers 5 removed
    `warmup_ratio`; a float below 1 in `warmup_steps` is the same ratio.
    Without this the script crashed after the baseline evaluation.
  - The `--max-seq-length` default went from 2048 to 4096. Once Unsloth
    formats a row (state plus 76 options), it is 2,601 tokens at the median
    and 2,845 at most with the Qwen tokenizer. At 2048 every row lost the end
    of its state, which is the pass history. Code Llama's tokenizer
    (`llm-compiler-7b`) usually needs more tokens than Qwen's.
- `README.md`: Docker and Compiler-R1 sections.
- `.gitignore` / `.dockerignore`: Unsloth writes `unsloth_compiled_cache/`
  into the working directory.

## 5. Open items and caveats

- **Features come from LLVM 10.** AutoPhase features and `over_oz` come from
  CompilerGym's LLVM 10 environment, the same source as
  `extract_autophase.py`, while labels use LLVM 17 names. The project doc's
  "rebuild labels on LLVM 17" step is half done: programs are chosen by
  `OverOz` from `opt-17`, but the features would have to be computed on LLVM 17
  IR, which CompilerGym cannot do.
- **Most passes change nothing visible.** About 88% of steps leave all 56
  AutoPhase features the same, as do the last 17 of the 30 passes on average.
  Whether to trim them is undecided.
- **A full training run is very long.** Two epochs are about 104,000 optimizer
  steps. The laptop test took about 27 s per step with a 0.8B model, so plan on
  a subset. `train.sbatch` asks for 2 hours and 16 GB.
- **The fixed-length `stop` label.** Every Compiler-R1 sequence has exactly 30
  passes, so `stop` always comes after step 30 rather than when no pass helps.
- **Replacement passes shift the label mix.** `dce` (most common label) also
  stands in for `die`, and `function-attrs` for `prune-eh`.
- **`llm-compiler-7b` is gated.** Export `HF_TOKEN` (Compose passes it
  through). Training it needs far more than the 6 GB on the laptop GPU; use
  Great Lakes or Colab. `training/train.sbatch` still needs the environment path;
  Great Lakes uses Apptainer (`apptainer build train.sif
  docker-daemon://decisionphase:train`).
- **Jetson Orin Nano (ARM64).** Neither image runs there as built. The data
  pipeline cannot run natively, because CompilerGym 0.2.5 is x86_64 only.
  Training would need an L4T/JetPack base image and Jetson PyTorch builds,
  and 8 GB of shared memory is too little for 7B fine-tuning. The good fit is
  inference: running a small trained decision model plus `opt-17` locally.
- **Docker Desktop on Windows.** After an unclean shutdown, its backend can
  fail to start because stale Unix socket files cannot be removed (for example
  `%LOCALAPPDATA%\docker-secrets-engine\engine.sock` or
  `%LOCALAPPDATA%\Docker\run\dockerInference`). Windows' own delete fails on
  them, but `rm` from WSL works; Docker recreates them on start.
- **Native WSL setup (without Docker).** `scripts/setup.sh` works with a uv
  Python 3.8 (`PYTHON=$(uv python find 3.8)`). CompilerGym then also needs
  `g++` and `libtinfo5` from apt, and `llvm-dis-17` from the LLVM 17.0.6
  release. The Docker images are the easier path.
