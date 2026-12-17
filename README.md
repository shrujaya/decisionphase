# DecisionPhase

DecisionPhase is our CSE 583 project. We fine-tune a language model to choose
LLVM optimization passes one at a time, with the goal of making a program
smaller than `-Oz` does.

At each step the model sees the program's 56
[AutoPhase](https://arxiv.org/abs/2003.00671) features (counts of things like
instructions, branches and basic blocks) and the passes applied so far. It then picks
one of 75 passes, or `stop`.

## How it works

1. Replay: we take 19,600 programs and their 30-pass sequences from
   [Compiler-R1](https://github.com/Mind4Compiler/Compiler-R1) and run them in
   CompilerGym (LLVM 10), recording the features after every pass.
2. Build the dataset: we keep the 17,450 programs that tie or beat `-Oz`, cut
   the passes that change no feature (about 88% of them), and turn each
   remaining step into a training row. The split is 80/10/10 by program.
3. Train: we fine-tune the base model with LoRA and a decision head using
   Unsloth.
4. Evaluate: the model picks passes for test programs it has not seen,
   CompilerGym applies them, and we compare the instruction count with `-Oz`.

[This diagram](docs/diagrams/full-diagram.png) shows the whole pipeline, and
[this one](docs/diagrams/eval-input-output.png) shows how the model picks passes
for one program.

## Results

OverOz is `(Oz count - final count) / Oz count` in LLVM IR instructions, so
positive means smaller than `-Oz`. These are the results on our 1,746 test
programs, with both models trained for one epoch on half of the training
programs. "With `-Oz` fallback" means we also compile with `-Oz` and keep
whichever result is smaller.

| Passes chosen by | Next-pass accuracy | Mean OverOz | With `-Oz` fallback | Beat / tied / lost to `-Oz` |
|---|---|---|---|---|
| `llm-compiler-7b` | 30.8% | -3.17% | +1.88% | 462 / 895 / 389 |
| `llm-compiler-7b`, no `stop` (30 passes) | same model | +0.78% | **+3.02%** | 629 / 972 / 145 |
| `llm-compiler-7b`, no `stop`, retry passes with no effect | same model | **+1.59%** | +2.99% | 567 / 989 / 190 |
| `llm-compiler-7b`, stops only if at least 70% sure, with retries | same model | +0.05% | +2.79% | 590 / 951 / 205 |
| `Qwen2.5-7B-Instruct` | 23.9% | -45.63% | +0.09% | 121 / 846 / 779 |
| `Qwen2.5-7B-Instruct`, no `stop` (30 passes) | same model | -13.53% | +0.56% | 217 / 1,025 / 504 |
| Compiler-R1's sequences (where our labels come from) | | +4.50% | +4.50% | 787 / 954 / 5 |

- `llm-compiler-7b` tends to stop too early. Without `stop` it beats `-Oz`
  on average, but only slightly, and the mean is still a little below zero
  (-0.44%, or -0.28% with retries) if the six source datasets are weighted
  equally.
- Only letting it stop when it is at least 70% sure is a faster middle option. It
  uses about 7 passes instead of 30 and takes 1.4 seconds per program instead of
  5.7. This does not carry over to the 335 programs below, where it gets +0.28%
  with the fallback.
- Qwen chose `stop` right away on every program, so its first score is just the
  unoptimized code.
- On Compiler-R1's own 335 test programs, which include four suites we did not
  train on, our best run averages -27.42%, or +1.50% with the fallback.
  Compiler-R1's sequences get +6.19% in our scorer, and its paper reports 8.46%
  for its 7B model with a different way of counting.

Some limits to keep in mind:

- Our test split only has programs where Compiler-R1's sequence ties or beats
  `-Oz`, so its +4.50% is higher than it would be on all programs.
- At test time the pass history includes passes that changed nothing, but the
  training data leaves those out. The model sees longer histories than it was
  trained on, which may hurt the 30-pass runs.

All of the runs are in
[docs/all-evaluation-runs-summary.md](docs/all-evaluation-runs-summary.md), with
more detail in the [model comparison](docs/model-evaluation-comparison.md),
[results without `stop`](docs/no-stop-evaluation.md) and
[inference options](docs/inference-flags-comparison.md).

## Requirements

| What | Needed for |
|---|---|
| Docker with Compose v2 | Everything below |
| About 4 GB of disk for the `data` image and 13 GB for the `train` image | Building the images |
| NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (or Docker Desktop with WSL 2 on Windows) | Training and running the model. About 16 GB of GPU memory or more for the 7B models |
| Hugging Face account with access to [`facebook/llm-compiler-7b`](https://huggingface.co/facebook/llm-compiler-7b) | Training and running `llm-compiler-7b` |

The Docker images install all the other dependencies, so nothing else needs to
be set up by hand. The main ones are:

- `data` image (CPU): Python 3.8, CompilerGym 0.2.5 (which comes with LLVM 10),
  LLVM 17.0.6 tools and pytest. See [requirements.txt](requirements.txt) and the
  [Dockerfile](Dockerfile).
- `train` image (GPU): Python 3.12, Unsloth, PyTorch 2.11 with CUDA 12.8,
  Transformers and TRL. Versions are in
  [training/requirements.txt](training/requirements.txt).

To install without Docker, for example on a cluster, see
[Evaluating on Great Lakes](docs/usage.md#evaluating-on-great-lakes) and
[Submit on Slurm](docs/usage.md#submit-on-slurm).

## Setup and build

```sh
git clone https://github.com/shrujaya/decisionphase.git
cd decisionphase
docker compose build data     # CPU image, enough for the next section
docker compose build train    # GPU image, only needed to train or run the model
```

Run all the commands below from the repository root.

## Run without a GPU

These check that the setup works and run the parts of the pipeline that do not
need the model.

```sh
# Unit tests
docker compose run --rm data python -m pytest eval dataset scripts

# Steps 1 and 2 on a small sample: replay 40 programs, then build training rows
docker compose run --rm data python dataset/compiler_r1_trajectories.py \
    --limit 40 --out data/compiler_r1/sample/trajectories.jsonl
docker compose run --rm data python dataset/make_splits.py \
    --trajectories data/compiler_r1/sample/trajectories.jsonl \
    --score-llvm 10 --drop-no-effect all --out-dir data/compiler_r1/sample/decision

# Step 4's scorer, on Compiler-R1's own sequences for the cbench suite
docker compose run --rm data python eval/score_sequences.py --suites cbench
```

The last one should end with a mean of 5.51% for cbench, next to 5.64% from
Compiler-R1 (see [eval/README.md](eval/README.md) for why they differ a little).
On an Apple Silicon Mac the image runs emulated, which is slower but works.

## Train and run the model

This part needs the GPU.

### 1. Get the data

Download the dataset we used for the results above (32,731 / 8,119 / 8,352 rows
for train / validation / test) and unzip it:

```sh
mkdir -p data/compiler_r1
curl -L -O https://github.com/shrujaya/decisionphase/releases/download/data-v3/decisionphase-fe4ef04-decision-splits-llvm10-50pct.zip
unzip decisionphase-fe4ef04-decision-splits-llvm10-50pct.zip -d data/compiler_r1/
```

It has half of the training programs. The
[data-v3 release](https://github.com/shrujaya/decisionphase/releases/tag/data-v3)
also has the full training set (65,689 rows). Checksums and the steps to rebuild
the data are in [docs/usage.md](docs/usage.md#prebuilt-data).

### 2. Get a trained model

Both of our trained models are in
[this Google Drive folder](https://drive.google.com/drive/folders/1f8UVCojFGB5yKzgfdOaPq-UDgTCpgXHB).
They are about 400 MB each, which is too big for the repository. Download the
model you want and put it in `data/models/`, so that you have for example
`data/models/llm-compiler-7b-llvm10-50pct/decision_model/`.

Each one is only the LoRA adapter and the decision head. The base model downloads
from Hugging Face the first time you run it, so `llm-compiler-7b` still needs
access and an `HF_TOKEN`, but Qwen does not.

Built with LLM Compiler. Our fine-tuned `llm-compiler-7b` is under Meta's
[LLM Compiler license](licenses/llm-compiler/LICENSE.txt), and the required notice
is in [NOTICE.txt](licenses/llm-compiler/NOTICE.txt).

To train one yourself instead:

```sh
export HF_TOKEN=<your Hugging Face token>
docker compose run --rm train python training/train_decision.py --epochs 1 \
    --train data/compiler_r1/decision-llvm10-50pct/train.jsonl \
    --validation data/compiler_r1/decision-llvm10-50pct/validation.jsonl \
    --test data/compiler_r1/decision-llvm10-50pct/test.jsonl \
    --output data/models/decision
```

This saves the model in `data/models/decision/decision_model` and its scores in
`metrics.json`. Expect about 6 hours on an RTX PRO 6000. Add
`--model unsloth/Qwen2.5-7B-Instruct` to train the Qwen model, or
`--model unsloth/Qwen3.5-0.8B` for a quick try on a smaller GPU. We trained on
Great Lakes, see [Submit on Slurm](docs/usage.md#submit-on-slurm).

### 3. Run the trained model

Start the model server in one terminal and wait until it prints
`Decision model ready`. For a model you trained with the command above, use
`data/models/decision/decision_model` as the checkpoint.

```sh
export HF_TOKEN=<your Hugging Face token>
docker compose run --rm --use-aliases train \
    python training/serve_decision.py \
    --checkpoint data/models/llm-compiler-7b-llvm10-50pct/decision_model
```

Then have it pick passes for a program from another terminal:

```sh
docker compose run --rm data python eval/run_decision_model.py \
    --decision-url http://train:8765/predict \
    --benchmark benchmark://cbench-v1/crc32 --no-stop
```

It prints each pass with the instruction count before and after, then the final
count, the `-Oz` count and the OverOz. To run it on your own program, use
`--ir-file program.ll` instead of `--benchmark`.

The demo compiles a C file, runs the model on it, and shows how the IR changed:

```sh
docker compose run --rm data python eval/demo.py \
    --decision-url http://train:8765/predict --example dot_product --no-stop
```

Use `--source program.c` for your own file, which has to be inside the repository
folder so the container can see it.

To score every test program, use the same server:

```sh
docker compose run --rm data python eval/evaluate_decision_model.py \
    --decision-url http://train:8765/predict --no-stop \
    --programs data/compiler_r1/decision-llvm10-50pct/test.jsonl \
    --out data/eval/test-no-stop.jsonl
```

The other options and the Great Lakes jobs are in
[Running the trained model](docs/usage.md#running-the-trained-model).

## Repository layout

| Path | What it has |
|---|---|
| `compiler-r1/` | Compiler-R1's pass sequences, and our LLVM 17 version of them |
| `dataset/` | Replays the sequences and builds the training rows and splits, with tests |
| `training/` | Fine-tuning script, model server and Slurm scripts |
| `eval/` | Scorer, model evaluation and demo, with tests ([eval/README.md](eval/README.md)) |
| `eval/results/` | Results for each test program, and the training metrics of both models |
| `scripts/` | Environment setup and the earlier LLVM 17 export, which data-v3 does not use |
| `docs/usage.md` | All options for Docker, data, training, evaluation and the exporters |
| `docs/all-evaluation-runs-summary.md` | Every evaluation run in one place, with links to the detailed pages |
| `docs/diagrams/` | Diagrams of the pipeline and of how the model is used |
| `docs/pipeline-notes.md` | Notes from building the first version, before we moved scoring to LLVM 10 |
| `licenses/llm-compiler/` | Meta's license and notice for the `llm-compiler-7b` model |
