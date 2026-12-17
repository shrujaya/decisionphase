# Evaluation

Measures how much smaller than `-Oz` the code gets when passes are applied, on our
1,746 test programs and on Compiler-R1's 335, and compares with Compiler-R1. OverOz = (Oz count - final count) / Oz count,
in LLVM IR instructions; positive is smaller than `-Oz`. Suite results are averaged per suite,
then the seven suite averages are averaged (the way Compiler-R1's paper does it).

This page covers the scorer and how we checked it against the authors' numbers. To run a trained
model, see [Running the trained model](../docs/usage.md#running-the-trained-model). Results are in
[all-evaluation-runs-summary.md](../docs/all-evaluation-runs-summary.md).

## Setup

Everything runs in the data image (CompilerGym needs Python 3.8):

```sh
docker compose build data
docker compose run --rm data python -m pytest eval dataset
```

Test programs. The seven `val-<suite>.csv` files (program, the authors' pass sequence, their
OverOz) download automatically into `data/compiler_r1/r1_test/` from Compiler-R1 commit
`89f2059`. The authors' own IR files come from the
[`llvm_raw_code` release](https://github.com/Mind4Compiler/Compiler-R1/releases/tag/llvm_raw_code)
(`llvmir_datasets.zip`, 143 MB, SHA-256
`47ef0c1726e65d4568b19dce92168bb10ba296770b6025f426f411ed12c0270e`). Only the test programs
are needed:

```sh
mkdir -p data/compiler_r1/r1_llvmir && cd data/compiler_r1/r1_llvmir
curl -fLO https://github.com/Mind4Compiler/Compiler-R1/releases/download/llvm_raw_code/llvmir_datasets.zip
python3 -c "import zipfile; z = zipfile.ZipFile('llvmir_datasets.zip'); [z.extract(n) for n in z.namelist() if n.startswith('llvmir_datasets/test/') and n.endswith('.ll')]"
```

## Commands

```sh
# Main scorer: CompilerGym (LLVM 10), one pass at a time, counts without debug-info calls.
docker compose run --rm data python eval/score_sequences.py --source llvmir
docker compose run --rm data python eval/score_sequences.py --source compilergym --suites cbench

# Compiler-R1's own scoring method, only for comparing with their paper (see below).
docker compose run --rm data python eval/score_r1_method.py
```

Both write one JSON line per program to `data/eval/` as soon as it finishes and skip programs
already there, so a cut-off run resumes (`--overwrite` starts over). Mismatches with the
authors' scores go to `<out>.mismatches.jsonl`, rewritten for the suites of the latest run.
All 335 programs take about 15 seconds on an 8-core laptop.

## Files

| File | What it does |
|---|---|
| `r1_programs.py` | Downloads, reads and checks the 335 test programs (29/11/12/40/121/32/90 per suite). |
| `score_sequences.py` | Applies a program's pass sequence in CompilerGym and computes OverOz. `--source` picks CompilerGym's copy of the program or the authors' `.ll` file. |
| `score_r1_method.py` | Compiler-R1's method: one `opt` call on the IR text, debug calls counted. |
| `run_decision_model.py` | Runs the trained model on one program: ask for a pass, apply it, repeat. |
| `evaluate_decision_model.py` | Runs the model on every program in a split file and summarizes OverOz by dataset. |
| `evaluate_r1_paper.py` | Runs the model on the 335 test programs and summarizes OverOz by suite. |
| `evaluate_decision_model.sbatch` | Slurm job for either evaluation, including the model server. |
| `demo.py`, `run_demo.sh`, `demo_examples/` | Demo that compiles a C, C++ or IR file and shows how the model changed it. |
| `results/` | Results and summaries of the runs we report, and the training metrics of both models. |
| `test_*.py` | Tests; the CompilerGym ones run in the data image. |

## Checking the scorer with the authors' sequences

Each test program comes with a sequence the authors found by search and its OverOz. Applying
those sequences should give back their numbers.

| Scored with | blas | cbench | chstone | mibench | npb | opencv | tensorflow | Mean of 7 |
|---|---|---|---|---|---|---|---|---|
| Authors' own numbers (CSV) | 3.32% | 5.64% | 7.86% | 7.46% | 24.15% | 4.77% | 6.13% | **8.48%** |
| CompilerGym, CompilerGym's programs | 3.32% | 5.51% | 7.69% | 2.31% | 8.49% | 5.39% | 5.72% | 5.49% |
| CompilerGym, authors' `.ll` files | 3.32% | 5.36% | 7.69% | 6.72% | 8.46% | 5.67%\* | 6.10% | 6.19% |
| Compiler-R1 method, authors' `.ll` | 2.71% | 5.31% | 8.33% | 5.31% | 24.39% | 4.63% | 6.07% | 8.11% |

Exact matches out of 29/11/12/40/121/32/90 with CompilerGym on the authors' files:
29, 4, 3, 35, 10, 26, 83. \* Two opencv files (`opencv-v0_371`, `opencv-v0_423`) fail to load
from the authors' IR: CompilerGym's clang crashes computing their code size. They count as 0.

What explains the differences:

1. **Different starting programs.** CompilerGym's own copies of mibench, cbench and chstone
   are not exactly the IR the authors used (their `-Oz` counts differ; chstone is compiled
   from C locally). The authors' `.ll` files fix most of this: mibench goes from -5.15 to
   -0.75 points.
2. **Debug-info calls (npb).** 120 of 121 npb test programs carry debug info. Compiler-R1's
   counter includes `llvm.dbg.*` intrinsic calls; CompilerGym's does not. `-Oz` keeps those
   calls, while many of the authors' sequences drop them, so npb looks far better when they
   are counted: e.g. `npb-v0_41` is 21 vs 21 instructions in CompilerGym (0%) but 21 vs 23
   counting debug calls (+8.7%). Counting them reproduces npb (24.39% vs 24.15%, 91 of 121
   exact).
3. **One `opt` call vs one pass at a time.** Compiler-R1's scoring runs the whole sequence
   in one `opt` invocation; CompilerGym applies passes one by one. Results differ slightly
   (blas: 29 of 29 exact one at a time, 18 of 29 in one call).

Compiler-R1's paper scores its model with the same function (`get_overOz` in
`agent_r1/tool/tools/comiler_autotuning/raw_tool/get_instrcount.py`, called from
`vllm_infer/chat.py`), so its npb result (22.44%) most likely includes the debug-call effect.
This is from reading their code and reproducing their numbers; their bundled `opt` and counter
binaries were not run.

## Choices we made

- **Program source:** the model runs on the 335 programs use the authors' `.ll` files for every
  suite. The two opencv files that do not load count as 0.
- **Which score to report:** CompilerGym without debug calls, the same counting our features and
  labels use. The score from Compiler-R1's method is only there to compare with the paper.
- **Passes that change nothing** stay in the model's pass history and count toward the 30-pass
  limit. The training data leaves them out, so this is one way evaluation differs from training.
  `--retry-no-effect` tries the model's second choice instead.
