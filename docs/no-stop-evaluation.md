# No-Stop Decision Model Evaluation

**Evaluation date:** December 15, 2026

## Evaluation setup

Both checkpoints were evaluated with the `stop` option removed from the decision
schema (`--no-stop` / `EVAL_NO_STOP=1`, `--max-passes 30`) on the same 1,746
unique programs from the LLVM 10 held-out test split (`8,352` decision records)
using CompilerGym `llvm-v0`.

- **LLM-Compiler-7B (`models/llm-compiler-7b-llvm10-50pct/decision_model`):**
  Completed (`1,746 / 1,746` scored, `0` errors; Slurm job `1059701`, elapsed
  `02:41:18`).
- **Qwen2.5-7B-Instruct (`models/Qwen2.5-7B-Instruct-llvm10-50pct/decision_model`):**
  In progress (Slurm job `1065687`, `RUNNING`; earlier job `1059702` failed during
  Hugging Face cache download on `/home` due to disk quota).

**OverOz** is defined as:

```text
(IrInstructionCountOz - final IrInstructionCount) / IrInstructionCountOz
```

Positive OverOz means fewer LLVM IR instructions than `-Oz`.

## Overall rollout results (LLM-Compiler-7B)

| Metric | With `stop` | Without `stop` (`30` passes) |
|---|---:|---:|
| Successfully scored / failed | `1,746` / `0` | `1,746` / `0` |
| Mean OverOz, program-weighted | `-3.1742%` | **`+0.7762%`** |
| Mean OverOz, equal weight per dataset | `-2.8318%` | **`-0.4445%`** |
| Median OverOz | `0.0000%` | `0.0000%` |
| Standard deviation of OverOz | `30.5474` pp | `20.8507` pp |
| Best / worst program OverOz | `+57.9592%` / `-612.6984%` | `+71.4286%` / `-333.3333%` |
| Beat / tied / worse than `-Oz` | `462` / `895` / `389` | **`629` / `972` / `145`** |
| Beat / tied / worse rates | `26.46%` / `51.26%` / `22.28%` | **`36.03%` / `55.67%` / `8.30%`** |
| Mean passes applied per program | `1.739` | `30` |
| Programs with zero passes applied | `825` (`47.25%`) | `0` (`0%`) |

### Head-to-head vs. with-`stop` rollout

- Without `stop`, LLM-Compiler-7B scored better on **`609`** programs, tied on
  **`1,015`**, and scored worse on **`122`**.
- Compared with the unoptimized starting IR (`261.42` mean instructions; `-Oz`
  mean `224.26`), the no-stop run achieved **`221.90`** mean final
  instructions (mean reduction **`39.52` instructions / `18.28%`**), lowering
  the instruction count on `952` programs, leaving it unchanged on `742`, and
  increasing it on `52`.
- Across all **`52,380` applied pass steps**, instruction count decreased on
  `4,835` steps, did not change on `46,648`, and increased on `897`.

Most-selected passes in the no-stop run:

| Pass | Selections |
|---|---:|
| `globalopt` | `12,178` |
| `simplifycfg` | `9,519` |
| `ipsccp` | `6,527` |
| `mergefunc` | `6,216` |
| `instcombine` | `5,523` |
| `newgvn` | `4,417` |
| `aggressive-instcombine` | `3,722` |
| `flattencfg` | `911` |
| `licm` | `734` |
| `inline` | `697` |
| `sroa` | `493` |
| `loop-simplifycfg` | `385` |

## Results by dataset (with Compiler-R1 reference sequences)

W/T/L is the count of programs that beat, tied, or scored worse than `-Oz`.

| Dataset | Programs | LLM with `stop` mean OverOz | LLM no `stop` mean OverOz | LLM no `stop` median OverOz | LLM no `stop` W/T/L | Compiler-R1 sequences (`llvm-v0`) | Compiler-R1 (`Experiment_1_2.csv`)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blas-v0` | `11` | `-3.8549%` | `-0.5417%` | `0.0000%` | `1/6/4` | `+2.4707%` | `+2.4707%` |
| `github-v0` | `698` | `-0.3273%` | `+0.6797%` | `0.0000%` | `111/571/16` | `+1.3747%` | `+1.3788%` |
| `linux-v0` | `490` | `-1.5334%` | `+0.5872%` | `0.0000%` | `179/311/0` | `+0.6307%` | `+0.6307%` |
| `opencv-v0` | `14` | `-2.0564%` | `-1.9674%` | `0.0000%` | `1/7/6` | `+6.9341%` | `+6.9341%` |
| `poj104-v1` | `495` | `-9.0609%` | `+1.4896%` | `+3.5088%` | `330/54/111` | `+12.7752%` | `+14.2131%` |
| `tensorflow-v0` | `38` | `-0.1581%` | `-2.9145%` | `0.0000%` | `7/23/8` | `+3.4722%` | `+3.5131%` |
| **Overall (program-weighted)** | **`1,746`** | **`-3.1742%`** | **`+0.7762%`** | `0.0000%` | **`629/972/145`** | **`+4.4951%`** | **`+4.9053%`** |
| **Overall (equal-dataset)** | **`1,746`** | **`-2.8318%`** | **`-0.4445%`** | — | — | **`+4.6096%`** | **`+4.8567%`** |

### Notes on the Compiler-R1 columns

- The Compiler-R1 columns reflect Compiler-R1's search-found 30-pass reference
  sequences from [Experiment_1_2.csv](../compiler-r1/Experiment_1_2.csv) on the
  exact same `1,746` held-out programs (rather than Compiler-R1's trained-model
  paper benchmark suites in [r1_programs.py](../eval/r1_programs.py), which do
  not include `github-v0`, `linux-v0`, or `poj104-v1`).
- **Compiler-R1 sequences (`llvm-v0`):** The `Experiment_1_2.csv` sequences
  replayed directly in CompilerGym `llvm-v0` (same scorer and instruction
  counter as DecisionPhase).
- \* **`Experiment_1_2.csv`:** The `OverOz` values recorded in Compiler-R1's CSV,
  which used Compiler-R1's own `opt` / instruction counter.

## Per-program optimization time

Measured via `inference_seconds` across all `1,746` programs on a single RTX PRO
6000 GPU (after `env.reset()`, covering all `/predict` calls and `env.step()`
applications):

| Run | Mean passes | Mean / program | Median / program | P95 | Min / Max | Total inference time |
|---|---:|---:|---:|---:|---:|---:|
| **LLM-Compiler-7B (no `stop`)** | `30.00` | **`5.436s`** | `5.461s` | `5.548s` | `5.143s` / `12.096s` | `158.2 min` (`9,491.1s`) |
| **LLM-Compiler-7B (with `stop`)** | `1.74` | **`0.472s`** | `0.319s` | `1.242s` | `0.151s` / `10.248s` | `13.7 min` (`823.4s`) |
| **Qwen2.5-7B-Instruct (with `stop`)** | `0.00` | **`0.142s`** | `0.138s` | `0.140s` | `0.135s` / `7.552s` | `4.1 min` (`248.2s`) |

### Comparison with Compiler-R1 paper timings

Reported average time per program from Compiler-R1
([arXiv:2506.15701](https://arxiv.org/abs/2506.15701), Table 1):

| Method | Average time per program |
|---|---:|
| **DecisionPhase LLM-Compiler-7B (no `stop`, 30 passes)** | **`5.44s`** |
| Compiler-R1 **GRPO-1.5B** (interactive) | `20s` |
| Compiler-R1 **GRPO-7B** (interactive) | `26s` |
| Compiler-R1 SFT-Qwen-1.5B baseline | `29s` |
| OpenTuner | `200s` |
| Genetic Algorithm (GA) | `561s` |
| CompTuner | `9,800s+` |

*Caveat:* Compiler-R1's `20s`–`26s` timings were measured on its paper hardware
and vLLM setup over its `335`-program test split (`val-*.csv`) using multi-turn
autoregressive generation with tool calls, whereas `5.44s` was measured on an
RTX PRO 6000 across the `1,746` programs in `test.jsonl` using single-forward-pass
classification-head predictions.

## Result files

- LLM-Compiler-7B (no `stop`) per-program results:
  [llm-compiler-7b-llvm10-50pct-test-no-stop.jsonl](../data/eval/llm-compiler-7b-llvm10-50pct-test-no-stop.jsonl)
  (and `/scratch/engin_root/mgawthro/decisionphase/eval-data/llm-compiler-7b-llvm10-50pct-test-no-stop.jsonl`)
- LLM-Compiler-7B (no `stop`) summary:
  [llm-compiler-7b-llvm10-50pct-test-no-stop.summary.json](../data/eval/llm-compiler-7b-llvm10-50pct-test-no-stop.summary.json)
- LLM-Compiler-7B (with `stop`) results & summary:
  [llm-compiler-7b-llvm10-50pct-test.jsonl](../data/eval/llm-compiler-7b-llvm10-50pct-test.jsonl),
  [llm-compiler-7b-llvm10-50pct-test.summary.json](../data/eval/llm-compiler-7b-llvm10-50pct-test.summary.json)
- Qwen2.5-7B-Instruct (no `stop`, running):
  `/scratch/engin_root/mgawthro/decisionphase/eval-data/Qwen2.5-7B-Instruct-llvm10-50pct-test-no-stop.jsonl`
