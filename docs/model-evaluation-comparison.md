# Decision Model Evaluation Comparison

**Evaluation date:** December 14, 2026

## Evaluation setup

Both checkpoints were evaluated on the same 1,746 unique programs from the
LLVM 10 held-out test split (8,352 decision records), using CompilerGym
`llvm-v0`. Both runs scored all programs with zero errors. The test split and
baseline instruction counts matched between runs.

**OverOz** is calculated as:

```text
(IrInstructionCountOz - final IrInstructionCount) / IrInstructionCountOz
```

Positive OverOz means fewer LLVM IR instructions than `-Oz`. It is not a
measurement of runtime or binary size. The reported program-weighted mean is
the mean of each program's OverOz ratio, so a few very negative scores can have
a large effect. The equal-dataset mean gives each of the six datasets equal
weight.

## Overall rollout results

| Metric | LLM-Compiler-7B | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Successfully scored | 1,746 | 1,746 |
| Failed programs | 0 | 0 |
| Mean OverOz, program-weighted | **-3.1742%** | **-45.6305%** |
| Mean OverOz, equal weight per dataset | **-2.8318%** | **-28.5938%** |
| Median OverOz | 0.0000% | 0.0000% |
| Standard deviation of OverOz | 30.5474 percentage points | 87.9505 percentage points |
| Best / worst program OverOz | +57.9592% / -612.6984% | +57.6233% / -1,441.2698% |
| Beat / tied / worse than `-Oz` | 462 / 895 / 389 | 121 / 846 / 779 |
| Beat / tied / worse rates | 26.46% / 51.26% / 22.28% | 6.93% / 48.45% / 44.62% |
| Mean passes applied per program | 1.739 | 0 |
| Programs with no passes applied | 825 (47.25%) | **1,746 (100%)** |

The Qwen rollout chose `stop` immediately for every program. Its OverOz results
therefore describe the **no-pass baseline**, rather than sequences of
Qwen-selected optimizations. This is especially pronounced on `poj104-v1`,
where it applied no passes on all 495 programs and 494 scored worse than
`-Oz`.

### Head-to-head on the same programs

- LLM-Compiler-7B scored better on **713** programs.
- The models tied on **1,031**.
- Qwen scored better on **2**.
- Mean Qwen-minus-LLM OverOz difference: **-42.4563 percentage points**.

Because Qwen applied no passes, this comparison also reflects whether the LLM
model's passes changed the final instruction count versus the original
program: it reduced the count on 713 programs, left it unchanged on 1,031, and
increased it on 2.

## LLM-Compiler-7B pass and instruction statistics

The model applied at least one pass on **921 programs**. On those programs,
its mean OverOz was **-1.9269%** program-weighted and **-1.7383%**
equal-dataset. It beat, tied, or scored worse than `-Oz` on **406 / 261 / 254**
programs. It averaged **3.296 passes** there (median 4, maximum 8).

Pass-count distribution across all 1,746 programs:

| Passes | Programs |
|---:|---:|
| 0 | 825 |
| 1 | 395 |
| 2 | 5 |
| 3 | 48 |
| 4 | 74 |
| 5 | 240 |
| 6 | 125 |
| 7 | 31 |
| 8 | 3 |

Across **3,036 applied pass steps**, instruction count decreased on 2,553
steps (84.09%), did not change on 448 (14.76%), and increased on 35 (1.15%).
Across complete program sequences, final instruction count was lower than the
starting count on 713 programs, unchanged on 1,031, and higher on 2.

Pass selection frequencies:

| Pass | Selections |
|---|---:|
| `simplifycfg` | 568 |
| `instcombine` | 552 |
| `inline` | 454 |
| `newgvn` | 371 |
| `sroa` | 368 |
| `elim-avail-extern` | 183 |
| `ipsccp` | 178 |
| `aggressive-instcombine` | 155 |
| `jump-threading` | 76 |
| `early-cse` | 56 |
| `early-cse<memssa>` | 42 |
| `globalopt` | 22 |
| `lower-constant-intrinsics` | 9 |
| `gvn` | 1 |
| `mem2reg` | 1 |

## Results by dataset

W/T/L is the count of programs that beat, tied, or scored worse than `-Oz`.

| Dataset | Programs | LLM mean OverOz | LLM W/T/L | LLM mean passes | Qwen mean OverOz | Qwen W/T/L | Qwen mean passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blas-v0` | 11 | -3.8549% | 0/2/9 | 2.82 | -7.5848% | 0/2/9 | 0 |
| `github-v0` | 698 | -0.3273% | 99/504/95 | 0.28 | -5.6284% | 48/504/146 | 0 |
| `linux-v0` | 490 | -1.5334% | 119/322/49 | 0.51 | -3.6429% | 70/319/101 | 0 |
| `opencv-v0` | 14 | -2.0564% | 1/8/5 | 1.86 | -4.3350% | 1/5/8 | 0 |
| `poj104-v1` | 495 | -9.0609% | 238/33/224 | 4.99 | -149.0132% | 1/0/494 | 0 |
| `tensorflow-v0` | 38 | -0.1581% | 5/26/7 | 1.61 | -1.3585% | 1/16/21 | 0 |

The very negative Qwen mean is heavily affected by `poj104-v1`. Since OverOz
is a per-program ratio, programs with large original instruction counts
relative to their `-Oz` counts can produce very large negative percentages
when no passes are applied.

## Instruction counts and inference time

Mean instruction counts per program:

| Metric | LLM-Compiler-7B | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Starting instruction count | 261.42 | 261.42 |
| `-Oz` instruction count | 224.26 | 224.26 |
| Final instruction count | 225.76 | 261.42 |
| Mean reduction from start | 35.66 instructions (16.63%) | 0 |

Mean / median recorded inference time per program was **0.472 / 0.319 seconds**
for LLM-Compiler-7B and **0.142 / 0.138 seconds** for Qwen. These are
per-program evaluation timings, not an isolated hardware benchmark.

## Checkpoint training metadata

These are checkpoint metrics on **test decision records**, not the 1,746
program iterative rollout results above.

| Metric | LLM-Compiler-7B | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Base model | `facebook/llm-compiler-7b` | `unsloth/Qwen2.5-7B-Instruct` |
| Final test record accuracy | **30.8429%** | 23.9464% |
| Final test ECE | **1.0802%** | 1.7171% |
| Validation accuracy | **31.9005%** | 24.3626% |
| Validation ECE | 1.5094% | **1.4865%** |
| Validation loss | **2.4065** | 2.8913 |
| Baseline test accuracy | 0.0120% | **5.9148%** |
| Baseline test ECE | **1.4298%** | 4.5345% |

Both used the same recorded training setup: 32,731 train, 8,119 validation,
and 8,352 test decision records; 1 epoch; 4,092 global steps; effective batch
size 8 (batch size 1 with gradient accumulation 8); LoRA rank 16; learning
rate 0.0002; head learning rate 0.0001; and max sequence length 4,096. The
checkpoint metadata reports an A100 80GB PCIe MIG 3g.40gb GPU for both.

The checkpoint metadata lists wall times of **336.83 minutes** for
LLM-Compiler-7B and **165.21 minutes** for Qwen. Its separate
`train_runtime_seconds` field reports 6,940.88 seconds and 4.9983 seconds,
respectively. The Qwen value is inconsistent with its reported wall time and
should not be relied on.

## Interpretation and caveat

Qwen's test-record accuracy is 23.95%, yet it stopped on the first step of
every rollout. Teacher-forced test accuracy does not guarantee good iterative
behavior, but this discrepancy is large enough that the Qwen inference and
decision path should be investigated before interpreting its rollout score as
its optimization capability.

## Result files

- LLM-Compiler-7B per-program results:
  `/scratch/engin_root/mgawthro/decisionphase/eval-data/decision-model-results.jsonl`
- LLM-Compiler-7B summary:
  `/scratch/engin_root/mgawthro/decisionphase/eval-data/decision-model-results.summary.json`
- LLM-Compiler-7B checkpoint metrics: [metrics.json](../models/llm-compiler-7b-llvm10-50pct/metrics.json)
- Qwen per-program results:
  `/scratch/engin_root/mgawthro/decisionphase/eval-data/Qwen2.5-7B-Instruct-llvm10-50pct-test.jsonl`
- Qwen summary:
  `/scratch/engin_root/mgawthro/decisionphase/eval-data/Qwen2.5-7B-Instruct-llvm10-50pct-test.summary.json`
- Qwen checkpoint metrics: [metrics.json](../models/Qwen2.5-7B-Instruct-llvm10-50pct/metrics.json)
