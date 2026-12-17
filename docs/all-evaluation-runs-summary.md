# All Evaluation Runs Summary (CompilerGym `llvm-v0`)

**Updated:** December 16, 2026

All DecisionPhase and Compiler-R1 reference sequence results below are measured on the exact same scorer: **CompilerGym `llvm-v0` (LLVM 10, without debug-info intrinsic calls)**, using:

```text
OverOz = (IrInstructionCountOz - final IrInstructionCount) / IrInstructionCountOz
```

- **OverOz with `-Oz` fallback:** `max(OverOz, 0)` per program (assumes compiling with `-Oz` as well and falling back whenever the predicted sequence produces more instructions).
- **OverOz without fallback (raw):** Unclamped mean `OverOz` directly from the predicted sequence.
- **Improved (`> -Oz`):** Number of programs where final IR instruction count was strictly lower than `-Oz` (`OverOz > 0`).
- **Time / program:** Mean (and median) `inference_seconds` per program on a single RTX PRO 6000 GPU.

---

## 1. Held-out test split (`1,746` programs, `test.jsonl`)

All `1,746` programs scored with `0` failures. Program-weighted means average across all `1,746` programs equally; equal-dataset means average the 6 dataset averages (`blas-v0`, `github-v0`, `linux-v0`, `opencv-v0`, `poj104-v1`, `tensorflow-v0`).

| Model | Run option / flags | Mean passes | OverOz w/ `-Oz` fallback (prog-wt / eq-ds) | OverOz w/o fallback (prog-wt / eq-ds) | Improved (`> -Oz`) / Tied / Worse | Time / prog (mean / med) |
|---|---|---:|---:|---:|---|---:|
| **LLM-Compiler-7B** | `with stop` (baseline) | `1.74` | `+1.8763%` / `+1.0852%` | `-3.1742%` / `-2.8318%` | **462** (`26.5%`) / `895` / `389` | `0.472s` / `0.319s` |
| **LLM-Compiler-7B** | `with stop + --retry-no-effect` | `1.73` | `+1.8794%` / `+1.0877%` | `-3.1942%` / `-2.8797%` | **465** (`26.6%`) / `896` / `385` | `0.483s` / `0.315s` |
| **LLM-Compiler-7B** | `with stop + --no-repeat + --retry-no-effect` | `1.73` | `+1.8794%` / `+1.0877%` | `-3.1942%` / `-2.8797%` | **465** (`26.6%`) / `896` / `385` | `0.480s` / `0.315s` |
| **LLM-Compiler-7B** | `with stop + --retry-no-effect + --min-stop-confidence 0.70` | `6.86` | `+2.7877%` / `+1.6815%` | `+0.0479%` / `-1.0766%` | **590** (`33.8%`) / `951` / `205` | `1.378s` / `0.318s` |
| **LLM-Compiler-7B** | `--no-stop` | `30.00` | **`+3.0208%`** / **`+1.8982%`** | `+0.7762%` / `-0.4445%` | **629** (`36.0%`) / `972` / `145` | `5.436s` / `5.461s` |
| **LLM-Compiler-7B** | `--no-stop + --retry-no-effect` | `30.00` | `+2.9904%` / `+1.8592%` | **`+1.5933%`** / **`-0.2842%`** | **567** (`32.5%`) / `989` / `190` | `5.673s` / `5.645s` |
| **LLM-Compiler-7B** | `--no-stop + --no-repeat + --retry-no-effect` | `30.00` | `+2.9694%` / `+1.8483%` | `+1.4774%` / `-0.3403%` | **567** (`32.5%`) / `993` / `186` | `5.589s` / `5.611s` |
| **Qwen2.5-7B-Instruct** | `with stop` (baseline) | `0.00` | `+0.0901%` / `+0.0514%` | `-45.6305%` / `-28.5938%` | **121** (`6.9%`) / `846` / `779` | `0.142s` / `0.138s` |
| **Qwen2.5-7B-Instruct** | `--no-stop` | `30.00` | `+0.5582%` / `+0.3380%` | `-13.5252%` / `-8.9077%` | **217** (`12.4%`) / `1,025` / `504` | `4.257s` / `4.251s` |
| **Compiler-R1** *(ref. sequences)* | `Experiment_1_2.csv` in `llvm-v0` | `30.00` | *`+4.5046%`* / *`+4.6152%`* | *`+4.4951%`* / *`+4.6096%`* | ***787** (`45.1%`) / `954` / `5`* | — *(search target)* |

---

## 2. Compiler-R1 335 paper programs (`val-*.csv`, authors' `.ll` files)

Evaluated on the `335` paper test programs (`blas`, `cbench`, `chstone`, `mibench`, `npb`, `opencv`, `tensorflow`) in CompilerGym `llvm-v0`. As noted in [eval/README.md](../eval/README.md), `333` programs load and score; two `opencv` `.ll` files (`opencv-v0_371.ll` and `opencv-v0_423.ll`) fail to initialize in CompilerGym and count as `0.0` in suite means. Following Compiler-R1's paper convention, **Mean of 7** averages the 7 suite means equally (`prog-wt` averages all 335 programs equally).

| Model | Run option / flags | Mean passes | OverOz w/ `-Oz` fallback (Mean of 7 / prog-wt) | OverOz w/o fallback (Mean of 7 / prog-wt) | Improved (`> -Oz`) / Tied / Worse (`err`) | Time / prog (mean / med) |
|---|---|---:|---:|---:|---|---:|
| **LLM-Compiler-7B** | `with stop` (baseline) | `0.97` | `+0.23%` / `+0.23%` | `-68.12%` / `-68.52%` | **12** (`3.6%`) / `79` / `242` (`2`) | `0.349s` / `0.161s` |
| **LLM-Compiler-7B** | `with stop + --retry-no-effect` | `1.20` | `+0.25%` / `+0.24%` | `-68.13%` / `-68.53%` | **11** (`3.3%`) / `78` / `244` (`2`) | `0.406s` / `0.162s` |
| **LLM-Compiler-7B** | `with stop + --no-repeat + --retry-no-effect` | `1.21` | `+0.25%` / `+0.24%` | `-68.13%` / `-68.53%` | **11** (`3.3%`) / `78` / `244` (`2`) | `0.405s` / `0.161s` |
| **LLM-Compiler-7B** | `with stop + --retry-no-effect + --min-stop-confidence 0.70` | `12.18` | `+0.28%` / `+0.32%` | `-67.39%` / `-67.27%` | **16** (`4.8%`) / `82` / `235` (`2`) | `2.344s` / `0.336s` |
| **LLM-Compiler-7B** | `--no-stop` | `30.00` | `+1.33%` / `+2.33%` | `-47.61%` / `-39.88%` | **46** (`13.7%`) / `97` / `190` (`2`) | `5.449s` / `5.437s` |
| **LLM-Compiler-7B** | `--no-stop + --retry-no-effect` | `30.00` | **`+1.50%`** / **`+2.98%`** | **`-27.42%`** / **`-16.19%`** | **57** (`17.0%`) / `93` / `183` (`2`) | `5.738s` / `5.686s` |
| **LLM-Compiler-7B** | `--no-stop + --no-repeat + --retry-no-effect` | `30.00` | **`+1.50%`** / **`+2.98%`** | **`-27.42%`** / **`-16.19%`** | **57** (`17.0%`) / `93` / `183` (`2`) | `5.666s` / `5.635s` |
| **Qwen2.5-7B-Instruct** | `with stop` (baseline) | `0.00` | `+0.18%` / `+0.19%` | `-71.87%` / `-69.85%` | **9** (`2.7%`) / `48` / `276` (`2`) | `0.160s` / `0.140s` |
| **Qwen2.5-7B-Instruct** | `--no-stop` | `30.00` | `+1.00%` / `+1.75%` | `-32.46%` / `-26.13%` | **38** (`11.3%`) / `99` / `196` (`2`) | `4.345s` / `4.331s` |
| **Compiler-R1** *(ref. sequences)* | `val-*.csv` authors' seqs in `llvm-v0` | `~30` | *`+6.77%`* / *`+7.92%`* | *`+6.19%`* / *`+6.78%`* | ***169** (`50.4%`) / `107` / `57` (`2`)* | — *(search target)* |
| **Compiler-R1** *(paper GRPO-7B)* | Reported in [arXiv:2506.15701](https://arxiv.org/abs/2506.15701) Table 1* | — | — | *`8.46%`* *(paper metric)* | — | **`26s`** *(paper vLLM)* |
| **Compiler-R1** *(paper GRPO-1.5B)* | Reported in [arXiv:2506.15701](https://arxiv.org/abs/2506.15701) Table 1* | — | — | *`3.87%`* *(paper metric)* | — | **`20s`** *(paper vLLM)* |

*\*Note on Compiler-R1 paper rows:* The Compiler-R1 authors did not release trained checkpoints, so `GRPO-7B` and `GRPO-1.5B` could not be re-run in CompilerGym `llvm-v0` on RTX PRO 6000. Their reported paper scores (`8.46%` / `3.87%`) come from their paper's hardware/vLLM setup and count `llvm.dbg.*` calls (primarily affecting `npb`), whereas the `val-*.csv` row above replays their reference test sequences directly in CompilerGym `llvm-v0` without debug calls.

---

## 3. Notes on these numbers

- **The test split favors Compiler-R1's sequences.** We only kept programs where its sequence ties or beats `-Oz`, because those sequences are our labels. In our replay they average 4.94% on the 1,746 test programs but 3.49% on all 19,600, and 2,150 of those end up worse than `-Oz`.
- **The pass history is different at test time.** The training rows leave out passes that change no AutoPhase feature, so the longest history in training is 22 passes. During evaluation every applied pass goes into the history, including the ones that did nothing. This may hurt the 30-pass runs.
- **Some `poj104-v1` programs were compiled differently.** 30 of the 495 have different starting instruction counts here than in the replay we built the dataset from, and 28 of them also have different `-Oz` counts. CompilerGym compiles these from source, so different system headers on Great Lakes are the likely cause. All nine of our runs on this split use the same counts, so they can still be compared with each other.

---

## 4. Result files

Everything is in [eval/results/](../eval/results/). The results files have one line per program, with the passes it picked and the instruction counts.

| Model | Options | Our 1,746 test programs | Compiler-R1's 335 programs |
|---|---|---|---|
| `llm-compiler-7b` | with stop | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-with-stop.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-with-stop.summary.json) |
| `llm-compiler-7b` | with stop, retry-no-effect | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test-with-stop-retry.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test-with-stop-retry.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-with-stop-retry.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-with-stop-retry.summary.json) |
| `llm-compiler-7b` | with stop, no-repeat, retry-no-effect | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test-with-stop-norepeat-retry.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test-with-stop-norepeat-retry.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-with-stop-norepeat-retry.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-with-stop-norepeat-retry.summary.json) |
| `llm-compiler-7b` | with stop, retry-no-effect, 0.70 stop confidence | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test-stop-conf070-retry.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test-stop-conf070-retry.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-stop-conf070-retry.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-stop-conf070-retry.summary.json) |
| `llm-compiler-7b` | no stop | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test-no-stop.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test-no-stop.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-no-stop.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-no-stop.summary.json) |
| `llm-compiler-7b` | no stop, retry-no-effect | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test-no-stop-retry.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test-no-stop-retry.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-no-stop-retry.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-no-stop-retry.summary.json) |
| `llm-compiler-7b` | no stop, no-repeat, retry-no-effect | [results](../eval/results/llm-compiler-7b-llvm10-50pct-test-no-stop-norepeat-retry.jsonl), [summary](../eval/results/llm-compiler-7b-llvm10-50pct-test-no-stop-norepeat-retry.summary.json) | [results](../eval/results/llm-compiler-7b-r1-paper-no-stop-norepeat-retry.jsonl), [summary](../eval/results/llm-compiler-7b-r1-paper-no-stop-norepeat-retry.summary.json) |
| `Qwen2.5-7B-Instruct` | with stop | [results](../eval/results/Qwen2.5-7B-Instruct-llvm10-50pct-test.jsonl), [summary](../eval/results/Qwen2.5-7B-Instruct-llvm10-50pct-test.summary.json) | [results](../eval/results/Qwen2.5-7B-Instruct-r1-paper-with-stop.jsonl), [summary](../eval/results/Qwen2.5-7B-Instruct-r1-paper-with-stop.summary.json) |
| `Qwen2.5-7B-Instruct` | no stop | [results](../eval/results/Qwen2.5-7B-Instruct-llvm10-50pct-test-no-stop.jsonl), [summary](../eval/results/Qwen2.5-7B-Instruct-llvm10-50pct-test-no-stop.summary.json) | [results](../eval/results/Qwen2.5-7B-Instruct-r1-paper-no-stop.jsonl), [summary](../eval/results/Qwen2.5-7B-Instruct-r1-paper-no-stop.summary.json) |
| Compiler-R1's sequences | | not saved | [results](../eval/results/authors_sequences.llvmir.jsonl) |
