# Inference Flag Combinations Comparison

**Evaluation date:** December 15–16, 2026  
**Checkpoints tested:**
- `models/llm-compiler-7b-llvm10-50pct/decision_model` (`facebook/llm-compiler-7b`)
- `models/Qwen2.5-7B-Instruct-llvm10-50pct/decision_model` (`unsloth/Qwen2.5-7B-Instruct`)

See also [model-evaluation-comparison.md](model-evaluation-comparison.md) and [no-stop-evaluation.md](no-stop-evaluation.md).

## Flags evaluated

- **Baseline (`with stop`):** Allows `stop` as an option (`max_passes=30`).
- **`--no-stop` (`EVAL_NO_STOP=1`):** Removes `stop` from the decision schema so the model applies all `30` passes.
- **`--no-repeat` (`EVAL_NO_REPEAT=1`):** If the top-ranked choice repeats the previous step's pass, selects the 2nd highest-rated choice instead.
- **`--retry-no-effect` (`EVAL_RETRY_NO_EFFECT=1`):** Previews the selected pass via `env.fork()`; if all 56 AutoPhase features stay unchanged, rolls back and applies the 2nd choice instead (in `with stop` mode, allows `stop` if it is #2).
- **`--min-stop-confidence 0.70` (`EVAL_MIN_STOP_CONFIDENCE=0.70`):** Only accepts `stop` when its predicted probability is at least `0.70`; otherwise uses the next choice. Run together with `--retry-no-effect`.
- **`-Oz` fallback (`max(OverOz, 0)`):** Real-world deployment assumption where any program whose final IR instruction count exceeds `-Oz` (`OverOz < 0`) falls back to `-Oz` (`0.0%`).

*(Qwen2.5-7B `with stop + --no-repeat + --retry-no-effect` was omitted because Qwen with `stop` selects `stop` as its #1 choice at step 0 on 100% of programs, so neither fallback flag ever fires.)*

---

## 1. Held-out test split (`1,746` programs, `test.jsonl`)

### Overall comparison

| Model & flags | Mean passes | Zero-pass progs | `-Oz` fallback (prog-wt) | `-Oz` fallback (eq-ds) | Raw mean (prog-wt) | Raw mean (eq-ds) | Beat / tied / worse vs. `-Oz` | Unique passes / 30 | Sec / prog | Triggers (`NR` / `RNE`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **LLM (`with stop`)** | `1.74` | `825` | `+1.8763%` | `+1.0852%` | `-3.1742%` | `-2.8318%` | `462 / 895 / 389` | `1.69` | `0.472s` | `0 / 0` |
| **LLM (`with stop + RNE`)** | `1.73` | `872` | `+1.8794%` | `+1.0877%` | `-3.1942%` | `-2.8797%` | `465 / 896 / 385` | `1.69` | `0.483s` | `0 / 216` |
| **LLM (`with stop + NR + RNE`)** | `1.73` | `872` | `+1.8794%` | `+1.0877%` | `-3.1942%` | `-2.8797%` | `465 / 896 / 385` | `1.69` | `0.480s` | `0 / 216` |
| **LLM (`stop>=0.70 + RNE`)** | `6.86` | `493` | `+2.7877%` | `+1.6815%` | `+0.0479%` | `-1.0766%` | `590 / 951 / 205` | `3.24` | `1.378s` | `0 / 6,080` |
| **LLM (`--no-stop`)** | `30.00` | `0` | **`+3.0208%`** | **`+1.8982%`** | `+0.7762%` | `-0.4445%` | **`629 / 972 / 145`** | `5.52` | `5.436s` | `0 / 0` |
| **LLM (`--no-stop + RNE`)** | `30.00` | `0` | `+2.9904%` | `+1.8592%` | **`+1.5933%`** | **`-0.2842%`** | `567 / 989 / 190` | **`7.45`** | `5.673s` | `0 / 44,283` |
| **LLM (`--no-stop + NR + RNE`)** | `30.00` | `0` | `+2.9694%` | `+1.8483%` | `+1.4774%` | `-0.3403%` | `567 / 993 / 186` | `7.42` | `5.589s` | `1 / 44,299` |
| **Qwen (`with stop`)** | `0.00` | `1,746` | `+0.0901%` | `+0.0514%` | `-45.6305%` | `-28.5938%` | `121 / 846 / 779` | `0.00` | `0.142s` | `0 / 0` |
| **Qwen (`--no-stop`)** | `30.00` | `0` | `+0.5582%` | `+0.3380%` | `-13.5252%` | `-8.9077%` | `217 / 1,025 / 504` | `4.94` | `4.257s` | `0 / 0` |
| *Compiler-R1 (`Experiment_1_2.csv`, `llvm-v0`)* | `30.00` | `0` | *`+4.5046%`* | *`+4.6152%`* | *`+4.4951%`* | *`+4.6096%`* | `787 / 954 / 5` | `21.63` | — | — |

### Per-dataset `-Oz` fallback mean (`max(OverOz, 0)`)

| Dataset | Programs | LLM `stop` | LLM `stop+RNE` | LLM `stop+NR+RNE` | LLM `stop>=0.70+RNE` | LLM `no-stop` | LLM `no-stop+RNE` | LLM `no-stop+NR+RNE` | Qwen `stop` | Qwen `no-stop` | Compiler-R1 (`llvm-v0`, raw) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blas-v0` | `11` | `0.0000%` | `0.0000%` | `0.0000%` | `0.0000%` | **`+0.0660%`** | `+0.0220%` | `+0.0220%` | `0.0000%` | **`+0.0660%`** | `+2.4707%` |
| `github-v0` | `698` | `+0.5060%` | `+0.5025%` | `+0.5025%` | `+0.5520%` | `+0.8523%` | **`+0.9379%`** | `+0.9306%` | `+0.1793%` | `+0.4159%` | `+1.3747%` |
| `linux-v0` | `490` | `+0.2051%` | `+0.2087%` | `+0.2087%` | `+0.3227%` | **`+0.5872%`** | `+0.5771%` | `+0.5764%` | `+0.0586%` | `+0.0990%` | `+0.6307%` |
| `opencv-v0` | `14` | `+0.0557%` | `+0.0557%` | `+0.0557%` | `+0.4267%` | **`+0.9647%`** | **`+0.9647%`** | **`+0.9647%`** | `+0.0557%` | `+0.0742%` | `+6.9341%` |
| `poj104-v1` | `495` | `+5.6965%` | `+5.7085%` | `+5.7085%` | `+8.7179%` | **`+8.8370%`** | `+8.6242%` | `+8.5605%` | `+0.0047%` | `+1.2732%` | `+12.7752%` |
| `tensorflow-v0` | `38` | `+0.0481%` | `+0.0510%` | `+0.0510%` | `+0.0694%` | `+0.0820%` | `+0.0291%` | `+0.0355%` | `+0.0101%` | **`+0.0995%`** | `+3.4722%` |

### Per-dataset raw mean OverOz

| Dataset | Programs | LLM `stop` | LLM `stop+RNE` | LLM `stop+NR+RNE` | LLM `stop>=0.70+RNE` | LLM `no-stop` | LLM `no-stop+RNE` | LLM `no-stop+NR+RNE` | Qwen `stop` | Qwen `no-stop` | Compiler-R1 (`llvm-v0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blas-v0` | `11` | `-3.8549%` | `-4.0265%` | `-4.0265%` | `-1.1138%` | `-0.5417%` | `-2.0804%` | `-2.2369%` | `-7.5848%` | **`-0.5058%`** | `+2.4707%` |
| `github-v0` | `698` | `-0.3273%` | `-0.3372%` | `-0.3372%` | `+0.0483%` | `+0.6797%` | **`+0.8493%`** | `+0.8442%` | `-5.6284%` | `+0.1916%` | `+1.3747%` |
| `linux-v0` | `490` | `-1.5334%` | `-1.4953%` | `-1.4953%` | `-1.0844%` | **`+0.5872%`** | `+0.5738%` | `+0.5731%` | `-3.6429%` | `-0.9815%` | `+0.6307%` |
| `opencv-v0` | `14` | `-2.0564%` | `-2.0491%` | `-2.0491%` | `-2.6803%` | `-1.9674%` | `-2.1746%` | **`-1.7987%`** | `-4.3350%` | `-2.7149%` | `+6.9341%` |
| `poj104-v1` | `495` | `-9.0609%` | `-9.1465%` | `-9.1465%` | `+1.5163%` | `+1.4896%` | **`+4.1980%`** | `+3.8015%` | `-149.0132%` | `-46.7084%` | `+12.7752%` |
| `tensorflow-v0` | `38` | **`-0.1581%`** | `-0.2237%` | `-0.2237%` | `-3.1459%` | `-2.9145%` | `-3.0715%` | `-3.2253%` | `-1.3585%` | `-2.7269%` | `+3.4722%` |

---

## 2. Compiler-R1 335 paper programs (`--source llvmir`, `333/335` scored)

All runs below evaluated the authors' `.ll` files (`llvmir_datasets/test/`). As documented in [eval/README.md](../eval/README.md), two `opencv` files (`opencv-v0_371.ll` and `opencv-v0_423.ll`) fail to load in CompilerGym and count as `0.0` in suite means.

### Overall comparison (mean of 7 suite means)

| Model & flags | Mean passes | Zero-pass progs | `-Oz` fallback (`llvm-v0`) | `-Oz` fallback (R1 method) | Raw (`llvm-v0`) | Raw (R1 method) | Beat / tied / worse vs. `-Oz` | Unique passes / 30 | Sec / prog | Triggers (`NR` / `RNE`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **LLM (`with stop`)** | `0.97` | `198` | `+0.23%` | `+0.22%` | `-68.12%` | `-63.24%` | `12 / 79 / 242` | `0.76` | `0.349s` | `0 / 0` |
| **LLM (`with stop + RNE`)** | `1.20` | `205` | `+0.25%` | `+0.23%` | `-68.13%` | `-63.24%` | `11 / 78 / 244` | `1.01` | `0.406s` | `0 / 217` |
| **LLM (`with stop + NR + RNE`)** | `1.21` | `205` | `+0.25%` | `+0.23%` | `-68.13%` | `-63.24%` | `11 / 78 / 244` | `1.01` | `0.405s` | `0 / 220` |
| **LLM (`stop>=0.70 + RNE`)** | `12.18` | `119` | `+0.28%` | `+0.25%` | `-67.39%` | `-62.55%` | `16 / 82 / 235` | `3.25` | `2.344s` | `0 / 3,116` |
| **LLM (`--no-stop`)** | `30.00` | `0` | `+1.33%` | `+1.02%` | `-47.61%` | `-46.66%` | `46 / 97 / 190` | `6.23` | `5.449s` | `0 / 0` |
| **LLM (`--no-stop + RNE`)** | `30.00` | `0` | **`+1.50%`** | `+1.10%` | **`-27.42%`** | **`-31.58%`** | **`57 / 93 / 183`** | **`8.40`** | `5.738s` | `0 / 7,872` |
| **LLM (`--no-stop + NR + RNE`)** | `30.00` | `0` | **`+1.50%`** | **`+1.11%`** | **`-27.42%`** | **`-31.58%`** | **`57 / 93 / 183`** | **`8.40`** | `5.666s` | `1 / 7,871` |
| **Qwen (`with stop`)** | `0.00` | `333` | `+0.18%` | `+0.20%` | `-71.87%` | `-66.99%` | `9 / 48 / 276` | `0.00` | `0.160s` | `0 / 0` |
| **Qwen (`--no-stop`)** | `30.00` | `0` | `+1.00%` | `+0.99%` | `-32.46%` | `-33.76%` | `38 / 99 / 196` | `4.90` | `4.345s` | `0 / 0` |
| *Authors' sequences (`val-*.csv`)* | `~30` | `0` | *`+6.77%`* | — | *`+6.19%`* | *`+8.11%` (CSV `+8.48%`)* | `169 / 107 / 57` | — | — | — |

### Per-suite `-Oz` fallback mean (`max(OverOz, 0)`, CompilerGym `llvm-v0`)

| Suite | Programs (`ok/err`) | LLM `stop` | LLM `stop+RNE` | LLM `stop+NR+RNE` | LLM `stop>=0.70+RNE` | LLM `no-stop` | LLM `no-stop+RNE` | LLM `no-stop+NR+RNE` | Qwen `stop` | Qwen `no-stop` | Authors (`llvm-v0`, raw) | Authors (CSV, raw) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blas` *(seen)* | `29` (`29/0`) | `0.00%` | `0.00%` | `0.00%` | **`+0.03%`** | **`+0.03%`** | **`+0.03%`** | **`+0.03%`** | `0.00%` | **`+0.03%`** | `+3.32%` | `+3.32%` |
| `opencv` *(seen)* | `32` (`30/2`) | `+1.28%` | `+1.43%` | `+1.43%` | `+1.35%` | **`+1.46%`** | **`+1.46%`** | **`+1.46%`** | `+0.99%` | **`+1.46%`** | `+5.67%` | `+4.77%` |
| `tensorflow` *(seen)* | `90` (`90/0`) | `+0.15%` | `+0.14%` | `+0.14%` | `+0.27%` | `+0.25%` | **`+0.30%`** | **`+0.30%`** | `+0.11%` | `+0.25%` | `+6.10%` | `+6.13%` |
| `cbench` *(unseen)* | `11` (`11/0`) | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | **`+0.44%`** | `+5.36%` | `+5.64%` |
| `chstone` *(unseen)* | `12` (`12/0`) | `0.00%` | `0.00%` | `0.00%` | `0.00%` | **`+1.05%`** | `+0.43%` | `+0.43%` | `0.00%` | `0.00%` | `+7.69%` | `+7.86%` |
| `mibench` *(unseen)* | `40` (`40/0`) | `0.00%` | `0.00%` | `0.00%` | `0.00%` | **`+1.17%`** | `+1.04%` | `+1.04%` | `0.00%` | `+0.92%` | `+6.72%` | `+7.46%` |
| `npb` *(unseen)* | `121` (`121/0`) | `+0.19%` | `+0.19%` | `+0.19%` | `+0.31%` | `+5.37%` | **`+7.25%`** | **`+7.25%`** | `+0.19%` | `+3.93%` | `+8.46%` | `+24.15%` |
| **Mean of 7** | **`335`** | **`+0.23%`** | **`+0.25%`** | **`+0.25%`** | **`+0.28%`** | **`+1.33%`** | **`+1.50%`** | **`+1.50%`** | **`+0.18%`** | **`+1.00%`** | **`+6.19%`** | **`+8.48%`** |

### Per-suite raw mean OverOz (CompilerGym `llvm-v0`)

| Suite | LLM `stop` | LLM `stop+RNE` | LLM `stop+NR+RNE` | LLM `stop>=0.70+RNE` | LLM `no-stop` | LLM `no-stop+RNE` | LLM `no-stop+NR+RNE` | Qwen `stop` | Qwen `no-stop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blas` | `-5.14%` | `-5.33%` | `-5.33%` | `-1.75%` | **`-1.61%`** | `-1.73%` | `-1.73%` | `-6.55%` | `-1.63%` |
| `opencv` | `-0.95%` | `-0.81%` | `-0.81%` | `+0.21%` | `+0.03%` | `+0.45%` | `+0.45%` | `-2.30%` | **`+0.58%`** |
| `tensorflow` | `-0.94%` | `-0.95%` | `-0.95%` | `-0.99%` | **`-0.62%`** | `-1.00%` | `-1.00%` | `-1.93%` | `-0.84%` |
| `cbench` | `-104.37%` | `-104.37%` | `-104.37%` | `-104.93%` | `-101.73%` | `-98.31%` | `-98.31%` | `-116.86%` | **`-55.70%`** |
| `chstone` | `-98.15%` | `-98.15%` | `-98.15%` | `-99.59%` | `-91.49%` | **`-41.25%`** | **`-41.25%`** | `-107.80%` | `-59.64%` |
| `mibench` | `-147.82%` | `-147.82%` | `-147.82%` | `-147.82%` | `-69.62%` | **`-28.96%`** | **`-28.96%`** | `-148.22%` | `-73.92%` |
| `npb` | `-119.45%` | `-119.45%` | `-119.45%` | `-116.86%` | `-68.24%` | **`-21.18%`** | **`-21.18%`** | `-119.46%` | `-36.07%` |
| **Mean of 7** | **`-68.12%`** | **`-68.13%`** | **`-68.13%`** | **`-67.39%`** | **`-47.61%`** | **`-27.42%`** | **`-27.42%`** | **`-71.87%`** | **`-32.46%`** |

---

## 3. Key takeaways

1. **`--no-stop` is the single largest improvement:** Under `-Oz` fallback, removing `stop` lifts LLM-Compiler-7B from `+1.88%` → **`+3.02%`** on `test.jsonl` (recovering `~67%` of Compiler-R1's `+4.50%` gain) and from `+0.23%` → **`+1.33%`–`+1.50%`** on the 335 paper programs.
2. **Adding `--no-repeat --retry-no-effect` while keeping `stop` has almost no effect:** With `stop` available, `stop` is often #1 at step 0 or #2 right after a no-op pass (which actually increased zero-pass runs on `test.jsonl` from `825` → `872`), leaving `-Oz` fallback at `+1.88%` (`test.jsonl`) and `+0.25%` (`335` paper).
3. **Adding `--no-repeat --retry-no-effect` to `--no-stop` rescues worst-case stalls and helps out-of-distribution:**
   - On `test.jsonl`, raw OverOz nearly doubled (`+0.78%` → **`+1.48%`**), though `-Oz` fallback dipped slightly (`+3.02%` → `+2.97%`, `629` → `567` beating `-Oz`).
   - On the 335 out-of-distribution paper programs, both raw (`-47.61%` → **`-27.42%`**) and `-Oz` fallback (`+1.33%` → **`+1.50%`**, `46` → **`57`** beats) improved, driven by `npb` (`+5.37%` → **`+7.25%`**).
   - Overhead of `env.fork()` rollback was ~`+0.15s`–`+0.22s` per 30-pass program (`5.44s` → `5.59s`).
4. **LLM-Compiler-7B vs. Qwen2.5-7B:** LLM-Compiler-7B outperforms Qwen2.5-7B across both benchmarks under `-Oz` fallback (`+3.02%` vs. `+0.56%` on `test.jsonl`; `+1.50%` vs. `+1.00%` on the 335 paper suites).
5. **Why `--no-repeat` rarely fired on LLM-Compiler-7B:** LLM-Compiler-7B loops in **2-step cycles** (`A → B → A → B`) rather than consecutive repeats, so `--no-repeat` only triggered once per run while `--retry-no-effect` triggered on `~79%–85%` of steps. Even with both flags, unique passes rose only to `7.42–8.40 / 30` (vs. `21.63 / 30` in Compiler-R1's `Experiment_1_2.csv`).
6. **A `0.70` stop threshold is a faster middle option on our test split only:** It keeps most of the `--no-stop + --retry-no-effect` gain with `-Oz` fallback (`+2.79%` vs. `+2.99%`) using `6.86` passes instead of `30` and `1.38s` instead of `5.67s` per program. Without fallback it only ties `-Oz` (`+0.05%`). On the 335 paper programs it barely helps (`+0.28%` with fallback, `-67.39%` raw), because the model is still very sure about stopping on the four suites it was not trained on: it chose `stop` on `180` of those `184` programs, and averaged only `0.9` passes on `npb`.

---

## 4. Running these combinations & result files

- **CLI flags** ([run_decision_model.py](../eval/run_decision_model.py), [evaluate_decision_model.py](../eval/evaluate_decision_model.py), [evaluate_r1_paper.py](../eval/evaluate_r1_paper.py)):
  - `--no-stop` / `--allow-stop`
  - `--no-repeat`
  - `--retry-no-effect`
  - `--min-stop-confidence <p>`
  - `--max-passes <N>` (default `30`)
- **Slurm batch env vars** ([evaluate_decision_model.sbatch](../eval/evaluate_decision_model.sbatch)):
  - `EVAL_MODE=splits` or `r1-paper`
  - `EVAL_NO_STOP=0|1`, `EVAL_NO_REPEAT=0|1`, `EVAL_RETRY_NO_EFFECT=0|1`, `EVAL_MIN_STOP_CONFIDENCE=<p>`
- **Result files:** every run on this page is in [eval/results/](../eval/results/). The full list is in [all-evaluation-runs-summary.md](all-evaluation-runs-summary.md#4-result-files).
