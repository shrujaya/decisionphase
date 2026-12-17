#!/bin/bash
#SBATCH --job-name=decision-eval
#SBATCH --account=cse583f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=decision-eval-%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mode="${EVAL_MODE:-splits}"
checkpoint="${EVAL_CHECKPOINT:-$SLURM_SUBMIT_DIR/models/llm-compiler-7b-llvm10-50pct/decision_model}"
if [[ "$mode" == "splits" ]]; then
    programs="${EVAL_PROGRAMS:?Set EVAL_PROGRAMS to the held-out split test.jsonl path}"
elif [[ "$mode" == "r1-paper" ]]; then
    programs="${EVAL_PROGRAMS:-}"
else
    echo "EVAL_MODE must be 'splits' or 'r1-paper', got: $mode" >&2
    exit 2
fi
output="${EVAL_OUTPUT:-$SLURM_SUBMIT_DIR/data/eval/llm-compiler-7b-llvm10-50pct-test.jsonl}"
summary="${EVAL_SUMMARY:-${output%.jsonl}.summary.json}"
model_venv="${EVAL_MODEL_VENV:-/home/$USER/venvs/decisionphase}"
compiler_gym_venv="${EVAL_COMPILER_GYM_VENV:?Set EVAL_COMPILER_GYM_VENV to a Python 3.8 environment with CompilerGym 0.2.5}"
port="${EVAL_PORT:-$((18000 + (${SLURM_JOB_ID:-0} % 10000)))}"
no_stop="${EVAL_NO_STOP:-0}"
no_repeat="${EVAL_NO_REPEAT:-0}"
retry_no_effect="${EVAL_RETRY_NO_EFFECT:-0}"
min_stop_confidence="${EVAL_MIN_STOP_CONFIDENCE:-}"
max_passes="${EVAL_MAX_PASSES:-}"

if [[ ! -d "$checkpoint" ]]; then
    echo "Decision checkpoint not found: $checkpoint" >&2
    exit 2
fi
if [[ "$mode" == "splits" && ! -s "$programs" ]]; then
    echo "Held-out programs file missing or empty: $programs" >&2
    exit 2
fi
if [[ ! -x "$model_venv/bin/python" ]]; then
    echo "Model Python not found: $model_venv/bin/python" >&2
    exit 2
fi
if [[ ! -x "$compiler_gym_venv/bin/python" ]]; then
    echo "CompilerGym Python not found: $compiler_gym_venv/bin/python" >&2
    exit 2
fi

mkdir -p "$(dirname "$output")" "$(dirname "$summary")"
nvidia-smi

serve_args=(--checkpoint "$checkpoint" --host 127.0.0.1 --port "$port")
if [[ "$mode" == "splits" ]]; then
    eval_script="eval/evaluate_decision_model.py"
    eval_args=(
        --programs "$programs"
        --out "$output"
        --summary "$summary"
        --decision-url "http://127.0.0.1:${port}/predict"
    )
else
    eval_script="eval/evaluate_r1_paper.py"
    eval_args=(
        --out "$output"
        --summary "$summary"
        --decision-url "http://127.0.0.1:${port}/predict"
        --source "${EVAL_R1_SOURCE:-llvmir}"
    )
    if [[ -n "${EVAL_R1_DATA_DIR:-}" ]]; then
        eval_args+=(--data-dir "$EVAL_R1_DATA_DIR")
    fi
    if [[ -n "${EVAL_R1_LLVMIR_DIR:-}" ]]; then
        eval_args+=(--llvmir-dir "$EVAL_R1_LLVMIR_DIR")
    fi
    if [[ "${EVAL_SCORE_R1_METHOD:-0}" == "1" ]]; then
        eval_args+=(--score-r1-method)
    fi
    if [[ "${EVAL_FALLBACK_COMPILERGYM:-0}" == "1" ]]; then
        eval_args+=(--fallback-compilergym)
    fi
fi
is_truthy() {
    case "${1,,}" in
        1|true|yes) return 0 ;;
        0|false|no|"") return 1 ;;
        *) echo "Boolean flag must be 0/1 or false/true, got: $1" >&2; exit 2 ;;
    esac
}
if is_truthy "$no_stop"; then
    serve_args+=(--no-stop)
    eval_args+=(--no-stop)
fi
if is_truthy "$no_repeat"; then
    eval_args+=(--no-repeat)
fi
if is_truthy "$retry_no_effect"; then
    eval_args+=(--retry-no-effect)
fi
if [[ -n "$min_stop_confidence" ]]; then
    eval_args+=(--min-stop-confidence "$min_stop_confidence")
fi
if [[ -n "$max_passes" ]]; then
    eval_args+=(--max-passes "$max_passes")
fi

server_log="${output%.jsonl}.server.log"
"$model_venv/bin/python" -u training/serve_decision.py "${serve_args[@]}" \
    >"$server_log" 2>&1 &
server_pid=$!
cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 360); do
    if "$model_venv/bin/python" -c \
        "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" \
        >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Decision model server exited before becoming ready. Log: $server_log" >&2
        exit 1
    fi
    sleep 5
done
if [[ "$ready" != 1 ]]; then
    echo "Timed out waiting for the decision model server. Log: $server_log" >&2
    exit 1
fi

"$compiler_gym_venv/bin/python" -u "$eval_script" "${eval_args[@]}"
