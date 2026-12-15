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

checkpoint="${EVAL_CHECKPOINT:-$SLURM_SUBMIT_DIR/models/llm-compiler-7b-llvm10-50pct/decision_model}"
programs="${EVAL_PROGRAMS:?Set EVAL_PROGRAMS to the held-out split test.jsonl path}"
output="${EVAL_OUTPUT:-$SLURM_SUBMIT_DIR/data/eval/llm-compiler-7b-llvm10-50pct-test.jsonl}"
summary="${EVAL_SUMMARY:-${output%.jsonl}.summary.json}"
model_venv="${EVAL_MODEL_VENV:-/home/$USER/venvs/decisionphase}"
compiler_gym_venv="${EVAL_COMPILER_GYM_VENV:?Set EVAL_COMPILER_GYM_VENV to a Python 3.8 environment with CompilerGym 0.2.5}"
port="${EVAL_PORT:-$((18000 + (${SLURM_JOB_ID:-0} % 10000)))}"
no_stop="${EVAL_NO_STOP:-0}"
max_passes="${EVAL_MAX_PASSES:-}"

if [[ ! -d "$checkpoint" ]]; then
    echo "Decision checkpoint not found: $checkpoint" >&2
    exit 2
fi
if [[ ! -s "$programs" ]]; then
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
eval_args=(
    --programs "$programs"
    --out "$output"
    --summary "$summary"
    --decision-url "http://127.0.0.1:${port}/predict"
)
case "${no_stop,,}" in
    1|true|yes)
        serve_args+=(--no-stop)
        eval_args+=(--no-stop)
        ;;
    0|false|no|"")
        ;;
    *)
        echo "EVAL_NO_STOP must be 0/1 or false/true, got: $no_stop" >&2
        exit 2
        ;;
esac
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

"$compiler_gym_venv/bin/python" -u eval/evaluate_decision_model.py "${eval_args[@]}"
