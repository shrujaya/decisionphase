#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

has_decision_url=0
has_checkpoint=0
has_model_python=0
for arg in "$@"; do
    case "$arg" in
        --decision-url|--decision-url=*) has_decision_url=1 ;;
        --checkpoint|--checkpoint=*) has_checkpoint=1 ;;
        --model-python|--model-python=*) has_model_python=1 ;;
    esac
done

compiler_gym_venv="${DEMO_COMPILER_GYM_VENV:-${EVAL_COMPILER_GYM_VENV:-}}"
if [[ -z "$compiler_gym_venv" ]]; then
    for candidate in \
        "/scratch/engin_root/$USER/decisionphase/compiler-gym-venv" \
        "$repo_root/.venv"; do
        if [[ -x "$candidate/bin/python" ]]; then
            compiler_gym_venv="$candidate"
            break
        fi
    done
fi
if [[ -z "$compiler_gym_venv" || ! -x "$compiler_gym_venv/bin/python" ]]; then
    echo "CompilerGym Python 3.8 venv not found." >&2
    echo "Set DEMO_COMPILER_GYM_VENV (or EVAL_COMPILER_GYM_VENV) to your CompilerGym venv path." >&2
    exit 2
fi

extra_args=()
if [[ "$has_decision_url" == "0" ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
        echo "No CUDA GPU detected in this shell." >&2
        echo "Start an interactive GPU session first, for example:" >&2
        echo "  salloc --account=cse583f26_class --partition=gpu-rtx6000 --gres=gpu:rtx_pro_6000_blackwell:1 --cpus-per-task=4 --mem=32G --time=01:00:00" >&2
        echo "(Or pass --decision-url http://<host>:<port>/predict to connect to a running server.)" >&2
        exit 2
    fi

    if [[ "$has_model_python" == "0" ]]; then
        model_venv="${DEMO_MODEL_VENV:-${EVAL_MODEL_VENV:-/home/$USER/venvs/decisionphase}}"
        if [[ ! -x "$model_venv/bin/python" ]]; then
            echo "Model Python not found: $model_venv/bin/python" >&2
            echo "Set DEMO_MODEL_VENV to your Unsloth/GPU venv." >&2
            exit 2
        fi
        extra_args+=(--model-python "$model_venv/bin/python")
    fi

    if [[ "$has_checkpoint" == "0" ]]; then
        checkpoint="${DEMO_CHECKPOINT:-${EVAL_CHECKPOINT:-}}"
        if [[ -z "$checkpoint" ]]; then
            for candidate in \
                "$repo_root/models/llm-compiler-7b-llvm10-50pct/decision_model" \
                "$repo_root/models/Qwen2.5-7B-Instruct-llvm10-50pct/decision_model"; do
                if [[ -d "$candidate" ]]; then
                    checkpoint="$candidate"
                    break
                fi
            done
        fi
        if [[ -z "$checkpoint" || ! -d "$checkpoint" ]]; then
            echo "Decision checkpoint directory not found. Pass --checkpoint PATH or set DEMO_CHECKPOINT." >&2
            exit 2
        fi
        extra_args+=(--checkpoint "$checkpoint")
    fi
fi

# Convenience: allow `./eval/run_demo.sh path/to/prog.c [flags...]`
args=("$@")
if [[ "${#args[@]}" -gt 0 && "${args[0]}" != -* && -f "${args[0]}" ]]; then
    args=("--source" "${args[@]}")
fi

exec "$compiler_gym_venv/bin/python" -u "$repo_root/eval/demo.py" "${extra_args[@]}" "${args[@]}"
