#!/bin/bash
#SBATCH --job-name=training
#SBATCH --account=cse583f26_class
# RTX 6000 supports the installed CUDA 12.8 PyTorch build; the gpu partition uses V100s.
#SBATCH --partition=gpu-rtx6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --mem=32G
#SBATCH --time=16:00:00
# Send SIGTERM five minutes before the time limit so Transformers can save a checkpoint.
#SBATCH --signal=TERM@300
#SBATCH --output=%x-%j.log

set -euo pipefail

# Submit from the repository root: sbatch training/train.sbatch
cd "$SLURM_SUBMIT_DIR"

if [[ -z "${TRAIN_VENV:-}" ]]; then
    echo "Set TRAIN_VENV to the Python environment with training/requirements.txt installed." >&2
    echo "Example: sbatch --export=ALL,TRAIN_VENV=/path/to/venv training/train.sbatch" >&2
    exit 2
fi
if [[ ! -f "$TRAIN_VENV/bin/activate" ]]; then
    echo "Training environment activation script not found: $TRAIN_VENV/bin/activate" >&2
    exit 2
fi
source "$TRAIN_VENV/bin/activate"

scratch_dir="/scratch/engin_root/$USER/decisionphase"
data_dir="${TRAIN_DATA_DIR:-$scratch_dir/decision-llvm10}"
# Named after the base model, so runs with different models do not overwrite each other.
model_name="$(basename "${TRAIN_MODEL:-llm-compiler-7b}")"
output_dir="${TRAIN_OUTPUT_DIR:-$scratch_dir/models/$model_name-llvm10}"
epochs="${TRAIN_EPOCHS:-1}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$scratch_dir/huggingface/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$scratch_dir/huggingface/xet}"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"

# Triton needs Python headers, which are missing from the system Python used by this venv.
export CPATH="/sw/pkgs/arc/python/3.12.1/include/python3.12${CPATH:+:$CPATH}"

for dataset in \
    "$data_dir/train.jsonl" \
    "$data_dir/validation.jsonl" \
    "$data_dir/test.jsonl"
do
    if [[ ! -s "$dataset" ]]; then
        echo "Dataset split is missing or empty: $dataset" >&2
        echo "Prepare the selected train, validation, and test JSONL splits before submitting." >&2
        exit 2
    fi
done

nvidia-smi

train_args=(
    --train "$data_dir/train.jsonl"
    --validation "$data_dir/validation.jsonl"
    --test "$data_dir/test.jsonl"
    --output "$output_dir"
    --epochs "$epochs"
)
if [[ -n "${TRAIN_MODEL:-}" ]]; then
    train_args+=(--model "$TRAIN_MODEL")
fi
if [[ -n "${TRAIN_EVAL_EVERY:-}" ]]; then
    train_args+=(--eval-every "$TRAIN_EVAL_EVERY")
fi
# Set TRAIN_WANDB_PROJECT to send loss and learning-rate curves to Weights & Biases.
if [[ -n "${TRAIN_WANDB_PROJECT:-}" ]]; then
    export WANDB_PROJECT="$TRAIN_WANDB_PROJECT"
    export WANDB_DIR="${WANDB_DIR:-$output_dir}"
    mkdir -p "$WANDB_DIR"
    train_args+=(--report-to wandb --run-name "${TRAIN_RUN_NAME:-$(basename "$output_dir")-$SLURM_JOB_ID}")
fi
if [[ -n "${TRAIN_RESUME_FROM_CHECKPOINT:-}" ]]; then
    train_args+=(--resume-from-checkpoint "$TRAIN_RESUME_FROM_CHECKPOINT")
fi

srun python -u training/train_decision.py \
    "${train_args[@]}"
