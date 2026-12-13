#!/bin/bash
#SBATCH --job-name=training
#SBATCH --account=cse583f26_class
# Start on whichever opens first: a 40 GB slice of an A100 or an RTX 6000. Both support the
# installed CUDA 12.8 PyTorch build; the gpu partition uses V100s, which do not.
#SBATCH --partition=gpu_mig40,gpu-rtx6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
# The class account allows 8 hours per job. If a run needs longer, submit this again to continue.
#SBATCH --time=08:00:00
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

# Not everyone has an engin_root scratch directory, so fall back to the class one.
if [[ -d "/scratch/engin_root/$USER" ]]; then
    scratch_dir="/scratch/engin_root/$USER/decisionphase"
else
    scratch_dir="/scratch/cse583f26_class_root/cse583f26_class/$USER/decisionphase"
fi
data_dir="${TRAIN_DATA_DIR:-$scratch_dir/decision-llvm10-50pct}"
# Named after the base model and the data, so different runs do not overwrite or resume each other.
model_name="$(basename "${TRAIN_MODEL:-llm-compiler-7b}")"
data_name="$(basename "$data_dir")"
output_dir="${TRAIN_OUTPUT_DIR:-$scratch_dir/models/$model_name-${data_name#decision-}}"
epochs="${TRAIN_EPOCHS:-1}"

# A queued follow-up job has nothing left to do once a run has written its final metrics.
if [[ -s "$output_dir/metrics.json" ]]; then
    echo "Training already finished: $output_dir/metrics.json exists. Set a new TRAIN_OUTPUT_DIR to start over."
    exit 0
fi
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
# Continue from the newest complete checkpoint in the output directory, if there is one.
resume="${TRAIN_RESUME_FROM_CHECKPOINT:-}"
if [[ -z "$resume" && -d "$output_dir/trainer_state" ]]; then
    while IFS= read -r checkpoint; do
        # Skip checkpoints that were cut off while saving.
        if [[ -s "$checkpoint/trainer_state.json" && ! -e "$checkpoint/checkpoint-is-incomplete.txt" ]]; then
            resume="$checkpoint"
        fi
    done < <(find "$output_dir/trainer_state" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
fi
if [[ -n "$resume" ]]; then
    echo "Resuming from $resume"
    train_args+=(--resume-from-checkpoint "$resume")
else
    echo "Starting a new run in $output_dir"
fi

srun python -u training/train_decision.py \
    "${train_args[@]}"
