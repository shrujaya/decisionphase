#!/bin/bash
# Fine-tune the decision model on Qwen3.5-9B, a newer and slightly larger Qwen than the
# Qwen2.5-7B-Instruct that Compiler-R1 used, with the same data and settings as the other runs.
# It is the same architecture as the Qwen3.5-0.8B used for the pipeline's smoke test.
#
# Run from a Great Lakes login node:
#   TRAIN_VENV=/absolute/path/to/venv bash training/submit_qwen3.5-9b.sh
#
# A 9B model is slower per step than a 7B one, and the 40 GB A100 slice is slower than the
# RTX 6000, so this queues TRAIN_JOBS jobs (default 3) that run one after another. Each resumes
# from the newest checkpoint, and a job that starts after training has finished exits straight
# away. Other TRAIN_* settings from train.sbatch, such as TRAIN_EPOCHS or TRAIN_DATA_DIR, are
# passed through.
set -euo pipefail

model="unsloth/Qwen3.5-9B"
job_name="qwen3.5-9b"
jobs="${TRAIN_JOBS:-3}"

if [[ -z "${TRAIN_VENV:-}" ]]; then
    echo "Set TRAIN_VENV to the Python environment with training/requirements.txt installed." >&2
    exit 2
fi

# sbatch must run from the repository root, which train.sbatch uses as its working directory.
cd "$(dirname "$0")/.."

previous=""
for ((i = 1; i <= jobs; i++)); do
    dependency=()
    if [[ -n "$previous" ]]; then
        dependency=(--dependency="afterany:$previous")
    fi
    previous="$(sbatch --parsable ${dependency[@]+"${dependency[@]}"} \
        --job-name="$job_name" \
        --export="ALL,TRAIN_MODEL=$model" \
        training/train.sbatch)"
    previous="${previous%%;*}"
    echo "Queued $model, job $i of $jobs: $previous (log: $job_name-$previous.log)"
done
