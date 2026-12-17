#!/bin/bash
# Fine-tune the decision model on Qwen2.5-7B-Instruct, the base model behind Compiler-R1's
# best result (GRPO-7B), with the same data and settings as the llm-compiler-7b run.
#
# Run from a Great Lakes login node:
#   TRAIN_VENV=/absolute/path/to/venv bash training/submit_qwen2.5-7b.sh
#
# One epoch may not fit in one 8-hour job, so this queues TRAIN_JOBS jobs (default 2) that run
# one after another. Each resumes from the newest checkpoint, and a job that starts after
# training has finished exits straight away. Other TRAIN_* settings from train.sbatch, such as
# TRAIN_EPOCHS or TRAIN_DATA_DIR, are passed through.
set -euo pipefail

model="unsloth/Qwen2.5-7B-Instruct"
job_name="qwen2.5-7b"
jobs="${TRAIN_JOBS:-2}"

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
