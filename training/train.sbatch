#!/bin/bash
#SBATCH --job-name=training
#SBATCH --account=cse583f26_class
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

# Submit from the repository root: sbatch training/train.sbatch
cd "$SLURM_SUBMIT_DIR"

# TODO: set this to your environment (packages in training/requirements.txt)
source /absolute/path/to/venv/bin/activate

nvidia-smi

srun python -u training/train_decision.py \
    --train data/compiler_r1/decision/train.jsonl \
    --validation data/compiler_r1/decision/validation.jsonl \
    --test data/compiler_r1/decision/test.jsonl \
    --output data/models/decision
