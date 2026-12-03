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

cd /absolute/path/to/project

source /absolute/path/to/venv/bin/activate

nvidia-smi

srun python -u train.py