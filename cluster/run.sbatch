#!/bin/bash
# One single-GPU job running a python script of a deployed commit, e.g. scripts/export_few_shot_features.py.
# Submitted by cluster/submit.sh --sbatch cluster/run.sbatch from a deployed commit's directory.
#
# Arguments: <data dir> <log dir> <script> [script arguments...]. Hugging Face downloads are cached next to
# <log dir> (project space, not $HOME).
#SBATCH --job-name=omnimouse-run
#SBATCH --output=../../slurm/omnimouse-run-%j.out
#SBATCH -t 04:00:00
#SBATCH -p react
#SBATCH -G A100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem 64G
#SBATCH --constraint inet

set -euo pipefail
DATA_DIR="$1"
LOG_DIR="$2"
shift 2

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
source "$REPO/.venv/bin/activate"
export PROJECT_ROOT="$REPO"
export HF_HOME="$(dirname "$LOG_DIR")/.hf-cache"
echo "host=$(hostname) commit=$(basename "$REPO") data=$DATA_DIR args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python "$@"
