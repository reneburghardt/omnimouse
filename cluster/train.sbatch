#!/bin/bash
# One OmniMouse training job on one node, one task per GPU (torchrun-style env:// rendezvous from SLURM's
# task ids). Submitted by cluster/submit.sh from a deployed commit's directory.
#
# Arguments: <data dir> <log dir> [hydra overrides...]. A run with the same paths.run_name resumes from its
# last checkpoint in <log dir> (tasks/train.py), so a chained copy of this job continues the run.
#SBATCH --job-name=omnimouse
#SBATCH --output=../../slurm/omnimouse-%j.out
#SBATCH -t 48:00:00
#SBATCH -p react
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH -G A100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem 200G
#SBATCH --constraint inet

set -euo pipefail
DATA_DIR="$1"
LOG_DIR="$2"
shift 2

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
source "$REPO/.venv/bin/activate"
export PROJECT_ROOT="$REPO"

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=$((29400 + SLURM_JOB_ID % 1000))
export WORLD_SIZE=$SLURM_NTASKS
echo "host=$(hostname) commit=$(basename "$REPO") world_size=$WORLD_SIZE args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

srun bash -c '
  export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID
  exec train "$@"
' _ "paths.data_dir=$DATA_DIR" "paths.log_dir=$LOG_DIR/" "$@"
