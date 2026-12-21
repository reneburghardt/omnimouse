#!/bin/bash
# Deploy a pushed commit of this repo to the cluster and submit cluster/train.sbatch (or --sbatch) there.
#
# Usage: cluster/submit.sh [--ref BRANCH|COMMIT] [--chain N] [--time LIMIT] [--sbatch FILE] [arguments...]
#   --ref    a branch on origin (its tip there) or a commit on some origin branch (default: HEAD)
#   --chain  submit N copies, each starting once the previous one has ended (a long run resumes itself)
#   --time   replaces the sbatch script's time limit, e.g. 01:00:00
#   --sbatch the job script (default cluster/train.sbatch, whose arguments are hydra overrides;
#            cluster/run.sbatch runs a python script: its arguments are the script and the script's)
#
# The deployed commit goes to $REMOTE_BASE/runs/<sha> (cloned, `uv sync --frozen` once), logs and
# checkpoints to $REMOTE_BASE/logs, job output to $REMOTE_BASE/slurm. Settings come from the git-ignored
# cluster/local.env:
#   REMOTE_HOST=<ssh host>
#   REMOTE_BASE='$HOME/<project dir>'    # single-quoted: expanded on the cluster
#   DATA_DIR='<folder holding the session folders>'    # expanded on the cluster too
#   UV_SETUP='module load uv && '        # optional, run before uv on the cluster
#
# Example:
#   cluster/submit.sh --ref few-shot-n8 --time 01:00:00 experiment=few_shot_5M_n8 trainer/logger=wandb \
#       trainer.max_steps=1000 paths.run_name=few_shot_5M_n8_throughput
#   cluster/submit.sh --ref few-shot-features --sbatch cluster/run.sbatch scripts/export_few_shot_features.py \
#       --chunks <file> --hf-repo the-enigma-project/omnimouse-5M --experiment omnimouse_5M --output <file>
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[ -f cluster/local.env ] && source cluster/local.env
: "${REMOTE_HOST:?set REMOTE_HOST in cluster/local.env}"
: "${REMOTE_BASE:?set REMOTE_BASE in cluster/local.env}"
: "${DATA_DIR:?set DATA_DIR in cluster/local.env}"
UV_SETUP="${UV_SETUP:-}"

REF=HEAD
CHAIN=1
TIME=""
SBATCH_FILE=cluster/train.sbatch
while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --chain) CHAIN="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --sbatch) SBATCH_FILE="$2"; shift 2 ;;
    *) break ;;
  esac
done
[[ "$CHAIN" =~ ^[1-9][0-9]*$ ]] || { echo "Error: --chain must be a positive integer" >&2; exit 1; }

if git ls-remote --exit-code --heads origin "refs/heads/$REF" >/dev/null 2>&1; then
  git fetch -q origin "+refs/heads/$REF:refs/remotes/origin/$REF"
  REF="origin/$REF"
fi
SHA=$(git rev-parse --verify "${REF}^{commit}")
if [ -z "$(git branch -r --contains "$SHA" 2>/dev/null)" ]; then
  echo "Error: $SHA is on no origin branch -- push it first." >&2
  exit 1
fi
REPO_URL=$(git remote get-url origin)

OVERRIDES=""
for arg in "$@"; do OVERRIDES+=" $(printf '%q' "$arg")"; done
TIME_FLAG=""
[ -n "$TIME" ] && TIME_FLAG="-t $TIME"

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
BASE=$REMOTE_BASE
DATA=$DATA_DIR
RUN_DIR=\$BASE/runs/$SHA
if [ ! -x "\$RUN_DIR/.venv/bin/train" ]; then
  echo "Deploying $SHA to \$RUN_DIR"
  rm -rf "\$RUN_DIR"
  git clone -q $(printf '%q' "$REPO_URL") "\$RUN_DIR"
  git -C "\$RUN_DIR" checkout -q $SHA
  (cd "\$RUN_DIR" && ${UV_SETUP}export UV_CACHE_DIR=\$BASE/.uv-cache && uv sync --frozen)
fi
mkdir -p "\$BASE/logs" "\$BASE/slurm"
cd "\$RUN_DIR"
DEPENDENCY=""
for i in \$(seq $CHAIN); do
  JOB=\$(sbatch --parsable $TIME_FLAG \$DEPENDENCY $(printf '%q' "$SBATCH_FILE") "\$DATA" "\$BASE/logs"$OVERRIDES)
  echo "Submitted job \$JOB (\$i of $CHAIN)"
  DEPENDENCY="--dependency=afterany:\$JOB"
done
EOF
)
ssh "$REMOTE_HOST" "bash -lc $(printf '%q' "$REMOTE_SCRIPT")"
