#!/usr/bin/env bash
# Visualization, inference and evaluation for the fine-tuning branch, in one command:
#
#   ./fine-tuning/visualize.sh dataset --data <dataset>        contact sheets of a built dataset
#   ./fine-tuning/visualize.sh bag <bag.mcap|dir|drive path>   stage 1 + SemVecNet + Lanelet2 + videos
#   ./fine-tuning/visualize.sh compare [bag]                   old vs fine-tuned weights, same stage-1 run
#   ./fine-tuning/visualize.sh --local bag <bag>               run here, no SLURM
#
# `bag` reuses an existing run directory (pass it as --out) and re-runs only the stages you ask for with
# --stages 23. `compare` defaults to an unseen daytime drive and to the newest fine-tuned checkpoint.
#
# Environment overrides:
#   SEMVECNET_RUNS     output root for `bag` (default ~/Desktop/data/semvecnet_runs)
#   SEMVECNET_CMP_OUT  output root for `compare` (default ~/semvecnet-compare/<timestamp>)
#   SEMVECNET_ASSETS   HRNet weights/engines (default $SEMVECNET_WORK/assets)
#   SEMVECNET_WORK     work dir shared with prepare_dataset.sh (default ~/semvecnet-phase1)
#   SEMVECNET_ENGINE   TensorRT engine (default <assets>/hrnet_<gpu>.engine)
#   SEMVECNET_NEW_CKPT fine-tuned weights for `compare` (default newest ~/semvecnet-finetune/*/ringroad_finetuned.pth)
#   SBATCH_EXTRA       extra sbatch options, e.g. SBATCH_EXTRA="--time=8:00:00"
#
# GPU: server jobs use a whole RTX 3090; local runs use any NVIDIA GPU the images can run on.
#
#SBATCH --job-name=semvecnet-visualize
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=shard:rtx_3090:24576,tmpdisk:102400
#SBATCH --time=4:00:00
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
fi

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
LOCAL=0
if [ "${1:-}" = "--local" ] || [ "${1:-}" = "--no-slurm" ]; then LOCAL=1; shift; fi
python3 "$REPO/fine-tuning/helpers/check_map.py" visualize "$@"
# shellcheck source=helpers/slurm.sh
source "$REPO/fine-tuning/helpers/slurm.sh"
slurm_submit "visualization" "visualize" "$LOCAL" "$@"

export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
[ -f "$REPO/fine-tuning/rclone.conf" ] && export RCLONE_CONFIG="$REPO/fine-tuning/rclone.conf"
WORK="${SEMVECNET_WORK:-$HOME/semvecnet-phase1}"
export SEMVECNET_ASSETS="${SEMVECNET_ASSETS:-$WORK/assets}"

cd "$REPO"
step() { echo; echo "==== [$(date '+%F %T')] $*"; }

step "Job ${SLURM_JOB_ID:-local} on $(hostname); repo $REPO ($(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
docker_up
case "${1:-}" in
    dataset) ;;
    *) stage1_engine "$WORK" ;;
esac

python3 -u "$REPO/fine-tuning/helpers/visualize.py" "$@"
