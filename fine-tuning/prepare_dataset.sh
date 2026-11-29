#!/usr/bin/env bash
# Fine-tuning dataset generation, in one command from a WATcloud login node or any machine with a GPU:
#
#   ./fine-tuning/prepare_dataset.sh                       # all Ring Road bags (see helpers/common.py plans)
#   ./fine-tuning/prepare_dataset.sh --plan smoke          # three-bag smoke test
#   ./fine-tuning/prepare_dataset.sh --plan b              # Plan B: eight bag splits
#   SEMVECNET_PLAN=/path/to/plan.txt ./fine-tuning/prepare_dataset.sh
#   ./fine-tuning/prepare_dataset.sh --plan b --keep-snow  # export snow runs (December - March) too
#   ./fine-tuning/prepare_dataset.sh --local               # run here, no SLURM
#
# On a login node the script submits itself as a batch job and follows its log. Inside the job it downloads
# each bag split, builds its semantic BEV maps (HRNet + LiDAR), estimates the pose/map offset, deletes the
# split, and finally exports the train/test dataset. Rerunning resumes: finished splits are skipped.
#
# Environment overrides:
#   SEMVECNET_WORK      assets + per-split stage-1 runs (default ~/semvecnet-phase1)
#   SEMVECNET_DATA      dataset output (default <repo>/data)
#   SEMVECNET_PLAN      all (default), b, smoke, or a plan file
#   SEMVECNET_ENGINE    TensorRT engine path (default <work>/assets/hrnet_<gpu>.engine)
#   SBATCH_EXTRA        extra sbatch options, e.g. SBATCH_EXTRA="--time=2-00:00:00"
#
#SBATCH --job-name=semvecnet-stage1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=shard:rtx_3090:24576,tmpdisk:102400
#SBATCH --time=1-00:00:00
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
fi

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
LOCAL=0
if [ "${1:-}" = "--local" ] || [ "${1:-}" = "--no-slurm" ]; then LOCAL=1; shift; fi
python3 "$REPO/fine-tuning/helpers/check_map.py" dataset "$@"
# shellcheck source=helpers/slurm.sh
source "$REPO/fine-tuning/helpers/slurm.sh"
slurm_submit "dataset" "stage1" "$LOCAL" "$@"

export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
[ -f "$REPO/fine-tuning/rclone.conf" ] && export RCLONE_CONFIG="$REPO/fine-tuning/rclone.conf"
WORK="${SEMVECNET_WORK:-$HOME/semvecnet-phase1}"
DATA="${SEMVECNET_DATA:-$REPO/data}"
CACHE="${SEMVECNET_CACHE:-/tmp/semvecnet_bags}"
export SEMVECNET_WORK="$WORK" SEMVECNET_DATA="$DATA"

step() { echo; echo "==== [$(date '+%F %T')] $*"; }

cd "$REPO"
step "Job ${SLURM_JOB_ID:-local} on $(hostname); repo $REPO ($(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "  work $WORK; dataset -> $DATA; bag cache $CACHE"
df -h /tmp "$HOME" | sed 's/^/  /'
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/  GPU /' || true

if ! command -v rclone >/dev/null 2>&1; then
    step "Installing rclone into ~/.local/bin"
    mkdir -p "$HOME/.local/bin"
    tmp="$(mktemp -d)"
    curl -fsSL -o "$tmp/rclone.zip" https://downloads.rclone.org/rclone-current-linux-amd64.zip
    python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); n = next(n for n in z.namelist() if n.endswith("/rclone")); open(sys.argv[2], "wb").write(z.read(n))' \
        "$tmp/rclone.zip" "$HOME/.local/bin/rclone"
    chmod +x "$HOME/.local/bin/rclone"
    rm -rf "$tmp"
fi
if ! rclone listremotes 2>/dev/null | grep -qx 'gdrive:'; then
    echo "WARNING: rclone has no remote named \"gdrive\"; only local .mcap paths in the plan will work." >&2
    echo "         Configure it with \`rclone config\` or copy a working rclone.conf into fine-tuning/." >&2
fi

docker_up
stage1_engine "$WORK"
export SEMVECNET_ASSETS="${SEMVECNET_ASSETS:-$WORK/assets}"

step "Stage 1: download -> semantic maps -> alignment -> delete; then the train/test export"
python3 -u "$REPO/fine-tuning/helpers/prepare_dataset.py" \
    --work-dir "$WORK" --cache "$CACHE" --dataset-out "$DATA" "$@"

step "Done. Dataset in $DATA"
ls "$DATA" | sed 's/^/  /'
