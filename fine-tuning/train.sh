#!/usr/bin/env bash
# Fine-tune SemVecNet (ResNet-50 + MapTRv2) on the Ring Road dataset, in one command from a WATcloud
# login node (RTX 3090) or any local machine with an NVIDIA GPU:
#
#   ./fine-tuning/train.sh
#   EPOCHS=80 BATCH=4 LR=1e-4 ./fine-tuning/train.sh
#   ./fine-tuning/train.sh --local
#
# GPU: server jobs use a whole RTX 3090; local runs use any NVIDIA GPU the SemVecNet image can run on. The
# script finds a GPU that passes a PyTorch conv/backward check, then runs helpers/train_ringroad.py:
# baseline test/train mAP, training with a [TRAIN]
# line every 10 iterations and a [SUMMARY] line every epoch, and best.pth / latest.pth /
# ringroad_finetuned.pth / metrics.json in the output directory.
#
# Environment overrides:
#   SEMVECNET_DATASET  dataset from prepare_dataset.sh (default <repo>/data)
#   SEMVECNET_FT_OUT   output dir (default ~/semvecnet-finetune/<job id>)
#   SEMVECNET_CKPT     start weights (default ckpts/mAP_epoch_99.pth, fetched if missing)
#   SEMVECNET_DOCKER_GPUS  force the docker --gpus value
#   EPOCHS (60) LR (1e-4) WORKERS (4) AUGMENT (1)
#   BATCH              default 4, or 2 on GPUs with less than 12 GB
#   CONDITION_REPEAT_CAP (3) DENSE_REPEAT (2)  balancing for rare conditions and dense maps
#   SBATCH_EXTRA       extra sbatch options, e.g. SBATCH_EXTRA="--time=1-00:00:00"
#
#SBATCH --job-name=semvecnet-finetune
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=shard:rtx_3090:24576,tmpdisk:102400
#SBATCH --time=12:00:00
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
fi

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
LOCAL=0
if [ "${1:-}" = "--local" ] || [ "${1:-}" = "--no-slurm" ]; then LOCAL=1; shift; fi
# shellcheck source=helpers/slurm.sh
source "$REPO/fine-tuning/helpers/slurm.sh"
slurm_submit "fine-tuning" "finetune" "$LOCAL" "$@"

export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
[ -f "$REPO/fine-tuning/rclone.conf" ] && export RCLONE_CONFIG="$REPO/fine-tuning/rclone.conf"
DATASET="$(realpath -m "${SEMVECNET_DATASET:-$REPO/data}")"
CKPT="$(realpath -m "${SEMVECNET_CKPT:-$REPO/SemVecNet/ckpts/mAP_epoch_99.pth}")"
IMAGE=naruarjun/semvecnet:v2

check_inputs() {
    local s
    for s in train test; do
        [ -f "$DATASET/$s/$s.pkl" ] || { echo "ERROR: $DATASET/$s/$s.pkl not found (set SEMVECNET_DATASET)" >&2; exit 1; }
    done
    if [ ! -s "$CKPT" ]; then
        [ -z "${SEMVECNET_CKPT:-}" ] || { echo "ERROR: checkpoint $CKPT not found" >&2; exit 1; }
        command -v rclone >/dev/null || { echo "ERROR: $CKPT missing and rclone not installed (run prepare_dataset.sh once)" >&2; exit 1; }
        echo ">> Downloading the start checkpoint to $CKPT"
        mkdir -p "$(dirname "$CKPT")"
        rclone copyto --drive-root-folder-id 1bV7mnjSOYg2M-LBbM59C_eFDIvqvZZ7i \
            'gdrive:SemVecNet checkpoints/nuscenes-semantic/mAP_epoch_99.pth' "$CKPT.part"
        mv "$CKPT.part" "$CKPT"
    fi
}

OUT="$(realpath -m "${SEMVECNET_FT_OUT:-$HOME/semvecnet-finetune/${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}}")"
cd "$REPO"
step() { echo; echo "==== [$(date '+%F %T')] $*"; }

step "Job ${SLURM_JOB_ID:-local} on $(hostname); repo $REPO ($(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "  dataset $DATASET, start weights $CKPT, output $OUT"
check_inputs
df -h /tmp "$HOME" | sed 's/^/  /'
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader | sed 's/^/  GPU /' || true

docker_up
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "  image $IMAGE present"
else
    step "Pulling the SemVecNet image $IMAGE (~7 GB download, ~24 GB unpacked)"
    docker pull "$IMAGE"
fi
USER_ARGS=(--user "$(id -u):$(id -g)")
docker info --format '{{.SecurityOptions}}' | grep -q rootless && USER_ARGS=()

step "Finding this job's GPU inside Docker"
torch_ok() {
    docker run --rm --gpus "$1" "$IMAGE" python -c \
        'import torch; x = torch.ones(1, 3, 8, 8, device="cuda", requires_grad=True); torch.nn.Conv2d(3, 4, 3).cuda()(x).sum().backward(); p = torch.cuda.get_device_properties(0); print("OK", p.total_memory // 2**20, "MiB", p.name)' \
        2>&1 | grep -E '^OK|Error|error' | tail -1
}
UUIDS="$(docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE" --query-gpu=uuid --format=csv,noheader 2>/dev/null || true)"
CANDIDATES=()
if [ -n "${SEMVECNET_DOCKER_GPUS:-}" ]; then
    CANDIDATES=("$SEMVECNET_DOCKER_GPUS")
else
    CVD="${CUDA_VISIBLE_DEVICES:-}"
    for d in ${CVD//,/ }; do CANDIDATES+=("\"device=$d\""); done
    for u in $UUIDS; do CANDIDATES+=("\"device=$u\""); done
    CANDIDATES+=(all)
fi
GPUS=""
for c in "${CANDIDATES[@]}"; do
    r="$(torch_ok "$c" || true)"
    echo "  --gpus $c: ${r:-no output}"
    if [[ "$r" == OK* ]]; then GPUS="$c"; read -r _ GPU_MIB _ <<< "$r"; break; fi
done
[ -n "$GPUS" ] || { echo "ERROR: PyTorch cannot use any GPU inside Docker (see the lines above)" >&2; exit 1; }
echo "  using --gpus $GPUS"
BATCH="${BATCH:-$([ "$GPU_MIB" -lt 12000 ] && echo 2 || echo 4)}"

step "Fine-tuning (EPOCHS=${EPOCHS:-60} BATCH=$BATCH LR=${LR:-1e-4} AUGMENT=${AUGMENT:-1}) -> $OUT"
mkdir -p "$OUT"
docker run --rm --gpus "$GPUS" --ipc=host "${USER_ARGS[@]}" \
    -e HOME=/tmp -e MPLCONFIGDIR=/tmp -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
    -v "$REPO/SemVecNet/projects:/workspace/SemVecNet/projects:ro" -v "$REPO/fine-tuning:/repo/fine-tuning:ro" \
    -v "$CKPT:/weights.pth:ro" -v "$DATASET:/dataset:ro" -v "$OUT:/out" -w /workspace/SemVecNet \
    "$IMAGE" python -u /repo/fine-tuning/helpers/train_ringroad.py --data-root /dataset --output /out \
        --checkpoint /weights.pth --epochs "${EPOCHS:-60}" --batch "$BATCH" --lr "${LR:-1e-4}" \
        --workers "${WORKERS:-4}" --augment "${AUGMENT:-1}" \
        --condition-repeat-cap "${CONDITION_REPEAT_CAP:-3}" --dense-repeat "${DENSE_REPEAT:-2}" 2>&1 \
    | grep --line-buffered -v -E '^(=+|NVIDIA Release|PyTorch Version|Container image|Copyright|All rights|Various files|This container|By pulling|https://|NOTE: |   insufficient|   docker run|   Use the NVIDIA|WARNING: The NVIDIA)'

step "Done. Fine-tuned weights: $OUT/ringroad_finetuned.pth"
ls -la "$OUT" | sed 's/^/  /'
