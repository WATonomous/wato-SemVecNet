#!/usr/bin/env bash
# Shared SLURM submit/follow + Docker setup for the three fine-tuning entry points.
# Server jobs run on an RTX 3090 and ask for the whole card. Local runs ignore all of this.
# Source this file, then call:
#   slurm_submit NAME LOG_STEM LOCAL "$@"   # submits and follows on a login node, otherwise returns
#   docker_up                               # starts rootless Docker inside a SLURM job

# All the shards (MiB of GPU memory) of one RTX 3090, as the cluster reports them; 24576 if it cannot tell.
max_3090_shard() {
    sinfo -h -N -o '%G' 2>/dev/null | awk '
        function count(name,    s) {
            if (!match($0, name ":rtx_3090:[0-9]+K?")) return 0
            s = substr($0, RSTART, RLENGTH); sub(/.*:/, "", s)
            return s ~ /K$/ ? (s + 0) * 1024 : s + 0
        }
        { g = count("gpu"); m = g ? int(count("shard") / g) : 0; if (m > best) best = m }
        END { print best ? best : 24576 }'
}

slurm_submit() {
    local name="$1" stem="$2" local_mode="$3"
    shift 3
    if [ "$local_mode" = 0 ] && [ -z "${SLURM_JOB_ID:-}" ] && command -v sbatch >/dev/null 2>&1; then
        mkdir -p "$REPO/logs"
        # shellcheck disable=SC2086
        local job
        job="$(sbatch --parsable --output="$REPO/logs/$stem-%j.out" \
            --export="ALL,SEMVECNET_REPO=$REPO" \
            --gres="shard:rtx_3090:$(max_3090_shard),tmpdisk:102400" ${SBATCH_EXTRA:-} "$0" "$@")" || exit 1
        job="${job%%;*}"
        local log="$REPO/logs/$stem-$job.out"
        echo ">> Submitted $name job $job. Log: $log"
        echo "   Ctrl-C only stops following the log. Later: tail -f $log | squeue -u \$USER | scancel $job"
        while [ ! -f "$log" ] && [ -n "$(squeue -h -j "$job" 2>/dev/null)" ]; do
            squeue -h -j "$job" -o '   job %i: %T %R' 2>/dev/null
            sleep 30
        done
        [ -f "$log" ] || { echo "Job $job left the queue without a log; see: sacct -j $job" >&2; exit 1; }
        tail -n +1 -F "$log" &
        local tail_pid=$!
        trap 'kill "$tail_pid" 2>/dev/null' EXIT
        while [ -n "$(squeue -h -j "$job" 2>/dev/null)" ]; do sleep 30; done
        sleep 5
        sacct -j "$job" --format=JobID,State,ExitCode,Elapsed -X 2>/dev/null || true
        exit 0
    fi
    if [ "$local_mode" = 0 ] && [ -z "${SLURM_JOB_ID:-}" ] && ! command -v sbatch >/dev/null 2>&1; then
        echo ">> sbatch not found; running locally"
    fi
}

docker_up() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        slurm-start-dockerd.sh
        if ! docker info >/dev/null 2>&1; then
            local s
            for s in "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/docker.sock" /tmp/run/docker.sock \
                     "/run/user/$(id -u)/docker.sock"; do
                if [ -S "$s" ] && DOCKER_HOST="unix://$s" docker info >/dev/null 2>&1; then
                    export DOCKER_HOST="unix://$s"; break
                fi
            done
        fi
    fi
    if ! docker info >/dev/null 2>&1; then
        echo "ERROR: Docker daemon not reachable" >&2
        exit 1
    fi
    echo "  docker $(docker version --format '{{.Server.Version}}'), $(docker info --format '{{.SecurityOptions}}' | grep -o rootless || echo rootful)"
}

# Pick the TensorRT engine for the GPU model this job got (a resumed job may land on another model).
stage1_engine() {
    local work="$1"
    local base="${SEMVECNET_HRNET_BASE:-naruarjun/tensorrt-nvidia-semseg}"
    local gpus="${SEMVECNET_DOCKER_GPUS:-all}"
    if [ -n "${SEMVECNET_ENGINE:-}" ]; then return; fi
    docker pull -q "$base" >/dev/null 2>&1 || true
    local seen
    seen="$(docker run --rm --gpus all --entrypoint nvidia-smi "$base" -L 2>/dev/null || true)"
    if [ "$(echo "$seen" | grep -c '^GPU')" -gt 1 ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        export SEMVECNET_DOCKER_GPUS="\"device=$CUDA_VISIBLE_DEVICES\""
        gpus="$SEMVECNET_DOCKER_GPUS"
    fi
    local name
    name="$(docker run --rm --gpus "$gpus" --entrypoint nvidia-smi "$base" \
        --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -c 'A-Za-z0-9\n' '_')"
    export SEMVECNET_ENGINE="$work/assets/hrnet_${name:-gpu}.engine"
    echo "  TensorRT engine: $SEMVECNET_ENGINE"
}
