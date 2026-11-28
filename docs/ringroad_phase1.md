# Ring Road Phase 1 on a GPU server

Phase 1 builds the fine-tuning dataset from ROS 2 MCAP bags: semantic BEV maps (stage 1), a pose/map
alignment per split, and the train/test export. Training is Phase 2 (`train.sh`).

## WATcloud SLURM cluster

On a login node, from a fresh checkout:

```sh
./fine-tuning/prepare_dataset.sh
```

The script installs rclone into `~/.local/bin` if it is missing and checks that the `gdrive` remote
can see the Bags folder. Set up `gdrive` before the first run, either by copying a working
`rclone.conf` into the repo root (`scp rclone.conf <server>:<repo>/`; it is gitignored because it
holds your Google Drive token, and every script uses it ahead of `~/.config/rclone/rclone.conf`) or
by running `rclone config`. The script then submits itself with `sbatch` (8 CPUs, 32 GB, a 16 GiB GPU
shard, 100 GiB tmpdisk, 1 day) and follows the job log at `logs/stage1-<job>.out`. Ctrl-C stops
following the log; the job keeps running. Inside the job:

1. Starts rootless Docker (`slurm-start-dockerd.sh`), pulls `naruarjun/tensorrt-nvidia-semseg` into
   the job's `/tmp` and checks the GPU from inside a container.
2. Builds the HRNet TensorRT engine once per GPU model (~15 min), in
   `~/semvecnet-phase1/assets/hrnet_<gpu>.engine`.
3. For each split in the selected plan (default: all usable bags; `--plan b` for the old eight,
   `--plan smoke` for three): downloads it to `/tmp`, makes the semantic maps, aligns them to
   `ring_road.osm` and deletes the split. The log shows scan progress and the result per run.
4. Writes the dataset to `data/` in the repo: `train/` and `test/` (`maps/`, `labels/` with the Ring
   Road ground-truth vectors, `train.pkl` / `test.pkl`), `previews/` and `manifest.json`.

If the job hits its time limit or fails, run the script again; finished splits are skipped. Override
resources with `SBATCH_EXTRA`, e.g.
`SBATCH_EXTRA="--gres shard:rtx_3090:16384,tmpdisk:102400 --time=3-00:00:00" ./fine-tuning/prepare_dataset.sh`.
`SEMVECNET_WORK` (default `~/semvecnet-phase1`, ~3 GB of assets and per-split runs) and
`SEMVECNET_DATA` (default `<repo>/data`) move the outputs. `/home` has a 20 GiB quota, so bags and
Docker images never go there.

## Any GPU server with Docker

```sh
./fine-tuning/prepare_dataset.sh --local
```

You need Linux (x86-64), Python 3.9+, Git, Docker with the NVIDIA Container Toolkit and a compatible
NVIDIA driver/GPU, and `rclone` with a Google Drive remote named `gdrive`. The remote needs access to
both the shared Bags folder and the
[model weights folder](https://drive.google.com/drive/folders/1bV7mnjSOYg2M-LBbM59C_eFDIvqvZZ7i).
Configure it with `rclone config` before running; for a headless server, follow rclone's remote
authorization instructions. Do not commit its configuration or credentials.

Allow **80 GB** for Phase 1 on a fresh server, or **100–120 GB** if you later keep both the HRNet and
SemVecNet images. `SEMVECNET_WORK` controls bags, assets and outputs, not Docker's storage location.
Phase 1 builds the HRNet Docker image and a TensorRT engine for the server GPU; it does not pull the
SemVecNet training image or start fine-tuning.

## What runs

The built-in plans live in [`fine-tuning/helpers/common.py`](../fine-tuning/helpers/common.py):

- `all` (default) — every usable Ring Road bag.
- `b` — the fixed eight-split Plan B, including Drive copies of the two May 30 files.
- `smoke` — three bags covering 6-cam night, 6-cam day and an 8-cam INSPVA bag.

For Plan B a fresh server transfers about **154 GB** in total, but the largest individual split is
**21.5 GB**. Each split is downloaded, mapped at 5 Hz near the Lanelet2 map, aligned, and deleted
before the next transfer. Native six-camera bags use all six cameras; eight-camera bags use all
eight. If a bag fails, the script stops before the next split (add `--keep-going` to continue) and
keeps any completed download for retry. Rerun with the same `SEMVECNET_WORK` to skip successful
splits.

The Feb 24 daytime drive is held out for testing; the dusk, night and May 30 runs are for training.
The exporter keeps roughly one frame per 30 m (15 m in dense areas), subject to alignment and
coverage filters. **~250 train / ~110 test are estimates**, not quotas. The command reports the
actual counts and writes per-run keep/drop counts to `dataset/manifest.json`.

## Inspect the outputs

- `runs/<split>/maps/` contains numbered semantic PNGs. `cams/` contains matching camera JPEGs.
- `runs/<split>/offset/` contains `overlay.png` and `zoom.png` once alignment completes;
  `runs/batch_log.jsonl` records every run.
- `dataset/previews/train/` and `dataset/previews/test/` contain semantic maps with ground-truth
  vectors drawn on top.
- `./fine-tuning/visualize.sh dataset --data data` writes contact sheets to `data/visualization/`.

## Fine-tune on WATcloud

From the login node:

```sh
./fine-tuning/train.sh
```

The launcher follows `logs/finetune-<job>.out`; Ctrl-C leaves the submitted job running. It starts
from `SemVecNet/ckpts/mAP_epoch_99.pth` and fetches it with the configured rclone `gdrive:` remote if
missing. Set `SEMVECNET_DATASET` or `SEMVECNET_CKPT` to use different inputs. Defaults are 60
epochs, batch size 4, 4 loader workers and AdamW at 0.0001. For example,
`BATCH=2 EPOCHS=10 ./fine-tuning/train.sh` reduces the batch size and duration. Set `AUGMENT=0` to
disable training flips, rotations and translations. Evaluation always uses the original maps.

Epoch 0 measures the starting weights. During training, `[TRAIN]` reports loss, learning rate and
time left in the epoch. Each `[SUMMARY]` gives mean training loss, Chamfer mAP on the same 150
training maps (or all if smaller), full test mAP and the four test class APs averaged over 0.5, 1.0
and 1.5 metres.

Results go to `~/semvecnet-finetune/<job-id>/`. Set `SEMVECNET_FT_OUT` to select a fresh output
directory. It contains the two ground-truth JSON caches, `metrics.csv`, `metrics.json`, and
weights-only `latest.pth` and `best.pth`. At completion `ringroad_finetuned.pth` is a hard link to the
highest-test-mAP checkpoint, including epoch 0 if fine-tuning never improves it.

## Evaluate and compare

```sh
./fine-tuning/visualize.sh bag BAG                    # stage 1 + inference + Lanelet2 eval + videos
./fine-tuning/visualize.sh bag BAG --out RUN --stages 23
./fine-tuning/visualize.sh compare                    # old vs fine-tuned weights on the same bag
```

`compare` defaults to
`recording_20261004_184219/recording_20261004_184219_0.mcap` and the newest
`~/semvecnet-finetune/*/ringroad_finetuned.pth`; override with a bag argument, `--old`, `--new` or
`SEMVECNET_NEW_CKPT`. It writes `old_vs_new.mp4` and `metrics_old_vs_new.{json,md}` next to the
per-model run directories.
