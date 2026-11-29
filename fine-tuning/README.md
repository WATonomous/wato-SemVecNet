# Ring Road fine-tuning

Three entry points do all the work; shared code lives in [`helpers/`](helpers/). Run them from the
repository root.

```sh
./fine-tuning/prepare_dataset.sh      # build the train/test dataset (SLURM or --local)
./fine-tuning/train.sh                # fine-tune SemVecNet on that dataset
./fine-tuning/visualize.sh bag BAG    # semantic maps -> predictions -> eval + videos
./fine-tuning/visualize.sh compare    # old vs fine-tuned weights on the same bag
./fine-tuning/visualize.sh dataset --data data   # image grid to check a dataset's labels
```

Each script submits itself to SLURM when `sbatch` is available and otherwise runs locally; pass
`--local` to force a local run. Use `SBATCH_EXTRA` for extra `sbatch` options, e.g.
`SBATCH_EXTRA="--time=2-00:00:00"`.

**GPU:** server jobs run on a whole RTX 3090 only (CUDA failed to initialise on the 4090 node).
`--local` runs use whatever NVIDIA GPU you have, with all of its memory.

## Setup

Download `ring_road.osm` from `maps/ring_road/lanelet` in the [Maps folder](https://drive.google.com/drive/folders/19dYQiaLV9ZQ7KtriXxWlO38N4E2GCZSF)
(WATonomous members only) and place it at `<repo>/fine-tuning/ring_road.osm`. It is required for
dataset generation and map-based evaluation/visualization; it is not included in this repository.
Alternatively, pass `--osm /path/to/ring_road.osm` to dataset preparation or
`--gt /path/to/ring_road.osm` to visualization. `visualize.sh bag --gt none` skips map-based scoring.
Training and dataset previews do not need the map.

Bags and weights come from Google Drive through an `rclone` remote named `gdrive`, with access to the
shared Bags folder and the
[model weights folder](https://drive.google.com/drive/folders/1bV7mnjSOYg2M-LBbM59C_eFDIvqvZZ7i).
Run `rclone config`, or copy a working `rclone.conf` into `fine-tuning/` (it is gitignored because it
holds your Drive token; never commit it).

- **WATcloud:** run the scripts from a login node. `prepare_dataset.sh` installs rclone if it is
  missing. Jobs get 8 CPUs, 32 GB and a whole RTX 3090. `/home` has a 20 GiB quota, so bags and
  Docker images stay out of it.
- **Your own machine (`--local`):** Linux x86-64, Python 3.9+, Git, rclone, and Docker with the
  NVIDIA Container Toolkit. Allow 80 GB for the dataset step, or 100-120 GB with both Docker images.

## Where outputs go

Relative paths are resolved from the repository root.

| what | default location |
|---|---|
| dataset (written by `prepare_dataset.sh`, read by `train.sh`) | `<repo>/data/` |
| per-bag working files (`outputs/runs/`) and HRNet engines (`assets/`) | `~/semvecnet-phase1/` |
| downloaded bags, deleted after use | `/tmp/semvecnet_bags/` |
| SLURM logs | `<repo>/logs/` |
| trained weights and metrics | `~/semvecnet-finetune/<job id>/` |
| `visualize.sh dataset` | `<dataset>/visualization/` |
| `visualize.sh bag` | `~/Desktop/data/semvecnet_runs/<bag name>/` |
| `visualize.sh compare` | `~/semvecnet-compare/<timestamp>/` |

## `prepare_dataset.sh`

For each bag split in a plan: downloads it, builds its semantic BEV maps (HRNet + LiDAR), estimates
the pose/map offset and deletes the split. It then exports the Ring Road train/test dataset. The
HRNet engine is built once per GPU model (about 15 minutes).

```sh
./fine-tuning/prepare_dataset.sh --plan all     # every usable bag (default)
./fine-tuning/prepare_dataset.sh --plan b       # Plan B: eight bag splits
./fine-tuning/prepare_dataset.sh --plan smoke   # three-bag smoke test
./fine-tuning/prepare_dataset.sh --plan b --keep-snow   # keep snow runs too
SEMVECNET_PLAN=/path/to/plan.txt ./fine-tuning/prepare_dataset.sh
```

Plan B is eight bag splits (files) from five recordings, not eight cameras: five splits have 8
cameras and three have 6. Every plan uses all the cameras a bag has.

Use `SEMVECNET_PLAN` (or `--plan`, which overrides it) to process your own list of bags. A plan file has one line per split: `<path in the Drive Bags folder> <camera set> [stage-1 options]`.
The built-in plans live in [`helpers/common.py`](helpers/common.py). Plan B transfers about 154 GB
in total; the largest split is 21.5 GB.

Rerunning resumes and skips finished splits. A failed split stops the run unless you pass
`--keep-going`. `SEMVECNET_WORK` and `SEMVECNET_DATA` move the outputs.

### What gets exported

- `train/` and `test/` (`maps/`, `labels/`, `train.pkl` / `test.pkl`), `previews/` and
  `manifest.json`, which records what was kept and dropped per run.
- **Snow runs (recorded December to March) and night frames are left out.** Pass `--keep-snow` to
  include the snow runs, such as the February recordings in Plan B. Finished splits are not
  processed again, so rerunning with the flag only redoes the export. Night frames stay out.
- About one frame every 5 m, or 3 m near junctions, crosswalks and tight curves.
- Whole drives go to either train or test, targeting 20% test.

To check a run, look in `~/semvecnet-phase1/outputs/runs/<split>/`: `maps/` (semantic maps),
`cams/` (camera images) and `offset/overlay.png` (alignment). `outputs/runs/batch_log.jsonl` records
every run.

## `train.sh`

Checks that the GPU can run a conv/backward pass, then starts from
`SemVecNet/ckpts/mAP_epoch_99.pth` (downloaded if missing), reports baseline mAP, then trains and writes `best.pth`,
`latest.pth`, `ringroad_finetuned.pth` and `metrics.{json,csv}` to `$SEMVECNET_FT_OUT` (default
`~/semvecnet-finetune/<job id>`). Overrides: `EPOCHS`, `BATCH` (default 4, or 2 below 12 GB), `LR`,
`AUGMENT`, `WORKERS`, `SEMVECNET_DATASET`, `SEMVECNET_CKPT`. If an 8 GB card runs out of memory,
use `BATCH=1`.

Defaults are 60 epochs, 4 loader workers and AdamW at 0.0001. `AUGMENT=0` turns off training flips,
rotations and translations. Epoch 0 scores the starting weights. `[TRAIN]` lines show loss and time
left; `[SUMMARY]` lines show train and test mAP (Chamfer, averaged over 0.5, 1.0 and 1.5 m) and
per-class AP. `ringroad_finetuned.pth` is the best test-mAP checkpoint, which is the starting weights
if training never improves on them.

## `visualize.sh`

- `dataset --data DIR` is for checking labels before training: it draws up to 12 samples each from
  train and test, with their ground-truth lines, into `DIR/visualization/dataset.jpg`.
- `bag BAG` runs stage 1 (unless reusing a run with `--out DIR --stages 23`), SemVecNet inference,
  Lanelet2 evaluation and the side-by-side videos.
- `compare [BAG]` runs stage 1 once, scores the original and fine-tuned checkpoints against the same
  aligned ground truth, and writes `old_vs_new.mp4` plus `metrics_old_vs_new.{json,md}`.
- `compare` defaults to `recording_20261004_184219/recording_20261004_184219_0.mcap` and the newest
  `~/semvecnet-finetune/*/ringroad_finetuned.pth`. Override with a bag argument, `--old`, `--new` or
  `SEMVECNET_NEW_CKPT`.
- `bag` and `compare` expect 8 cameras. For a 6-camera bag use `bag BAG --cameras all`.

## Helpers

| file | purpose |
|---|---|
| `common.py` | paths, images, camera presets, bag plans, rclone/Docker/MCAP helpers |
| `slurm.sh` | shared SLURM submit/follow and rootless-Docker setup |
| `pipeline.py` | Docker orchestration for stage 1, dataset export and model runs |
| `prepare_dataset.py` | batch stage-1 driver behind `prepare_dataset.sh` |
| `visualize.py` | mode driver behind `visualize.sh` |
| `mcap_mapping.py` | stage 1: MCAP bag -> semantic BEV maps |
| `dataset_geo.py` | semantic-map raster helpers |
| `lanelet2.py` | Lanelet2 ground truth, scoring and drawing |
| `dataset.py` | offset estimation, dataset export, filtering and re-splitting |
| `infer.py`, `run_model.py` | SemVecNet inference, evaluation and rendering CLI |
| `render.py`, `weights.py` | side-by-side frames and old-vs-new comparison |
| `train_ringroad.py` | training loop |
| `catalog.py`, `calibrate.py` | bag inventory and camera calibration |

Run any Python helper with `--help` for its arguments. Training configuration and dataset plugins
remain under `SemVecNet/projects/`.
