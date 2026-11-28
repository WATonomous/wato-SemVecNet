# Ring Road fine-tuning

Three entry points do all the work; shared code lives in [`helpers/`](helpers/). Run them from the
repository root. See [the Phase 1 guide](../docs/ringroad_phase1.md) for prerequisites, dataset
layout and cluster resources.

```sh
./fine-tuning/prepare_dataset.sh      # build the train/test dataset (SLURM or --local)
./fine-tuning/train.sh                # fine-tune SemVecNet on that dataset
./fine-tuning/visualize.sh bag BAG    # semantic maps -> predictions -> eval + videos
./fine-tuning/visualize.sh compare    # old vs fine-tuned weights on the same bag
./fine-tuning/visualize.sh dataset --data data   # contact sheets of a built dataset
```

Each script submits itself to SLURM when `sbatch` is available and otherwise runs locally; pass
`--local` to force a local run. Use `SBATCH_EXTRA` for extra `sbatch` options, e.g.
`SBATCH_EXTRA="--time=2-00:00:00"`.

## `prepare_dataset.sh`

Downloads each bag split listed in a plan, builds its semantic BEV maps (HRNet + LiDAR), estimates
the pose/map offset, deletes the split, and finally exports the Ring Road train/test dataset.

```sh
./fine-tuning/prepare_dataset.sh --plan all     # every usable bag (default)
./fine-tuning/prepare_dataset.sh --plan b       # the eight-drive Plan B
./fine-tuning/prepare_dataset.sh --plan smoke   # three-bag smoke test
SEMVECNET_PLAN=/path/to/plan.txt ./fine-tuning/prepare_dataset.sh
```

A plan file has one line per split: `<path in the Drive Bags folder> <camera set> [stage-1 options]`.
The built-in plans live in [`helpers/common.py`](helpers/common.py). Rerunning resumes; finished
splits are skipped.

## `train.sh`

Runner-up: an RTX 3090 is required (the SemVecNet image cannot initialise CUDA on the RTX 4090
node). It starts from `SemVecNet/ckpts/mAP_epoch_99.pth`, reports baseline mAP, then trains and
writes `best.pth`, `latest.pth`, `ringroad_finetuned.pth` and `metrics.{json,csv}` to
`$SEMVECNET_FT_OUT` (default `~/semvecnet-finetune/<job id>`). Overrides: `EPOCHS`, `BATCH`, `LR`,
`AUGMENT`, `WORKERS`, `SEMVECNET_DATASET`, `SEMVECNET_CKPT`.

## `visualize.sh`

- `dataset --data DIR` writes semantic-map / ground-truth contact sheets to `DIR/visualization/`.
- `bag BAG` runs stage 1 (unless reusing a run with `--out DIR --stages 23`), SemVecNet inference,
  Lanelet2 evaluation and the side-by-side videos.
- `compare [BAG]` runs stage 1 once, scores the original and fine-tuned checkpoints against the same
  aligned ground truth, and writes `old_vs_new.mp4` plus `metrics_old_vs_new.{json,md}`.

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
