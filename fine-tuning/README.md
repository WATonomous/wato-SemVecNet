# Ring Road fine-tuning

Run commands from the repository root. See [the Phase 1 guide](../docs/ringroad_phase1.md)
for prerequisites, dataset layout, cluster resources and configuration.

```sh
./fine-tuning/run_stage1_slurm.sh   # build the dataset on WATcloud
./fine-tuning/fine-tune.sh          # train using the exported dataset
./fine-tuning/compare-weights.sh    # compare original and fine-tuned checkpoints
```

## Scripts

- `run_mcap_pipeline.sh`: run semantic mapping, inference, evaluation and visualization on an MCAP.
- `run_stage1_slurm.sh`, `run_phase1.py`, `batch_stage1.py`, `batch_progress.py`: launch and monitor batch dataset generation.
- `catalog_bags.py`, `phase1_plan_*.txt`: inventory bags and select the splits to process.
- `mcap_semantic_mapping.py`, `calibrate_cameras.py`, `mcap_estimate_offset.py`: generate and align semantic maps.
- `build_finetune_dataset.py`, `filter_dataset.py`, `resplit_dataset.py`, `finetune_common.py`: export, filter and split training data and share dataset helpers.
- `fine-tune.sh`, `finetune_ringroad.py`: submit and run fine-tuning.
- `mcap_infer_semvecnet.py`, `mcap_eval_lanelet2.py`, `mcap_compare_viz.py`: infer, evaluate and visualize maps.
- `compare-weights.sh`, `mcap_compare_weights.py`: compare checkpoint metrics and visualizations.
- `plot_lanelet2.py`: visualize the Lanelet2 ground truth.

Python scripts accept `--help` for their arguments. Training configuration and
dataset plugins remain under `SemVecNet/projects/`, where the framework loads them.
