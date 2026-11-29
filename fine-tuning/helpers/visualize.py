#!/usr/bin/env python3
"""Visualization, inference and evaluation for the fine-tuning branch.

  visualize.py bag     BAG [--out DIR] [--checkpoint CKPT] [--gt MAP|none]
  visualize.py compare [BAG] [--old CKPT] [--new CKPT] [--out DIR]
  visualize.py dataset --data DATASET [--split train|test|both]

`bag` builds (or reuses) the semantic maps of one bag, runs SemVecNet, scores it against the Lanelet2
map and renders the side-by-side videos. `compare` does the same for two checkpoints on the same
stage-1 run and writes the old-vs-new table and video. `dataset` writes contact sheets of a built
dataset. Normally started by fine-tuning/visualize.sh.
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from common import (DEFAULT_ASSETS, DEFAULT_CKPT, DEFAULT_CMP_OUT, DEFAULT_RUNS, HRNET_IMAGE, OSM,
                    REPO, SVN_IMAGE, ensure_docker, ensure_rclone_remote, download, require_osm)
from pipeline import (compare_weights, dataset_preview, ensure_checkpoint, estimate_offset, model,
                      prepare_semvecnet, prepare_stage1_assets, stage1)


def _engine(args):
    return Path(os.environ.get('SEMVECNET_ENGINE') or args.assets / 'hrnet.engine')


def _gt(args):
    return None if str(args.gt).lower() == 'none' else Path(args.gt).expanduser().resolve()


def _common_args(p):
    p.add_argument('--gt', default=str(OSM), help='Lanelet2 map, or none to skip scoring (default ring_road.osm)')
    p.add_argument('--assets', type=Path, default=Path(os.environ.get('SEMVECNET_ASSETS', DEFAULT_ASSETS)))
    p.add_argument('--gpus', default=os.environ.get('SEMVECNET_DOCKER_GPUS', 'all'))
    p.add_argument('--class-thr', default='divider=0.1', help='per-class score thresholds (default divider=0.1)')
    p.add_argument('--score-thr', type=float, default=0.4)


def cmd_bag(args):
    out = Path(args.out or Path(os.environ.get('SEMVECNET_RUNS', DEFAULT_RUNS)) / Path(args.bag).stem).resolve()
    stages = set(args.stages)
    a = _common_args_cache(args)
    ensure_docker()
    if '1' in stages:
        prepare_stage1_assets(args.assets, _engine(args), args.gpus)
        bag, _ = download(args.bag, Path(os.environ.get('SEMVECNET_CACHE', '/tmp/semvecnet_bags')))
        stage1(bag, out, 'pano8', a, _gt(args), args.gpus, _engine(args), live=True)
    if stages & {'2', '3'}:
        prepare_semvecnet(args.gpus)
        ckpt = ensure_checkpoint(args.checkpoint)
        model_extra = ['--class-thr', args.class_thr, '--score-thr', str(args.score_thr)]
        if '2' in stages:
            print('>> SemVecNet inference', flush=True)
            model('infer', out, args.gpus, checkpoint=ckpt, extra=model_extra +
                  (['--divider-paint-check'] if args.divider_paint_check else []))
        if '3' in stages and _gt(args):
            print(f'>> Accuracy against {_gt(args).name}', flush=True)
            model('evaluate', out, args.gpus, osm=_gt(args), extra=model_extra +
                  ([] if args.pose_offset is None else ['--pose-offset', *map(str, args.pose_offset)]))
        print('>> Side-by-side render', flush=True)
        model('render', out, args.gpus, extra=['--class-thr', args.class_thr, '--score-thr', str(args.score_thr)])
    print(f'>> Done. Outputs in {out}', flush=True)
    return 0


def _common_args_cache(args):
    """Stage-1 options that visualize.sh forwards to a bag run."""
    a = ['--expect-cameras', '8'] if args.cameras == 'pano8' else []
    a += ['--cameras', args.cameras] if args.cameras and args.cameras != 'pano8' else []
    a += ['--near-map'] if _gt(args) else []
    a += ['--max-frames', str(args.max_frames)] if args.max_frames else []
    a += ['--hz', str(args.hz)] if args.hz else []
    return a


def cmd_compare(args):
    out = Path(args.out or Path(os.environ.get('SEMVECNET_CMP_OUT', DEFAULT_CMP_OUT)) / datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f'{out} is not empty')
    old = ensure_checkpoint(args.old)
    new = Path(args.new).expanduser() if args.new else None
    if new is None:
        found = sorted(Path.home().glob('semvecnet-finetune/*/ringroad_finetuned.pth'),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        new = found[0] if found else None
    if new is None or not new.is_file():
        sys.exit('no fine-tuned weights: train first or pass --new CKPT')
    new = new.resolve()
    if not _gt(args):
        sys.exit('compare needs a Lanelet2 map (--gt) to score both checkpoints')
    ensure_docker()
    if not Path(args.bag).expanduser().exists():
        ensure_rclone_remote()
    prepare_stage1_assets(args.assets, _engine(args), args.gpus)
    bag, _ = download(args.bag, Path(os.environ.get('SEMVECNET_CACHE', '/tmp/semvecnet_bags')))
    out.mkdir(parents=True, exist_ok=True)

    print('>> Stage 1: semantic maps (shared by both models)', flush=True)
    s1 = ['--near-map', '--hz', '5', '--expect-cameras', '8']
    s1 += ['--max-frames', str(args.max_frames)] if args.max_frames else []
    stage1(bag, out / 'stage1', 'pano8', s1, _gt(args), args.gpus, _engine(args), live=True)
    frames = out / 'stage1' / 'frames.jsonl'
    n = sum(1 for _ in frames.open()) if frames.exists() else 0
    if not n:
        sys.exit('stage 1 wrote no keyframes (is this slice of the bag on the Ring Road map?)')
    print(f'  {n} keyframes', flush=True)

    prepare_semvecnet(args.gpus)
    offset = []
    if _gt(args):
        print('>> Pose/map offset from the semantic maps', flush=True)
        estimate_offset(out / 'stage1', _gt(args), args.gpus)
        try:
            o = json.loads((out / 'stage1/offset/offset.json').read_text())['run_offset']
            offset = ['--pose-offset', str(o[0]), str(o[1])]
            print(f'  using --pose-offset {o[0]:+.2f} {o[1]:+.2f} for both models', flush=True)
        except (OSError, KeyError, ValueError):
            print('  WARNING: no offset estimate; each model estimates its own', flush=True)

    extra = ['--class-thr', args.class_thr, '--score-thr', str(args.score_thr)]
    for name, ckpt in (('old', old), ('new', new)):
        print(f'>> Stages 2+3 with the {name} weights ({ckpt})', flush=True)
        dst = out / name
        _link_tree(out / 'stage1', dst)
        model('infer', dst, args.gpus, checkpoint=ckpt, extra=extra)
        if _gt(args):
            model('evaluate', dst, args.gpus, osm=_gt(args), extra=extra + offset)
        model('render', dst, args.gpus, extra=extra)

    print('>> Old vs new', flush=True)
    compare_weights(out / 'old', out / 'new', out, args.gpus)
    print(f'>> Done. Outputs in {out}', flush=True)
    return 0


def _link_tree(src, dst):
    """Hard-link a stage-1 run so both model runs share its maps without extra space."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob('*'):
        target = dst / p.relative_to(src)
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif not target.exists():
            try:
                os.link(p, target)
            except OSError:
                shutil.copy2(p, target)


def cmd_dataset(args):
    ensure_docker()
    dataset_preview(args.data, args.split, args.out, args.gpus)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    bag = sub.add_parser('bag', help='stage 1 + SemVecNet + evaluation + render for one bag')
    bag.add_argument('bag', help='.mcap path, rosbag2 dir, or a path in the Drive Bags folder')
    bag.add_argument('--out', type=Path, help='run directory (default $SEMVECNET_RUNS/<bag name>)')
    bag.add_argument('--checkpoint', help='SemVecNet weights (default ckpts/mAP_epoch_99.pth)')
    bag.add_argument('--stages', default='123', help='stages to run, e.g. 23 on an existing run (default 123)')
    bag.add_argument('--cameras', default='pano8', help='pano8, all, or a comma list (default pano8)')
    bag.add_argument('--max-frames', type=int, default=0)
    bag.add_argument('--hz', type=float, default=None)
    bag.add_argument('--pose-offset', type=float, nargs=2, default=None, metavar=('DX', 'DY'))
    bag.add_argument('--divider-paint-check', action='store_true')
    _common_args(bag)

    cmp_ = sub.add_parser('compare', help='old vs fine-tuned weights on the same stage-1 run')
    cmp_.add_argument('bag', nargs='?', default='recording_20261004_184219/recording_20261004_184219_0.mcap')
    cmp_.add_argument('--out', type=Path)
    cmp_.add_argument('--old', help='original weights (default ckpts/mAP_epoch_99.pth)')
    cmp_.add_argument('--new', help='fine-tuned weights (default newest ~/semvecnet-finetune/*/ringroad_finetuned.pth)')
    cmp_.add_argument('--max-frames', type=int, default=600, help='keyframes to process (default 600 ~ 2 min at 5 Hz)')
    _common_args(cmp_)

    ds = sub.add_parser('dataset', help='contact sheets of a built dataset')
    ds.add_argument('--data', required=True, type=Path)
    ds.add_argument('--split', choices=('train', 'test', 'both'), default='both')
    ds.add_argument('--out', type=Path)
    ds.add_argument('--gpus', default=os.environ.get('SEMVECNET_DOCKER_GPUS', 'all'))

    args = ap.parse_args()
    if args.mode == 'compare' or (args.mode == 'bag' and set(args.stages) & {'1', '3'}):
        if _gt(args):
            require_osm(_gt(args))
    return dict(bag=cmd_bag, compare=cmd_compare, dataset=cmd_dataset)[args.mode](args)


if __name__ == '__main__':
    sys.exit(main())
