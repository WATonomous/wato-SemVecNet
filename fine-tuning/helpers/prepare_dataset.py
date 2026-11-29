#!/usr/bin/env python3
"""Stage 1 of fine-tuning: download each Ring Road bag split, make its semantic BEV maps, estimate the
pose/map offset, then export the train/test dataset. Normally started by fine-tuning/prepare_dataset.sh.

Resumable: a split with DONE or SKIPPED is left alone. Only one bag split is on disk at a time.
"""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import (DEFAULT_WORK, OFFSET_VERSION, OSM, PLAN_ALL, REPO, download, ensure_docker,
                    ensure_rclone_remote, load_plan, off_route, parse_plan, progress, run_name,
                    seed_static_tf, require_osm)
from pipeline import estimate_offset, export_dataset, prepare_stage1_assets, stage1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', default=os.environ.get('SEMVECNET_PLAN', 'all'),
                    help='all, b, smoke, or a plan file (default $SEMVECNET_PLAN or all)')
    ap.add_argument('--work-dir', type=Path, default=Path(os.environ.get('SEMVECNET_WORK', DEFAULT_WORK)))
    ap.add_argument('--cache', type=Path, help='where bag splits are downloaded (default <work-dir>/cache)')
    ap.add_argument('--dataset-out', type=Path, help='dataset output (default $SEMVECNET_DATA or <repo>/data)')
    ap.add_argument('--osm', type=Path, default=OSM)
    ap.add_argument('--keep', action='store_true', help='keep downloaded splits')
    ap.add_argument('--keep-going', action='store_true', help='log a failed run and continue')
    ap.add_argument('--no-offset', action='store_true')
    ap.add_argument('--keep-inputs', action='store_true', help="keep stage 1's inputs/ for visualize.sh")
    ap.add_argument('--live', action='store_true', help='show scan progress and write stage1.log')
    ap.add_argument('--skip-stage1', action='store_true', help='only (re-)estimate offsets and export')
    ap.add_argument('--keep-snow', action='store_true', help='export snow runs (recorded December - March) too')
    args = ap.parse_args()
    require_osm(args.osm)

    work = args.work_dir.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    root = work / 'outputs'
    runs = root / 'runs'
    cache = (args.cache or work / 'cache').expanduser().resolve()
    dataset = (args.dataset_out or Path(os.environ.get('SEMVECNET_DATA', REPO / 'data'))).expanduser().resolve()
    assets = work / 'assets'
    engine = Path(os.environ.get('SEMVECNET_ENGINE') or assets / 'hrnet.engine')
    gpus = os.environ.get('SEMVECNET_DOCKER_GPUS', 'all')
    runs.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)

    lock = (work / '.phase1.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f'Dataset preparation is already running in {work}')

    jobs, plan_name = load_plan(args.plan)
    expected = {run_name(split, camset) for split, items in jobs.items() for camset, _ in items}
    extra = {p.parent.name for p in runs.glob('*/DONE')} - expected
    if extra:
        print(f'[Runs] {len(extra)} finished runs not in the {plan_name} are included: {", ".join(sorted(extra))}',
              flush=True)

    ensure_docker()
    print(f'[Setup] work {work}, dataset -> {dataset}, bag cache {cache}', flush=True)
    prepare_stage1_assets(assets, engine, gpus)

    log = runs / 'batch_log.jsonl'

    def finished(out):
        return (out / 'DONE').exists() or (out / 'SKIPPED').exists()

    if not args.skip_stage1:
        todo = [(s, v) for s, v in jobs.items() if not all(finished(runs / run_name(s, c)) for c, _ in v)]
        print(f'[Bags] {len(jobs)} splits, {sum(len(v) for v in jobs.values())} runs; '
              f'{len(todo)} splits still to do ({plan_name})', flush=True)
        if not args.keep:
            pending = {s for s, _ in todo}
            for s in jobs.keys() - pending:
                if not Path(s).expanduser().is_file():
                    (cache / Path(s).name).unlink(missing_ok=True)

        failures = []
        for i, (split, items) in enumerate(todo, 1):
            progress(f'[{i}/{len(todo)}] Downloading / checking cache:', (i - 1) / max(len(todo), 1), Path(split).name)
            try:
                bag, downloaded = download(split, cache, args.live)
            except Exception as exc:  # noqa: BLE001 - continue with the next split
                print(f'!! {split}: download failed: {exc}', flush=True)
                for camset, _ in items:
                    failures.append(run_name(split, camset))
                    with open(log, 'a') as f:
                        f.write(json.dumps(dict(split=split, camera_set=camset, run=run_name(split, camset),
                                                status='download failed', error=str(exc))) + '\n')
                continue
            print(f'== {split}', flush=True)
            for camset, opts in items:
                name = run_name(split, camset)
                out = runs / name
                if finished(out):
                    continue
                rec = dict(split=split, camera_set=camset, run=name, extra=opts,
                           time=time.strftime('%Y-%m-%d %H:%M:%S'))
                t = time.time()
                print(f'  Preprocessing {name}; map previews: {out / "maps"}', flush=True)
                seed_static_tf(runs, split, camset, out)
                rc = stage1(bag, out, camset, opts, args.osm, gpus=gpus, engine=engine, live=args.live)
                n = sum(1 for _ in open(out / 'frames.jsonl')) if (out / 'frames.jsonl').exists() else 0
                rec.update(stage1_rc=rc, keyframes=n, stage1_s=round(time.time() - t))
                if n == 0 and off_route(out):
                    rec['status'] = 'skipped: no keyframe near the map'
                    out.mkdir(parents=True, exist_ok=True)
                    (out / 'SKIPPED').write_text(json.dumps(rec, indent=1))
                elif rc != 0 or n == 0:
                    rec['status'] = 'stage 1 failed'
                else:
                    if not args.no_offset:
                        print(f'  Estimating pose offsets for {name}', flush=True)
                        rec['offset_rc'] = estimate_offset(out, args.osm, gpus)
                        oj = out / 'offset' / 'offset.json'
                        if rec['offset_rc'] == 0 and oj.is_file():
                            o = json.loads(oj.read_text())
                            rec.update(offset=o['run_offset'], verdict=o['verdict'], usable=o['usable'])
                        else:
                            rec['status'] = 'offset failed'
                    if 'status' not in rec:
                        if not args.keep_inputs and (out / 'inputs').is_dir():
                            shutil.rmtree(out / 'inputs')
                        rec['status'] = 'done'
                        tmp = out / 'DONE.tmp'
                        tmp.write_text(json.dumps(rec, indent=1))
                        tmp.replace(out / 'DONE')
                print(f'  -> {name}: {rec["status"]}', flush=True)
                with open(log, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
                if rec['status'] != 'done' and not rec['status'].startswith('skipped'):
                    failures.append(name)
                    if not args.keep_going:
                        sys.exit(f'{name}: {rec["status"]}; stopped before the next split. See {log}.')
            if downloaded and not args.keep:
                bag.unlink(missing_ok=True)
                print(f'  Deleted cached split {bag.name}', flush=True)
        if failures:
            print(f'WARNING: {len(failures)} runs failed and are retried on the next run: {", ".join(failures)}',
                  flush=True)

    # offsets from an older estimator are recomputed: no bag needed
    for done in sorted(runs.glob('*/DONE')):
        run, oj = done.parent, done.parent / 'offset' / 'offset.json'
        try:
            stale = json.loads(oj.read_text()).get('version') != OFFSET_VERSION
        except (OSError, ValueError):
            stale = True
        if stale and not args.no_offset:
            print(f'[Offsets] Re-estimating {run.name} (estimator v{OFFSET_VERSION})', flush=True)
            estimate_offset(run, args.osm, gpus)

    print('[Export] Generating ground-truth labels, train/test sets, and overlay previews', flush=True)
    if export_dataset(runs, dataset, args.osm, gpus, ['--keep-snow'] if args.keep_snow else None):
        sys.exit('Dataset export failed; see the log above.')
    manifest = json.loads((dataset / 'manifest.json').read_text())['totals']
    for split in ('train', 'test'):
        if not manifest[split]['maps'] or not (dataset / split / f'{split}.pkl').is_file():
            sys.exit(f'{split} export is empty; check per-run filtering in {dataset / "manifest.json"}')
    print(f'[Done] {manifest["train"]["maps"]} train / {manifest["test"]["maps"]} test maps. Dataset: {dataset}',
          flush=True)
    print(f'Log: {log}', flush=True)


if __name__ == '__main__':
    main()
