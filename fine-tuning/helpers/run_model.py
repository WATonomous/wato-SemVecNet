#!/usr/bin/env python3
"""SemVecNet on a stage-1 run: infer, evaluate against Lanelet2, render, compare checkpoints, preview a dataset.

  run_model.py infer    --run RUN [--checkpoint CKPT] [--class-thr divider=0.1]
  run_model.py evaluate --run RUN --osm ring_road.osm [--class-thr divider=0.1]
  run_model.py render   --run RUN [--only-gt]
  run_model.py weights  --old RUN --new RUN --out DIR
  run_model.py dataset  --data DATASET [--split train|test|both]

Normally started by fine-tuning/visualize.sh; run --help after the subcommand for its options.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point

from lanelet2 import (MAP_CLASSES, Frame, WorldGT, draw_eval_frame, draw_global, estimate_offset,
                      find_junctions, frame_gt, load_lanelet2, score, thr_of, thr_text)
def evaluate(argv=None):
    ap = argparse.ArgumentParser(prog='run_model.py evaluate', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='output dir of stages 1 and 2')
    ap.add_argument('--osm', required=True, help='Lanelet2 map (.osm, lat/lon)')
    ap.add_argument('--epsg', type=int, default=None, help='CRS of the ego poses (default: UTM zone of the map)')
    ap.add_argument('--score-thr', type=float, default=0.4)
    ap.add_argument('--class-thr', default='', help='per-class thresholds overriding --score-thr for drawing and '
                    'precision/recall, e.g. divider=0.1 (AP always uses every prediction)')
    ap.add_argument('--map-buffer', type=float, default=3.0, help='metres around lanelets that count as mapped')
    ap.add_argument('--max-offmap', type=float, default=3.0, help='skip frames with the ego this far off the map')
    ap.add_argument('--pose-offset', type=float, nargs=2, default=None, metavar=('DX', 'DY'),
                    help='world shift added to the ego pose; default: estimated, reported, and applied only to '
                         'the "offset_corrected" scores')
    ap.add_argument('--junction-radius', type=float, default=25.0,
                    help='a frame counts for an intersection when the ego is within this many metres of it')
    ap.add_argument('--no-viz', action='store_true')
    ap.add_argument('--nproc', type=int, default=8)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))  # SemVecNet root, so `projects` is importable
    if args.class_thr:
        t = {c: args.score_thr for c in MAP_CLASSES}
        t.update({k: float(v) for k, v in (kv.split('=') for kv in args.class_thr.split(',') if kv)})
        args.score_thr = t
    run = Path(args.run)
    out = run / 'eval'
    out.mkdir(exist_ok=True)
    meta = json.loads((run / 'meta.json').read_text())
    frames = [json.loads(l) for l in (run / 'frames.jsonl').read_text().splitlines() if l.strip()]
    preds = json.loads((run / 'predictions.json').read_text())['results']
    by_token = {r['sample_token']: r for r in preds}
    if meta.get('origin') is None:
        sys.exit('meta.json has no pose origin; rerun stage 1')
    origin = np.array(meta['origin'][:2])

    lanelets, epsg = load_lanelet2(args.osm, args.epsg)
    gt = WorldGT(lanelets, args.map_buffer)
    world_lines = gt.world_lines()
    print(f'Map {args.osm}: {gt.n_road} road + {gt.n_cross} crosswalk lanelets, EPSG:{epsg}; '
          f'{len(gt.dividers)} divider pieces; poses from {meta.get("pose_source")} ({meta.get("ego_frame")})', flush=True)

    # keep frames on the map
    frs, used, skipped = [], [], 0
    for f in frames:
        fr = Frame(origin + np.array(f['pose'][:2]), f['pose'][2])
        if gt.road_union.distance(Point(*fr.ego)) > args.max_offmap or str(f['idx']) not in by_token:
            skipped += 1
            continue
        frs.append(fr)
        used.append(f)
    print(f'{len(used)} / {len(frames)} frames on the map ({skipped} skipped: ego > {args.max_offmap} m off the lanelets)')
    if not used:
        sys.exit('No frames on the map: is the bag driven on the mapped roads, and is the pose in UTM '
                 f'(EPSG:{epsg})? First ego position: {origin + np.array(frames[0]["pose"][:2])}')
    pred_list = [by_token[str(f['idx'])] for f in used]

    est, cost0, cost1 = estimate_offset(world_lines, frs, pred_list, args.score_thr)
    print(f'Pose/map offset estimate: dx={est[0]:+.2f} m dy={est[1]:+.2f} m '
          f'(mean distance of confident divider/boundary points to GT {cost0 or 0:.2f} -> {cost1 or 0:.2f} m)', flush=True)

    def mapped_only(fr, res):
        keep = []
        for v in res['vectors']:
            line = LineString(fr.to_world_pts(v['pts']))
            if line.length > 0 and line.intersection(gt.mapped).length / line.length >= 0.5:
                keep.append(v)
        return dict(res, vectors=keep)

    metrics = dict(map=args.osm, epsg=epsg, frames_scored=len(used), frames_skipped=skipped,
                   score_thr=args.score_thr, map_buffer_m=args.map_buffer,
                   pose_offset_estimate=[float(est[0]), float(est[1])])
    runs = [('raw', np.zeros(2) if args.pose_offset is None else np.array(args.pose_offset))]
    if args.pose_offset is None and np.linalg.norm(est) > 0.05:
        runs.append(('offset_corrected', est))
    gts_raw = res_mapped_raw = None
    for name, off in runs:
        frs_off = [Frame(fr.ego + off, fr.yaw) for fr in frs]
        annotations = [dict(sample_token=str(f['idx']), vectors=frame_gt(gt, fr)) for f, fr in zip(used, frs_off)]
        results_mapped = [mapped_only(fr, r) for fr, r in zip(frs_off, pred_list)]
        if gts_raw is None:
            gts_raw, res_mapped_raw = annotations, results_mapped
            (out / 'gt.json').write_text(json.dumps(dict(GTs=annotations)))
        metrics[name] = dict(
            pose_offset=[float(off[0]), float(off[1])],
            mapped=score(results_mapped, annotations, out / name / 'mapped', args.score_thr, args.nproc),
            full=score(pred_list, annotations, out / name / 'full', args.score_thr, args.nproc))
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))

    if not args.no_viz:
        (out / 'viz').mkdir(exist_ok=True)
        writer = None
        for f, fr, r, g in zip(used, frs, pred_list, gts_raw):
            pv = [v for v in r['vectors'] if v['confidence_level'] >= thr_of(args.score_thr, v['cls_name'])]
            front = cv2.imread(str(run / f['front'])) if f.get('front') else None
            img = draw_eval_frame(cv2.imread(str(run / f['map'])), front, g['vectors'], pv, f'frame {f["idx"]}')
            cv2.imwrite(str(out / 'viz' / f'{f["idx"]:06d}.png'), img)
            if writer is None:
                writer = cv2.VideoWriter(str(out / 'eval.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                         float(f.get('fps', 2.0)), (img.shape[1], img.shape[0]))
            writer.write(img)
        if writer is not None:
            writer.release()
        draw_global(world_lines, frs, pred_list, args.score_thr, np.zeros(2), out / 'global_overlay.png',
                    margin=15.0, whole_map=True)
        draw_global(world_lines, frs, pred_list, args.score_thr, np.zeros(2), out / 'global_overlay_drive.png')

    # ---------------- per intersection: frames with the ego within --junction-radius of it
    juncs = find_junctions(gt)
    jdir = out / 'junctions'
    jdir.mkdir(exist_ok=True)
    dist = np.array([[j['poly'].distance(Point(*fr.ego)) for j in juncs] for fr in frs]).reshape(len(frs), len(juncs))
    near = dist <= args.junction_radius
    jmetrics, tiles = {}, []
    for k, j in enumerate(juncs):
        idx = np.where(near[:, k])[0]
        entry = dict(compass=j['compass'], center_utm=[round(float(v), 2) for v in j['center']], frames=int(len(idx)))
        if len(idx):
            entry.update(score([res_mapped_raw[i] for i in idx], [gts_raw[i] for i in idx],
                               out / 'raw' / 'junctions' / j['name'], args.score_thr, args.nproc))
            if not args.no_viz:
                c = j['center']
                title = f'{j["name"]} ({j["compass"]})  {len(idx)} frames  mAP {entry["mAP"]:.3f}'
                draw_global(world_lines, [frs[i] for i in idx], [pred_list[i] for i in idx], args.score_thr,
                            np.zeros(2), jdir / f'{j["name"]}.png', res=0.05, bounds=(c - 40, c + 40), title=title)
                closest = used[idx[np.argmin(dist[idx, k])]]
                frame_img = cv2.imread(str(out / 'viz' / f'{closest["idx"]:06d}.png'))
                if frame_img is not None:
                    cv2.imwrite(str(jdir / f'{j["name"]}_closest_frame.png'), frame_img)
                tiles.append(cv2.resize(cv2.imread(str(jdir / f'{j["name"]}.png')), (800, 800), interpolation=cv2.INTER_AREA))
        jmetrics[j['name']] = entry
    far = np.where(~near.any(1))[0] if len(juncs) else np.arange(len(frs))
    metrics['raw']['junctions'] = jmetrics
    if len(far):
        metrics['raw']['away_from_junctions'] = dict(frames=int(len(far)), **score(
            [res_mapped_raw[i] for i in far], [gts_raw[i] for i in far], out / 'raw' / 'away', args.score_thr, args.nproc))
    if tiles:
        cols = min(3, len(tiles))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        cv2.imwrite(str(out / 'junctions.png'), np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]))
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))

    print('\n' + '=' * 78)
    print(f'SemVecNet vs {Path(args.osm).name}: {len(used)} frames, chamfer AP (mean of 0.5/1.0/1.5 m)')
    for name, _ in runs:
        for region in ('mapped', 'full'):
            m = metrics[name][region]
            row = '  '.join(f'{c} {m["AP"][c]:.3f}' for c in MAP_CLASSES)
            print(f'  {name:16s} {region:6s}  mAP {m["mAP"]:.3f}   {row}')
    m = metrics['raw']['mapped']['at_score_thr']['per_class']
    print(f'  raw/mapped @{thr_text(args.score_thr)}, 1.0 m: ' +
          '  '.join(f'{c} P {m[c]["precision"]:.2f} R {m[c]["recall"]:.2f} (GT {m[c]["num_gt"]})' for c in MAP_CLASSES))
    print(f'\n  Intersections (raw, mapped; ego within {args.junction_radius:.0f} m):')
    rows = list(metrics['raw']['junctions'].items())
    if 'away_from_junctions' in metrics['raw']:
        rows.append(('away', dict(compass='-', **metrics['raw']['away_from_junctions'])))
    for name, e in rows:
        if not e['frames']:
            print(f'    {name:5s} {e["compass"]:3s} not driven')
            continue
        pr = e['at_score_thr']['per_class']
        print(f'    {name:5s} {e["compass"]:3s} {e["frames"]:4d} frames  mAP {e["mAP"]:.3f}  ' +
              '  '.join(f'{c} AP {e["AP"][c]:.2f} P {pr[c]["precision"]:.2f} R {pr[c]["recall"]:.2f}' for c in MAP_CLASSES))
    print('=' * 78)
    print(f'Wrote {out / "metrics.json"}' + ('' if args.no_viz else
          f', {out / "eval.mp4"}, {out / "global_overlay.png"} (whole map), {out / "global_overlay_drive.png"}'))


def dataset(argv=None):
    """Contact sheets of a built dataset: semantic map | ground-truth polylines."""
    ap = argparse.ArgumentParser(prog='run_model.py dataset', description=dataset.__doc__)
    ap.add_argument('--data', required=True, type=Path, help='dataset directory from prepare_dataset.sh')
    ap.add_argument('--split', choices=('train', 'test', 'both'), default='both')
    ap.add_argument('--count', type=int, default=12, help='images per split (default 12)')
    ap.add_argument('--out', type=Path, help='output directory (default <data>/visualization)')
    args = ap.parse_args(argv)

    import pickle
    from dataset import draw_preview

    out = args.out or args.data / 'visualization'
    out.mkdir(parents=True, exist_ok=True)
    splits = ('train', 'test') if args.split == 'both' else (args.split,)
    tiles = []
    for split in splits:
        pkl = args.data / split / f'{split}.pkl'
        if not pkl.exists():
            print(f'  no {pkl}, skipping {split}')
            continue
        infos = pickle.load(open(pkl, 'rb'))['infos']
        if not infos:
            continue
        idx = np.linspace(0, len(infos) - 1, min(args.count, len(infos))).round().astype(int)
        cols = []
        for k in idx:
            info = infos[int(k)]
            label = json.loads((args.data / split / 'labels' / (info['sem_path'][5:-4] + '.json')).read_text())
            sem = cv2.imread(str(args.data / split / info['sem_path']))
            if sem is None:
                continue
            img = draw_preview(sem, label['vectors'],
                               f'{split}  {info["scene_token"]} #{info["keyframe"]}  {info.get("light", "")}')
            cols.append(img)
            cv2.imwrite(str(out / f'{split}_{int(k):04d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if cols:
            while len(cols) % 3:
                cols.append(np.zeros_like(cols[0]))
            tiles.append(np.vstack([np.hstack(cols[r:r + 3]) for r in range(0, len(cols), 3)]))
    if tiles:
        width = max(t.shape[1] for t in tiles)
        padded = [cv2.copyMakeBorder(t, 0, 0, 0, width - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        cv2.imwrite(str(out / 'dataset.jpg'), np.vstack(padded), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'Wrote {out / "dataset.jpg"} and individual images in {out}')
    return 0


COMMANDS = dict(infer='infer', evaluate='lanelet2', render='render', weights='weights', dataset='dataset')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=sorted(COMMANDS))
    ap.add_argument('args', nargs=argparse.REMAINDER)
    ns = ap.parse_args()
    if ns.command == 'evaluate':
        return evaluate(ns.args)
    if ns.command == 'dataset':
        return dataset(ns.args)
    mod = __import__(COMMANDS[ns.command])
    return mod.main(ns.args)


if __name__ == '__main__':
    sys.exit(main())
