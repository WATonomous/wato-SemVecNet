#!/usr/bin/env python3
"""Ring Road dataset tools: stage-1 pose/map offset, export, filter and re-split.

  dataset.py offset  --run RUN [--run RUN ...] --osm ring_road.osm
  dataset.py build   --runs RUNS_DIR --osm ring_road.osm --out DATASET [build options]
  dataset.py filter  --src DATASET --osm ring_road.osm --out DATASET_CLEAN
  dataset.py resplit --src DATASET --out DATASET_MIXED --test PATTERN [...]

Run with --help after the subcommand for its options. dataset.py and run_model.py run inside
the SemVecNet image; the three top-level scripts start them with the right mounts.
"""
import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import math
import pickle
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point

from common import OFFSET_VERSION
from dataset_geo import (MAP_RES, MAP_X, MAP_Y, WorldRaster, class_masks, curb_mask, dedupe, ego_pose_world,
                         load_run, paint_mask, pixels_to_world)
from lanelet2 import (LIDAR_X_IN_EGO, MAP_CLASSES, Frame, WorldGT, find_junctions, frame_gt,
                      load_lanelet2)

VERSION = OFFSET_VERSION

TERMS = dict(lane=(1.0, 1.0, 1), crosswalk=(1.0, 1.5, 2), curb=(0.3, 1.5, 1), road=(0.0, 1.5, 3), sidewalk=(0.0, 1.5, 2))
LINE_TERMS = ('lane', 'crosswalk', 'curb')  # the ones that pin the position down; road/sidewalk only help
MIN_PTS = 50
LANE_TOL, CURB_TOL = 0.4, 0.5  # m: a paint / curb point "sits on" a map line within this distance (keyframe fit)
# edge lines are painted inside the curb, which the map's outer lanelet bounds follow: paint within this distance of
# the road boundary also counts as on a map line (at night HRNet often sees only the edge lines)
EDGE_TOL = 0.8
MIN_FRAME_PTS = 40             # nearby paint + curb points a keyframe needs for its fit to mean anything


def near_mask(fwd, lat):
    """Pixels within fwd m ahead/behind and lat m left/right of the ego: the camera ground labels are only accurate
    close to the car (a small pitch error moves paint 25 m ahead by a metre)."""
    v = np.arange(int(2 * MAP_X / MAP_RES))[:, None]
    u = np.arange(int(2 * MAP_Y / MAP_RES))[None, :]
    return (np.abs(MAP_X - v * MAP_RES) <= fwd) & (np.abs(MAP_Y - u * MAP_RES) <= lat)


def collect(run, frames, origin, gt, max_offmap, near=(12.0, 10.0)):
    """Per keyframe: world points of every evidence class (keyframes with the ego far off the map are skipped)."""
    out = []
    keep = near_mask(*near)
    for f in frames:
        ego, _ = ego_pose_world(f, origin)
        if gt.road_union.distance(Point(*ego)) > max_offmap:
            continue
        img = cv2.imread(str(run / f['map']))
        if img is None:
            continue
        m = class_masks(img)
        m['curb'] = curb_mask(m)
        m['lane'] = paint_mask(m)
        m = {c: v & keep for c, v in m.items()}
        out.append((f, {c: pixels_to_world(m[c], f, origin, TERMS[c][2]) for c in TERMS}))
    return out


def group(items):
    return {c: dedupe(np.concatenate([p[c] for _, p in items])) if items else np.zeros((0, 2)) for c in TERMS}


def distance_fields(raster, gt, world_lines):
    bounds = [ll[s] for ll in gt.lanelets.values() for s in ('left', 'right')]
    road = raster.fill(gt.road_union)
    cross = raster.blank()
    for p in gt.crosswalks:
        raster.fill(p, cross)
    return dict(lane=raster.distance(raster.draw_lines(bounds)),
                crosswalk=raster.distance(cross),
                curb=raster.distance(raster.draw_lines(world_lines['boundary'])),
                road=raster.distance(road),
                sidewalk=raster.distance(1 - road))


def make_cost(raster, fields, groups):
    use = {c: p for c, p in groups.items() if len(p) >= MIN_PTS}

    def cost(d):
        tot = wsum = 0.0
        for c, p in use.items():
            w, cap, _ = TERMS[c]
            tot += w * np.minimum(raster.sample(fields[c], p + d), cap).mean()
            wsum += w
        return tot / wsum if wsum else np.nan
    return cost


def search(cost, center, levels):
    best = np.asarray(center, float)
    for step, span in levels:
        g = np.arange(-span, span + 1e-9, step)
        cands = [best + np.array([dx, dy]) for dx in g for dy in g]
        vals = np.array([cost(c) for c in cands])
        if np.all(np.isnan(vals)):
            return best
        best = cands[int(np.nanargmin(vals))]
    return best


def keep_mapped(raster, mapped, groups):
    """Drop evidence outside the mapped area (+ buffer): parking lots, side streets and their paint have no map
    element to align with and only add noise."""
    return {c: p[raster.sample(mapped, p, outside=0) > 0.5] for c, p in groups.items()}


def fit(raster, field, pts, d, near=1.0, tight=0.3):
    """Alignment of paint with map lines: median distance of the points within `near` m of a line (inliers),
    and the fraction of all points within `tight` m."""
    if len(pts) < MIN_PTS:
        return None
    v = raster.sample(field, pts + d)
    inl = v[v <= near]
    return dict(inlier_median_m=round(float(np.median(inl)), 3) if len(inl) else None,
                within_m=tight, fraction_within=round(float((v <= tight).mean()), 3))


# ----------------------------------------------------------------------------------------------- drawing


def draw(lo, res, size, gt, world_lines, layers, traj=None):
    """World -> image (north up). layers: list of (points, BGR)."""
    W, H = size
    img = np.full((H, W, 3), 25, np.uint8)

    def px(p):
        p = (np.asarray(p, float) - lo) / res
        return np.stack([p[:, 0], H - 1 - p[:, 1]], 1).round().astype(np.int32)

    for ll in gt.lanelets.values():
        for s in ('left', 'right'):
            cv2.polylines(img, [px(ll[s])], False, (110, 110, 110), 1, cv2.LINE_AA)
    for l in world_lines['boundary']:
        cv2.polylines(img, [px(l)], False, (0, 0, 220), 1, cv2.LINE_AA)
    for l in world_lines['ped_crossing']:
        cv2.polylines(img, [px(l)], False, (220, 90, 0), 1, cv2.LINE_AA)
    if traj is not None and len(traj) > 1:
        cv2.polylines(img, [px(traj)], False, (255, 255, 255), 1, cv2.LINE_AA)
    for pts, color in layers:
        if len(pts):
            q = px(pts)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            img[q[ok, 1], q[ok, 0]] = color
    return img


def draw_outputs(out, gt, world_lines, items, groups, off_run, traj):
    lo, hi = traj.min(0) - 35, traj.max(0) + 35
    res = max(0.25, float((hi - lo).max()) / 6000)
    size = tuple(int(v) for v in np.ceil((hi - lo) / res))
    img = draw(lo, res, size, gt, world_lines,
               [(groups['lane'], (0, 140, 255)), (groups['lane'] + off_run, (0, 230, 0))], traj)
    cv2.putText(img, f'lane paint before (orange) / after (green) offset {off_run[0]:+.2f} {off_run[1]:+.2f} m',
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / 'overlay.png'), img)

    rows = []
    for k in np.linspace(0, len(items) - 1, min(4, len(items))).round().astype(int):
        f, p = items[k]
        c = p['road'].mean(0) if len(p['road']) else None
        if c is None:
            continue
        lo_c, res_c, n = c - 30, 0.1, 600
        panels = []
        for d, title in ((np.zeros(2), 'before'), (f['offset'], 'after')):
            pan = draw(lo_c, res_c, (n, n), gt, world_lines,
                       [(p['curb'] + d, (255, 0, 255)), (p['crosswalk'] + d, (255, 255, 0)), (p['lane'] + d, (255, 255, 255))])
            cv2.putText(pan, f'frame {f["idx"]} {title} ({d[0]:+.2f}, {d[1]:+.2f}) m', (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(pan)
        rows.append(np.hstack(panels))
    if rows:
        cv2.imwrite(str(out / 'zoom.png'), np.vstack(rows))


# ----------------------------------------------------------------------------------------------- main


def estimate(run, osm, window_s, prior, max_offmap, search_m, min_fit, gt_cache={}):
    run = Path(run)
    meta, frames = load_run(run)
    origin = np.array(meta['origin'][:2], float)
    if osm not in gt_cache:
        lanelets, epsg = load_lanelet2(osm)
        gt = WorldGT(lanelets, map_buffer=3.0)
        gt_cache[osm] = (gt, gt.world_lines(), epsg)
    gt, world_lines, epsg = gt_cache[osm]
    if 'novatel' not in str(meta.get('pose_source', '')):
        print(f'  WARNING: pose source {meta.get("pose_source")} is not NovAtel GNSS odometry; '
              'the poses may not be in the map CRS at all', flush=True)

    items = collect(run, frames, origin, gt, max_offmap)
    if len(items) < 5:
        print(f'  {run.name}: only {len(items)} keyframes within {max_offmap} m of the map - nothing to align', flush=True)
        return None
    groups = group(items)
    pts_all = np.concatenate([g for g in groups.values() if len(g)])
    raster = WorldRaster(pts_all.min(0) - search_m - 5, pts_all.max(0) + search_m + 5)
    fields = distance_fields(raster, gt, world_lines)
    mapped = raster.fill(gt.mapped).astype(np.float32)
    groups = keep_mapped(raster, mapped, groups)
    items = [(f, keep_mapped(raster, mapped, p)) for f, p in items]

    cost = make_cost(raster, fields, groups)
    c0 = cost(np.zeros(2))
    off_run = search(cost, np.zeros(2), ((0.25, search_m), (0.05, 0.3), (0.01, 0.06)))
    c1 = cost(off_run)

    # windows, regularised towards the run offset
    t = np.array([f['stamp_ns'] for f, _ in items]) / 1e9
    edges = np.arange(t[0], t[-1] + window_s, window_s)
    windows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = [it for it, ti in zip(items, t) if a <= ti < b]
        if not sel:
            continue
        g = group(sel)
        n_line = sum(len(g[c]) for c in LINE_TERMS)
        wc = make_cost(raster, fields, g)
        if n_line < 6 * MIN_PTS:
            off, fallback = off_run, True
        else:
            off = search(lambda d: wc(d) + prior * float(np.sum((d - off_run) ** 2)), off_run,
                         ((0.25, search_m), (0.05, 0.3), (0.01, 0.06)))
            fallback = False
        windows.append(dict(t_start=float(a - t[0]), t_end=float(b - t[0]), frames=len(sel), lane_points=len(g['lane']),
                            line_points=n_line, offset=[round(float(v), 3) for v in off], fallback_to_run=fallback,
                            cost_before=round(float(wc(np.zeros(2))), 4), cost_after=round(float(wc(off)), 4)))

    centres = np.array([(w['t_start'] + w['t_end']) / 2 for w in windows]) + t[0]
    offs = np.array([w['offset'] for w in windows])
    per_frame = {}
    for f in frames:
        ts = f['stamp_ns'] / 1e9
        per_frame[str(f['idx'])] = [round(float(np.interp(ts, centres, offs[:, k])), 3) for k in range(2)]
    for f, _ in items:
        f['offset'] = np.array(per_frame[str(f['idx'])])

    # per-keyframe alignment after its own offset: share of its nearby lane paint / curb points that sit on a map line
    frame_fit = {}
    for f, p in items:
        rec = dict(offset=per_frame[str(f['idx'])])
        for key, d in (('fit_before', np.zeros(2)), ('fit', f['offset'])):
            ok = n = 0
            for c, tol in (('lane', LANE_TOL), ('curb', CURB_TOL)):
                if len(p[c]):
                    on = raster.sample(fields[c], p[c] + d) <= tol
                    if c == 'lane':
                        on |= raster.sample(fields['curb'], p[c] + d) <= EDGE_TOL
                    ok += int(on.sum())
                    n += len(p[c])
            rec[key] = round(ok / n, 3) if n else None
        rec['points'] = n
        frame_fit[str(f['idx'])] = rec
    for f in frames:  # keyframes off the map: offset only, no fit (the dataset export drops them anyway)
        frame_fit.setdefault(str(f['idx']), dict(offset=per_frame[str(f['idx'])], fit=None, fit_before=None, points=0))
    usable = [r for r in frame_fit.values() if r['fit'] is not None and r['fit'] >= min_fit and r['points'] >= MIN_FRAME_PTS]
    share = len(usable) / max(len(items), 1)

    lane = {k: fit(raster, fields['lane'], groups['lane'], d) for k, d in (('before', np.zeros(2)), ('after', off_run))}
    curb = {k: fit(raster, fields['curb'], groups['curb'], d, near=1.5, tight=0.5)
            for k, d in (('before', np.zeros(2)), ('after', off_run))}
    spread = float(np.max(np.linalg.norm(offs - off_run, axis=1))) if len(offs) else 0.0
    verdict = 'good' if share >= 0.6 else 'check' if share >= 0.3 else 'bad'

    out = run / 'offset'
    out.mkdir(exist_ok=True)
    result = dict(version=VERSION, run=run.name, osm=str(osm), epsg=epsg, pose_source=meta.get('pose_source'),
                  run_offset=[round(float(v), 3) for v in off_run], verdict=verdict,
                  cost_before=round(float(c0), 4), cost_after=round(float(c1), 4),
                  lane_paint_fit=lane, curb_fit=curb,
                  max_window_deviation_m=round(spread, 3), window_s=window_s, prior=prior,
                  keyframes_used=len(items), keyframes_total=len(frames),
                  usable=dict(min_fit=min_fit, min_points=MIN_FRAME_PTS, keyframes=len(usable), share=round(share, 3)),
                  points={c: int(len(p)) for c, p in groups.items()}, windows=windows, frames=frame_fit)
    (out / 'offset.json').write_text(json.dumps(result, indent=1))
    traj = np.array([ego_pose_world(f, origin)[0] for f, _ in items])
    draw_outputs(out, gt, world_lines, items, groups, off_run, traj)
    fmt = lambda r: '-' if r is None else f'{r["inlier_median_m"]} m, {100 * r["fraction_within"]:.0f}% within {r["within_m"]} m'
    print(f'  {run.name}: offset {off_run[0]:+.2f} {off_run[1]:+.2f} m  [{verdict}]\n'
          f'      lane paint to lanelet bounds: {fmt(lane["before"])}  ->  {fmt(lane["after"])}\n'
          f'      curbs to road boundary:       {fmt(curb["before"])}  ->  {fmt(curb["after"])}\n'
          f'      window offsets up to {spread:.2f} m from the run offset; {len(items)}/{len(frames)} keyframes on the map, '
          f'{len(groups["lane"])} lane / {len(groups["curb"])} curb / {len(groups["crosswalk"])} crosswalk points\n'
          f'      usable for training (fit >= {min_fit}): {len(usable)}/{len(items)} keyframes ({100 * share:.0f}%)',
          flush=True)
    return result


CLASS_BGR = [(0, 165, 255), (255, 0, 0), (0, 0, 255), (0, 200, 0)]  # divider, ped_crossing, boundary, centerline
MODEL_FRAME = 'x right, y forward, m; origin 0.944 m ahead of the rear axle (nuScenes LIDAR_TOP), as MapTRv2 predicts'
# recordings dated December - March (Waterloo winter: snow banks along the Ring Road, which HRNet labels as lane
# paint and sidewalk, so those semantic maps are too messy to learn from)
DEFAULT_SNOW_PATTERNS = ['*20[0-9][0-9]12[0-3][0-9]_*', '*20[0-9][0-9]0[1-3][0-3][0-9]_*']


def solar_elevation(stamp_ns, lat, lon):
    t = dt.datetime.fromtimestamp(stamp_ns / 1e9, dt.timezone.utc)
    g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour + t.minute / 60 - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    ha = math.radians(((t.hour * 60 + t.minute + t.second / 60) + eqt + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)))


def light(stamp_ns, lat, lon):
    e = solar_elevation(stamp_ns, lat, lon)
    return 'day' if e > 6 else 'dusk' if e > -6 else 'night'


def camera_set(run_dir):
    done = run_dir / 'DONE'
    if done.exists():
        return json.loads(done.read_text()).get('camera_set')
    return run_dir.name.rsplit('__', 1)[-1] if '__' in run_dir.name else None


def check_image(run_dir, frame, sem_bgr, vectors, title, scale=3):
    """One image to verify a training map: the cameras (all of them for new runs, else the front camera with its
    segmentation) | the semantic map | the map dimmed with the ground-truth polylines drawn on."""
    sem = cv2.resize(sem_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    with_gt = draw_preview(sem_bgr, vectors, '', scale)
    h = sem.shape[0]
    panels = []
    cam_rel = frame.get('cams_all') or frame.get('front')
    cam = cv2.imread(str(run_dir / cam_rel)) if cam_rel else None
    if cam is not None:
        panels.append(cv2.resize(cam, (int(cam.shape[1] * h / cam.shape[0]), h), interpolation=cv2.INTER_AREA))
    sep = np.full((h, 6, 3), 255, np.uint8)
    for p in (sem, with_gt):
        panels += [sep, p] if panels else [p]
    img = np.hstack(panels)
    bar = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    x = img.shape[1] - 4 * 120
    for name, bgr in zip(MAP_CLASSES, CLASS_BGR):  # legend for the polyline colours
        cv2.line(bar, (x, 13), (x + 18, 13), bgr, 3)
        cv2.putText(bar, name, (x + 22, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        x += 120
    return np.vstack([bar, img])


def draw_preview(sem_bgr, vectors, title, scale=3):
    m = cv2.resize(sem_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    m = (0.6 * m).astype(np.uint8)
    for v in vectors:
        p = np.asarray(v['pts'], float)
        ex, ey = p[:, 1] + LIDAR_X_IN_EGO, -p[:, 0]  # model frame -> ego (x fwd, y left)
        px = np.stack([(15.0 - ey) / 0.2 * scale, (30.0 - ex) / 0.2 * scale], 1).round().astype(np.int32)
        cv2.polylines(m, [px], False, CLASS_BGR[MAP_CLASSES.index(v['cls'])], 2, cv2.LINE_AA)
    cv2.putText(m, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return m


def junction_leg_count(gt, junction, radius=35.0, min_radius=10.0, angle_tol=25.0):
    """Count road arms at a find_junctions() polygon by clustering nearby lanelet-centreline bearings."""
    center = junction['center']
    bearings = []
    core = junction['poly'].buffer(min_radius)
    for lanelet in gt.lanelets.values():
        line = lanelet['center']
        if line.distance(junction['poly']) > radius:
            continue
        for point in np.asarray(line.coords):
            delta = point - center
            distance = np.linalg.norm(delta)
            if min_radius <= distance <= radius and not core.contains(Point(*point)):
                bearings.append(math.degrees(math.atan2(delta[1], delta[0])) % 360)
    clusters = []
    for bearing in sorted(bearings):
        if not any(abs((bearing - other + 180) % 360 - 180) <= angle_tol for other in clusters):
            clusters.append(bearing)
    if len(clusters) > 1 and abs((clusters[0] - clusters[-1] + 180) % 360 - 180) <= angle_tol:
        clusters.pop()
    return len(clusters)


def nearest_junction(ego, junctions, radius):
    nearby = [(np.linalg.norm(ego - j['center']), j) for j in junctions]
    if not nearby:
        return None
    distance, junction = min(nearby, key=lambda item: item[0])
    return junction if distance < radius else None


def snow_for(run_name, patterns):
    return any(fnmatch.fnmatch(run_name, pattern) for pattern in patterns)


def select(run_dir, gt, dense_geoms, junctions, args):
    """Kept keyframes of one run: [(frame, corrected ego xy, yaw, offset, fit, vectors)], plus drop counts."""
    meta, frames = load_run(run_dir)
    origin = np.array(meta['origin'][:2], float)
    oj = run_dir / 'offset' / 'offset.json'
    offs = json.loads(oj.read_text())['frames'] if oj.exists() and not args.no_offset else {}
    drops = dict(warmup=0, off_map=0, alignment=0, junction_missing_road=0, unmapped=0, no_gt=0, spacing=0)
    if not frames:
        return [], drops

    ego = np.array([ego_pose_world(f, origin)[0] for f in frames])
    off = np.array([offs.get(str(f['idx']), {}).get('offset', [0.0, 0.0]) for f in frames]) if offs else np.zeros((len(frames), 2))
    ego_c = ego + off
    yaw = np.array([f['pose'][2] for f in frames])
    t = np.array([f['stamp_ns'] for f in frames]) / 1e9
    # continuous stretches (stage 1 --near-map leaves gaps where the car was away from the map)
    seg_start = t.copy()
    for i in range(1, len(t)):
        seg_start[i] = seg_start[i - 1] if t[i] - t[i - 1] < 2.5 else t[i]
    step = np.r_[0, np.linalg.norm(np.diff(ego, axis=0), axis=1)]
    step[np.r_[False, np.diff(t) >= 2.5]] = 0
    dist = np.cumsum(step)
    # tight curves: heading change per metre over the neighbouring +-10 m of driving
    curv = np.zeros(len(frames))
    for i in range(len(frames)):
        a = np.searchsorted(dist, dist[i] - 10)
        b = min(np.searchsorted(dist, dist[i] + 10, side='right') - 1, len(frames) - 1)
        if dist[b] - dist[a] > 5:
            dyaw = np.angle(np.exp(1j * (yaw[b] - yaw[a])))
            curv[i] = abs(dyaw) / (dist[b] - dist[a])

    lo, hi = ego_c.min(0) - 45, ego_c.max(0) + 45
    raster = WorldRaster(lo, hi, res=0.5)
    mapped = raster.fill(gt.mapped).astype(np.float32)

    kept, last = [], -1e9
    for i, f in enumerate(frames):
        if t[i] - seg_start[i] < args.warmup:
            drops['warmup'] += 1
            continue
        if gt.road_union.distance(Point(*ego_c[i])) > args.max_offmap:
            drops['off_map'] += 1
            continue
        rec = offs.get(str(f['idx']), {})
        fit = rec.get('fit')
        if offs and args.min_fit > 0 and (fit is None or fit < args.min_fit or rec.get('points', 0) < args.min_points):
            drops['alignment'] += 1
            continue
        sem = cv2.imread(str(run_dir / f['map']))
        junction = nearest_junction(ego_c[i], junctions, args.dense_radius)
        if junction is not None:
            pose = [ego_c[i][0], ego_c[i][1], yaw[i]]
            _, patches = uncovered_road(sem, pose, raster, mapped)
            if any(area >= args.missing_road_min_area and reach >= args.missing_road_min_reach
                   for area, reach in patches):
                drops['junction_missing_road'] += 1
                continue
        dense = curv[i] > 1.0 / args.curve_radius or any(g.distance(Point(*ego_c[i])) < args.dense_radius for g in dense_geoms)
        if dist[i] - last < (args.dense_spacing if dense else args.spacing):
            drops['spacing'] += 1
            continue
        road = class_masks(sem)['road']
        f_c = dict(f, pose=[ego_c[i][0] - origin[0], ego_c[i][1] - origin[1], yaw[i]])
        pts = pixels_to_world(road, f_c, origin, stride=3)
        if len(pts) and (raster.sample(mapped, pts, outside=0) < 0.5).mean() > args.max_unmapped:
            drops['unmapped'] += 1
            continue
        vectors = [dict(cls=v['cls_name'], pts=v['pts']) for v in frame_gt(gt, Frame(ego_c[i], yaw[i]))]
        if not vectors:
            drops['no_gt'] += 1
            continue
        kept.append((f, ego_c[i], float(yaw[i]), off[i], fit, dense, junction['legs'] if junction else None, vectors))
        last = dist[i]
    return kept, drops


FILTER_BGR = {'divider': (0, 165, 255), 'ped_crossing': (255, 80, 0), 'boundary': (0, 0, 255), 'centerline': (0, 200, 0)}


def uncovered_road(sem, pose, raster, mapped):
    """Observed road outside the mapped area: (mask, [(area m2, reach m) per patch])."""
    m = class_masks(sem)
    road = m['road'] | m['crosswalk']
    allpts = pixels_to_world(np.ones(road.shape, bool), dict(pose=pose), np.zeros(2))
    inside = (raster.sample(mapped, allpts, outside=0) >= 0.5).reshape(road.shape)
    un = cv2.morphologyEx((road & ~inside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    reach = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5) * MAP_RES  # m to the mapped area
    n, lab, stats, _ = cv2.connectedComponentsWithStats(un, 8)
    patches = [(float(stats[k, cv2.CC_STAT_AREA] * MAP_RES ** 2), float(reach[lab == k].max())) for k in range(1, n)]
    return un, patches


def filter_preview(sem, un, vectors, title):
    k = 3
    a = cv2.resize(sem, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    b = a.copy()
    m = cv2.resize(un * 255, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) > 0
    b[m] = (0.4 * b[m] + 0.6 * np.array([0, 255, 255])).astype(np.uint8)
    for v in vectors:
        p = np.array(v['pts'])
        px = np.stack([(5 * p[:, 0] + 75) * k, (-5 * p[:, 1] + (30 - 0.943713) * 5) * k], 1).round().astype(np.int32)
        cv2.polylines(b, [px], False, FILTER_BGR[v['cls']], 2, cv2.LINE_AA)
    img = np.hstack([a, b])
    cv2.putText(img, title, (5, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def cmd_offset(argv=None):
    ap = argparse.ArgumentParser(prog='dataset.py offset', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', nargs='+', required=True, help='stage-1 run directories')
    ap.add_argument('--osm', required=True, help='Lanelet2 map, e.g. ring_road.osm')
    ap.add_argument('--window', type=float, default=20.0, help='seconds per window offset (default 20)')
    ap.add_argument('--prior', type=float, default=0.05, help='pull of window offsets towards the run offset, per m^2')
    ap.add_argument('--max-offmap', type=float, default=10.0, help='skip keyframes with the ego this far off the map')
    ap.add_argument('--search', type=float, default=3.0, help='search range of the offsets, +- m')
    ap.add_argument('--min-fit', type=float, default=0.5, help='keyframe fit (share of nearby paint/curb points on a '
                    'map line after correction) needed to count as usable for training')
    args = ap.parse_args(argv)
    bad = 0
    for r in args.run:
        res = estimate(r, args.osm, args.window, args.prior, args.max_offmap, args.search, args.min_fit)
        bad += res is None or res['verdict'] != 'good'
    if bad:
        print(f'{bad} run(s) need a look: open <run>/offset/overlay.png and zoom.png', flush=True)


def cmd_build(argv=None):
    ap = argparse.ArgumentParser(prog='dataset.py build', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True, help='directory of prepare_dataset.sh run directories')
    ap.add_argument('--osm', required=True)
    ap.add_argument('--out', required=True, help='dataset directory (train/, test/, previews/, manifest.json)')
    ap.add_argument('--test', nargs='*', default=[], help='run-name patterns of the held-out drive(s)')
    ap.add_argument('--test-fraction', type=float, default=0.2,
                    help='target test fraction of final maps when --test is not supplied (default: 0.2)')
    ap.add_argument('--snow', nargs='*', default=DEFAULT_SNOW_PATTERNS,
                    help='run-name patterns recorded with snow (default: recordings dated December - March)')
    ap.add_argument('--keep-snow', action='store_true', help='export snow runs too (default: leave them out)')
    ap.add_argument('--keep-night', action='store_true', help='export night keyframes too (default: leave them out)')
    ap.add_argument('--test-cameras', default='pano8',
                    help='deprecated compatibility option; whole drives now stay in one split')
    # 5 m: snow-free Ring Road data is scarce, so neighbouring keyframes overlap heavily (training sees them as
    # augmented views); the per-drive train/test split keeps that overlap out of the test score
    ap.add_argument('--spacing', type=float, default=5.0, help='m of driving between kept keyframes')
    ap.add_argument('--dense-spacing', type=float, default=3.0, help='m between kept keyframes near junctions, '
                    'crosswalks and on tight curves')
    ap.add_argument('--dense-radius', type=float, default=30.0, help='m from a junction / crosswalk that counts as near')
    ap.add_argument('--curve-radius', type=float, default=40.0, help='curves tighter than this radius (m) count as dense')
    ap.add_argument('--warmup', type=float, default=6.0, help='s dropped at the start of every continuous stretch')
    ap.add_argument('--max-offmap', type=float, default=3.0)
    ap.add_argument('--min-fit', type=float, default=0.5, help='keyframe alignment fit needed (0 = keep all)')
    ap.add_argument('--min-points', type=int, default=40)
    ap.add_argument('--max-unmapped', type=float, default=0.25)
    ap.add_argument('--missing-road-min-area', type=float, default=60.0,
                    help='m2 uncovered observed road that marks a missing junction arm')
    ap.add_argument('--missing-road-min-reach', type=float, default=8.0,
                    help='m an uncovered patch must extend beyond mapped road')
    ap.add_argument('--no-offset', action='store_true', help='ignore offset/offset.json (raw GNSS poses)')
    ap.add_argument('--previews', type=int, default=24, help='preview images per split')
    ap.add_argument('--no-check', action='store_true', help='skip check/<split>/<run>/<idx>.jpg (cameras | semantic '
                    'map | map with ground-truth polylines, one per kept map)')
    ap.add_argument('--dry-run', action='store_true', help='report selections and split counts without writing --out')
    args = ap.parse_args(argv)
    if not 0 < args.test_fraction < 1:
        ap.error('--test-fraction must be between 0 and 1')

    runs_dir, out = Path(args.runs), Path(args.out)
    runs = sorted(p for p in runs_dir.iterdir() if (p / 'DONE').exists() and (p / 'frames.jsonl').exists())
    if not args.keep_snow:
        snowy = [r.name for r in runs if snow_for(r.name, args.snow)]
        if snowy:
            print(f'Leaving out {len(snowy)} snow runs: {", ".join(snowy)}', flush=True)
        runs = [r for r in runs if r.name not in snowy]
    if not runs:
        sys.exit(f'No finished runs (DONE) in {runs_dir}')
    lanelets, epsg = load_lanelet2(args.osm)
    gt = WorldGT(lanelets, map_buffer=3.0)
    junctions = find_junctions(gt)
    for junction in junctions:
        junction['legs'] = junction_leg_count(gt, junction)
    dense_geoms = [j['poly'] for j in junctions] + list(gt.crosswalks)
    from pyproj import Transformer
    c = np.array(gt.road_union.centroid.coords[0])
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(c[0], c[1])

    # Select first: both the split target and strata are based on maps that survive all filters.
    selected = {}
    run_meta = {}
    for run in runs:
        meta, _ = load_run(run)
        kept, drops = select(run, gt, dense_geoms, junctions, args)
        if not args.keep_night:  # HRNet labels most of a dark scene as road: those maps are unreadable
            day = [k for k in kept if light(k[0]['stamp_ns'], lat, lon) != 'night']
            drops['night'] = len(kept) - len(day)
            kept = day
        selected[run] = (kept, drops)
        run_meta[run] = meta

    by_drive = {}
    for run, (kept, _) in selected.items():
        by_drive.setdefault(run.name.rsplit('__', 1)[0], []).append(run)

    def run_strata(run):
        camera = camera_set(run)
        return Counter((light(f['stamp_ns'], lat, lon), 'snow' if snow_for(run.name, args.snow) else 'no snow', camera)
                       for f, *_ in selected[run][0])

    drive_strata = {drive: sum((run_strata(run) for run in drive_runs), Counter())
                    for drive, drive_runs in by_drive.items()}
    all_strata = sum(drive_strata.values(), Counter())
    target = {key: count * args.test_fraction for key, count in all_strata.items()}
    test_drives = set()
    if args.test:
        test_drives = {drive for drive in by_drive
                       if any(fnmatch.fnmatch(drive, pattern) or
                              any(fnmatch.fnmatch(run.name, pattern) for run in drive_runs)
                              for pattern in args.test)}
    else:
        # Largest drives first minimizes indivisible-drive overshoot; hash breaks ties independently of directory order.
        order = sorted(by_drive, key=lambda drive: (-sum(drive_strata[drive].values()),
                                                     hashlib.sha256(drive.encode()).hexdigest()))
        assigned = Counter()
        def score(counts):
            # Weight by available maps, not by the tiny per-stratum target: otherwise a one-map stratum can
            # dominate the decision and turn a nominal 20% holdout into a much larger one.
            strata_error = sum((counts[key] - target[key]) ** 2 / max(all_strata[key], 1) for key in target)
            overall_error = (sum(counts.values()) - sum(all_strata.values()) * args.test_fraction) ** 2 / \
                            max(sum(all_strata.values()), 1)
            return strata_error + overall_error
        for drive in order:
            with_drive = assigned + drive_strata[drive]
            if score(with_drive) < score(assigned):
                test_drives.add(drive)
                assigned = with_drive
        if not test_drives and order:
            # A drive can be larger than its stratum target; still provide a meaningful held-out set.
            test_drives.add(min(order, key=lambda drive: abs(sum(drive_strata[drive].values()) -
                                                               sum(all_strata.values()) * args.test_fraction)))

    def split_of(run):
        return 'test' if run.name.rsplit('__', 1)[0] in test_drives else 'train'

    if not args.dry_run:
        for sub in ('train', 'test', 'previews', 'check', 'manifest.json'):  # only what this tool writes
            p = out / sub
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    infos = dict(train=[], test=[])
    manifest = dict(created=dt.datetime.now().isoformat(timespec='seconds'), osm=Path(args.osm).name, epsg=epsg,
                    model_frame=MODEL_FRAME, map_classes=MAP_CLASSES,
                    settings={k: v for k, v in vars(args).items() if k not in ('runs', 'out')}, runs={})
    for run in runs:
        split = split_of(run)
        meta = run_meta[run]
        kept, drops = selected[run]
        cams = len(meta.get('cameras', []))
        for f, ego_c, yaw, off, fit, dense, junction_legs, vectors in kept:
            idx = f'{f["idx"]:06d}'
            lt = light(f['stamp_ns'], lat, lon)
            rel_map = f'maps/{run.name}/{idx}.png'
            label = dict(token=f'{run.name}_{idx}', run=run.name, bag=[Path(b).name for b in meta.get('bag', [])],
                          keyframe=f['idx'], stamp_ns=f['stamp_ns'], camera_set=camera_set(run), cameras=cams,
                          light=lt, snow=snow_for(run.name, args.snow), dense_area=bool(dense),
                          junction_legs=junction_legs,
                          pose_utm=[round(float(ego_c[0] - off[0]), 3), round(float(ego_c[1] - off[1]), 3), round(yaw, 5)],
                          offset_m=[round(float(off[0]), 3), round(float(off[1]), 3)],
                          pose_utm_corrected=[round(float(ego_c[0]), 3), round(float(ego_c[1]), 3), round(yaw, 5)],
                          alignment_fit=fit, frame=MODEL_FRAME, map=rel_map,
                          vectors=[dict(cls=v['cls'], pts=np.round(v['pts'], 3).tolist()) for v in vectors])
            if not args.dry_run:
                (out / split / 'maps' / run.name).mkdir(parents=True, exist_ok=True)
                (out / split / 'labels' / run.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(run / f['map'], out / split / rel_map)
                (out / split / 'labels' / run.name / f'{idx}.json').write_text(json.dumps(label))
                if not args.no_check:
                    (out / 'check' / split / run.name).mkdir(parents=True, exist_ok=True)
                    title = (f'{run.name} #{f["idx"]}  {split}  {lt}{"  snow" if label["snow"] else ""}  {cams} cams  '
                             f'fit {"-" if fit is None else round(fit, 2)}'
                             f'{f"  {junction_legs}-way junction" if junction_legs else ""}')
                    cv2.imwrite(str(out / 'check' / split / run.name / f'{idx}.jpg'),
                                check_image(run, f, cv2.imread(str(run / f['map'])), label['vectors'], title),
                                [cv2.IMWRITE_JPEG_QUALITY, 80])
            infos[split].append(dict(
                token=label['token'], scene_token=run.name, frame_idx=len(infos[split]), timestamp=f['stamp_ns'] / 1e9,
                sem_path=rel_map, ego_xy=np.array(ego_c, np.float64), yaw=yaw, camera_set=label['camera_set'],
                cameras=cams, light=lt, snow=label['snow'], junction_legs=junction_legs,
                annotation={c: [np.asarray(v['pts'], np.float32) for v in vectors if v['cls'] == c] for c in MAP_CLASSES}))
        manifest['runs'][run.name] = dict(split=split, keyframes=sum(drops.values()) + len(kept), kept=len(kept),
                                          dropped=drops, cameras=cams, camera_set=camera_set(run),
                                          light=sorted({light(f['stamp_ns'], lat, lon) for f, *_ in kept}))
        print(f'  {split:5s} {run.name:48s} kept {len(kept):4d} / {manifest["runs"][run.name]["keyframes"]:4d}  '
              f'dropped {drops}', flush=True)

    if not args.dry_run:
        for split, lst in infos.items():
            if not lst:
                continue
            with open(out / split / f'{split}.pkl', 'wb') as fh:
                pickle.dump(dict(infos=lst, metadata=dict(version='ringroad-v1', map_classes=MAP_CLASSES,
                                                           model_frame=MODEL_FRAME)), fh, protocol=4)
            sample = [lst[i] for i in np.linspace(0, len(lst) - 1, min(args.previews, len(lst))).round().astype(int)]
            (out / 'previews' / split).mkdir(parents=True, exist_ok=True)
            for info in sample:
                lab = json.loads((out / split / 'labels' / (info['sem_path'][5:-4] + '.json')).read_text())
                img = draw_preview(cv2.imread(str(out / split / info['sem_path'])), lab['vectors'],
                                   f'{lab["run"]} #{lab["keyframe"]} {lab["light"]}')
                cv2.imwrite(str(out / 'previews' / split / f'{info["token"]}.png'), img)
    manifest['totals'] = {s: dict(maps=len(l), runs=len({i['scene_token'] for i in l}),
                                  by_light={k: sum(i['light'] == k for i in l) for k in ('day', 'dusk', 'night')},
                                   by_snow={k: sum(bool(i['snow']) == (k == 'snow') for i in l)
                                            for k in ('snow', 'no snow')},
                                   by_camera_set={k: sum(i['camera_set'] == k for i in l) for k in sorted({i['camera_set'] for i in l})},
                                   near_junction={f'{k}-way': sum(i['junction_legs'] == k for i in l) for k in (3, 4)},
                                   vectors={c: sum(len(i['annotation'][c]) for i in l) for c in MAP_CLASSES})
                           for s, l in infos.items()}
    manifest['split'] = dict(method='explicit --test whole-drive override' if args.test else 'deterministic greedy',
                             test_fraction=args.test_fraction, test_drives=sorted(test_drives),
                             strata_target={' / '.join(map(str, k)): round(v, 2) for k, v in target.items()},
                             junctions=[dict(name=j['name'], legs=j['legs']) for j in junctions])
    if not args.dry_run:
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    for s, tot in manifest['totals'].items():
        print(f'{s}: {tot["maps"]} maps from {tot["runs"]} runs; light {tot["by_light"]}; snow {tot["by_snow"]}; '
              f'cameras {tot["by_camera_set"]}; junctions {tot["near_junction"]}')
    if not infos['test']:
        print('WARNING: empty test set - pass --test with the held-out drive', flush=True)
    print('Dry run only; no files written.' if args.dry_run else f'Dataset in {out}')


def cmd_filter(argv=None):
    ap = argparse.ArgumentParser(prog='dataset.py filter', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--osm', required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--exclude-junction', nargs='*', default=['J1'], help='OSM junction names to drop (J1 J2 ...)')
    ap.add_argument('--exclude-radius', type=float, default=40.0)
    ap.add_argument('--min-area', type=float, default=60.0, help='m2 of uncovered road that counts as a missing road')
    ap.add_argument('--min-reach', type=float, default=8.0, help='m the patch must reach beyond the mapped area')
    ap.add_argument('--report-only', action='store_true', help='print what would be dropped, write nothing')
    args = ap.parse_args(argv)
    if not args.report_only and not args.out:
        ap.error('--out is required unless --report-only')
    if args.out and args.out.resolve() == args.src.resolve():
        ap.error('--out must differ from --src')

    lanelets, _ = load_lanelet2(args.osm)
    gt = WorldGT(lanelets, map_buffer=3.0)
    juncs = {j['name']: j for j in find_junctions(gt)}
    unknown = [n for n in args.exclude_junction if n not in juncs]
    if unknown:
        sys.exit(f'unknown junction(s) {unknown}; the OSM has {sorted(juncs)}')
    for n in args.exclude_junction:
        print(f'excluding {n} at UTM {juncs[n]["center"].round(1).tolist()} (radius {args.exclude_radius} m)')

    data = {s: pickle.load(open(args.src / s / f'{s}.pkl', 'rb')) for s in ('train', 'test')}
    labels = {s: {i['token']: json.loads((args.src / s / 'labels' / (i['sem_path'][5:-4] + '.json')).read_text())
                  for i in d['infos']} for s, d in data.items()}
    poses = np.array([l['pose_utm_corrected'][:2] for ls in labels.values() for l in ls.values()])
    raster = WorldRaster(poses.min(0) - 50, poses.max(0) + 50, res=0.5)
    mapped = raster.fill(gt.mapped).astype(np.float32)

    if args.out and not args.report_only:
        if args.out.exists():
            shutil.rmtree(args.out)
        args.out.mkdir(parents=True)
    manifest = json.loads((args.src / 'manifest.json').read_text())
    manifest['filter'] = dict(source=str(args.src), settings={k: str(v) if isinstance(v, Path) else v
                                                               for k, v in vars(args).items()}, dropped={})
    totals = {}
    for split, d in data.items():
        keep, reasons = [], {}
        for info in d['infos']:
            lab = labels[split][info['token']]
            ego = np.array(lab['pose_utm_corrected'][:2])
            reason = next((f'junction_{n}' for n in args.exclude_junction
                           if np.linalg.norm(ego - juncs[n]['center']) < args.exclude_radius), None)
            sem = cv2.imread(str(args.src / split / info['sem_path']))
            un, patches = uncovered_road(sem, lab['pose_utm_corrected'], raster, mapped)
            legs = [(a, r) for a, r in patches if a >= args.min_area and r >= args.min_reach]
            if reason is None and legs:
                reason = 'missing_road'
            if reason is None:
                keep.append(info)
                continue
            reasons[info['token']] = dict(reason=reason, patches=[[round(a), round(r, 1)] for a, r in legs])
            if not args.report_only:
                big = max(legs, default=(0, 0))
                img = filter_preview(sem, un, lab['vectors'], f'{split} {info["token"][-36:]}  {reason}  '
                                                       f'{big[0]:.0f} m2, reaches {big[1]:.1f} m')
                (args.out / 'dropped' / split / reason).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.out / 'dropped' / split / reason / f'{info["token"]}.png'), img)
        by = {}
        for r in reasons.values():
            by[r['reason']] = by.get(r['reason'], 0) + 1
        print(f'{split}: keep {len(keep)} / {len(d["infos"])}  dropped {by}')
        manifest['filter']['dropped'][split] = reasons
        totals[split] = dict(maps=len(keep), runs=len({i['scene_token'] for i in keep}),
                             by_light={k: sum(i['light'] == k for i in keep) for k in ('day', 'dusk', 'night')},
                             vectors={c: sum(len(i['annotation'][c]) for i in keep) for c in MAP_CLASSES})
        if args.report_only:
            continue
        for info in keep:
            rel_label = 'labels/' + info['sem_path'][5:-4] + '.json'
            for rel in (info['sem_path'], rel_label):
                (args.out / split / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.src / split / rel, args.out / split / rel)
        keep = [dict(i, frame_idx=k) for k, i in enumerate(keep)]
        with open(args.out / split / f'{split}.pkl', 'wb') as fh:
            pickle.dump(dict(infos=keep, metadata=d['metadata']), fh, protocol=4)
    if not args.report_only:
        manifest['totals_before_filter'] = manifest.get('totals')
        manifest['totals'] = totals
        (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
        print(f'Wrote {args.out}; check what was dropped in {args.out / "dropped"}')


def cmd_resplit(argv=None):
    ap = argparse.ArgumentParser(prog='dataset.py resplit', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--repeat', nargs='*', default=[])
    ap.add_argument('--snow', nargs='*', default=[])
    args = ap.parse_args(argv)
    if args.out.resolve() == args.src.resolve():
        ap.error('--out must differ from --src')
    repeat = [(p.rsplit('=', 1)[0], int(p.rsplit('=', 1)[1])) for p in args.repeat]

    match = lambda run, pats: any(fnmatch.fnmatch(run, p) for p in pats)
    infos, metadata = [], None
    for split in ('train', 'test'):
        d = pickle.load(open(args.src / split / f'{split}.pkl', 'rb'))
        metadata = d['metadata']
        infos += [(split, i) for i in d['infos']]
    runs = sorted({i['scene_token'] for _, i in infos})
    unknown = [p for p in args.test + [p for p, _ in repeat] + args.snow if not any(fnmatch.fnmatch(r, p) for r in runs)]
    if unknown:
        raise SystemExit(f'patterns matching no run: {unknown}\nruns: {runs}')

    if args.out.exists():
        shutil.rmtree(args.out)
    out = {'train': [], 'test': []}
    for src_split, info in infos:
        run = info['scene_token']
        split = 'test' if match(run, args.test) else 'train'
        for rel in (info['sem_path'], 'labels/' + info['sem_path'][5:-4] + '.json'):
            (args.out / split / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.src / src_split / rel, args.out / split / rel)
        n = next((k for p, k in repeat if fnmatch.fnmatch(run, p)), 1) if split == 'train' else 1
        for c in range(n):
            out[split].append(dict(info, token=info['token'] if c == 0 else f'{info["token"]}_rep{c}'))

    manifest = json.loads((args.src / 'manifest.json').read_text())
    manifest['resplit'] = dict(source=str(args.src), test=args.test, repeat=args.repeat, snow=args.snow)
    cond = lambda i: f'{i["light"]}, {"snow" if match(i["scene_token"], args.snow) else "no snow"}'
    totals = {}
    for split, lst in out.items():
        lst = [dict(i, frame_idx=k) for k, i in enumerate(lst)]
        with open(args.out / split / f'{split}.pkl', 'wb') as fh:
            pickle.dump(dict(infos=lst, metadata=metadata), fh, protocol=4)
        unique = [i for i in lst if '_rep' not in i['token']]
        totals[split] = dict(maps=len(unique), samples_per_epoch=len(lst),
                             runs=sorted({i['scene_token'] for i in lst}),
                             conditions_maps=dict(Counter(cond(i) for i in unique)),
                             conditions_per_epoch=dict(Counter(cond(i) for i in lst)))
        print(f'{split}: {len(unique)} maps ({len(lst)} samples per epoch)')
        for k in sorted(totals[split]['conditions_maps']):
            print(f'   {k:18s} {totals[split]["conditions_maps"][k]:4d} maps   {totals[split]["conditions_per_epoch"][k]:4d} per epoch')
        for r in totals[split]['runs']:
            n = sum(i['scene_token'] == r for i in unique)
            print(f'     {r:48s} {n:4d}  x{sum(i["scene_token"] == r for i in lst) // max(n, 1)}')
    manifest['totals_before_resplit'] = manifest.get('totals')
    manifest['totals'] = totals
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(f'Wrote {args.out}')


COMMANDS = dict(offset=cmd_offset, build=cmd_build, filter=cmd_filter, resplit=cmd_resplit)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=sorted(COMMANDS))
    ap.add_argument('args', nargs=argparse.REMAINDER)
    ns = ap.parse_args()
    return COMMANDS[ns.command](ns.args)


if __name__ == '__main__':
    sys.exit(main())
