#!/usr/bin/env python3
"""Draw a (large) .osm file in chunks, to see what road geometry it has.

Reads the roads (ways with a highway tag) and pedestrian crossings of a plain OpenStreetMap .osm, e.g. one converted
from a GeoPackage with ogr2osm (whose original tags sit in a packed `other_tags` string, which is unpacked here), and
writes:
  overview.png           every road of the file
  chunk_<row>_<col>.png  --chunk x --chunk m squares around --center (default: the area covered by --lanelet2)
Roads are coloured by class with their `lanes` count written on them; footway=crossing ways are blue. With
--lanelet2 (a Lanelet2 map such as ring_road.osm), its lane boundaries are drawn on top in white, so the plain OSM's
single road centrelines can be compared with lane-level geometry.
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fine-tuning/helpers'))
from common import require_osm

import cv2
import numpy as np
from pyproj import Transformer

CLASS_BGR = {  # highway class -> colour, thickness
    'motorway': ((60, 60, 230), 4), 'trunk': ((60, 60, 230), 4), 'primary': ((40, 140, 255), 3),
    'secondary': ((40, 200, 255), 3), 'tertiary': ((120, 230, 230), 2), 'residential': ((200, 200, 200), 2),
    'unclassified': ((200, 200, 200), 2), 'service': ((130, 130, 130), 1), 'motorway_link': ((60, 60, 230), 2),
    'primary_link': ((40, 140, 255), 2), 'secondary_link': ((40, 200, 255), 2), 'tertiary_link': ((120, 230, 230), 1),
}
FOOT = ((90, 160, 90), 1)  # footway / path / cycleway
CROSSING = ((255, 120, 0), 2)
TAG = re.compile(r'"([^"]+)"=>"([^"]*)"')


def tags_of(el):
    t = {k.get('k'): k.get('v') for k in el.findall('tag')}
    for k, v in TAG.findall(t.pop('other_tags', '') or ''):  # ogr2osm keeps the original tags in other_tags
        t.setdefault(k, v)
    return {k: v for k, v in t.items() if v not in ('', None)}


def read_osm(path):
    """(node id -> (lon, lat), [(tags, [node ids])] of the ways with a highway tag)."""
    nodes, ways = {}, []
    for _, el in ET.iterparse(path, events=('end',)):
        if el.tag == 'node':
            nodes[el.get('id')] = (float(el.get('lon')), float(el.get('lat')))
            el.clear()
        elif el.tag == 'way':
            t = tags_of(el)
            if 'highway' in t:
                ways.append((t, [n.get('ref') for n in el.findall('nd')]))
            el.clear()
        elif el.tag == 'relation':
            el.clear()
    return nodes, ways


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('osm')
    ap.add_argument('--out', required=True)
    ap.add_argument('--lanelet2', help='Lanelet2 .osm to overlay (e.g. ring_road.osm); also sets the default --center')
    ap.add_argument('--center', type=float, nargs=2, metavar=('LAT', 'LON'), help='centre of the chunk grid')
    ap.add_argument('--chunk', type=float, default=400.0, help='chunk size, m')
    ap.add_argument('--grid', type=int, default=3, help='grid x grid chunks')
    ap.add_argument('--res', type=float, default=0.4, help='m per pixel in the chunks')
    args = ap.parse_args()
    if args.lanelet2:
        require_osm(args.lanelet2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f'reading {args.osm} ...', flush=True)
    nodes, ways = read_osm(args.osm)
    print(f'  {len(nodes)} nodes, {len(ways)} highway ways', flush=True)
    lon0 = float(np.median([p[0] for p in nodes.values()]))
    zone = int((lon0 + 180) // 6) + 1
    utm = Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    lines = []  # (tags, xy array in UTM metres)
    for t, refs in ways:
        ll = [nodes[r] for r in refs if r in nodes]
        if len(ll) >= 2:
            a = np.array(ll)
            lines.append((t, np.stack(utm.transform(a[:, 0], a[:, 1]), 1)))

    lanelet_lines = []
    if args.lanelet2:
        root = ET.parse(args.lanelet2).getroot()
        ln = {n.get('id'): (float(n.get('lon')), float(n.get('lat'))) for n in root.iter('node')}
        wy = {w.get('id'): [nd.get('ref') for nd in w.findall('nd')] for w in root.iter('way')}
        for rel in root.iter('relation'):
            if {t.get('k'): t.get('v') for t in rel.findall('tag')}.get('type') != 'lanelet':
                continue
            for m in rel.findall('member'):
                if m.get('role') in ('left', 'right') and m.get('ref') in wy:
                    a = np.array([ln[r] for r in wy[m.get('ref')] if r in ln])
                    if len(a) >= 2:
                        lanelet_lines.append(np.stack(utm.transform(a[:, 0], a[:, 1]), 1))
        print(f'  {len(lanelet_lines)} lanelet boundaries from {args.lanelet2}', flush=True)

    def style(t):
        if t.get('footway') == 'crossing' or t.get('highway') == 'crossing':
            return CROSSING
        if t['highway'] in CLASS_BGR:
            return CLASS_BGR[t['highway']]
        return FOOT if t['highway'] in ('footway', 'path', 'cycleway', 'steps', 'pedestrian') else None

    def render(lo, size_m, res, path, title, labels=True):
        n = int(round(size_m / res))
        img = np.full((n, n, 3), 25, np.uint8)
        px = lambda xy: np.stack([(xy[:, 0] - lo[0]) / res, n - 1 - (xy[:, 1] - lo[1]) / res], 1).round().astype(np.int32)
        inside = lambda xy: (xy[:, 0].max() >= lo[0] and xy[:, 0].min() <= lo[0] + size_m
                             and xy[:, 1].max() >= lo[1] and xy[:, 1].min() <= lo[1] + size_m)
        drawn = defaultdict(int)
        for t, xy in sorted(lines, key=lambda l: style(l[0]) is CROSSING):  # crossings on top
            s = style(t)
            if s is None or not inside(xy):
                continue
            cv2.polylines(img, [px(xy)], False, s[0], max(1, int(s[1] * 0.4 / res)) if labels else s[1], cv2.LINE_AA)
            drawn['crossing' if s is CROSSING else t['highway']] += 1
            if labels and 'lanes' in t and s is not CROSSING:
                m = px(xy[len(xy) // 2:len(xy) // 2 + 1])[0]
                cv2.putText(img, f"{t['lanes']}L", (int(m[0]) + 3, int(m[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
        for xy in lanelet_lines:
            if inside(xy):
                cv2.polylines(img, [px(xy)], False, (255, 255, 255), 1, cv2.LINE_AA)
                drawn['lanelet bound'] += 1
        cv2.rectangle(img, (0, 0), (n, 22), (0, 0, 0), -1)
        cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        legend = [('primary', CLASS_BGR['primary'][0]), ('secondary', CLASS_BGR['secondary'][0]),
                  ('tertiary', CLASS_BGR['tertiary'][0]), ('residential', CLASS_BGR['residential'][0]),
                  ('service', CLASS_BGR['service'][0]), ('footway/path', FOOT[0]), ('crossing', CROSSING[0])]
        if lanelet_lines:
            legend.append(('ring_road.osm lanelet bound', (255, 255, 255)))
        y = 40
        for name, c in legend:
            cv2.line(img, (8, y - 4), (30, y - 4), c, 2)
            cv2.putText(img, name, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
            y += 15
        cv2.imwrite(str(path), img)
        return dict(drawn)

    allxy = np.concatenate([xy for _, xy in lines])
    lo, hi = np.percentile(allxy, 1, axis=0), np.percentile(allxy, 99, axis=0)
    span = float((hi - lo).max())
    print('overview', render(lo, span, span / 4000, out / 'overview.png', f'{Path(args.osm).name}: all roads', False),
          flush=True)

    if args.center:
        c = np.array(utm.transform(args.center[1], args.center[0]))
    elif lanelet_lines:
        c = np.concatenate(lanelet_lines).mean(0)
    else:
        c = (lo + hi) / 2
    g0 = c - args.grid * args.chunk / 2
    for r in range(args.grid):
        for k in range(args.grid):
            clo = g0 + np.array([k * args.chunk, (args.grid - 1 - r) * args.chunk])
            lon, lat = utm.transform(*(clo + args.chunk / 2), direction='INVERSE')
            stats = render(clo, args.chunk, args.res, out / f'chunk_{r}_{k}.png',
                           f'chunk {r},{k}  {args.chunk:.0f} m  centre {lat:.5f},{lon:.5f}')
            print(f'chunk_{r}_{k}', stats, flush=True)


if __name__ == '__main__':
    main()
