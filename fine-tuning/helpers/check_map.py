#!/usr/bin/env python3
"""Check map arguments before shell entry points submit jobs or set up Docker."""
import argparse
import sys

from common import OSM, require_osm


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('mode', choices=('dataset', 'visualize'))
    parser.add_argument('--osm', default=str(OSM))
    parser.add_argument('--gt', default=str(OSM))
    parser.add_argument('--stages', default='123')
    args, rest = parser.parse_known_args()
    if any(arg in ('-h', '--help') for arg in rest):
        return
    if args.mode == 'dataset':
        require_osm(args.osm)
    elif rest and rest[0] in ('bag', 'compare'):
        if args.gt.lower() != 'none' and (rest[0] == 'compare' or set(args.stages) & {'1', '3'}):
            require_osm(args.gt)


if __name__ == '__main__':
    sys.exit(main())
