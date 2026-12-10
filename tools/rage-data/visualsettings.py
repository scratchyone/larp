#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parse a RAGE 'visualsettings' style text table (``key value  # comment``) and classify the keys.

Reads the file from the user's own game data; nothing from the game is bundled here.
The classification is keyword based (generic graphics vocabulary), so treat it as a first sort,
not a verdict.

  visualsettings.py dump FILE [--csv OUT]        parse + classify every key
  visualsettings.py diff OLD NEW                 show keys whose value changed
  visualsettings.py apply FILE OVERRIDES OUT     rewrite FILE with ``key value`` lines from OVERRIDES
"""
import argparse
import csv
import re
import sys

LINE = re.compile(r'^\s*([A-Za-z_][\w.\-]*)\s+([^#\s][^#]*?)\s*(?:#\s*(.*))?$')

RULES = [
    ('population', r'traffic(?!light)|popul|crowd|density|vehiclecount|spawn|removal'),
    ('art_direction', r'colou?r|tint|intensity|exposure|tonemap|bloom|whitebalance|gamma|saturation|contrast|'
                      r'\bhue|albedo|bright|lum(inance)?|hdr|\.(red|green|blue|alpha)$|palette|filmic|grade'),
    ('quality_samples_res', r'numsamples|samples?(min|max)?$|sample_?count|_probes$|resolution|\bres[xy]?\b|\.res\.|'
                            r'(width|height)$|size\d|numvertexbuffers|maxcascades|quality|screenspaceerror|^vrs\.|'
                            r'tessellation|poolsize|budget|count$|numparticles|max_?gather|max_?shade|steps?$'),
    ('lod_distance', r'lod|dist|range|fade|cull|far$|near$|radius|coverage'),
]
RULES = [(n, re.compile(p, re.I)) for n, p in RULES]
VARIANT = re.compile(r'(\.(ps\d|xbox|scarlett|orbis|prospero|durango|pc|win)$)|(high|low|medium|ultra)(settings)?$', re.I)


def parse(path):
    out = []
    with open(path, encoding='latin1') as f:
        for n, raw in enumerate(f, 1):
            s = raw.rstrip('\n')
            if not s.strip() or s.lstrip().startswith(('#', '//')):
                continue
            m = LINE.match(s)
            if not m:
                continue
            key, val, com = m.group(1), m.group(2).strip(), (m.group(3) or '').strip()
            out.append(dict(line=n, key=key, value=val, comment=com))
    return out


def classify(key):
    for name, rx in RULES:
        if rx.search(key):
            return name
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('dump'); d.add_argument('file'); d.add_argument('--csv')
    df = sp.add_parser('diff'); df.add_argument('old'); df.add_argument('new')
    a = sp.add_parser('apply'); a.add_argument('file'); a.add_argument('overrides'); a.add_argument('out')
    args = ap.parse_args()
    if args.cmd == 'dump':
        rows = parse(args.file)
        for r in rows:
            r['group'] = r['key'].split('.')[0]
            r['category'] = classify(r['key'])
            r['variant_hint'] = bool(VARIANT.search(r['key']))
        w = csv.DictWriter(open(args.csv, 'w', newline='') if args.csv else sys.stdout,
                           fieldnames=['line', 'group', 'key', 'value', 'category', 'variant_hint', 'comment'])
        w.writeheader()
        w.writerows(rows)
    elif args.cmd == 'diff':
        a_, b_ = {r['key']: r['value'] for r in parse(args.old)}, {r['key']: r['value'] for r in parse(args.new)}
        for k in sorted(set(a_) | set(b_)):
            if a_.get(k) != b_.get(k):
                print('%s: %s -> %s' % (k, a_.get(k), b_.get(k)))
    else:
        ov = {r['key']: r['value'] for r in parse(args.overrides)}
        done = set()
        with open(args.file, encoding='latin1') as f, open(args.out, 'w', encoding='latin1', newline='') as o:
            for raw in f:
                m = LINE.match(raw.rstrip('\n'))
                if m and m.group(1) in ov and not raw.lstrip().startswith('#'):
                    k = m.group(1)
                    raw = raw.replace(m.group(2), ov[k], 1)
                    done.add(k)
                o.write(raw)
        missing = sorted(set(ov) - done)
        if missing:
            print('not found (not written): ' + ', '.join(missing), file=sys.stderr)
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
