#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a hash->name list for RAGE metadata from the user's OWN files.

Names in PSO schemas (and in the exe's parser tables) are stored only as case-sensitive Jenkins
one-at-a-time hashes. This tool harvests identifier-like strings from whatever files you point it at
(the game exe, carved XML/text metas, RBF files, word lists you own), adds a few spelling variants,
hashes them and keeps only the names whose hash occurs in the target PSO files.

  hashnames.py --pso DIR_OR_FILES... --from FILES... [--wordlist FILE...] -o names.tsv

Output: 'hexhash<TAB>name' lines, usable with rage_pso.py --names. Nothing is bundled here.
"""
import argparse
import os
import re
import sys

from rage_pso import Pso, joaat

IDENT = re.compile(rb'[A-Za-z_][A-Za-z0-9_]{1,95}')
NSIDENT = re.compile(rb'[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+')


def iter_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, fs in os.walk(p):
                for f in sorted(fs):
                    yield os.path.join(root, f)
        else:
            yield p


def targets(paths):
    t, kinds = set(), {}
    for f in iter_files(paths):
        try:
            p = Pso(open(f, 'rb').read())
        except Exception:
            continue
        for S in p.structs.values():
            t.add(S['hash']); kinds.setdefault(S['hash'], 'struct')
            for m in S['members']:
                t.add(m['hash']); kinds.setdefault(m['hash'], 'member')
        for E in p.enums.values():
            t.add(E['hash']); kinds.setdefault(E['hash'], 'enum')
            for h in E['values'].values():
                t.add(h); kinds.setdefault(h, 'enumvalue')
    return t, kinds


def variants(w):
    yield w
    if '::' in w:
        yield w.replace('::', '__')
    if w.startswith('m_'):
        yield w[2:]
    else:
        yield 'm_' + w
    if w[:1].isalpha():
        yield w[0].upper() + w[1:]
        yield w[0].lower() + w[1:]
    if not w.startswith('rage__'):
        yield 'rage__' + w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pso', nargs='+', required=True, help='PSO files or directories (hash targets)')
    ap.add_argument('--from', dest='src', nargs='+', default=[], help='files to harvest identifiers from')
    ap.add_argument('--wordlist', nargs='*', default=[], help='plain name lists (one per line)')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    tgt, kinds = targets(a.pso)
    print('%d target hashes' % len(tgt), file=sys.stderr)
    found = {}
    def offer(w):
        for v in variants(w):
            h = joaat(v)
            if h in tgt and h not in found:
                found[h] = v
    for f in iter_files(a.src):
        data = open(f, 'rb').read()
        words = set(IDENT.findall(data)) | set(NSIDENT.findall(data))
        for w in words:
            offer(w.decode('latin1'))
    for f in a.wordlist:
        for line in open(f, encoding='latin1'):
            w = line.strip()
            if w:
                offer(w)
    with open(a.out, 'w') as o:
        for h in sorted(found):
            o.write('%08x\t%s\n' % (h, found[h]))
    by = {}
    for h in found:
        by[kinds[h]] = by.get(kinds[h], 0) + 1
    tot = {}
    for h in tgt:
        tot[kinds[h]] = tot.get(kinds[h], 0) + 1
    for k in sorted(tot):
        print('%-10s %6d / %6d named' % (k, by.get(k, 0), tot[k]), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
