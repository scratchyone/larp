#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Carve zlib streams out of a RAGE archive the user owns and rebuild files split into 64 KiB chunks.

Only reads data that is stored as ordinary zlib in the archive; it does not touch the archive's
encrypted table of contents and does not decrypt anything. Streams are written in archive order
with an index CSV (archive_offset, compressed_len, inflated_len, file).

Large files are stored as consecutive zlib streams of 0x10000-multiple inflated size, each 16-byte
aligned; a stream is appended to the previous one when the previous inflated size is such a multiple
and the gap is < 16 bytes. For PSO (PSIN) files the section chain is checked afterwards.

  rpf_carve.py ARCHIVE OUTDIR [--only-magic PSIN]
"""
import argparse
import csv
import os
import re
import struct
import sys
import zlib

HEADER = re.compile(rb'\x78[\xda\x9c\x01\x5e]')


def streams(data):
    i, n, mv = 0, len(data), memoryview(data)
    while True:
        m = HEADER.search(data, i)
        if not m:
            return
        j = m.start()
        d, parts, k, bad = zlib.decompressobj(), [], j, False
        try:
            while not d.eof and k < n:
                parts.append(d.decompress(mv[k:k + 0x40000]))
                k += 0x40000
        except zlib.error:
            bad = True
        out = b''.join(parts)
        if bad or not d.eof or not out:
            i = j + 1
            continue
        clen = min(k, n) - j - len(d.unused_data)
        yield j, clen, out
        i = j + clen


def pso_complete(d):
    p = 0
    while p + 8 <= len(d):
        t, s = d[p:p + 4], struct.unpack('>I', d[p + 4:p + 8])[0]
        if s < 8 or p + s > len(d):
            return False
        p += s
        if t == b'CHKS':
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archive'); ap.add_argument('outdir')
    ap.add_argument('--only-magic', help='write only files starting with these bytes (e.g. PSIN)')
    a = ap.parse_args()
    data = open(a.archive, 'rb').read()
    os.makedirs(a.outdir, exist_ok=True)
    files, cur = [], None
    for off, clen, out in streams(data):
        if cur and cur['last_len'] % 0x10000 == 0 and off - cur['end'] < 16:
            cur['data'] += out
            cur.update(end=off + clen, last_len=len(out), clen=cur['clen'] + clen, parts=cur['parts'] + 1)
            continue
        cur = dict(off=off, end=off + clen, clen=clen, data=out, last_len=len(out), parts=1)
        files.append(cur)
    magic = a.only_magic.encode() if a.only_magic else None
    with open(os.path.join(a.outdir, 'index.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['archive_offset', 'compressed_len', 'inflated_len', 'parts', 'magic', 'complete', 'file'])
        for k, e in enumerate(files):
            d = e['data']
            if magic and not d.startswith(magic):
                continue
            name = '%06d_%08x.bin' % (k, e['off'])
            with open(os.path.join(a.outdir, name), 'wb') as o:
                o.write(d)
            comp = pso_complete(d) if d[:4] == b'PSIN' else ''
            w.writerow([e['off'], e['clen'], len(d), e['parts'], d[:4].hex(), comp, name])
    print('%d files' % len(files), file=sys.stderr)


if __name__ == '__main__':
    main()
