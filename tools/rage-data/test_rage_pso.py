# SPDX-License-Identifier: GPL-3.0-or-later
"""Round-trip a synthetic PSO (built here from scratch, no game data) through rage_pso."""
import struct
import unittest

from rage_pso import Pso, Namer, joaat, to_plain


def sec(tag, body):
    return tag + struct.pack('>I', len(body) + 8) + body


def ptr(block, off=0):
    return struct.pack('<Q', block | (off << 20))


def build():
    root, child, en = joaat('Root'), joaat('Child'), joaat('Quality')
    # Root: f32 Scale @0, enum32 Level @4, atArray32<u32> Counts @8, ptr<Child> Kid @0x18
    recs = [
        (joaat('Scale'), 0, 0x21, 0, 0, 0),
        (joaat('Level'), 4, 0x62, 0, 0, en),
        (0x100, 0, 0x15, 0, 0, 0),
        (joaat('Counts'), 8, 0x5c, 0, 2, 0),
        (joaat('Kid'), 0x18, 0x07, 0, 0, 0),
    ]
    crecs = [(joaat('Name'), 0, 0x42, 0, 0, 0)]
    hdr = lambda h, size, n, al: struct.pack('<IIBBHI', h, 0, 0, al, 0, 0) + b'\xaa' * 8 + struct.pack('<IHH', size, 0, n)
    lsch = hdr(root, 0x20, len(recs), 3) + hdr(child, 8, len(crecs), 3)
    lsch += b''.join(struct.pack('<IIBBHI', *r) for r in recs + crecs)
    lenm = struct.pack('<II', en, 0) + b'\xee' * 8 + struct.pack('<II', 2, 0)
    lenm += struct.pack('<qII', 0, joaat('Low'), 0) + struct.pack('<qII', 1, joaat('High'), 0)
    # blocks: 1 Root, 2 u32[3], 3 Child, 4 chars
    b1 = struct.pack('<fi', 2.5, 1) + struct.pack('<II', 3, 3) + ptr(2) + ptr(3)
    b2 = struct.pack('<3I', 7, 8, 9)
    b3 = ptr(4)
    b4 = b'hello\0'
    blocks = [(root, b1), (0x15, b2), (child, b3), (0x10, b4)]
    tab = b''.join(struct.pack('<II', h, len(b)) + b'\xaa' * 8 for h, b in blocks) + b'p' * 8
    body, pos = tab, 8 + len(tab)
    for _, b in blocks:
        pad = (-pos) % 16
        body += b'\0' * pad + b
        pos += pad + len(b)
    lrsc = b'0DRPz\0\0\0' + b'\0' * 8 + ptr(1) + b'\0' * 0x38
    return sec(b'PSIN', body) + sec(b'LSCH', lsch) + sec(b'LENM', lenm) + sec(b'LRSC', lrsc) + sec(b'CHKS', b'\0' * 12)


class T(unittest.TestCase):
    def test_decode(self):
        p = Pso(build())
        names = {joaat(n): n for n in ('Root', 'Child', 'Scale', 'Level', 'Counts', 'Kid', 'Name', 'Low', 'High', 'Quality')}
        tree = to_plain(p.root(), Namer(names, p.enums))
        self.assertEqual(p.issues, [])
        self.assertEqual(tree['@type'], 'Root')
        self.assertEqual(tree['Scale'], 2.5)
        self.assertEqual(tree['Level'], 'High')
        self.assertEqual(tree['Counts'], [7, 8, 9])
        self.assertEqual(tree['Kid'], {'@type': 'Child', 'Name': 'hello'})


if __name__ == '__main__':
    unittest.main()
