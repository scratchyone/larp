# SPDX-License-Identifier: GPL-3.0-or-later
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import rage_psc  # noqa: E402


def build_pe(data_blob, text_blob, relocs, data_rva=0x2000, text_rva=0x1000):
    """A minimal x64 PE with .text, .data and a base-relocation directory."""
    base = 0x140000000
    reloc_rva = 0x4000
    pages = {}
    for r in relocs:
        pages.setdefault(r & ~0xFFF, []).append(r & 0xFFF)
    rel = b""
    for page, offs in sorted(pages.items()):
        ents = b"".join(struct.pack("<H", 0xA000 | o) for o in offs)
        if len(ents) % 4:
            ents += b"\0\0"
        rel += struct.pack("<II", page, 8 + len(ents)) + ents
    secs = [(".text", text_rva, text_blob), (".data", data_rva, data_blob), (".reloc", reloc_rva, rel)]
    hdr = bytearray(0x400)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, 0x80)
    hdr[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HH", hdr, 0x84, 0x8664, len(secs))
    struct.pack_into("<H", hdr, 0x94, 0xF0)
    opt = 0x98
    struct.pack_into("<H", hdr, opt, 0x20B)
    struct.pack_into("<Q", hdr, opt + 24, base)
    struct.pack_into("<I", hdr, opt + 108, 16)
    struct.pack_into("<II", hdr, opt + 112 + 8 * 5, reloc_rva, len(rel))
    raw = 0x400
    body = b""
    for i, (name, va, blob) in enumerate(secs):
        s = opt + 0xF0 + 40 * i
        hdr[s:s + 8] = name.encode().ljust(8, b"\0")
        size = (len(blob) + 0x1FF) & ~0x1FF
        struct.pack_into("<IIII", hdr, s + 8, len(blob), va, size, raw + len(body))
        body += blob.ljust(size, b"\0")
    return bytes(hdr) + body, base


class Synthetic(unittest.TestCase):
    def test_joaat_is_case_sensitive(self):
        self.assertNotEqual(rage_psc.joaat("Alpha"), rage_psc.joaat("alpha"))
        self.assertEqual(rage_psc.joaat(""), 0)

    def test_decodes_a_synthetic_record(self):
        data_rva, text_rva = 0x2000, 0x1000
        base = 0x140000000
        d = bytearray(0x400)
        # member table blob at P = 0x100: count 2, member records at P+0x18+off
        P = 0x100
        d[P + 1:P + 3] = struct.pack("<H", 2)
        d[P + 3:P + 7] = struct.pack("<HH", 0x10, 0x3C)
        m1 = P + 0x18 + 0x10
        struct.pack_into("<IBBHHH", d, m1, rage_psc.joaat("Speed"), 7, 0, 1, 0xFFFF, 0)
        struct.pack_into("<d", d, m1 + 0xC, 2.5)
        m2 = P + 0x18 + 0x3C
        struct.pack_into("<IBBHHH", d, m2, rage_psc.joaat("Count"), 5, 0, 1, 0xFFFF, 0)
        struct.pack_into("<d", d, m2 + 0xC, 7.0)
        # struct record at 0x200
        R = 0x200
        struct.pack_into("<QQIIH", d, R, 0, base + data_rva + P, rage_psc.joaat("Thing"), 8, 2 << 7)
        struct.pack_into("<II", d, R + 0x1A, 0, 4)
        # text: getter = lea rcx,[rip+R]; call reg; ret ; reg: ret
        t = bytearray(0x40)
        lea_at = 0
        t[lea_at:lea_at + 3] = b"\x48\x8d\x0d"
        struct.pack_into("<i", t, lea_at + 3, (data_rva + R) - (text_rva + lea_at + 7))
        call_at = 7
        reg_at = 0x20
        t[call_at] = 0xE8
        struct.pack_into("<i", t, call_at + 1, (text_rva + reg_at) - (text_rva + call_at + 5))
        t[call_at + 5] = 0xC3
        t[reg_at] = 0xC3
        img, _ = build_pe(bytes(d), bytes(t), [data_rva + R + 8])
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(img)
        try:
            pe = rage_psc.PE(f.name)
            sch = rage_psc.Schema(pe)
            self.assertEqual(sch.reg, text_rva + reg_at)
            st = sch.structs[data_rva + R]
            self.assertEqual(st["hash"], rage_psc.joaat("Thing"))
            self.assertEqual(st["size"], 8)
            self.assertEqual(st["align"], 4)
            self.assertEqual([m["offset"] for m in st["members"]], [0, 4])
            self.assertEqual([m["type"] for m in st["members"]], [7, 5])
            self.assertEqual([m["init"] for m in st["members"]], [2.5, 7.0])
        finally:
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
