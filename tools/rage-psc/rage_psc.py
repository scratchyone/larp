#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decode the RAGE parser (reflection) schema compiled into a title executable.

Everything is read from the user's own files at run time: the executable gives
the struct/member/enum layout (as name hashes), and names come only from
dictionaries built from files the user points at (their own data files and the
executable's own strings). Nothing title-specific is stored in this file.

Layout (x64 PE, as decoded by this tool and checked across every record):

  struct record R (8-aligned, in .data), passed in rcx to the registration
  function by each struct's lazy getter:
    +0x00 u64   runtime parStructure* (0 in the file)
    +0x08 u64   P, pointer to the member table blob (relocated)
    +0x10 u32   name hash (joaat, case-sensitive, '::' written '__')
    +0x14 u32   size of the C++ object
    +0x18 u16   flags; (flags >> 7) & 7 is log2 of the alignment
    +0x1a u32[] offset of each member in the object
  member table at P (packed):
    +0x01 u16   member count N
    +0x03 u16[N] offset of each member record, relative to P + 0x18
  member record M (packed):
    +0x00 u32   name hash
    +0x04 u8    type, +0x05 u8 subtype, +0x06 u16 flags, +0x08 u16, +0x0a u16
    +0x0c ...   type data: f64 init value for scalar types; for struct
                members a parStructure* slot written at run time by the
                parent's getter (`call child_getter; mov [rip+M+0xc], rax`);
                for arrays u32 element size at +0x0c and a pointer at +0x18
                to (element record - 0x18); for enums/bitsets a pointer at
                +0x14 to a block whose first u64 points at
                {u32 hash, i64 value} entries ending with hash 0; for maps
                pointers to the key and value records at +0x1c and +0x24.
"""

import argparse
import bisect
import csv
import json
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

TYPE_NAMES = {
    0: "bool", 1: "s8", 2: "u8", 3: "s16", 4: "u16", 5: "s32", 6: "u32", 7: "float",
    8: "vector2", 9: "vector3", 10: "vector4", 11: "string", 12: "struct", 13: "array",
    14: "enum", 15: "bitset", 16: "map", 17: "matrix34", 18: "matrix44", 19: "Vec2V",
    20: "Vec3V", 21: "Vec4V", 22: "Mat33V", 23: "Mat34V", 24: "Mat44V", 25: "ScalarV",
    26: "BoolV", 27: "VecBoolV", 28: "ptrdiff", 29: "size_t", 30: "float16", 31: "s64",
    32: "u64", 33: "double", 34: "guid",
}
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SCALAR = {0, 1, 2, 3, 4, 5, 6, 7, 28, 29, 30, 31, 32, 33}


def joaat(s):
    h = 0
    for c in s.encode("latin1", "replace") if isinstance(s, str) else s:
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    return (h + (h << 15)) & 0xFFFFFFFF


class PE:
    def __init__(self, path):
        self.buf = open(path, "rb").read()
        b = self.buf
        e = struct.unpack_from("<I", b, 0x3C)[0]
        nsec = struct.unpack_from("<H", b, e + 6)[0]
        optsz = struct.unpack_from("<H", b, e + 20)[0]
        opt = e + 24
        self.base = struct.unpack_from("<Q", b, opt + 24)[0]
        ndirs = struct.unpack_from("<I", b, opt + 108)[0]
        dirs = [struct.unpack_from("<II", b, opt + 112 + 8 * i) for i in range(ndirs)]
        self.sections = []
        for i in range(nsec):
            s = e + 24 + optsz + 40 * i
            name = b[s:s + 8].rstrip(b"\0").decode("latin1")
            vsz, va, rsz, rptr = struct.unpack_from("<IIII", b, s + 8)
            ch = struct.unpack_from("<I", b, s + 36)[0]
            self.sections.append((name, va, vsz, rptr, rsz, ch))
        self.relocs = []
        if len(dirs) > 5 and dirs[5][0]:
            rva, size = dirs[5]
            o, end = self.r2o(rva), self.r2o(rva) + size
            while o < end:
                page, bsz = struct.unpack_from("<II", b, o)
                if bsz < 8:
                    break
                for j in range((bsz - 8) // 2):
                    ent = struct.unpack_from("<H", b, o + 8 + 2 * j)[0]
                    if ent >> 12 == 10:
                        self.relocs.append(page + (ent & 0xFFF))
                o += bsz
        self.relocs.sort()
        self.relocset = set(self.relocs)

    def r2o(self, rva):
        for _, va, vsz, rptr, rsz, _ in self.sections:
            if va <= rva < va + rsz:
                return rva - va + rptr
        return None

    def section(self, name):
        return next(s for s in self.sections if s[0] == name)

    def u8(self, a): return self.buf[self.r2o(a)]
    def u16(self, a): return struct.unpack_from("<H", self.buf, self.r2o(a))[0]
    def u32(self, a): return struct.unpack_from("<I", self.buf, self.r2o(a))[0]
    def i32(self, a): return struct.unpack_from("<i", self.buf, self.r2o(a))[0]
    def f64(self, a): return struct.unpack_from("<d", self.buf, self.r2o(a))[0]
    def ptr(self, a):
        """RVA a relocated pointer at a points to, or None if a holds no pointer."""
        if a not in self.relocset:
            return None
        return struct.unpack_from("<Q", self.buf, self.r2o(a))[0] - self.base


def text_bytes(pe):
    name, va, vsz, rptr, rsz, _ = pe.section(".text")
    return va, pe.buf[rptr:rptr + min(vsz, rsz)]


def find_records(pe):
    """Find the registration function and every struct record passed to it."""
    tva, tx = text_bytes(pe)
    data_ranges = [(s[1], s[1] + s[4]) for s in pe.sections if s[0] == ".data"]

    def in_data(r):
        return any(lo <= r < hi for lo, hi in data_ranges)

    lea_rcx = {}
    for m in re.finditer(rb"\x48\x8d\x0d", tx):
        i = m.start()
        tgt = tva + i + 7 + struct.unpack_from("<i", tx, i + 3)[0]
        if tgt % 8 == 0 and in_data(tgt) and (tgt + 8) in pe.relocset:
            lea_rcx[i] = tgt
    leas = sorted(lea_rcx)
    score = Counter()
    sites = defaultdict(list)
    for m in re.finditer(rb"[\xe8\xe9]", tx):
        i = m.start()
        if i + 5 > len(tx):
            break
        k = bisect.bisect_left(leas, i) - 1
        if k < 0 or i - leas[k] > 48 or i - leas[k] < 7:
            continue
        tgt = tva + i + 5 + struct.unpack_from("<i", tx, i + 1)[0]
        rec = lea_rcx[leas[k]]
        p = pe.ptr(rec + 8)
        if p is None or pe.u32(rec + 0x10) == 0:
            continue
        score[tgt] += 1
        sites[tgt].append(rec)
    reg, n = score.most_common(1)[0]
    return reg, sorted(set(sites[reg]))


class Schema:
    def __init__(self, pe):
        self.pe = pe
        self.reg, self.recs = find_records(pe)
        self.recset = set(self.recs)
        self.structs = {}
        self.unreadable = []
        for r in self.recs:
            try:
                self.structs[r] = self.read_struct(r)
            except (TypeError, struct.error):
                self.unreadable.append(r)
        self.resolve_struct_members()
        self.resolve_bases()

    def read_struct(self, r):
        pe = self.pe
        P = pe.ptr(r + 8)
        if P is None or pe.r2o(P) is None:
            raise TypeError("member table not in the file (built at run time)")
        n = pe.u16(P + 1)
        st = dict(rec=r, hash=pe.u32(r + 0x10), size=pe.u32(r + 0x14),
                  align=1 << ((pe.u16(r + 0x18) >> 7) & 7), flags=pe.u16(r + 0x18), members=[])
        for i in range(n):
            mrec = P + 0x18 + pe.u16(P + 3 + 2 * i)
            mem = self.read_member(mrec)
            mem["offset"] = pe.u32(r + 0x1A + 4 * i)
            st["members"].append(mem)
        return st

    def read_member(self, a, depth=0):
        pe = self.pe
        t = pe.u8(a + 4)
        m = dict(addr=a, hash=pe.u32(a), type=t, subtype=pe.u8(a + 5),
                 flags=pe.u16(a + 6), extra=pe.u16(a + 0xA))
        if t in SCALAR:
            m["init"] = pe.f64(a + 0xC)
        elif t == 11:
            m["length"] = pe.u16(a + 0xA)
        elif t == 13 and depth < 4:
            m["elem_size"] = pe.u32(a + 0xC)
            m["count"] = pe.u32(a + 0x10)
            e = pe.ptr(a + 0x18)
            if e is not None and pe.r2o(e + 0x18) is not None:
                m["elem"] = self.read_member(e + 0x18, depth + 1)
        elif t in (14, 15):
            if t == 15:
                m["bits"] = pe.u32(a + 0xC)
            blk = pe.ptr(a + 0x14)
            if blk is not None and pe.r2o(blk) is not None:
                vals = pe.ptr(blk)
                if vals is not None and pe.r2o(vals) is not None:
                    m["values"] = self.read_enum(vals)
        elif t == 16 and depth < 4:
            for key, off in (("key", 0x1C), ("value", 0x24)):
                p = pe.ptr(a + off)
                if p is not None and pe.r2o(p) is not None:
                    m[key] = self.read_member(p, depth + 1)
        return m

    def read_enum(self, a):
        out = []
        o = self.pe.r2o(a)
        for i in range(4096):
            h, v = struct.unpack_from("<Iq", self.pe.buf, o + 12 * i)
            if h == 0:
                break
            out.append((h, v))
        return out

    def resolve_struct_members(self):
        """Struct-typed members get their type at run time: the parent's getter
        calls the child's getter and stores the result at member+0xc. Read
        those stores and map each child getter to the record it registers."""
        pe = self.pe
        tva, tx = text_bytes(pe)
        want = {}
        for st in self.structs.values():
            for m in self.iter_members(st):
                if m["type"] == 12:
                    want[m["addr"] + 0xC] = m
        getter_rec = self.getter_rec
        for mm in re.finditer(rb"[\x48\x4c]\x89[\x05\x0d\x15\x1d\x25\x2d\x35\x3d]", tx):
            j = mm.start()
            tgt = tva + j + 7 + struct.unpack_from("<i", tx, j + 3)[0]
            m = want.get(tgt)
            if m is None:
                continue
            for back in range(5, 16):
                c = j - back
                if tx[c] == 0xE8:
                    g = tva + c + 5 + struct.unpack_from("<i", tx, c + 1)[0]
                    r = getter_rec(g)
                    if r is not None:
                        m["struct_rec"] = r
                        break

    def getter_rec(self, g, depth=0):
        """The record a struct getter registers (following jump thunks)."""
        cache = self.__dict__.setdefault("_getter_cache", {})
        if g in cache:
            return cache[g]
        if "_text" not in self.__dict__:
            self._text = text_bytes(self.pe)
        tva, tx = self._text
        res = None
        o = g - tva
        if 0 <= o < len(tx) - 5:
            if tx[o] == 0xE9 and depth < 4:
                res = self.getter_rec(g + 5 + struct.unpack_from("<i", tx, o + 1)[0], depth + 1)
            else:
                for mm in re.finditer(rb"[\x48\x4c][\x8b\x8d][\x05\x0d\x15\x1d\x25\x2d\x35\x3d]", tx[o:o + 48]):
                    j = o + mm.start()
                    tgt = tva + j + 7 + struct.unpack_from("<i", tx, j + 3)[0]
                    if tgt in self.recset:
                        res = tgt
                        break
        cache[g] = res
        return res

    def resolve_bases(self):
        """A getter registers its record, then calls the base class's getter
        and hands the result to a set-base function: `call base_getter;
        mov rcx, <this structure>; mov rdx, rax; call set_base`. The set-base
        function is the most common such target; the owner of each call is
        the record registered last before it in the same getter."""
        pe = self.pe
        tva, tx = text_bytes(pe)
        site = []
        for m in re.finditer(rb"\xe8", tx):
            i = m.start()
            if i + 5 <= len(tx) and tva + i + 5 + struct.unpack_from("<i", tx, i + 1)[0] == self.reg:
                site.append(i)
        site.sort()
        owner = {}
        for i in site:
            for back in range(7, 49):
                if tx[i - back:i - back + 3] == b"\x48\x8d\x0d":
                    owner[i] = tva + i - back + 7 + struct.unpack_from("<i", tx, i - back + 3)[0]
                    break
        pat = re.compile(rb"\xe8(.{4})((?:[\x48\x49\x4c\x4d]\x89[\xc0-\xff]){1,3})\xe8(.{4})", re.S)
        cands = []
        for m in pat.finditer(tx):
            if b"\x48\x89\xc2" not in m.group(2) and b"\x49\x89\xc2" not in m.group(2):
                continue
            j = m.start()
            g = tva + j + 5 + struct.unpack_from("<i", m.group(1))[0]
            sb = tva + m.end(3) + struct.unpack_from("<i", m.group(3))[0]
            k = bisect.bisect_right(site, j) - 1
            if k < 0 or j - site[k] > 0x4000 or site[k] not in owner:
                continue
            cands.append((sb, owner[site[k]], g))
        if not cands:
            return
        self.set_base = Counter(c[0] for c in cands).most_common(1)[0][0]
        for sb, rec, g in cands:
            if sb != self.set_base or rec not in self.structs:
                continue
            b = self.getter_rec(g)
            st, bs = self.structs[rec], self.structs.get(b)
            if bs is None or b == rec:
                continue
            own = min([m["offset"] for m in st["members"]] or [st["size"]])
            bend = max([m["offset"] for m in bs["members"]] or [-1])
            if bs["size"] <= st["size"] and bend < own:
                st["base_rec"] = b

    def all_members(self, st, depth=0):
        """Members of st including those of its base classes."""
        b = self.structs.get(st.get("base_rec"))
        own = list(st["members"])
        return (self.all_members(b, depth + 1) if b is not None and depth < 16 else []) + own

    @staticmethod
    def iter_members(st):
        def walk(m):
            yield m
            for k in ("elem", "key", "value"):
                if k in m:
                    yield from walk(m[k])
        for m in st["members"]:
            yield from walk(m)


def tokens_from_text(text, out):
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_:.]*", text):
        out.add(w)
        if "::" in w:
            out.add(w.replace("::", "__"))
        for p in re.split(r"[:.]+", w):
            if p:
                out.add(p)
        for p in w.split("__"):
            if p:
                out.add(p)


def build_dictionary(paths, pe, extra_lists=()):
    toks = set()
    for p in paths:
        files = [p] if os.path.isfile(p) else [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs]
        for f in files:
            with open(f, "rb") as fh:
                while True:
                    chunk = fh.read(64 << 20)
                    if not chunk:
                        break
                    for s in re.findall(rb"[\x20-\x7e]{3,}", chunk):
                        tokens_from_text(s.decode("latin1"), toks)
    for s in re.findall(rb"[\x20-\x7e]{3,}", pe.buf):
        tokens_from_text(s.decode("latin1"), toks)
    for p in extra_lists:
        for line in open(p, encoding="utf-8", errors="replace"):
            line = line.strip()
            if IDENT.match(line) and len(line) <= 96:
                toks.add(line)
    names = {}
    for w in toks:
        if not IDENT.match(w) or len(w) > 96:
            continue
        variants = ["rage__" + w, (w[0].lower() if w[0].isupper() else w[0].upper()) + w[1:]]
        if "_" in w.strip("_") and "__" not in w:
            parts = [p for p in w.lower().split("_") if p]
            variants.append(parts[0] + "".join(p.capitalize() for p in parts[1:]))
            variants.append("".join(p.capitalize() for p in parts))
        for v in variants:
            names.setdefault(joaat(v), v)
    for w in toks:
        if IDENT.match(w) and len(w) <= 96:
            names[joaat(w)] = w  # names seen verbatim win over derived variants
    return names


def overlay_xml(paths, schema, name_of):
    """Walk XML files whose root element names a struct, map each element
    to (struct, member) and record the values found."""
    by_hash = {}
    for st in schema.structs.values():
        by_hash.setdefault(st["hash"], st)
    found = []

    def leaf_value(el):
        if el.attrib.get("value") is not None:
            return el.attrib["value"]
        if el.text and el.text.strip() and len(el) == 0:
            return el.text.strip()
        if {"x", "y"} <= set(el.attrib):
            return ",".join(el.attrib[k] for k in ("x", "y", "z", "w") if k in el.attrib)
        return None

    def walk(el, st, path, src):
        mems = {m["hash"]: m for m in schema.all_members(st)}
        for ch in el:
            if not isinstance(ch.tag, str):
                continue
            m = mems.get(joaat(ch.tag))
            if m is None:
                continue
            p = path + [ch.tag]
            sub = m
            if m["type"] == 12:
                cst = by_hash.get(joaat(ch.attrib["type"])) if "type" in ch.attrib else schema.structs.get(m.get("struct_rec"))
                if cst:
                    walk(ch, cst, p, src)
                continue
            if m["type"] == 13:
                e = m.get("elem")
                if e and e["type"] == 12:
                    cst = schema.structs.get(e.get("struct_rec"))
                    for i, item in enumerate(ch):
                        ist = by_hash.get(joaat(item.attrib["type"])) if "type" in item.attrib else cst
                        if ist:
                            walk(item, ist, p + ["%d" % i], src)
                    continue
                v = (ch.text or "").strip()
                found.append((st, sub, p, v[:200], src))
                continue
            v = leaf_value(ch)
            if v is not None:
                found.append((st, sub, p, v, src))

    for p in paths:
        files = [p] if os.path.isfile(p) else sorted(os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs)
        for f in files:
            raw = open(f, "rb").read()
            if b"<" not in raw[:4096]:
                continue
            txt = raw.decode("utf-8", "replace").lstrip("\ufeff")
            try:
                root = ET.fromstring(txt)
            except ET.ParseError:
                continue
            st = by_hash.get(joaat(root.tag))
            if st:
                walk(root, st, [root.tag], os.path.basename(f))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exe")
    ap.add_argument("--names", nargs="*", default=[], help="files or directories to harvest names from")
    ap.add_argument("--name-list", nargs="*", default=[], help="extra newline-separated candidate names")
    ap.add_argument("--xml", nargs="*", default=[], help="XML files or directories to overlay on the schema")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pe = PE(a.exe)
    sch = Schema(pe)
    names = build_dictionary(a.names, pe, a.name_list)
    nm = lambda h: names.get(h, "0x%08x" % h)

    def mem_json(m):
        j = dict(name=nm(m["hash"]), hash="0x%08x" % m["hash"], type=TYPE_NAMES.get(m["type"], "t%d" % m["type"]),
                 subtype=m["subtype"])
        for k in ("offset", "init", "length", "elem_size", "count", "bits"):
            if k in m:
                j[k] = m[k]
        if "values" in m:
            j["values"] = [[nm(h), v] for h, v in m["values"]]
        if "struct_rec" in m and m["struct_rec"] in sch.structs:
            j["struct"] = nm(sch.structs[m["struct_rec"]]["hash"])
        for k in ("elem", "key", "value"):
            if k in m:
                j[k] = mem_json(m[k])
        return j

    out = []
    for r, st in sorted(sch.structs.items()):
        j = dict(rva="0x%x" % r, name=nm(st["hash"]), hash="0x%08x" % st["hash"], size=st["size"],
                 align=st["align"], members=[mem_json(m) for m in st["members"]])
        if st.get("base_rec") in sch.structs:
            j["base"] = nm(sch.structs[st["base_rec"]]["hash"])
        out.append(j)
    json.dump(dict(registration_rva="0x%x" % sch.reg, set_base_rva="0x%x" % getattr(sch, "set_base", 0), structs=out,
                   unreadable=["0x%x" % r for r in sch.unreadable]), open(os.path.join(a.out, "schema.json"), "w"), indent=1)

    with open(os.path.join(a.out, "members.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["struct", "struct_hash", "struct_size", "struct_base", "member", "member_hash", "offset", "type", "subtype",
                    "init", "detail"])
        for st in out:
            for m in st["members"]:
                det = ""
                if "values" in m:
                    det = " ".join("%s=%d" % (n, v) for n, v in m["values"])
                elif "struct" in m:
                    det = m["struct"]
                elif "elem" in m:
                    e = m["elem"]
                    det = "of %s%s" % (e["type"], (" " + e["struct"]) if "struct" in e else "")
                w.writerow([st["name"], st["hash"], st["size"], st.get("base", ""), m["name"], m["hash"], m["offset"], m["type"],
                            m["subtype"], m.get("init", ""), det])

    if a.xml:
        found = overlay_xml(a.xml, sch, nm)
        with open(os.path.join(a.out, "overrides.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "path", "struct", "member", "type", "init", "value"])
            for st, m, p, v, src in found:
                w.writerow([src, "/".join(p), nm(st["hash"]), nm(m["hash"]), TYPE_NAMES.get(m["type"], m["type"]),
                            m.get("init", ""), v])

    nmem = sum(1 for st in sch.structs.values() for m in st["members"])
    named_mem = sum(1 for st in sch.structs.values() for m in st["members"] if m["hash"] in names)
    smem = [m for st in sch.structs.values() for m in sch.iter_members(st) if m["type"] == 12]
    stats = dict(records=len(sch.recs), decoded=len(sch.structs), unreadable=len(sch.unreadable),
                 structs_named=sum(1 for st in sch.structs.values() if st["hash"] in names),
                 members=nmem, members_named=named_mem,
                 structs_with_base=sum(1 for st in sch.structs.values() if "base_rec" in st),
                 struct_members=len(smem), struct_members_typed=sum(1 for m in smem if "struct_rec" in m),
                 dictionary=len(names))
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
