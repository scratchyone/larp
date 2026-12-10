# /// script
# requires-python = ">=3.10"
# dependencies = ["pefile>=2023.2.7", "capstone>=5.0.1", "numpy>=1.26"]
# ///
"""Find and classify every reader of the title's frame counters (1.0.2.1).

The title's timer (+0x22264d0) gives each time set a millisecond count, a frame
count (the u32 after it) and a step. HOME-2909's time-step fix makes the step
real at any frame rate, but code that counts *frames* never reads the step:
leonida counts about 690 readers of the game time set's frame count
(+0xabbef44). This script finds every RIP-relative access to the frame
counter(s), follows the loaded value through the rest of its function, and
sorts each site into a class that says whether it must stay per frame, should
follow wall time, or does not matter:

    uv run tools/frame-count-audit/frame_readers.py game_scarlett_master.exe

Outputs (``--out``, default ``frame-readers-out``): ``sites.csv`` (one row a
site, with its disassembly), ``summary.json`` / ``summary.md`` (counts by class
and verdict, the time-set window's fields, stamp families) and
``scale_candidates.json`` (timeout immediates in ``larp_game::hooks::
FrameCount``'s shape, each with its opcode bytes, for review before any goes
into larp).

It never writes to the executable, and refuses a build whose bytes at the
known 1.0.2.1 sites differ (``--any-build`` to look anyway).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import capstone as cs
import numpy as np
from capstone import x86

# The game time set (leonida 34d47268): ms count, then the frame count.
GAME_TIME = 0xABBEF40
FRAME_COUNT = 0xABBEF44
# The time sets' neighbourhood scanned for kin (other sets, steps).
WINDOW = (0xABBEE00, 0xABBF200)
# The timer that writes them once a frame, and its step function.
TIMER = 0x22264D0
STEP_FN = 0x2226040

# Bytes the 1.0.2.1 retail executable holds (larp's and leonida's/El1xr's
# checked sites): the build check. rva -> hex.
KNOWN_1021 = {
    0x222605A: "C5FA1025E2376204",  # vmovss xmm4, [nominal] (time sets' floor)
    0x2226854: "C5FA100DE82F6204",  # vmovss xmm1, [nominal] (camera's floor)
    0x6847660: "8988083D",  # the timer's minimum step in the file, 1/30
    0x3EAF5D0: "8B05D68EA405",  # mov eax, [frame_us] (rate the scripts are told)
    0x25E196F: "3DF5010000",  # cmp eax, 501
    0x5902955: "81F92C010000",  # cmp ecx, 300
    0x31B2495: "83F85A",  # cmp eax, 90
    0x3CCB9D7: "83FA3B",  # cmp edx, 59
    0x558BFB6: "4183F83B",  # cmp r8d, 59
    0x2789334: "83F81F",  # cmp eax, 31
    0x4A71EEC: "83ED1E",  # sub ebp, 30
}

# Seconds-like timeouts start here: a count of at least half a second at 30.
LONG_FRAMES = 15

# Verdicts.
KEEP = "MUST_NOT_SCALE"
SCALE = "SHOULD_SCALE"
OK_NOW = "TIME_CORRECT"
HARMLESS = "HARMLESS"
REVIEW = "NEEDS_REVIEW"

# class -> (verdict, why)
CLASSES = {
    "writer": (HARMLESS, "the timer's own increment (or another writer)"),
    "parity_ring": (KEEP, "frame & mask / frame % n / table index: buffer parity, ring slot, jitter phase"),
    "dedup": (KEEP, "frame == stamp: once-a-frame guard"),
    "per_frame_since": (KEEP, "frame - stamp against 0..2: this frame / last frame"),
    "short_timeout": (KEEP, "frame - stamp against 3..14 frames: a settle/debounce window, per frame by design"),
    "long_timeout": (SCALE, "frame - stamp against >= 15 frames: seconds at 30 fps, half as long at 60"),
    "frames_x_const": (SCALE, "frames converted to float and scaled by a constant: a frame-paced blend or fade"),
    "frames_x_step": (OK_NOW, "frames times the time set's step: wall time once the step is measured (HOME-2909)"),
    "lookback_long": (SCALE, "frame - N look back of >= 15 frames"),
    "lookback_short": (KEEP, "frame - N look back of < 15 frames"),
    "shift": (KEEP, "frame >> k: every 2^k frames (a scheduler or a coarse phase)"),
    "seed": (KEEP, "frame mixed into a hash or a seed: temporal noise, must stay per frame"),
    "stamp": (HARMLESS, "the frame stored as a stamp: its meaning is the comparisons of the same field (see families)"),
    "absolute_compare": (REVIEW, "the frame count compared with an immediate (boot/one-shot guard, or a schedule)"),
    "ordering": (REVIEW, "frame compared with a stored frame for order (<, >): expiry against a precomputed deadline?"),
    "deadline": (SCALE, "frame + N stored or compared: a deadline N frames ahead"),
    "call_arg": (REVIEW, "passed to a call: see the callee"),
    "returned": (REVIEW, "returned to the caller: a getter (its callers are audited as getter_call sites)"),
    "address": (REVIEW, "the counter's address taken (read through a pointer or passed on)"),
    "unknown": (REVIEW, "not followed to a use the script knows"),
}

GPR_FAMILY = {}
for fam, names in {
    "a": "rax eax ax al ah",
    "b": "rbx ebx bx bl bh",
    "c": "rcx ecx cx cl ch",
    "d": "rdx edx dx dl dh",
    "si": "rsi esi si sil",
    "di": "rdi edi di dil",
    "bp": "rbp ebp bp bpl",
    "sp": "rsp esp sp spl",
}.items():
    for n in names.split():
        GPR_FAMILY[n] = fam
for i in range(8, 16):
    for suf in ("", "d", "w", "b"):
        GPR_FAMILY[f"r{i}{suf}"] = f"r{i}"

ARG_REGS = ("c", "d", "r8", "r9")
JCC_EQ = {"je", "jne", "sete", "setne", "cmove", "cmovne"}


def family(name: str) -> str:
    if name.startswith(("xmm", "ymm", "zmm")):
        return "x" + name[3:]
    return GPR_FAMILY.get(name, name)


# --------------------------------------------------------------------------- image


@dataclass
class Section:
    name: str
    rva: int
    data: bytes
    vsize: int
    exec: bool


@dataclass
class Image:
    sections: list[Section]
    functions: np.ndarray  # (n, 2) begin, end rvas from .pdata, sorted
    sha256: str = ""

    def read(self, rva: int, n: int) -> bytes | None:
        for s in self.sections:
            if s.rva <= rva and rva + n <= s.rva + max(s.vsize, len(s.data)):
                off = rva - s.rva
                chunk = s.data[off : off + n]
                return chunk + b"\0" * (n - len(chunk))
        return None

    def function_at(self, rva: int) -> tuple[int, int] | None:
        f = self.functions
        if len(f) == 0:
            return None
        i = int(np.searchsorted(f[:, 0], rva, side="right")) - 1
        if i >= 0 and f[i, 0] <= rva < f[i, 1]:
            return int(f[i, 0]), int(f[i, 1])
        return None


def load(path: Path) -> Image:
    import pefile

    pe = pefile.PE(str(path), fast_load=True)
    sections = []
    for s in pe.sections:
        name = s.Name.rstrip(b"\0").decode(errors="replace")
        sections.append(
            Section(name, s.VirtualAddress, s.get_data(), s.Misc_VirtualSize, bool(s.Characteristics & 0x20000000))
        )
    exc = pe.OPTIONAL_HEADER.DATA_DIRECTORY[3]
    funcs = np.zeros((0, 2), dtype=np.int64)
    if exc.Size:
        raw = Image(sections, funcs).read(exc.VirtualAddress, exc.Size) or b""
        n = len(raw) // 12
        arr = np.frombuffer(raw[: n * 12], dtype="<u4").reshape(n, 3)[:, :2].astype(np.int64)
        funcs = arr[np.argsort(arr[:, 0])]
    img = Image(sections, funcs)
    img.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return img


def check_build(img: Image) -> list[str]:
    bad = []
    for rva, hexbytes in KNOWN_1021.items():
        want = bytes.fromhex(hexbytes)
        have = img.read(rva, len(want))
        if have != want:
            bad.append(f"+{rva:#x}: {have.hex() if have else 'unmapped'} != {hexbytes}")
    return bad


# --------------------------------------------------------------------------- reference scan


def rip_candidates(sec: Section, lo: int, hi: int) -> list[tuple[int, int, int]]:
    """Every (disp_rva, tail, ea) where a disp32 at disp_rva, followed by `tail`
    immediate bytes, would address [lo, hi) RIP-relatively."""
    out = []
    data = sec.data
    for phase in range(4):
        n = (len(data) - phase) // 4
        if n <= 0:
            continue
        disp = np.frombuffer(data, dtype="<i4", count=n, offset=phase).astype(np.int64)
        pos = np.arange(n, dtype=np.int64) * 4 + phase
        base = disp + pos + (sec.rva + 4)
        for tail in (0, 1, 2, 4):
            hit = np.nonzero((base + tail >= lo) & (base + tail < hi))[0]
            out += [(int(sec.rva + pos[h]), tail, int(base[h] + tail)) for h in hit]
    return sorted(set(out))


@dataclass
class Ref:
    rva: int  # instruction start
    size: int
    ea: int
    access: str  # read, write, rw, addr
    text: str
    raw: bytes
    in_pdata: bool


def decode_one(md: cs.Cs, img: Image, rva: int):
    code = img.read(rva, 16)
    if code is None:
        return None
    return next(md.disasm(code, rva, count=1), None)


def linear(md: cs.Cs, img: Image, begin: int, end: int):
    code = img.read(begin, end - begin) or b""
    return list(md.disasm(code, begin))


def confirm(md: cs.Cs, img: Image, cands, starts_cache: dict) -> list[Ref]:
    """Keep the candidates an instruction really holds: decoded from its
    function's start (.pdata) where there is one, else from the nearest
    plausible start before the displacement."""
    refs: dict[int, Ref] = {}
    for disp_rva, _tail, ea in cands:
        fn = img.function_at(disp_rva)
        insn = None
        if fn:
            if fn not in starts_cache:
                starts_cache[fn] = {i.address: i for i in linear(md, img, *fn)}
            by = starts_cache[fn]
            for k in range(2, 11):
                i = by.get(disp_rva - k)
                if i is not None and i.disp_offset == k:
                    insn = i
                    break
        else:
            for k in range(2, 11):
                i = decode_one(md, img, disp_rva - k)
                if i is not None and i.disp_offset == k and i.disp_size == 4:
                    insn = i
                    break
        if insn is None:
            continue
        mem = [o for o in insn.operands if o.type == x86.X86_OP_MEM and o.mem.base == x86.X86_REG_RIP]
        if not mem or insn.address + insn.size + mem[0].mem.disp != ea:
            continue
        acc = mem[0].access
        access = {1: "read", 2: "write", 3: "rw"}.get(acc, "read")
        if insn.mnemonic == "lea":
            access = "addr"
        refs[insn.address] = Ref(insn.address, insn.size, ea, access, f"{insn.mnemonic} {insn.op_str}", bytes(insn.bytes), fn is not None)
    return sorted(refs.values(), key=lambda r: r.rva)


# --------------------------------------------------------------------------- dataflow


@dataclass
class Site:
    rva: int
    function: int | None
    counter: int
    access: str
    insn: str
    klass: str = "unknown"
    verdict: str = REVIEW
    detail: str = ""
    frames: int | None = None  # the timeout / look-back count, if any
    imm_rva: int | None = None  # where that count's immediate lies
    imm_width: int | None = None
    opcode: str = ""  # the instruction's bytes before its immediate
    stamp_key: str = ""  # the memory operand a stamp lives in
    via: str = ""  # getter_call: the getter's rva
    context: list[str] = field(default_factory=list)


def mem_key(op, insn) -> str:
    m = op.mem
    base = insn.reg_name(m.base) if m.base else ""
    if m.base == x86.X86_REG_RIP:
        return f"[+{insn.address + insn.size + m.disp:#x}]"
    return f"[{family(base)}{m.disp:+#x}]" if base else f"[{m.disp:#x}]"


def read_f32(img: Image, rva: int) -> float | None:
    b = img.read(rva, 4)
    return struct.unpack("<f", b)[0] if b else None


MASKS = {(1 << k) - 1 for k in range(1, 17)}


def follow(img: Image, insns: list, start: int, tainted: set[str], counter_fields: set[int], elapsed: bool = False, limit: int = 64) -> dict:
    """Follows the registers in `tainted` (holding the frame count; `elapsed`:
    already a difference of two counts) forward from instruction index
    `start`, linearly to a `ret` or an unconditional `jmp`, and returns the
    uses seen, in order."""
    seen: dict = {"events": [], "context": []}
    plus = 0  # an offset added to the count (frame + N)
    float_regs: set[str] = set()
    last_cmp = None
    for j in range(start, min(start + limit, len(insns))):
        i = insns[j]
        seen["context"].append(f"{i.address:#x}: {i.mnemonic} {i.op_str}")
        mn = i.mnemonic
        ops = list(i.operands)

        def reg(o):
            return family(i.reg_name(o.reg)) if o.type == x86.X86_OP_REG else None

        read, written = i.regs_access()
        uses = {family(i.reg_name(r)) for r in (*read, *written)}
        if last_cmp and mn.startswith(("j", "set", "cmov")):
            seen["events"].append((last_cmp[0], last_cmp[1], mn))
            last_cmp = None
        if mn == "ret":
            if "a" in tainted:
                seen["events"].append(("returned", "", ""))
            break
        if not (uses & (tainted | float_regs)):
            if mn == "ret" or mn == "jmp":
                break
            continue
        dst = reg(ops[0]) if ops else None
        src = ops[1] if len(ops) > 1 else None
        if mn in ("mov", "movzx", "movsxd", "movsx") and src is not None:
            if ops[0].type == x86.X86_OP_MEM and reg(src) in tainted:
                kind = "deadline" if plus else ("elapsed" if elapsed else "")
                seen["events"].append(("store", mem_key(ops[0], i), kind))
                continue
            if src.type == x86.X86_OP_MEM and src.mem.index and family(i.reg_name(src.mem.index)) in tainted:
                seen["events"].append(("index", mem_key(src, i), ""))
                tainted.discard(dst)
                continue
            if dst and reg(src) in tainted:
                if dst in ARG_REGS:
                    seen.setdefault("args", set()).add(dst)
                tainted.add(dst)
                continue
            if dst in tainted:
                tainted.discard(dst)
                if not tainted and not float_regs:
                    break
            continue
        if mn == "lea" and dst and src is not None:
            m = src.mem
            if m.index and family(i.reg_name(m.index)) in tainted:
                seen["events"].append(("index", mem_key(src, i), ""))
                continue
            if m.base and family(i.reg_name(m.base)) in tainted:
                if m.disp < 0:
                    seen["events"].append(("lookback", -m.disp, ""))
                elif m.disp > 0:
                    plus = m.disp
                    seen["events"].append(("plus", m.disp, ""))
                tainted.add(dst)
                continue
        if mn in ("sub", "add") and src is not None:
            if dst in tainted and src.type == x86.X86_OP_IMM:
                v = src.imm if mn == "sub" else -src.imm
                if v > 0:
                    seen["events"].append(("lookback", v, ""))
                    seen.setdefault("lookback_imm", (i.address + i.imm_offset, i.imm_size, bytes(i.bytes[: i.imm_offset]).hex()))
                elif v < 0:
                    plus = -v
                    seen["events"].append(("plus", -v, ""))
                    seen.setdefault("plus_imm", (i.address + i.imm_offset, i.imm_size, bytes(i.bytes[: i.imm_offset]).hex()))
                continue
            if mn == "sub":
                elapsed = True
                other = src if dst in tainted else ops[0]
                key = mem_key(other, i) if other.type == x86.X86_OP_MEM else "reg"
                seen["events"].append(("elapsed", key, ""))
                if dst:
                    tainted.add(dst)
                continue
        if mn == "cmp" and src is not None:
            if src.type == x86.X86_OP_IMM:
                last_cmp = ("cmp_imm", (src.imm, elapsed, i.address + i.imm_offset, i.imm_size, bytes(i.bytes[: i.imm_offset]).hex()))
            elif ops[0].type == x86.X86_OP_MEM or src.type == x86.X86_OP_MEM:
                memop = ops[0] if ops[0].type == x86.X86_OP_MEM else src
                last_cmp = ("cmp_mem", (mem_key(memop, i), elapsed))
            else:
                last_cmp = ("cmp_mem", ("reg", elapsed))
            continue
        if mn in ("test", "and") and src is not None and src.type == x86.X86_OP_IMM and (src.imm & 0xFFFFFFFF) in MASKS:
            seen["events"].append(("mask", src.imm, ""))
            continue
        if mn in ("div", "idiv"):
            seen["events"].append(("modulo", "div", ""))
            continue
        if mn in ("imul", "mul") and any(o.type == x86.X86_OP_IMM for o in ops):
            imm = [o.imm for o in ops if o.type == x86.X86_OP_IMM][0] & 0xFFFFFFFF
            seen["events"].append(("modulo" if imm > 0x10000 else "multiply", hex(imm), ""))
            continue
        if mn in ("shr", "sar") and src is not None and src.type == x86.X86_OP_IMM:
            seen["events"].append(("shift", src.imm, ""))
            continue
        if mn in ("xor", "rol", "ror", "crc32") and src is not None and reg(src) != dst:
            seen["events"].append(("seed", mn, ""))
            continue
        if mn.startswith(("cvtsi2s", "vcvtsi2s", "vcvtusi2s")):
            float_regs.add(family(i.reg_name(ops[0].reg)))
            continue
        if mn.lstrip("v").startswith(("muls", "divs", "mulp", "divp")) and float_regs & uses:
            mems = [o for o in ops if o.type == x86.X86_OP_MEM]
            if mems and mems[0].mem.base == x86.X86_REG_RIP:
                ea = i.address + i.size + mems[0].mem.disp
                if ea in counter_fields or WINDOW[0] <= ea < WINDOW[1]:
                    seen["events"].append(("x_step", f"+{ea:#x}", ""))
                else:
                    seen["events"].append(("x_const", f"+{ea:#x}={read_f32(img, ea)}", mn))
            else:
                seen["events"].append(("x_reg", f"{mn} {i.op_str}", ""))
            continue
        if mn == "call":
            if seen.get("args"):
                seen["events"].append(("call", i.op_str, ",".join(sorted(seen["args"]))))
            break
        if mn == "ret":
            if "a" in tainted:
                seen["events"].append(("returned", "", ""))
            break
        if mn == "jmp":
            break
    if last_cmp:
        seen["events"].append((last_cmp[0], last_cmp[1], ""))
    return seen


def classify(site: Site, seen: dict) -> None:
    ev = seen["events"]
    kinds = [e[0] for e in ev]
    site.context = seen["context"][:24]

    def done(k: str, detail: str = "") -> None:
        site.klass = k
        site.verdict = CLASSES[k][0]
        site.detail = detail or CLASSES[k][1]

    if site.access in ("write", "rw"):
        return done("writer", site.insn)
    if site.access == "addr":
        return done("address")
    if any(k in ("mask", "modulo", "index") for k in kinds):
        e = next(e for e in ev if e[0] in ("mask", "modulo", "index"))
        return done("parity_ring", f"{e[0]} {e[1]}")
    if "seed" in kinds:
        return done("seed")
    for e in ev:
        if e[0] == "x_step":
            return done("frames_x_step", f"x {e[1]}")
        if e[0] == "x_const":
            return done("frames_x_const", f"{e[2]} {e[1]}")
    for e in ev:
        if e[0] == "cmp_imm":
            imm, was_elapsed, imm_rva, width, opcode = e[1]
            jcc = e[2]
            if was_elapsed:
                site.frames = imm
                site.imm_rva, site.imm_width, site.opcode = imm_rva, width, opcode
                if imm <= 2:
                    return done("per_frame_since", f"elapsed vs {imm} ({jcc})")
                if imm < LONG_FRAMES:
                    return done("short_timeout", f"elapsed vs {imm} frames ({jcc})")
                return done("long_timeout", f"elapsed vs {imm} frames = {imm / 30:.2f} s at 30 ({jcc})")
            return done("absolute_compare", f"frame vs {imm} ({jcc})")
        if e[0] == "cmp_mem":
            key, was_elapsed = e[1]
            site.stamp_key = key
            jcc = e[2]
            if was_elapsed:
                return done("ordering", f"elapsed vs {key} ({jcc}): a frame count held in memory")
            if jcc in JCC_EQ or not jcc:
                return done("dedup", f"frame == {key} ({jcc})")
            return done("ordering", f"frame vs {key} ({jcc})")
    for e in ev:
        if e[0] == "lookback":
            site.frames = e[1]
            if "lookback_imm" in seen:
                site.imm_rva, site.imm_width, site.opcode = seen["lookback_imm"]
            return done("lookback_long" if e[1] >= LONG_FRAMES else "lookback_short", f"frame - {e[1]}")
    if "shift" in kinds:
        return done("shift", f">> {next(e[1] for e in ev if e[0] == 'shift')}")
    for e in ev:
        if e[0] == "store":
            site.stamp_key = e[1]
            if e[2] == "deadline":
                plus = next((x[1] for x in ev if x[0] == "plus"), None)
                site.frames = plus
                if "plus_imm" in seen:
                    site.imm_rva, site.imm_width, site.opcode = seen["plus_imm"]
                return done("deadline", f"frame + {plus} stored in {e[1]}")
            return done("stamp", f"stored in {e[1]}" + (" (elapsed)" if e[2] == "elapsed" else ""))
    for e in ev:
        if e[0] == "elapsed":
            site.stamp_key = e[1]
    if "call" in kinds:
        e = next(e for e in ev if e[0] == "call")
        return done("call_arg", f"{e[2]} -> call {e[1]}")
    if "returned" in kinds:
        return done("returned")
    if "elapsed" in kinds:
        return done("unknown", f"elapsed vs {site.stamp_key}, then not followed")
    return done("unknown")


def analyse(img: Image, counters: list[int], window=WINDOW, log=print) -> dict:
    md = cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_64)
    md.detail = True
    t0 = time.time()
    cands = []
    for s in img.sections:
        if s.exec:
            cands += rip_candidates(s, window[0], window[1])
    log(f"{len(cands)} candidate displacements into {window[0]:#x}..{window[1]:#x} ({time.time() - t0:.1f} s)")
    cache: dict = {}
    refs = confirm(md, img, cands, cache)
    log(f"{len(refs)} instructions address the window ({time.time() - t0:.1f} s)")

    fields: dict[int, dict] = {}
    for r in refs:
        f = fields.setdefault(r.ea, {"read": 0, "write": 0, "rw": 0, "addr": 0, "in_timer": 0})
        f[r.access] += 1
        fn = img.function_at(r.rva)
        if fn and fn[0] in (TIMER, STEP_FN):
            f["in_timer"] += 1

    counter_set = set(counters)
    sites: list[Site] = []
    getters: dict[int, list[Site]] = {}
    for r in refs:
        if r.ea not in counter_set:
            continue
        fn = img.function_at(r.rva)
        site = Site(r.rva, fn[0] if fn else None, r.ea, r.access, r.text)
        if r.access in ("write", "rw"):
            site.klass, site.verdict, site.detail = "writer", HARMLESS, r.text
            sites.append(site)
            continue
        insns = cache.get(fn) if fn else None
        if insns is None:
            insns = {i.address: i for i in linear(md, img, r.rva, r.rva + 256)}
        order = list(insns.values())
        idx = next((k for k, i in enumerate(order) if i.address == r.rva), None)
        if idx is None:
            sites.append(site)
            continue
        i = order[idx]
        ops = list(i.operands)
        if r.access == "addr":
            seen = {"events": [], "context": [f"{i.address:#x}: {i.mnemonic} {i.op_str}"]}
        elif i.mnemonic == "cmp" and len(ops) == 2:
            # cmp [frames], x or cmp x, [frames]: the comparison is this instruction
            other = ops[1] if ops[0].type == x86.X86_OP_MEM else ops[0]
            jcc = next((o.mnemonic for o in order[idx + 1 : idx + 4] if o.mnemonic.startswith(("j", "set", "cmov"))), "")
            if other.type == x86.X86_OP_IMM:
                ev = ("cmp_imm", (other.imm, False, i.address + i.imm_offset, i.imm_size, bytes(i.bytes[: i.imm_offset]).hex()), jcc)
            else:
                ev = ("cmp_mem", (mem_key(other, i) if other.type == x86.X86_OP_MEM else "reg", False), jcc)
            seen = {"events": [ev], "context": [f"{o.address:#x}: {o.mnemonic} {o.op_str}" for o in order[idx : idx + 4]]}
        elif i.mnemonic == "sub" and ops[0].type == x86.X86_OP_REG:
            # sub reg, [frames]: reg = stamp - frame, an elapsed count (sign reversed)
            seen = follow(img, order, idx + 1, {family(i.reg_name(ops[0].reg))}, counter_set, elapsed=True)
            seen["events"].insert(0, ("elapsed", "reg", ""))
        elif ops and ops[0].type == x86.X86_OP_REG:
            seen = follow(img, order, idx + 1, {family(i.reg_name(ops[0].reg))}, counter_set)
        else:
            seen = follow(img, order, idx + 1, set(), counter_set)
        classify(site, seen)
        sites.append(site)
        if site.klass == "returned" and site.function is not None:
            getters.setdefault(site.function, []).append(site)

    # One level of getters: the callers of a function that returns the count.
    getter_sites = []
    if getters:
        calls = _calls_to(img, md, set(getters), cache)
        for call_rva, getter, fn in calls:
            order = list(cache[fn].values()) if fn in cache else []
            idx = next((k for k, i in enumerate(order) if i.address == call_rva), None)
            if idx is None:
                continue
            site = Site(call_rva, fn[0], getters[getter][0].counter, "read", f"call +{getter:#x}", via=f"{getter:#x}")
            classify(site, follow(img, order, idx + 1, {"a"}, counter_set))
            getter_sites.append(site)
    log(f"{len(sites)} sites on the counters, {len(getter_sites)} through getters ({time.time() - t0:.1f} s)")
    return {"fields": fields, "sites": sites + getter_sites, "refs": len(refs)}


def _calls_to(img: Image, md: cs.Cs, targets: set[int], cache: dict):
    out = []
    for s in img.sections:
        if not s.exec:
            continue
        data = np.frombuffer(s.data, dtype=np.uint8)
        e8 = np.nonzero(data[:-4] == 0xE8)[0]
        rel = (
            data[e8 + 1].astype(np.int64)
            | (data[e8 + 2].astype(np.int64) << 8)
            | (data[e8 + 3].astype(np.int64) << 16)
            | (data[e8 + 4].astype(np.int64) << 24)
        )
        rel = np.where(rel >= 1 << 31, rel - (1 << 32), rel)
        dest = s.rva + e8 + 5 + rel
        for t in targets:
            for h in np.nonzero(dest == t)[0]:
                at = int(s.rva + e8[h])
                fn = img.function_at(at)
                if not fn:
                    continue
                if fn not in cache:
                    cache[fn] = {i.address: i for i in linear(md, img, *fn)}
                if at in cache[fn]:
                    out.append((at, t, fn))
    return out


# --------------------------------------------------------------------------- report


def families(sites: list[Site]) -> dict[str, dict]:
    fam: dict[str, dict] = {}
    for s in sites:
        if not s.stamp_key or s.stamp_key == "reg":
            continue
        f = fam.setdefault(s.stamp_key, {"sites": [], "classes": {}})
        f["sites"].append(f"{s.rva:#x}")
        f["classes"][s.klass] = f["classes"].get(s.klass, 0) + 1
    return fam


def write_outputs(img: Image, result: dict, out: Path, counters: list[int], build_ok: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sites: list[Site] = result["sites"]
    with (out / "sites.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rva", "function", "counter", "access", "insn", "class", "verdict", "detail", "frames", "imm_rva", "imm_width", "opcode", "stamp_key", "via", "context"])
        for s in sites:
            w.writerow([
                f"{s.rva:#x}", f"{s.function:#x}" if s.function is not None else "", f"{s.counter:#x}", s.access, s.insn,
                s.klass, s.verdict, s.detail, s.frames if s.frames is not None else "",
                f"{s.imm_rva:#x}" if s.imm_rva is not None else "", s.imm_width or "", s.opcode, s.stamp_key, s.via,
                " | ".join(s.context),
            ])
    by_class: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    for s in sites:
        by_class[s.klass] = by_class.get(s.klass, 0) + 1
        by_verdict[s.verdict] = by_verdict.get(s.verdict, 0) + 1
    known = {0x25E1970: 501, 0x5902957: 300, 0x31B2497: 90, 0x3CCB9D9: 59, 0x558BFB9: 59, 0x2789336: 31, 0x4A71EEE: 30}
    found = {s.imm_rva for s in sites if s.imm_rva is not None}
    candidates = [
        {
            "site": f"{s.rva:#x}",
            "at": f"{s.imm_rva:#x}",
            "opcode": s.opcode.upper(),
            "wide": s.imm_width == 4,
            "frames": s.frames,
            "class": s.klass,
            "detail": s.detail,
            "in_larp": s.imm_rva in known,
            "rust": f"FrameCount {{ at: 0x{s.imm_rva:X}, opcode: &[{', '.join('0x' + s.opcode[k:k + 2].upper() for k in range(0, len(s.opcode), 2))}], wide: {str(s.imm_width == 4).lower()}, frames: {s.frames} }},",
        }
        for s in sites
        if s.verdict == SCALE and s.imm_rva is not None and s.frames and s.imm_width in (1, 4)
    ]
    (out / "scale_candidates.json").write_text(json.dumps(candidates, indent=2))
    fam = families(sites)
    mixed = {k: v for k, v in fam.items() if len({CLASSES[c][0] for c in v["classes"]}) > 1}
    summary = {
        "sha256": img.sha256,
        "build_1_0_2_1": build_ok,
        "counters": [f"{c:#x}" for c in counters],
        "instructions_in_window": result["refs"],
        "sites": len(sites),
        "by_verdict": dict(sorted(by_verdict.items(), key=lambda kv: -kv[1])),
        "by_class": dict(sorted(by_class.items(), key=lambda kv: -kv[1])),
        "window_fields": {f"{ea:#x}": v for ea, v in sorted(result["fields"].items())},
        "el1xr_counts_found": {f"{a:#x}": a in found for a in known},
        "stamp_families": len(fam),
        "stamp_families_mixed": mixed,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "# Frame-counter readers",
        "",
        f"sha256 `{img.sha256}`; 1.0.2.1 bytes {'match' if build_ok else 'DO NOT match'}; counters {', '.join(summary['counters'])}.",
        f"{result['refs']} instructions address the time-set window; {len(sites)} sites read or write the counters.",
        "",
        "| verdict | sites |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in summary["by_verdict"].items()],
        "",
        "| class | verdict | sites | meaning |",
        "|---|---|---:|---|",
        *[f"| {k} | {CLASSES[k][0]} | {v} | {CLASSES[k][1]} |" for k, v in summary["by_class"].items()],
        "",
        f"Scale candidates with an immediate: {len(candidates)} (`scale_candidates.json`).",
        "El1xr's seven counts found here: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in summary["el1xr_counts_found"].items()),
        f"Stamp families whose sites disagree on a verdict: {len(mixed)} (review before redirecting any of them).",
        "",
        "## Time-set window fields (rip-relative accesses)",
        "",
        "| address | read | write | rw | addr | in timer |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {k} | {v['read']} | {v['write']} | {v['rw']} | {v['addr']} | {v['in_timer']} |" for k, v in summary["window_fields"].items()],
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("exe", type=Path, help="game_scarlett_master.exe (1.0.2.1)")
    ap.add_argument("--out", type=Path, default=Path("frame-readers-out"))
    ap.add_argument("--counter", type=lambda v: int(v, 0), action="append", help="a frame counter's rva (default +0xabbef44; repeatable)")
    ap.add_argument("--kin", action="store_true", help="also audit every window field the timer writes with a read-modify-write (the other time sets' frame counts)")
    ap.add_argument("--window", type=lambda v: int(v, 0), nargs=2, default=WINDOW, metavar=("LO", "HI"))
    ap.add_argument("--any-build", action="store_true", help="run on a build whose known bytes differ")
    a = ap.parse_args(argv)
    img = load(a.exe)
    bad = check_build(img)
    if bad and not a.any_build:
        print("not the 1.0.2.1 executable (--any-build to look anyway):", *bad, sep="\n  ", file=sys.stderr)
        return 2
    counters = a.counter or [FRAME_COUNT]
    result = analyse(img, counters, tuple(a.window))
    if a.kin:
        kin = sorted(ea for ea, f in result["fields"].items() if f["rw"] and f["in_timer"] and ea not in counters)
        if kin:
            print("kin counters (read-modify-written in the timer):", ", ".join(f"{k:#x}" for k in kin))
            counters = counters + kin
            result = analyse(img, counters, tuple(a.window))
    summary = write_outputs(img, result, a.out, counters, not bad)
    print(json.dumps({k: summary[k] for k in ("sites", "by_verdict", "by_class", "el1xr_counts_found")}, indent=2))
    print(f"wrote {a.out}/sites.csv, summary.json, summary.md, scale_candidates.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
