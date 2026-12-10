"""Tests of frame_readers.py on a small PE made here: one function for each
class of reader, assembled with keystone, with .pdata for their bounds and a
data section where the game time set lies in 1.0.2.1."""

import json
import struct
import sys
from pathlib import Path

import pytest

keystone = pytest.importorskip("keystone")

sys.path.insert(0, str(Path(__file__).parent))
import frame_readers as fr  # noqa: E402

TEXT = 0x1000
PDATA = 0x8000
DATA = 0xABBE000  # the time sets' page
CONST = 0x9000  # .rdata constants
FRAMES = fr.FRAME_COUNT
STEP = 0xABBEF48
ONE_15TH = CONST + 0x10

ks = keystone.Ks(keystone.KS_ARCH_X86, keystone.KS_MODE_64)


def asm(line: str, at: int) -> bytes:
    """One instruction at `at`; `{X}` in it is RIP-relative to X."""
    if "{" not in line:
        enc, _ = ks.asm(line, at)
        return bytes(enc)
    target = int(line[line.index("{") + 1 : line.index("}")], 0)
    probe = bytes(ks.asm(line.replace(line[line.index("{") : line.index("}") + 1], "rip + 0x11223344"), at)[0])
    disp = target - (at + len(probe))
    sign = "+" if disp >= 0 else "-"
    enc, _ = ks.asm(line.replace(line[line.index("{") : line.index("}") + 1], f"rip {sign} {abs(disp):#x}"), at)
    assert len(enc) == len(probe)
    return bytes(enc)


# name -> lines; a line "@label" marks a place, "jcc label" jumps to it.
FUNCTIONS = {
    "parity": ["mov eax, dword ptr [{FRAMES}]", "and eax, 1", "lea rcx, [{CONST}]", "mov rcx, qword ptr [rcx + rax*8]", "ret"],
    "dedup": ["mov eax, dword ptr [{FRAMES}]", "cmp dword ptr [rbx + 0x10], eax", "je @end", "mov dword ptr [rbx + 0x10], eax", "@end", "ret"],
    "long_timeout": ["mov eax, dword ptr [{FRAMES}]", "sub eax, dword ptr [rcx + 0x20]", "cmp eax, 0x1f5", "jae @end", "nop", "@end", "ret"],
    "short_timeout": ["mov edx, dword ptr [{FRAMES}]", "sub edx, dword ptr [rcx + 0x24]", "cmp edx, 5", "jb @end", "nop", "@end", "ret"],
    "blend": ["mov eax, dword ptr [{FRAMES}]", "sub eax, dword ptr [rcx + 8]", "vcvtsi2ss xmm0, xmm0, eax", "vmulss xmm0, xmm0, dword ptr [{ONE_15TH}]", "ret"],
    "x_step": ["mov eax, dword ptr [{FRAMES}]", "sub eax, dword ptr [rcx + 8]", "vcvtsi2ss xmm1, xmm1, eax", "vmulss xmm1, xmm1, dword ptr [{STEP}]", "ret"],
    "stamp": ["mov eax, dword ptr [{FRAMES}]", "mov dword ptr [rdi + 0x30], eax", "ret"],
    "writer": ["inc dword ptr [{FRAMES}]", "ret"],
    "getter": ["mov eax, dword ptr [{FRAMES}]", "ret"],
    "caller": ["call {getter}", "sub eax, dword ptr [rbx + 4]", "cmp eax, 0x5a", "jb @end", "nop", "@end", "ret"],
    "lookback": ["mov ebp, dword ptr [{FRAMES}]", "sub ebp, 0x1e", "cmovb ebp, eax", "mov dword ptr [rsi], ebp", "ret"],
    "absolute": ["cmp dword ptr [{FRAMES}], 0xa", "jb @end", "nop", "@end", "ret"],
    "seed": ["mov eax, dword ptr [{FRAMES}]", "xor eax, ecx", "mov dword ptr [rsi], eax", "ret"],
    "shift": ["mov eax, dword ptr [{FRAMES}]", "shr eax, 3", "mov dword ptr [rsi], eax", "ret"],
    "deadline": ["mov eax, dword ptr [{FRAMES}]", "add eax, 0x3c", "mov dword ptr [rbx + 0x40], eax", "ret"],
    "per_frame": ["mov r8d, dword ptr [{FRAMES}]", "sub r8d, dword ptr [rcx]", "cmp r8d, 1", "jbe @end", "nop", "@end", "ret"],
    "ring3": ["mov eax, dword ptr [{FRAMES}]", "xor edx, edx", "mov ecx, 3", "div ecx", "mov dword ptr [rsi], edx", "ret"],
    "camera_read": ["mov eax, dword ptr [{GAME_TIME}]", "ret"],
    # Bytes that read as a displacement into the window but are no instruction's.
    "noise": ["mov rax, 0x0abbef44abbef44", "ret"],
}


def assemble():
    names = dict(FRAMES=FRAMES, CONST=CONST, ONE_15TH=ONE_15TH, STEP=STEP, GAME_TIME=fr.GAME_TIME)
    code = bytearray()
    starts, bounds = {}, {}
    # two passes: function starts first (for `call {getter}`), then labels
    for _ in range(2):
        code = bytearray()
        for name, lines in FUNCTIONS.items():
            at = TEXT + len(code)
            starts[name] = at
            labels = {}
            for _p in range(2):
                body = bytearray()
                for line in lines:
                    here = at + len(body)
                    if line.startswith("@"):
                        labels[line] = here
                        continue
                    for k, v in {**names, **{n: starts.get(n, TEXT) for n in FUNCTIONS}}.items():
                        line = line.replace("{" + k + "}", "{" + hex(v) + "}")
                    if line.startswith("call {"):
                        line = "call " + line[len("call {") : -1]
                    if "@" in line:
                        lab = line[line.index("@") :]
                        line = line.replace(lab, hex(labels.get(lab, here + 2)))
                    body += asm(line, here)
            code += body
            bounds[name] = (at, at + len(body))
            code += b"\xcc" * (-len(code) % 16)
    return bytes(code), bounds, starts


def write_pe(path: Path):
    code, bounds, starts = assemble()
    pdata = b"".join(struct.pack("<III", b, e, 0) for b, e in sorted(bounds.values()))
    rdata = bytearray(0x20)
    struct.pack_into("<f", rdata, 0x10, 1 / 15)
    data = bytearray(0x1000)
    sections = [(b".text", TEXT, code, 0x60000020), (b".pdata", PDATA, pdata, 0x40000040), (b".rdata", CONST, bytes(rdata), 0x40000040), (b".data", DATA, bytes(data), 0xC0000040)]
    falign = 0x200
    hdr = 0x400
    raw, offs, pos = b"", [], hdr
    for _n, _r, blob, _c in sections:
        blob = blob + b"\0" * (-len(blob) % falign)
        offs.append(pos)
        raw += blob
        pos += len(blob)
    image_size = DATA + 0x2000
    opt = struct.pack("<HBBIIIII", 0x20B, 14, 0, len(code), 0, 0, TEXT, TEXT)
    opt += struct.pack("<QIIHHHHHHIIIIHHQQQQII", 0x140000000, 0x1000, falign, 6, 0, 0, 0, 6, 0, 0, image_size, hdr, 0, 3, 0x8160, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
    dirs = [(0, 0)] * 16
    dirs[3] = (PDATA, len(pdata))
    opt += b"".join(struct.pack("<II", *d) for d in dirs)
    coff = struct.pack("<HHIIIHH", 0x8664, len(sections), 0, 0, 0, len(opt), 0x22)
    shdrs = b""
    for (n, rva, blob, ch), off in zip(sections, offs):
        vsize = 0x1000 if n == b".data" else len(blob)
        size = len(blob) + (-len(blob) % falign)
        shdrs += struct.pack("<8sIIIIIIHHI", n, vsize, rva, size, off, 0, 0, 0, 0, ch)
    dos = b"MZ" + b"\0" * 0x3A + struct.pack("<I", 0x40)
    head = dos + b"PE\0\0" + coff + opt + shdrs
    path.write_bytes(head + b"\0" * (hdr - len(head)) + raw)
    return bounds, starts


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("pe") / "title.exe"
    bounds, starts = write_pe(path)
    img = fr.load(path)
    result = fr.analyse(img, [FRAMES], log=lambda *_: None)
    by_fn = {}
    for s in result["sites"]:
        name = next(n for n, (b, e) in bounds.items() if b <= s.rva < e)
        by_fn.setdefault(name, []).append(s)
    return path, img, result, by_fn, bounds


def one(by_fn, name):
    (s,) = by_fn[name]
    return s


@pytest.mark.parametrize(
    "name, klass, verdict",
    [
        ("parity", "parity_ring", fr.KEEP),
        ("ring3", "parity_ring", fr.KEEP),
        ("dedup", "dedup", fr.KEEP),
        ("per_frame", "per_frame_since", fr.KEEP),
        ("short_timeout", "short_timeout", fr.KEEP),
        ("long_timeout", "long_timeout", fr.SCALE),
        ("blend", "frames_x_const", fr.SCALE),
        ("x_step", "frames_x_step", fr.OK_NOW),
        ("stamp", "stamp", fr.HARMLESS),
        ("writer", "writer", fr.HARMLESS),
        ("lookback", "lookback_long", fr.SCALE),
        ("absolute", "absolute_compare", fr.REVIEW),
        ("seed", "seed", fr.KEEP),
        ("shift", "shift", fr.KEEP),
        ("deadline", "deadline", fr.SCALE),
        ("getter", "returned", fr.REVIEW),
        ("caller", "long_timeout", fr.SCALE),
    ],
)
def test_each_reader_falls_in_its_class(built, name, klass, verdict):
    _, _, _, by_fn, _ = built
    s = one(by_fn, name)
    assert (s.klass, s.verdict) == (klass, verdict), (s.detail, s.context)


def test_no_site_outside_the_readers(built):
    _, _, result, by_fn, _ = built
    assert "noise" not in by_fn, "a displacement inside an immediate is no reference"
    assert "camera_read" not in by_fn, "the ms count is not the frame counter"
    assert len(result["sites"]) == len(FUNCTIONS) - 2


def test_timeouts_say_where_their_count_is(built):
    _, img, _, by_fn, _ = built
    s = one(by_fn, "long_timeout")
    assert s.frames == 501 and s.imm_width == 4 and s.opcode == "3d"
    assert img.read(s.imm_rva - 1, 5) == bytes([0x3D, 0xF5, 0x01, 0, 0])
    s = one(by_fn, "lookback")
    assert s.frames == 30 and s.imm_width == 1 and s.opcode == "83ed"
    assert img.read(s.imm_rva - 2, 3) == bytes([0x83, 0xED, 0x1E])
    s = one(by_fn, "deadline")
    assert s.frames == 60 and img.read(s.imm_rva - 2, 3) == bytes([0x83, 0xC0, 0x3C])
    s = one(by_fn, "caller")
    assert s.via and s.frames == 90
    assert "0.0666" in one(by_fn, "blend").detail


def test_outputs_and_build_check(built, tmp_path):
    path, img, result, _, _ = built
    assert fr.check_build(img), "the test image is not 1.0.2.1"
    assert fr.main([str(path), "--out", str(tmp_path / "o")]) == 2
    assert fr.main([str(path), "--out", str(tmp_path / "o"), "--any-build"]) == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert summary["sites"] == len(result["sites"])
    assert summary["by_verdict"][fr.SCALE] == 5
    cands = json.loads((tmp_path / "o" / "scale_candidates.json").read_text())
    assert {c["frames"] for c in cands} == {501, 30, 90, 60}
    assert any(c["rust"].startswith("FrameCount { at: 0x") and "opcode: &[0x3D]" in c["rust"] for c in cands)
    fields = summary["window_fields"]
    assert fields[hex(FRAMES)]["rw"] == 1 and fields[hex(fr.GAME_TIME)]["read"] == 1
    assert (tmp_path / "o" / "sites.csv").read_text().count("\n") == len(result["sites"]) + 1
