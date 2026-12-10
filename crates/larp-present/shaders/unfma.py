#!/usr/bin/env python3
"""unfma.py in.spv out.spv: every GLSL.std.450 Fma(a, b, c) becomes
OpFMul t = a * b; OpFAdd r = t + c (no NoContraction), the other reading of
FXC's `mad`. Everything else is copied word for word."""
import struct
import sys

FMA = 50
OP_EXT_INST_IMPORT, OP_EXT_INST, OP_FMUL, OP_FADD = 11, 12, 133, 129

words = list(struct.unpack(f"<{len(open(sys.argv[1], 'rb').read()) // 4}I", open(sys.argv[1], "rb").read()))
header, body = words[:5], words[5:]
bound = header[3]
glsl = set()
out = []
i = 0
while i < len(body):
    n, op = body[i] >> 16, body[i] & 0xFFFF
    ins = body[i:i + n]
    if op == OP_EXT_INST_IMPORT and bytes(struct.pack(f"<{n - 2}I", *ins[2:])).rstrip(b"\0") == b"GLSL.std.450":
        glsl.add(ins[1])
    if op == OP_EXT_INST and ins[3] in glsl and ins[4] == FMA:
        ty, result, a, b, c = ins[1], ins[2], ins[5], ins[6], ins[7]
        t = bound
        bound += 1
        out += [(5 << 16) | OP_FMUL, ty, t, a, b, (5 << 16) | OP_FADD, ty, result, t, c]
    else:
        out += ins
    i += n
header[3] = bound
open(sys.argv[2], "wb").write(struct.pack(f"<{5 + len(out)}I", *header, *out))
