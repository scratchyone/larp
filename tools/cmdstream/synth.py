#!/usr/bin/env python3
"""Writes a synthetic LARP_CMDSTREAM capture modelled on what is known of the
title's stream (HOME-2862/2917/2933/2946): about 200 lists a frame, 50 draws
and 15 dispatches a list, the pipeline changing every 1-7 draws, per-draw
root constants, root constant-buffer views allocated from a per-frame ring,
a table at each pipeline change, barriers every few dozen draws. Frame to
frame the structure repeats except for a share of lists whose draw counts
follow culling; parameters change as a ring allocator and per-frame
constants would change them.

    synth.py <out.bin> [--frames N] [--lists N] [--churn 0.1] [--seed N]

No game data: every number here is invented from the published statistics.
"""

import argparse
import random

MAGIC = b"LARPCS01"


def leb(v, out):
    while True:
        b = v & 0x7F
        v >>= 7
        if v == 0:
            out.append(b)
            return
        out.append(b | 0x80)


def op(out, code, *args):
    out.append(code)
    for a in args:
        leb(a, out)


def list_ops(k, frame, churn, rng_frame):
    """One list's recording for `frame`: the structure is a function of the
    list (and, for churned lists, of the frame); parameters of the frame."""
    s = random.Random(k * 7919)  # structure
    churned = s.random() < churn
    if churned:
        s = random.Random(k * 7919 + frame * 104729)
    out = bytearray()
    ring = 0x2_0000_0000 + (frame % 3) * (1 << 24)  # constant ring: a third per frame in flight
    at = ring + k * 64 * 256
    op(out, 8, 1, 0x9000 + k % 4, 0x1000 + (k % 6) * 0x40)  # targets
    op(out, 5, 2, 1, 2)  # heaps
    op(out, 9, 6, *([0] * 6))  # viewport words (shape only)
    op(out, 10, 4, 0, 0, 3840, 2160)
    dispatches = 15
    pipe = None
    for d in range(dispatches):
        if d % 2 == 0:
            pipe = 1000 + s.randrange(128)
            op(out, 1, pipe)
        words = [d, s.randrange(4096)] + [rng_frame.randrange(1 << 16) if j == 2 + d % 4 else s.randrange(1 << 16) for j in range(10)]
        op(out, 2, 1, 0, 0, len(words), *words)
        op(out, 15, 1 + s.randrange(256), 1 + s.randrange(4), 1)
        if d % 5 == 4:
            op(out, 18, 1)  # barrier
    op(out, 11, 4)
    draws = 50 + (s.randrange(-20, 20) if churned else 0)
    base = s.randrange(512)
    left = 0
    for d in range(draws):
        if left == 0:
            pipe = (base + s.randrange(16)) % 512
            left = 1 + s.randrange(7)
            op(out, 1, pipe)
            op(out, 4, 0, 4, 0x8000_0000 + s.randrange(1 << 16) * 32)
            mat = [s.randrange(1 << 32) for _ in range(4)]
            op(out, 2, 0, 3, 0, 4, *mat)
        left -= 1
        words = [d, rng_frame.randrange(1 << 32)] + [s.randrange(1 << 32) for _ in range(6)]
        op(out, 2, 0, 2, 0, len(words), *words)
        op(out, 3, 0, 1, at, 256)
        at += 256
        if s.random() < 0.5:
            op(out, 14, 3 * (1 + s.randrange(2000)), 1, s.randrange(1 << 20), 0, 0)
        else:
            op(out, 13, 3 * (1 + s.randrange(2000)), 1, 0, 0)
        if d % 25 == 24:
            op(out, 18, 1)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--lists", type=int, default=200)
    ap.add_argument("--churn", type=float, default=0.1, help="share of lists whose structure follows culling")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    data = bytearray(MAGIC)
    for f in range(a.frames):
        rng_frame = random.Random(a.seed * 1_000_003 + f)
        for k in range(a.lists):
            body = list_ops(k, f, a.churn, rng_frame)
            for v in (f, k + 1, k % 6 + 1, len(body)):
                leb(v, data)
            data += body
    open(a.out, "wb").write(data)


if __name__ == "__main__":
    main()
