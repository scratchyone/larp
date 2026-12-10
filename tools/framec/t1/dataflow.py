"""Where each read span's bytes came from, across the frames of a capture.

For a read of [s,e) by node n, the sources are the latest earlier card writes that
cover parts of the span (within this frame or earlier captured frames), each with
the segment it covers; whatever no card write covers is "memory": bytes that came
from the CPU (or from before the capture), whose change between two frames the
dirty journal answers.
"""
from bisect import bisect_left

GRANULE = 1 << 16
MAX_GRANULES = 1 << 14


def subtract(intervals, s, e):
    out = []
    for a, b in intervals:
        if e <= a or b <= s:
            out.append((a, b))
            continue
        if a < s:
            out.append((a, s))
        if e < b:
            out.append((e, b))
    return out


def intersect(intervals, s, e):
    return [(max(a, s), min(b, e)) for a, b in intervals if a < e and s < b]


class WriteIndex:
    """All card writes of a capture, by 64 KiB granule, in execution order."""

    def __init__(self, frames):
        self.frames = frames
        self.by_granule = {}
        self.big = []
        for fi, fr in enumerate(frames):
            for n in fr.nodes:
                for wi, (s, e) in enumerate(n.w):
                    ent = ((fi, n.pos), s, e, wi)
                    g0, g1 = s // GRANULE, (e - 1) // GRANULE
                    if g1 - g0 > MAX_GRANULES:
                        self.big.append(ent)
                        continue
                    for g in range(g0, g1 + 1):
                        self.by_granule.setdefault(g, []).append(ent)
        self.keys = {g: [x[0] for x in v] for g, v in self.by_granule.items()}

    def sources(self, fi, pos, span):
        """([(node key, write idx, seg_s, seg_e)], remainder intervals) for a read at (fi, pos)."""
        s, e = span
        if e <= s:
            return [], []
        here = (fi, pos)
        cands = {}
        g0, g1 = s // GRANULE, (e - 1) // GRANULE
        if g1 - g0 > MAX_GRANULES:
            for g, lst in self.by_granule.items():
                if g0 <= g <= g1:
                    for ent in lst:
                        if ent[0] < here and ent[1] < e and s < ent[2]:
                            cands[(ent[0], ent[3])] = ent
        else:
            for g in range(g0, g1 + 1):
                lst = self.by_granule.get(g)
                if not lst:
                    continue
                gs, ge = max(s, g * GRANULE), min(e, (g + 1) * GRANULE)
                left = [(gs, ge)]
                k = bisect_left(self.keys[g], here) - 1
                while k >= 0 and left:
                    ent = lst[k]
                    if ent[1] < ge and gs < ent[2]:
                        if intersect(left, ent[1], ent[2]):
                            cands[(ent[0], ent[3])] = ent
                            left = subtract(left, ent[1], ent[2])
                    k -= 1
        for ent in self.big:
            if ent[0] < here and ent[1] < e and s < ent[2]:
                cands[(ent[0], ent[3])] = ent
        remaining = [(s, e)]
        out = []
        for ent in sorted(cands.values(), key=lambda x: x[0], reverse=True):
            if not remaining:
                break
            segs = intersect(remaining, ent[1], ent[2])
            for a, b in segs:
                out.append((ent[0], ent[3], a, b))
            if segs:
                remaining = subtract(remaining, ent[1], ent[2])
        out.sort(key=lambda x: x[2])
        return out, remaining


def overlaps_any(sorted_spans, s, e):
    """sorted_spans: sorted list of [s,e). True if any overlaps [s,e)."""
    k = bisect_left(sorted_spans, (s, s))
    for j in (k - 1, k):
        if 0 <= j < len(sorted_spans):
            a, b = sorted_spans[j]
            if a < e and s < b:
                return True
    while k < len(sorted_spans) and sorted_spans[k][0] < e:
        if sorted_spans[k][1] > s:
            return True
        k += 1
    return False
