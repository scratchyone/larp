"""Align the cmds of one frame with those of an earlier frame.

Three key levels, matched coarse-to-fine inside each gap left by the finer level
(anchors first, so one inserted or dropped draw shifts nothing around it):
  exact:  kind, programs, shape, target/depth addresses, root constants, read and write spans
  mid:    kind, programs, shape, target/depth sizes
  coarse: kind, programs, target/depth sizes
Targets enter the coarse keys by size, not address, so ping-pong (double-buffered)
resources that swap addresses every frame still align by role.
"""
from difflib import SequenceMatcher


def _sz(span):
    return None if span is None else span[1] - span[0]


def key_coarse(n):
    return (n.k, n.p, tuple(_sz(s) for s in n.rt), _sz(n.ds))


def key_mid(n):
    return key_coarse(n) + (n.shape,)


def key_exact(n):
    return key_mid(n) + (tuple(n.rt), n.ds, n.rc, tuple(n.r), tuple(n.w))


LEVELS = (key_exact, key_mid, key_coarse)


class Interner:
    def __init__(self):
        self.ids = {}

    def __call__(self, key):
        return self.ids.setdefault(key, len(self.ids))


def _keys(nodes, intern):
    return [[intern(fn(n)) for n in nodes] for fn in LEVELS]


def _match(ka, kb, a0, a1, b0, b1, level, out):
    if a0 >= a1 or b0 >= b1 or level >= len(LEVELS):
        return
    sa = ka[level][a0:a1]
    sb = kb[level][b0:b1]
    if sa == sb:
        for j in range(a1 - a0):
            out[b0 + j] = a0 + j
        return
    sm = SequenceMatcher(None, sa, sb, autojunk=False)
    pa, pb = a0, b0
    for blk in sm.get_matching_blocks():
        ga, gb = a0 + blk.a, b0 + blk.b
        _match(ka, kb, pa, ga, pb, gb, level + 1, out)
        for j in range(blk.size):
            out[gb + j] = ga + j
        pa, pb = ga + blk.size, gb + blk.size


def align(prev_nodes, cur_nodes, intern=None):
    """Return a list m with m[j] = index in prev_nodes aligned to cur_nodes[j], or None."""
    intern = intern or Interner()
    ka = _keys(prev_nodes, intern)
    kb = _keys(cur_nodes, intern)
    out = {}
    _match(ka, kb, 0, len(prev_nodes), 0, len(cur_nodes), 0, out)
    return [out.get(j) for j in range(len(cur_nodes))]


def quality(prev_nodes, cur_nodes, m):
    """Alignment quality of cur against prev."""
    matched = [j for j, a in enumerate(m) if a is not None]
    exact = sum(1 for j in matched if key_exact(cur_nodes[j]) == key_exact(prev_nodes[m[j]]))
    ms_all = sum(n.ms for n in cur_nodes)
    ms_matched = sum(cur_nodes[j].ms for j in matched)
    runs = 0
    inside = False
    for a in m:
        if a is None and not inside:
            runs += 1
        inside = a is None
    lists = {}
    for j, n in enumerate(cur_nodes):
        t = lists.setdefault(n.l, [0, 0])
        t[0] += 1
        t[1] += m[j] is not None
    worst = min((v[1] / v[0] for v in lists.values()), default=1.0)
    return {
        "nodes": len(cur_nodes),
        "prev_nodes": len(prev_nodes),
        "matched": len(matched),
        "matched_frac": len(matched) / len(cur_nodes) if cur_nodes else 1.0,
        "exact_frac": exact / len(cur_nodes) if cur_nodes else 1.0,
        "ms_matched_frac": ms_matched / ms_all if ms_all else None,
        "inserted": len(cur_nodes) - len(matched),
        "deleted": len(prev_nodes) - len(matched),
        "unmatched_runs": runs,
        "worst_list_matched_frac": worst,
    }
