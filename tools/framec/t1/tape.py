"""Frame tape v0 reader for the T1 analysis (SCR-1641 DESIGN section 4).

One folder per capture: tape-<frame>.jsonl.gz (or .jsonl) per frame plus meta.json.
Nodes come out in execution order: submissions by "seq", their lists in order,
each list's cmds by "i". Cmds of lists that were never submitted go last.

Optional fields read when present (agreed with HOME-3002/HOME-3005, 2026-12-10):
"oh" output hashes [w idx, hash(, [mip, slice])], inside the cmd line or on separate
{"t":"oh","l","i",...} lines joined on (l, i); "oh_at" ("cmd" | "pass_end"); "oh_cut"
(write idxs that could not be hashed: unknown); "oht" tile hashes [w idx, tile size,
[hash...](, [mip, slice])]; "rtd"/"dsd"/"wd" dims (fmt = DXGI number as a string);
"wf" spans the cmd must fully overwrite. r/w are may-read/may-write supersets.
"""
import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DRAW_KINDS = {"draw", "draw_indexed", "draw_indirect", "mesh", "mesh_indirect"}
DISPATCH_KINDS = {"dispatch", "dispatch_indirect"}
COPY_KINDS = {"copy_buffer", "copy_texture", "copy_resource", "copy_memory", "resolve"}
CLEAR_KINDS = {"clear_rtv", "clear_dsv", "clear_uav"}
SKIP_KINDS = {"barrier", "query"}


@dataclass
class Node:
    f: int
    pos: int
    l: object
    i: int
    q: str
    k: str
    src: str
    p: tuple
    shape: object
    r: list
    w: list
    u: bool
    rt: list
    ds: object
    rc: object
    rh: dict
    ts: object
    oh: dict
    rtd: list = None
    dsd: object = None
    wd: dict = None
    oht: dict = None
    oh_at: str = None
    oh_cut: frozenset = frozenset()
    wf: list = None

    @property
    def ms(self):
        if not self.ts:
            return 0.0
        return max(0, self.ts[1] - self.ts[0]) / 1e6

    def write_bytes(self):
        return sum(e - s for s, e in self.w)


@dataclass
class Frame:
    f: int
    cpu_ms: object
    dirty: list
    nodes: list = field(default_factory=list)
    has_ts: bool = False
    warnings: list = field(default_factory=list)

    @property
    def gpu_ms(self):
        return sum(n.ms for n in self.nodes)


def _span(x):
    return (int(x[0]), int(x[1]))


def _shape(x):
    if isinstance(x, dict):
        return tuple(sorted((k, int(v)) for k, v in x.items()))
    if isinstance(x, list):
        return tuple(int(v) for v in x)
    return x


def _oh(entries):
    out = {}
    for e in entries or []:
        sub = tuple(e[2]) if len(e) > 2 and e[2] is not None else None
        out[(int(e[0]), sub)] = e[1]
    return out


def node_from(o, f, pos):
    ds = o.get("ds")
    return Node(
        f=f, pos=pos, l=o.get("l"), i=int(o.get("i", 0)), q=o.get("q", "direct"), k=o["k"],
        src=o.get("src", "title"), p=tuple(o.get("p") or ()), shape=_shape(o.get("shape")),
        r=[_span(s) for s in o.get("r") or ()], w=[_span(s) for s in o.get("w") or ()],
        u=bool(o.get("u", False)), rt=[_span(s) for s in o.get("rt") or ()],
        ds=_span(ds) if ds else None, rc=o.get("rc"),
        rh={int(a): h for a, h in o.get("rh") or ()}, ts=o.get("ts"), oh=_oh(o.get("oh")),
        rtd=[tuple(d) for d in o["rtd"]] if o.get("rtd") else None,
        dsd=tuple(o["dsd"]) if o.get("dsd") else None,
        wd={int(d[0]): tuple(d[1:]) for d in o["wd"]} if o.get("wd") else None,
        oht=_oht(o.get("oht")),
        oh_at=o.get("oh_at"),
        oh_cut=frozenset(int(k) for k in o.get("oh_cut") or ()),
        wf=[_span(x) for x in o["wf"]] if o.get("wf") else None,
    )


def _oht(entries):
    if not entries:
        return None
    out = {}
    for e in entries:
        sub = tuple(e[3]) if len(e) > 3 and e[3] is not None else None
        out[(int(e[0]), sub)] = (int(e[1]), list(e[2]))
    return out


def parse_lines(lines):
    """One frame's tape lines (dicts) -> Frame."""
    frame = None
    dirty = []
    submits = []
    cmds = []
    hashes = {}
    for o in lines:
        t = o.get("t")
        if t == "frame":
            frame = (int(o["f"]), o.get("cpu_ms"))
        elif t == "dirty":
            dirty.extend(_span(s) for s in o.get("spans") or ())
        elif t == "submit":
            submits.append(o)
        elif t == "cmd":
            cmds.append(o)
        elif t == "oh":
            h = hashes.setdefault((o.get("l"), int(o.get("i", 0))), {})
            for key in ("oh", "oht", "oh_at", "oh_cut"):
                if key in o:
                    h[key] = (h.get(key) or []) + o[key] if key in ("oh", "oht", "oh_cut") else o[key]
    if frame is None:
        raise ValueError("tape has no frame line")
    fr = Frame(f=frame[0], cpu_ms=frame[1], dirty=sorted(dirty))
    by_list = {}
    for o in cmds:
        extra = hashes.pop((o.get("l"), int(o.get("i", 0))), None)
        if extra:
            o = dict(o)
            for key, v in extra.items():
                o[key] = (o.get(key) or []) + v if isinstance(v, list) else v
        by_list.setdefault(o.get("l"), []).append(o)
    for v in by_list.values():
        v.sort(key=lambda o: int(o.get("i", 0)))
    if hashes:
        fr.warnings.append(f"frame {fr.f}: {len(hashes)} oh lines without a matching cmd")
    order = []
    seen = set()
    for s in sorted(submits, key=lambda s: s.get("seq", 0)):
        for l in s.get("lists") or ():
            if l in by_list and l not in seen:
                order.append(l)
                seen.add(l)
    unsubmitted = [l for l in by_list if l not in seen]
    if unsubmitted:
        fr.warnings.append(f"frame {fr.f}: {len(unsubmitted)} lists with cmds but no submit line; ordered last")
    order.extend(unsubmitted)
    for l in order:
        for o in by_list[l]:
            if o["k"] in SKIP_KINDS:
                continue
            n = node_from(o, fr.f, len(fr.nodes))
            fr.nodes.append(n)
            if n.ts:
                fr.has_ts = True
    return fr


def _read_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_capture(folder):
    folder = Path(folder)
    meta = {}
    if (folder / "meta.json").exists():
        meta = json.loads((folder / "meta.json").read_text())
    files = [p for p in folder.iterdir() if re.match(r"tape-\d+\.jsonl(\.gz)?$", p.name)]
    files.sort(key=lambda p: int(re.search(r"tape-(\d+)", p.name).group(1)))
    frames = [parse_lines(_read_lines(p)) for p in files]
    frames.sort(key=lambda fr: fr.f)
    return meta, frames
