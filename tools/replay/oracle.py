#!/usr/bin/env python3
"""oracle.py: the replay regression oracle's verdict (HOME-3152, SCR-1745).

A candidate build (an engine DLL and/or LARP_* switches, e.g. a translator
change) replays every capture of a library; each replay is compared with the
base build's replay of the same capture (the golden), with the capture's live
golden oracle (``golden/``, HOME-3145) and its live PNGs (``png/``) where they
exist. ``tools/replay/oracle.ps1`` runs the plays on windy and calls this
script between them; it also runs on its own on any machine that holds the
run folders.

Subcommands (stdlib only, except ``verdict`` for differing pictures, which
uses HOME-3061's ``tools/perc-verify/perc_verify.py``: numpy + flip-evaluator):

- ``compare A B``: frame by frame, the card-state hashes (``oracle.tsv`` and
  the probe's ``checkpoints.tsv``) and the presented picture. JSON out, plus
  the differing keys as a key file for the probe (``LARP_REPLAY_DUMP``).
- ``bisect init PA PB --frame F --state S``: from two probe plays with
  ``LARP_REPLAY_CHECKPOINTS=F``, the first submission whose hashes differ,
  then a binary search over that submission's work calls (draws, dispatches,
  copies, clears). Prints ``CUT <spec>`` (the next ``LARP_REPLAY_CUT`` for
  both arms) or ``DONE``.
- ``bisect step S CA CB``: the two cut plays' hashes; prints the next ``CUT``
  or ``DONE``.
- ``verdict``: one capture's verdict under the exactness tiers, with FLIP,
  nits and PQ-step stats and heatmaps for differing pictures.
- ``summary ROOT``: the library's verdict over every capture's verdict.

Exactness tiers (``--tier``; HOME-3054's classes, HOME-3061's thresholds):

- ``exact``: every hash of every frame equal to the base's; any difference
  FAILs. For changes that must not change output (refactors, perf work,
  translator rewrites meant to be bit-exact).
- ``perceptual``: exact pieces (buffers, depth and stencil, integer and
  typeless targets, depth twins, anything whose format is unknown) must
  match. Float/unorm colour targets and the picture may differ; the picture
  must pass perc-verify (PASS; REVIEW goes to Rachel's eyes; FAIL never
  ships). Depth and depth twins FAIL always (geometry). HOME-3054's rulings
  (2026-12-10): an exact piece may differ only as propagation, i.e. its
  writer read something that already differed (REVIEW); otherwise it is a
  translator bug (FAIL). Until the tape gives per-pass read sets, order
  stands in (an exact piece first differing after a colour target did) and
  is marked ``propagated-unproven``. Temporal feedback: over the frames,
  the picture's error must plateau (perc-verify's drift test: sustained
  growth FAILs; a plateau needs >= 60 frames to be judged).
- ``fix``: a correctness fix is meant to change output. Nothing is gated on
  equality; the report says what changed, where it first changed (pass,
  draw) and how much. FAIL only on new NaN/Inf in the picture, or when the
  base replay is not deterministic.

Trivial pictures (HOME-3048 / captain, 2026-12-11): a frame whose picture on
either side is at least 99% black (r=g=b=0) or has a mean Rec.709 luminance
under 2.0 of 255 (``larp_gpu::replay::png::{ZERO_SHARE, DARK_MEAN}``) is
TRIVIAL, never EXACT or PASS: black on black proves nothing. A frame whose
picture could not be checked (no numpy/Pillow) is INCONCLUSIVE at best.

Game data stays where the plays are: this writes metrics (JSON, CSV, MD) and,
with ``--maps``, heatmaps beside them; neither goes to git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

PRESENT_KIND = 0xFFFF
KIND = {1: "texture", 2: "twin", 3: "twin_plane", 4: "placed", 5: "view_entry", 6: "mip_handle", 7: "kept",
        8: "buffer", 9: "window", 10: "pieces", 11: "readback_buffer", 12: "query_answers",
        13: "rt_structure", PRESENT_KIND: "presented"}

# DXGI formats whose shader-visible values are float colour (float, unorm, snorm, srgb, shared exponent,
# packed float). Depth, typeless, integer and video formats are not here: their pieces stay exact.
COLOUR_FORMATS = {
    2, 10, 11, 13, 16, 24, 25, 26, 28, 29, 31, 34, 35, 37, 41, 49, 51, 54, 56, 58, 61, 63, 65, 67, 85, 86, 87,
    88, 89, 91, 93, 115,
}
DEPTH_FORMATS = {19, 20, 21, 22, 39, 40, 41, 44, 45, 46, 47, 53, 55}
DEPTH_ONLY = {19, 20, 40, 45, 55}


def key_str(k: tuple) -> str:
    kind, address, sub, variant = k
    return f"{KIND.get(kind, kind)}:{address:#x}:{sub}:{variant:#x}"


# --- reading a run --------------------------------------------------------------------------


def read_oracle(run: Path) -> dict[tuple[int, str], dict[tuple, str]]:
    """``{(frame, checkpoint): {key: hash}}`` from checkpoints.tsv and oracle.tsv (checkpoint ''
    is the frame's end). Keys are ``(kind, address, sub, variant)``."""
    out: dict[tuple[int, str], dict[tuple, str]] = {}
    for name in ("checkpoints.tsv", "oracle.tsv"):
        p = run / name
        if not p.is_file():
            continue
        for i, line in enumerate(p.read_text().splitlines()):
            line = line.rstrip("\r")
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split("\t")
            if not f[0].isdigit():
                continue
            if len(f) not in (7, 8):
                raise ValueError(f"{p}:{i + 1}: {len(f)} fields")
            key = (int(f[1]), int(f[2], 16), int(f[3]), int(f[4], 16))
            cp = f[7] if len(f) == 8 else ""
            out.setdefault((int(f[0]), cp), {})[key] = f[5]
    return out


def read_submissions(run: Path) -> list[dict]:
    p = run / "submissions.tsv"
    rows = []
    if not p.is_file():
        return rows
    for line in p.read_text().splitlines()[1:]:
        f = line.rstrip("\r").split("\t")
        if len(f) < 5:
            continue
        lists = []
        for item in filter(None, (x.strip() for x in f[4].split(" ; "))):
            head, _, cut = item.partition(" cut ")
            addr, _, rest = head.partition("@")
            seq, work, passes = rest.split(":", 2)
            entry = {"list": addr, "seq": int(seq), "work": int(work), "passes": passes.split("|") if passes else []}
            if cut:
                entry["cut"] = cut
            lists.append(entry)
        rows.append({"frame": int(f[0]), "index": int(f[1]), "seq": int(f[2]), "queue": f[3], "lists": lists})
    return rows


def checkpoint_order(entries: dict[tuple[int, str], dict]) -> dict[int, list[str]]:
    """Per frame, its checkpoints in play order (s0000, s0001, ..., then the end '')."""
    by: dict[int, list[str]] = {}
    for frame, cp in entries:
        by.setdefault(frame, []).append(cp)
    for frame, cps in by.items():
        cps.sort(key=lambda c: (c == "", c))
    return by


# --- compare --------------------------------------------------------------------------------


def compare_runs(a: Path, b: Path) -> dict:
    """Frame by frame: equal, differing keys, keys only on one side, the first differing checkpoint."""
    oa, ob = read_oracle(a), read_oracle(b)
    frames: dict[int, dict] = {}
    order = checkpoint_order({**oa, **ob})
    for frame in sorted(order):
        f = {"checkpoints": {}, "first_checkpoint": None}
        for cp in order[frame]:
            ha, hb = oa.get((frame, cp)), ob.get((frame, cp))
            if ha is None or hb is None:
                f["checkpoints"][cp] = {"missing": "A" if ha is None else "B"}
                continue
            diff = sorted(k for k in ha.keys() & hb.keys() if ha[k] != hb[k])
            only_a, only_b = sorted(ha.keys() - hb.keys()), sorted(hb.keys() - ha.keys())
            c = {"equal": len(ha.keys() & hb.keys()) - len(diff), "different": [list(k) for k in diff],
                 "only_a": [list(k) for k in only_a], "only_b": [list(k) for k in only_b]}
            f["checkpoints"][cp] = c
            if (diff or only_a or only_b) and f["first_checkpoint"] is None and cp != "":
                f["first_checkpoint"] = cp
        end = f["checkpoints"].get("")
        if end is None or "missing" in end:
            f["state"] = "missing"
        else:
            f["state"] = "equal" if not (end["different"] or end["only_a"] or end["only_b"]) else "different"
            pk = [k for k in end["different"] if k[0] == PRESENT_KIND]
            has_present = any(k[0] == PRESENT_KIND for k in oa.get((frame, ""), {}))
            f["picture"] = "different" if pk else ("equal" if has_present else "none")
        frames[frame] = f
    return {"a": str(a), "b": str(b), "frames": frames}


def differing_frames(cmp: dict) -> list[int]:
    return [int(fr) for fr, f in cmp["frames"].items() if f["state"] == "different"]


def write_keys(cmp: dict, path: Path, frames: list[int] | None = None) -> int:
    """The frame-end keys that differ (textures and buffers; not the picture) as a probe key file."""
    n = 0
    with path.open("w", newline="\n") as f:
        f.write("frame\tkind\taddress\tsub\tvariant\n")
        for fr, fd in sorted(cmp["frames"].items(), key=lambda x: int(x[0])):
            if frames is not None and int(fr) not in frames:
                continue
            end = fd["checkpoints"].get("", {})
            for k in end.get("different", []):
                if k[0] == PRESENT_KIND:
                    continue
                f.write(f"{fr}\t{k[0]}\t{k[1]:#x}\t{k[2]}\t{k[3]:#x}\n")
                n += 1
    return n


# --- bisect ---------------------------------------------------------------------------------


def cut_spec(lists: list[dict], p: int) -> str:
    """The cut that plays the submission's first ``p`` work calls (every list of it has an entry,
    so the cut is taken after this submission)."""
    parts, left = [], p
    for entry in lists:
        k = max(0, min(entry["work"], left))
        parts.append(f"{entry['seq']}:{k}")
        left -= k
    return ",".join(parts)


def locate(lists: list[dict], p: int) -> dict:
    """Which list and which of its work calls the submission's ``p``-th (1-based) is."""
    left = p
    for i, entry in enumerate(lists):
        if left <= entry["work"]:
            return {"list_index": i, "list": entry["list"], "list_reset_seq": entry["seq"], "work_call": left,
                    "list_work_calls": entry["work"], "list_passes": entry["passes"]}
        left -= entry["work"]
    raise ValueError(f"work call {p} is past the submission")


def bisect_init(pa: Path, pb: Path, frame: int, state: Path) -> str:
    cmp = compare_runs(pa, pb)
    f = cmp["frames"].get(frame)
    if f is None:
        raise SystemExit(f"bisect: frame {frame} is in neither probe play")
    subs = {(s["frame"], s["index"]): s for s in read_submissions(pa)}
    cps = [cp for cp in f["checkpoints"] if cp.startswith("s")]
    first = f["first_checkpoint"]
    st = {"frame": frame, "probe_a": str(pa), "probe_b": str(pb), "checkpoints": len(cps), "first_checkpoint": first,
          "steps": []}
    if not cps:
        st["result"] = {"error": "the probe plays have no checkpoints in this frame (LARP_REPLAY_CHECKPOINTS)"}
    elif first is None:
        st["result"] = {"error": "every checkpoint is equal while the frame's end differs: the difference comes "
                                 "after the last submission (present, copy-back) or from the snapshot itself"}
    else:
        idx = int(first[1:])
        sub = subs.get((frame, idx))
        prev_equal = idx == 0 or cmp["frames"][frame]["checkpoints"].get(f"s{idx - 1:04}", {}).get("different") == []
        st.update(submission=sub, index=idx, previous_equal=prev_equal,
                  differing_keys=f["checkpoints"][first].get("different", []))
        total = sum(entry["work"] for entry in sub["lists"]) if sub else 0
        if not sub or total == 0:
            st["result"] = {"submission": idx, "work_call": None,
                            "note": "no work calls recorded for the submission: the difference is the submission's "
                                    "own (layer work, barriers or copies the layer adds)"}
        else:
            st.update(lo=0, hi=total, total=total)
    out = next_step(st)
    state.write_text(json.dumps(st, indent=1))
    return out


def next_step(st: dict) -> str:
    if "result" in st:
        return "DONE " + json.dumps(st["result"])
    if st["hi"] - st["lo"] <= 1:
        where = locate(st["submission"]["lists"], st["hi"])
        st["result"] = {"submission": st["index"], "submission_seq": st["submission"]["seq"],
                        "queue": st["submission"]["queue"], "work_call_in_submission": st["hi"],
                        "work_calls_in_submission": st["total"], **where, "pass": st.get("hi_pass")}
        return "DONE " + json.dumps(st["result"])
    mid = (st["lo"] + st["hi"]) // 2
    st["mid"] = mid
    return f"CUT {cut_spec(st['submission']['lists'], mid)}"


def cut_pass(run: Path) -> str | None:
    """The event path of a cut play's last played work call: the last list of the cut submission
    that played any (from the probe's submissions.tsv)."""
    for s in read_submissions(run):
        cut = [e for e in s["lists"] if "cut" in e]
        if not cut:
            continue
        last = None
        for e in cut:
            k, _, at = e["cut"].partition(" at ")
            if int(k.split()[0]) > 0 and at not in ("", "-"):
                last = at
        return last
    return None


def bisect_step(state: Path, ca: Path, cb: Path) -> str:
    st = json.loads(state.read_text())
    if "result" in st:
        return next_step(st)
    oa, ob = read_oracle(ca), read_oracle(cb)
    ha, hb = oa.get((st["frame"], "cut")), ob.get((st["frame"], "cut"))
    if ha is None or hb is None:
        st["result"] = {"error": f"a cut play has no cut hashes ({ca if ha is None else cb})"}
    else:
        differs = ha != hb
        st["steps"].append({"mid": st["mid"], "differs": differs})
        if differs:
            st["hi"] = st["mid"]
            st["hi_pass"] = cut_pass(ca)
        else:
            st["lo"] = st["mid"]
    out = next_step(st)
    state.write_text(json.dumps(st, indent=1))
    return out


# --- classes and verdict --------------------------------------------------------------------


def dump_meta(run: Path, frame: int, key: tuple) -> dict | None:
    kind, address, sub, variant = key
    name = f"{KIND.get(kind, kind)}-{address:x}-{sub}-{variant:016x}"
    p = run / "dump" / str(frame) / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None


ZERO_SHARE = 0.99
DARK_MEAN = 2.0


def trivial_rgb(px) -> str | None:
    """``larp_gpu::replay::png::Image::trivial`` on an (h, w, >=3) uint8 array."""
    import numpy as np

    rgb = np.asarray(px)[..., :3].astype(np.float64)
    n = rgb.shape[0] * rgb.shape[1]
    if n == 0:
        return "no pixels"
    share = float((rgb == 0).all(-1).sum()) / n
    mean = float((rgb @ np.array([0.2126, 0.7152, 0.0722])).sum()) / n
    if share >= ZERO_SHARE:
        return f"{share * 100:.2f}% of its pixels black"
    if mean < DARK_MEAN:
        return f"mean luminance {mean:.2f} of 255"
    return None


def picture_trivial(run: Path, frame: int) -> tuple[str, str | None]:
    """(``trivial`` | ``ok`` | ``none`` | ``unchecked``, why) for the run's ``present/<frame>.png``."""
    p = run / "present" / f"{frame:06}.png"
    if not p.is_file():
        return "none", None
    try:
        try:
            from PIL import Image as PImage
            import numpy as np

            px = np.asarray(PImage.open(p).convert("RGB"))
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "perc-verify"))
            import perc_verify as pv  # noqa: E402

            img = pv.read_png(p)
            if img.codes is None or img.kind != "sdr8":
                return "unchecked", f"{p.name}: not an 8-bit picture"
            px = img.codes
        why = trivial_rgb(px)
    except ImportError as e:
        return "unchecked", f"no numpy ({e})"
    return ("trivial", why) if why else ("ok", None)


def piece_class(key: tuple, meta: dict | None) -> str:
    """``picture``, ``colour`` (may differ under the perceptual tier), ``depth`` (geometry: never),
    or ``exact``."""
    kind = key[0]
    if kind == PRESENT_KIND:
        return "picture"
    if kind in (2, 3):
        return "depth"
    if kind == 1 and meta is not None:
        fmt = int(meta.get("format", -1))
        if fmt in DEPTH_ONLY:
            return "depth"
        if fmt in COLOUR_FORMATS and fmt not in DEPTH_FORMATS:
            return "colour"
    return "exact"


def picture_metrics(a: Path, b: Path, out: Path | None, stem: str, maps: bool) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "perc-verify"))
    import perc_verify as pv  # noqa: E402  (HOME-3061)

    ia, ib = pv.load(a), pv.load(b)
    r = pv.compare(ia, ib, want_maps=maps)
    if maps and out is not None and not r.get("identical"):
        r["maps"] = [str(p) for p in pv.write_heatmaps(r, ia, out, stem)]
    r.pop("_maps", None)
    return r


def raw_texture_diff(a: Path, b: Path, out: Path | None, stem: str, maps: bool) -> dict:
    """Bytes of two dumps of one texture subresource: how many texels and rows differ, and a
    heatmap of the differing texels (byte level; no colour meaning assumed)."""
    ja = json.loads(a.with_suffix(".json").read_text())
    da, db = a.read_bytes(), b.read_bytes()
    r = {"format": ja.get("format"), "width": ja.get("width"), "height": ja.get("height"),
         "bytes_equal": da == db}
    if da == db or len(da) != len(db):
        if len(da) != len(db):
            r["note"] = f"sizes differ ({len(da)} vs {len(db)})"
        return r
    try:
        import numpy as np
    except ImportError:
        r["differing_bytes"] = sum(x != y for x, y in zip(da, db))
        return r
    w, h, pitch = int(ja["width"]), int(ja["height"]), int(ja.get("row_pitch") or 0)
    xa, xb = np.frombuffer(da, np.uint8), np.frombuffer(db, np.uint8)
    rows = len(da) // pitch if pitch else 0
    if rows and pitch:
        ma = xa[: rows * pitch].reshape(rows, pitch) != xb[: rows * pitch].reshape(rows, pitch)
        bpp = max(1, (pitch // max(w, 1)))
        texels = ma[:, : w * bpp].reshape(rows, w, bpp).any(-1)
        r["texels_differing"] = int(texels.sum())
        r["texels"] = int(texels.size)
        ys, xs = np.nonzero(texels)
        r["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
        if maps and out is not None:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            out.mkdir(parents=True, exist_ok=True)
            plt.imsave(p := out / f"{stem}-texels.png", texels[:h], cmap="magma", vmin=0, vmax=1)
            r["maps"] = [str(p)]
    return r


def live_png_compare(capture: Path, run: Path) -> dict:
    """The capture's live LARP_CAPTURE PNGs against the replay's (same names): byte-identical or not."""
    a, b = capture / "png", run / "png"
    if not a.is_dir() or not b.is_dir():
        return {"available": False}
    rows = {}
    for p in sorted(a.glob("*.png")):
        q = b / p.name
        if q.is_file():
            rows[p.name] = hashlib.sha256(p.read_bytes()).hexdigest() == hashlib.sha256(q.read_bytes()).hexdigest()
    return {"available": True, "compared": len(rows), "identical": sum(rows.values()),
            "different": sorted(k for k, v in rows.items() if not v)}


def verdict(args) -> dict:
    tier = args.tier
    base, cand = Path(args.base), Path(args.cand)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"capture": args.capture, "tier": tier, "base": str(base), "cand": str(cand), "frames": {}}
    cmp = compare_runs(base, cand)
    det = compare_runs(base, Path(args.base2)) if args.base2 else None
    nondet = set(differing_frames(det)) if det else set()
    rep["base_deterministic"] = None if det is None else not nondet
    rep["base_nondeterministic_frames"] = sorted(nondet)
    if args.capture and (Path(args.capture) / "golden" / "oracle.tsv").is_file():
        g = Path(args.capture) / "golden"
        rep["golden_vs_base"] = {fr: f["state"] for fr, f in compare_runs(g, base)["frames"].items()}
        rep["golden_vs_cand"] = {fr: f["state"] for fr, f in compare_runs(g, cand)["frames"].items()}
    if args.capture:
        rep["live_png_vs_base"] = live_png_compare(Path(args.capture), base)
        rep["live_png_vs_cand"] = live_png_compare(Path(args.capture), cand)
    probe = compare_runs(Path(args.probe_a), Path(args.probe_b)) if args.probe_a and args.probe_b else None
    bis = json.loads(Path(args.bisect).read_text()) if args.bisect and Path(args.bisect).is_file() else None
    worst = "EXACT"
    rank = {"EXACT": 0, "PASS": 1, "CHANGED": 1, "REVIEW": 2, "INCONCLUSIVE": 3, "TRIVIAL": 4, "FAIL": 4}
    rows = []
    for fr, f in sorted(cmp["frames"].items()):
        fv: dict = {"state": f["state"], "picture": f.get("picture")}
        if fr in nondet:
            fv["verdict"], fv["why"] = "INCONCLUSIVE", ["the base replay differs from itself in this frame"]
        elif f["state"] == "missing":
            fv["verdict"], fv["why"] = "FAIL", ["the frame is missing from one replay"]
        elif f["state"] == "equal":
            fv["verdict"], fv["why"] = "EXACT", []
        else:
            roots = ([base] + ([Path(args.probe_a)] if args.probe_a else []),
                     [cand] + ([Path(args.probe_b)] if args.probe_b else []))
            fv.update(frame_verdict(fr, f, roots, base, cand, tier, out, args.maps, probe))
        sides = {"base": picture_trivial(base, fr), "cand": picture_trivial(cand, fr)}
        fv["picture_check"] = {k: v[0] for k, v in sides.items()}
        triv = [f"{k} picture: {v[1]}" for k, v in sides.items() if v[0] == "trivial"]
        unchecked = [f"{k} picture unchecked: {v[1]}" for k, v in sides.items() if v[0] == "unchecked"]
        if triv and fv["verdict"] != "FAIL":
            fv["verdict"], fv["why"] = "TRIVIAL", triv + list(fv.get("why", []))
        elif triv:
            fv["why"] = triv + list(fv["why"])
        elif unchecked and fv["verdict"] in ("EXACT", "PASS", "CHANGED"):
            fv["verdict"], fv["why"] = "INCONCLUSIVE", unchecked + list(fv.get("why", []))
        if bis and bis.get("frame") == fr:
            fv["first_difference"] = {"checkpoint": bis.get("first_checkpoint"), "submission": bis.get("submission"),
                                      "result": bis.get("result"), "steps": len(bis.get("steps", []))}
        rep["frames"][fr] = fv
        worst = max(worst, fv["verdict"], key=rank.__getitem__)
        pic = fv.get("picture_metrics") or {}
        rows.append({"capture": Path(args.capture).name if args.capture else "", "frame": fr, "tier": tier,
                     "verdict": fv["verdict"], "state": f["state"],
                     **{k: pic.get(k) for k in ("pixels_changed", "flip_mean", "flip_p99", "flip_max",
                                                "pq_codes_max", "pq_codes_p999", "nits_abs_max", "new_nonfinite",
                                                "geometry_shift_tiles", "verdict")}})
    if tier == "perceptual":
        rep["temporal"] = temporal(rep["frames"])
        if rep["temporal"].get("drift"):
            worst = "FAIL"
    rep["verdict"] = worst
    (out / "verdict.json").write_text(json.dumps(rep, indent=1, default=str))
    with (out / "frames.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["frame"])
        w.writeheader()
        w.writerows(rows)
    (out / "verdict.md").write_text(render_md(rep))
    return rep


def first_dump(roots: list[Path], frame: int, name: str) -> Path | None:
    for r in roots:
        p = r / "dump" / str(frame) / f"{name}.bin"
        if p.is_file():
            return p
    return None


def frame_verdict(fr: int, f: dict, roots: tuple[list[Path], list[Path]], base: Path, cand: Path, tier: str,
                  out: Path, maps: bool, probe: dict | None) -> dict:
    end = f["checkpoints"][""]
    keys = [tuple(k) for k in end["different"]] + [tuple(k) for k in end["only_a"] + end["only_b"]]
    classes: dict[str, list] = {"picture": [], "colour": [], "depth": [], "exact": []}
    pieces = {}
    for k in keys:
        meta = next(filter(None, (dump_meta(r, fr, k) for r in roots[1] + roots[0])), None)
        c = piece_class(k, meta)
        classes[c].append(k)
        if c != "picture" and meta is not None:
            name = f"{KIND.get(k[0], k[0])}-{k[1]:x}-{k[2]}-{k[3]:016x}"
            pa, pb = first_dump(roots[0], fr, name), first_dump(roots[1], fr, name)
            if pa and pb:
                pieces[key_str(k)] = {"class": c, **raw_texture_diff(pa, pb, out / "maps" / str(fr), name, maps)}
    r: dict = {"differing": {c: [key_str(k) for k in v] for c, v in classes.items() if v}, "pieces": pieces}
    pa, pb = base / "present" / f"{fr:06}.bin", cand / "present" / f"{fr:06}.bin"
    if classes["picture"] and pa.is_file() and pb.is_file():
        try:
            r["picture_metrics"] = picture_metrics(pa, pb, out / "maps" / str(fr), f"{fr:06}", maps)
        except Exception as e:  # noqa: BLE001  (a missing numpy/flip is a reportable state, not a crash)
            r["picture_metrics"] = {"error": f"{type(e).__name__}: {e}"}
    pm = r.get("picture_metrics") or {}
    why = []
    if tier == "exact":
        why.append(f"{len(keys)} pieces differ")
        r["verdict"] = "FAIL"
    elif tier == "fix":
        if pm.get("new_nonfinite"):
            why.append(f"new NaN/Inf pixels: {pm['new_nonfinite']}")
        r["verdict"] = "FAIL" if why else "CHANGED"
    else:
        if classes["depth"]:
            why.append(f"depth/geometry pieces differ: {len(classes['depth'])}")
        exact_first = []
        if classes["exact"] and probe is not None and fr in probe["frames"]:
            pf = probe["frames"][fr]
            first_seen: dict = {}
            for cp, c in pf["checkpoints"].items():
                for k in c.get("different", []):
                    first_seen.setdefault(tuple(k), cp)
            order = checkpoint_order({(fr, cp): {} for cp in pf["checkpoints"]})[fr]
            pos = {cp: i for i, cp in enumerate(order)}
            colour_first = min((pos[first_seen[k]] for k in classes["colour"] if k in first_seen), default=None)
            for k in classes["exact"]:
                at = pos.get(first_seen.get(k), None)
                if colour_first is None or at is None or at <= colour_first:
                    exact_first.append(k)
            r["propagated_unproven"] = [key_str(k) for k in classes["exact"] if k not in exact_first]
        elif classes["exact"]:
            exact_first = classes["exact"]
        if exact_first:
            why.append(f"exact pieces differ before any colour target does: {len(exact_first)}")
        pv = pm.get("verdict")
        if classes["picture"] and pv is None:
            why.append("picture differs and has no metrics (" + pm.get("error", "no present .bin") + ")")
        if why:
            r["verdict"] = "FAIL"
        elif pv == "FAIL":
            r["verdict"], why = "FAIL", list(pm.get("reasons", []))
        elif pv == "REVIEW" or r.get("propagated_unproven"):
            r["verdict"] = "REVIEW"
            why += list(pm.get("reasons", []))
            if r.get("propagated_unproven"):
                why.append(f"propagated-unproven: exact pieces differ after colour did (order only, no read sets): "
                           f"{len(r['propagated_unproven'])}")
        else:
            r["verdict"] = "PASS"
    r["why"] = why
    return r


PLATEAU_FRAMES = 60


def temporal(frames: dict) -> dict:
    """The picture's error over the frames (an EXACT frame is 0): sustained growth means compounding
    temporal feedback (FAIL); a plateau is judged only over >= 60 frames."""
    rows = [{"flip_mean": (f.get("picture_metrics") or {}).get("flip_mean", 0.0) or 0.0}
            for _, f in sorted(frames.items(), key=lambda x: int(x[0]))]
    if len(rows) < 4 or not any(r["flip_mean"] for r in rows):
        return {"frames": len(rows), "judged": False, "note": "no picture error to follow"}
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "perc-verify"))
    try:
        import perc_verify as pv  # noqa: E402  (HOME-3061)
    except ImportError as e:
        return {"frames": len(rows), "judged": False, "note": f"no numpy: {e}"}
    d = pv.drift(rows)
    d["judged"] = bool(d["drift"]) or len(rows) >= PLATEAU_FRAMES
    if not d["judged"]:
        d["note"] = f"no growth seen, but a plateau needs >= {PLATEAU_FRAMES} frames"
    return d


def render_md(rep: dict) -> str:
    L = [f"# Replay oracle: {Path(rep['capture']).name if rep.get('capture') else 'capture'}",
         "", f"**Verdict: {rep['verdict']}** (tier `{rep['tier']}`)", "",
         f"- base `{rep['base']}`", f"- candidate `{rep['cand']}`",
         f"- base deterministic: {rep['base_deterministic']}"]
    for k in ("golden_vs_base", "golden_vs_cand"):
        if k in rep:
            v = rep[k]
            L.append(f"- {k.replace('_', ' ')}: {sum(s == 'equal' for s in v.values())}/{len(v)} frames equal")
    for k in ("live_png_vs_base", "live_png_vs_cand"):
        v = rep.get(k) or {}
        if v.get("available"):
            L.append(f"- {k.replace('_', ' ')}: {v['identical']}/{v['compared']} byte-identical")
    L += ["", "| frame | verdict | pieces differing | picture | FLIP mean / p99 / max | PQ steps max | max Δnits | first difference |",
          "|---|---|---|---|---|---|---|---|"]
    for fr, f in rep["frames"].items():
        pm = f.get("picture_metrics") or {}
        d = f.get("differing", {})
        nd = ", ".join(f"{c} {len(v)}" for c, v in d.items()) or "-"
        flip = (f"{pm['flip_mean']:.4f} / {pm['flip_p99']:.4f} / {pm['flip_max']:.3f}" if "flip_mean" in pm else "-")
        fd = f.get("first_difference") or {}
        res = fd.get("result") or {}
        where = "-"
        if res.get("work_call") is not None:
            where = (f"{fd.get('checkpoint')} list {res.get('list_index')} call {res.get('work_call')}"
                     f" `{res.get('pass') or '|'.join(res.get('list_passes', []))}`")
        elif fd.get("checkpoint"):
            where = str(fd["checkpoint"])
        L.append(f"| {fr} | {f['verdict']} | {nd} | {f.get('picture') or '-'} | {flip} | "
                 f"{pm.get('pq_codes_max', '-') if pm else '-'} | {pm.get('nits_abs_max', '-') if pm else '-'} | {where} |")
    t = rep.get("temporal")
    if t:
        L += ["", f"Temporal (picture error over frames): drift={t.get('drift')} judged={t.get('judged')} "
                  f"rho={t.get('spearman_rho', '-')} growth={t.get('growth', '-')} {t.get('note', '')}"]
    bad = {fr: f["why"] for fr, f in rep["frames"].items() if f.get("why")}
    if bad:
        L += ["", "## Why"] + [f"- frame {fr}: " + "; ".join(map(str, w)) for fr, w in bad.items()]
    return "\n".join(L) + "\n"


def summary(root: Path) -> dict:
    rank = {"EXACT": 0, "PASS": 1, "CHANGED": 1, "REVIEW": 2, "INCONCLUSIVE": 3, "TRIVIAL": 4, "FAIL": 4}
    caps = {}
    for v in sorted(root.glob("*/verdict/verdict.json")):
        r = json.loads(v.read_text())
        frames = r["frames"]
        caps[v.parent.parent.name] = {"verdict": r["verdict"], "frames": len(frames),
                                      "exact": sum(f["verdict"] == "EXACT" for f in frames.values()),
                                      "differing": sum(f["verdict"] != "EXACT" for f in frames.values())}
    overall = max((c["verdict"] for c in caps.values()), key=rank.__getitem__, default="NONE")
    s = {"verdict": overall, "captures": caps}
    (root / "summary.json").write_text(json.dumps(s, indent=1))
    L = [f"# Replay oracle library verdict: **{overall}**", "", "| capture | verdict | frames | bit-identical | differing |",
         "|---|---|---|---|---|"]
    L += [f"| {n} | {c['verdict']} | {c['frames']} | {c['exact']} | {c['differing']} |" for n, c in caps.items()]
    (root / "summary.md").write_text("\n".join(L) + "\n")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--out", type=Path)
    c.add_argument("--keys-out", type=Path, help="differing frame-end keys as a LARP_REPLAY_DUMP file")
    c.add_argument("--keys-frames", type=int, default=3, help="only the first N differing frames in --keys-out")
    b = sp.add_parser("bisect")
    bsp = b.add_subparsers(dest="bcmd", required=True)
    bi = bsp.add_parser("init")
    bi.add_argument("pa", type=Path)
    bi.add_argument("pb", type=Path)
    bi.add_argument("--frame", type=int, required=True)
    bi.add_argument("--state", type=Path, required=True)
    bs = bsp.add_parser("step")
    bs.add_argument("state", type=Path)
    bs.add_argument("ca", type=Path)
    bs.add_argument("cb", type=Path)
    v = sp.add_parser("verdict")
    v.add_argument("--capture", default="")
    v.add_argument("--base", required=True)
    v.add_argument("--base2")
    v.add_argument("--cand", required=True)
    v.add_argument("--probe-a")
    v.add_argument("--probe-b")
    v.add_argument("--bisect")
    v.add_argument("--tier", choices=["exact", "perceptual", "fix"], default="exact")
    v.add_argument("--out", required=True)
    v.add_argument("--maps", action="store_true", help="heatmaps (game-derived: private machines only)")
    s = sp.add_parser("summary")
    s.add_argument("root", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        cmp = compare_runs(a.a, a.b)
        diff = differing_frames(cmp)
        if a.out:
            a.out.write_text(json.dumps(cmp, indent=1))
        n = write_keys(cmp, a.keys_out, diff[: a.keys_frames]) if a.keys_out else 0
        print(f"oracle compare: {len(cmp['frames'])} frames, {len(diff)} differ"
              + (f" (first {diff[0]})" if diff else "") + (f"; {n} keys" if a.keys_out else ""))
        print("DIFFERING " + ",".join(map(str, diff)))
        return 2 if diff else 0
    if a.cmd == "bisect":
        print(bisect_init(a.pa, a.pb, a.frame, a.state) if a.bcmd == "init" else bisect_step(a.state, a.ca, a.cb))
        return 0
    if a.cmd == "verdict":
        r = verdict(a)
        print(f"oracle verdict: {r['verdict']}")
        return 0
    r = summary(a.root)
    print(f"oracle summary: {r['verdict']} over {len(r['captures'])} captures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
