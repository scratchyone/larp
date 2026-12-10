#!/usr/bin/env python3
"""perc-verify: does a LARP_PERCEPTUAL frame (B) differ perceptibly from the exact build's frame (A)?

Inputs are matched captures of the same frame, at full resolution where the
capture path allows. Readers:

- raw + meta (the replay lab's subresource dumps): ``<x>.bin`` with ``<x>.json``
  holding ``format`` (DXGI name or number), ``width``, ``height``, ``row_pitch``
  and ``color_space`` (``pq2020`` | ``scrgb`` | ``srgb`` | ``linear709``).
- PNG, 16-bit RGB, as larp's ``LARP_CAPTURE`` writes the presented frame (10-bit
  codes widened as ``c << 6 | c >> 4``; cICP 9/16 marks PQ BT.2020). 8-bit sRGB
  PNGs are read as SDR.
- DDS with a DX10 header (RenderDoc / PIX texture saves): R16G16B16A16_FLOAT,
  R32G32B32A32_FLOAT, R10G10B10A2_UNORM, R8G8B8A8_UNORM(_SRGB), B8G8R8A8_UNORM(_SRGB).
- EXR (RenderDoc saves): linear, read as scRGB (1.0 = 80 nits) unless told otherwise.
- NPY: float linear scRGB, for tests.

Every image becomes linear light in nits in its own primaries; PQ codes are kept
when the container has them. Metrics per pair: HDR-FLIP (NVIDIA flip-evaluator),
absolute error in nits, error in PQ code steps (perceptually uniform), new
non-finite pixels, an HDR highlight check, and a 1-pixel geometry-shift detector.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCRGB_NITS = 80.0

# --- transfer functions -----------------------------------------------------------------

M1, M2 = 2610 / 16384, 2523 / 4096 * 128
C1, C2, C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32


def pq_to_nits(e: np.ndarray) -> np.ndarray:
    p = np.power(np.clip(e, 0.0, 1.0), 1.0 / M2)
    return 10000.0 * np.power(np.maximum(p - C1, 0.0) / (C2 - C3 * p), 1.0 / M1)


def nits_to_pq(y: np.ndarray) -> np.ndarray:
    l = np.power(np.clip(y, 0.0, 10000.0) / 10000.0, M1)
    return np.power((C1 + C2 * l) / (1.0 + C3 * l), M2)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


BT2020_TO_709 = np.array(
    [[1.6604910, -0.5876411, -0.0728499], [-0.1245505, 1.1328999, -0.0083494], [-0.0181508, -0.1005789, 1.1187297]]
)
LUMA = {"bt709": np.array([0.2126, 0.7152, 0.0722]), "bt2020": np.array([0.2627, 0.6780, 0.0593])}


@dataclass
class Image:
    nits: np.ndarray  # HxWx3 float64, linear light in nits, in `primaries`
    primaries: str  # "bt709" | "bt2020"
    kind: str  # "pq10" | "float16" | "float32" | "sdr8"
    codes: np.ndarray | None = None  # HxWx3 integer codes (PQ / 8-bit), when the container has them
    source: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def luminance(self) -> np.ndarray:
        return self.nits @ LUMA[self.primaries]

    def linear709_scrgb(self) -> np.ndarray:
        rgb = self.nits if self.primaries == "bt709" else self.nits @ BT2020_TO_709.T
        return rgb / SCRGB_NITS


# --- readers ------------------------------------------------------------------------------

DXGI = {
    "R32G32B32A32_FLOAT": 2,
    "R16G16B16A16_FLOAT": 10,
    "R10G10B10A2_UNORM": 24,
    "R8G8B8A8_UNORM": 28,
    "R8G8B8A8_UNORM_SRGB": 29,
    "B8G8R8A8_UNORM": 87,
    "B8G8R8A8_UNORM_SRGB": 91,
}


def from_texels(fmt: int, w: int, h: int, pitch: int, data: bytes, color_space: str, source: str) -> Image:
    rows = np.frombuffer(data, np.uint8)[: pitch * h].reshape(h, pitch)
    if fmt in (10, 2):
        dt, bpp = (np.float16, 8) if fmt == 10 else (np.float32, 16)
        px = rows[:, : w * bpp].copy().view(dt).reshape(h, w, 4)[..., :3].astype(np.float64)
        cs = color_space or "scrgb"
        if cs == "scrgb":
            return Image(px * SCRGB_NITS, "bt709", "float16" if fmt == 10 else "float32", source=source)
        if cs == "linear709":
            return Image(px, "bt709", "float16" if fmt == 10 else "float32", source=source,
                         notes=["values taken as nits (linear709)"])
        raise ValueError(f"{source}: float format with color_space {cs!r} not handled")
    if fmt == 24:
        v = rows[:, : w * 4].copy().view("<u4").reshape(h, w)
        codes = np.stack([v & 0x3FF, (v >> 10) & 0x3FF, (v >> 20) & 0x3FF], -1).astype(np.int32)
        return pq10_image(codes, color_space or "pq2020", source)
    if fmt in (28, 29, 87, 91):
        px = rows[:, : w * 4].reshape(h, w, 4)[..., :3].astype(np.int32)
        if fmt in (87, 91):
            px = px[..., ::-1]
        return sdr8_image(np.ascontiguousarray(px), source)
    raise ValueError(f"{source}: DXGI format {fmt} not handled")


def pq10_image(codes: np.ndarray, color_space: str, source: str) -> Image:
    if color_space != "pq2020":
        raise ValueError(f"{source}: 10-bit container with color_space {color_space!r} not handled")
    lut = pq_to_nits(np.arange(1024) / 1023.0)
    return Image(lut[codes], "bt2020", "pq10", codes=codes, source=source)


def sdr8_image(codes: np.ndarray, source: str, paper_white: float = 80.0) -> Image:
    nits = srgb_to_linear(codes / 255.0) * paper_white
    return Image(nits, "bt709", "sdr8", codes=codes, source=source,
                 notes=["8-bit SDR: already tone-mapped, not an HDR measurement"])


def read_raw(path: Path) -> Image:
    meta = json.loads(path.with_suffix(".json").read_text())
    if int(meta.get("depth", 1)) != 1:
        raise ValueError(f"{path}: 3D subresource (depth {meta['depth']}) not handled")
    fmt = meta["format"]
    fmt = DXGI[fmt.removeprefix("DXGI_FORMAT_")] if isinstance(fmt, str) else int(fmt)
    w, h = int(meta["width"]), int(meta["height"])
    pitch = int(meta.get("row_pitch", 0)) or w * {2: 16, 10: 8}.get(fmt, 4)
    img = from_texels(fmt, w, h, pitch, path.read_bytes(), meta.get("color_space", ""), str(path))
    if not meta.get("color_space"):
        img.notes.append("meta has no color_space: float read as scRGB, 10-bit as PQ BT.2020 (assumed)")
    return img


def read_dds(path: Path, color_space: str) -> Image:
    b = path.read_bytes()
    if b[:4] != b"DDS ":
        raise ValueError(f"{path}: not a DDS file")
    h, w, pitch = struct.unpack_from("<III", b, 12)
    if b[84:88] != b"DX10":
        raise ValueError(f"{path}: only DX10-header DDS is read")
    fmt = struct.unpack_from("<I", b, 128)[0]
    bpp = {2: 16, 10: 8}.get(fmt, 4)
    return from_texels(fmt, w, h, w * bpp, b[148:], color_space, str(path))


def read_png(path: Path) -> Image:
    b = path.read_bytes()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    at, idat, cicp = 8, bytearray(), None
    while at < len(b):
        n = struct.unpack_from(">I", b, at)[0]
        kind, data = b[at + 4: at + 8], b[at + 8: at + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            idat += data
        elif kind == b"cICP":
            cicp = tuple(data)
        at += 12 + n
    if ctype not in (2, 6) or depth not in (8, 16) or interlace:
        raise ValueError(f"{path}: PNG colour type {ctype} depth {depth} interlace {interlace} not handled")
    chans = 3 if ctype == 2 else 4
    bpp = chans * depth // 8
    raw = np.frombuffer(zlib.decompress(bytes(idat)), np.uint8).reshape(h, 1 + w * bpp)
    out = np.zeros((h, w * bpp), np.uint8)
    prev = np.zeros(w * bpp, np.int32)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 0xFF
        else:
            cur = np.zeros_like(line)
            for x in range(w * bpp):
                a = cur[x - bpp] if x >= bpp else 0
                c = prev[x - bpp] if x >= bpp else 0
                up = prev[x]
                if f == 1:
                    p = a
                elif f == 3:
                    p = (a + up) >> 1
                else:
                    pa, pb, pc = abs(up - c), abs(a - c), abs(a + up - 2 * c)
                    p = a if pa <= pb and pa <= pc else (up if pb <= pc else c)
                cur[x] = (line[x] + p) & 0xFF
        out[y] = cur
        prev = cur
    if depth == 16:
        px = out.view(">u2").reshape(h, w, chans)[..., :3].astype(np.int32)
        codes = px >> 6
        if not np.array_equal((codes << 6) | (codes >> 4), px):
            raise ValueError(f"{path}: 16-bit PNG is not larp's widened 10-bit codes")
        if cicp is not None and cicp[:2] != (9, 16):
            raise ValueError(f"{path}: cICP {cicp} is not PQ BT.2020")
        img = pq10_image(codes, "pq2020", str(path))
        if cicp is None:
            img.notes.append("no cICP chunk: assumed PQ BT.2020 (larp writes cICP only while HDR is active)")
        return img
    return sdr8_image(out.reshape(h, w, chans)[..., :3].astype(np.int32), str(path))


def read_exr(path: Path, color_space: str) -> Image:
    import OpenEXR

    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        if "RGB" in ch or "RGBA" in ch:
            px = np.asarray(ch.get("RGB", ch.get("RGBA")).pixels)[..., :3]
        else:
            px = np.stack([np.asarray(ch[c].pixels) for c in "RGB"], -1)
    scale = SCRGB_NITS if (color_space or "scrgb") == "scrgb" else 1.0
    return Image(px.astype(np.float64) * scale, "bt709", "float32", source=str(path))


def load(path: str | Path, color_space: str = "") -> Image:
    p = Path(path)
    s = p.suffix.lower()
    if s == ".bin":
        return read_raw(p)
    if s == ".png":
        return read_png(p)
    if s == ".dds":
        return read_dds(p, color_space)
    if s == ".exr":
        return read_exr(p, color_space)
    if s == ".npy":
        return Image(np.load(p).astype(np.float64)[..., :3] * SCRGB_NITS, "bt709", "float32", source=str(p))
    raise ValueError(f"{p}: unknown capture type {s}")


# --- metrics ------------------------------------------------------------------------------

# Proposed gates (see README "Thresholds"). PASS needs every one; a FAIL gate is an
# invariant the perceptual tier must never break (a classifier bug, not a judgement call).
THRESHOLDS = {
    "flip_mean": 0.002,
    "flip_p99": 0.02,
    "flip_max": 0.10,
    "pq_codes_max": 2.05,
    "pq_codes_p999": 1.05,
    "highlight_iou_min": 0.98,
    "highlight_centroid_px": 0.25,
    "highlight_peak_pq_codes": 1.05,
}
FAIL_GATES = ("new_nonfinite", "geometry_shift_tiles")

TILE = 16
SHIFT_MIN_ERR = 4.0  # mean squared PQ-code error a tile needs before the shift test looks at it
SHIFT_RATIO = 0.25  # a neighbour offset must explain >= 75% of the tile's error


def pq_codes(y: np.ndarray) -> np.ndarray:
    """Luminance in 10-bit PQ code steps (float): equal steps are roughly equal visibility."""
    return nits_to_pq(y) * 1023.0


def geometry_shift(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Tiles where B looks like A moved by one pixel: B's error to A drops by 4x or more
    when B is compared against A offset by one pixel in some direction."""
    h, w = qa.shape
    th, tw = h // TILE, w // TILE
    if th == 0 or tw == 0:
        return np.zeros((0, 0), bool)

    def tile_mse(d):
        d = d[: th * TILE, : tw * TILE] ** 2
        return d.reshape(th, TILE, tw, TILE).mean(axis=(1, 3))

    e0 = tile_mse(qb - qa)
    best = np.full_like(e0, np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                best = np.minimum(best, tile_mse(qb - np.roll(qa, (dy, dx), (0, 1))))
    return (e0 >= SHIFT_MIN_ERR) & (best <= SHIFT_RATIO * e0)


HIGHLIGHT_FRACS = (0.001, 0.01)
BLOB_PEAK = 4.0  # a blob is a highlight when its peak stands this many PQ steps above t (in A or B)


def highlights(ya: np.ndarray, yb: np.ndarray, band: float = 2.0) -> dict:
    """Do the brightest pixels stay where they are and as bright? For the brightest 0.1% and 1%
    of A (threshold t from A, applied to both): overlap of the sets, and per highlight blob
    (connected pixels above t in A or B) the shift of its centroid weighted by how far each pixel
    is above t in PQ steps. Weighting by height above t keeps jitter at the edge of a set from
    moving centroids, and only blobs that peak BLOB_PEAK steps above t are judged (a plateau
    sitting on t, like sky, is not a highlight). A pixel counts against the overlap only when it
    is more than `band` PQ steps on the other side of t in the other image (bigger changes than
    that already fail the PQ-step gates)."""
    from scipy import ndimage

    qa, qb = pq_codes(ya), pq_codes(yb)
    out: dict = {}
    worst_iou, worst_shift, unmatched = 1.0, 0.0, 0
    for frac in HIGHLIGHT_FRACS:
        t = np.quantile(ya, 1.0 - frac)
        qt = float(pq_codes(np.array(t)))
        ta, tb = qa >= qt, qb >= qt
        lost, gained = ta & (qb < qt - band), tb & (qa < qt - band)
        union = np.count_nonzero(ta | tb)
        iou = 1.0 - (lost.sum() + gained.sum()) / union if union else 1.0
        wa, wb = np.where(ta, qa - qt, 0.0), np.where(tb, qb - qt, 0.0)
        labels, n = ndimage.label(ta | tb, structure=np.ones((3, 3)))
        idx = np.arange(1, n + 1)
        sa, sb = ndimage.sum(wa, labels, idx), ndimage.sum(wb, labels, idx)
        peak = np.zeros(n + 1)
        inside = labels > 0
        np.maximum.at(peak, labels[inside], np.maximum(wa, wb)[inside])
        peak = peak[1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            ca = np.array(ndimage.center_of_mass(wa, labels, idx)).reshape(-1, 2)
            cb = np.array(ndimage.center_of_mass(wb, labels, idx)).reshape(-1, 2)
        judged = np.asarray(peak) >= BLOB_PEAK
        one_sided = judged & ((sa == 0) | (sb == 0))
        both = judged & ~one_sided
        shift = float(np.hypot(*(ca[both] - cb[both]).T).max()) if both.any() else 0.0
        if one_sided.any():
            shift = float("inf")
        key = f"top{frac * 100:g}pct"
        out[f"highlight_{key}_threshold_nits"] = float(t)
        out[f"highlight_{key}_iou"] = float(iou)
        out[f"highlight_{key}_blobs"] = int(judged.sum())
        out[f"highlight_{key}_centroid_px"] = shift
        worst_iou, worst_shift = min(worst_iou, iou), max(worst_shift, shift)
        unmatched += int(one_sided.sum())
    pa, pb = float(ya.max()), float(yb.max())
    out.update({
        "highlight_iou": worst_iou,
        "highlight_centroid_px": worst_shift,
        "highlight_blobs_unmatched": unmatched,
        "peak_nits_a": pa,
        "peak_nits_b": pb,
        "peak_delta_nits": pb - pa,
        "highlight_peak_pq_codes": float(abs(pq_codes(np.array(pb)) - pq_codes(np.array(pa)))),
    })
    return out


def compare(a: Image, b: Image, ppd: float | None = None, want_maps: bool = False) -> dict:
    if a.nits.shape != b.nits.shape:
        raise ValueError(f"size differs: {a.nits.shape} vs {b.nits.shape}")
    if (a.kind, a.primaries) != (b.kind, b.primaries):
        raise ValueError(f"containers differ: {a.kind}/{a.primaries} vs {b.kind}/{b.primaries}")
    r: dict = {"width": a.nits.shape[1], "height": a.nits.shape[0], "kind": a.kind, "primaries": a.primaries}
    fa, fb = np.isfinite(a.nits).all(-1), np.isfinite(b.nits).all(-1)
    r["nonfinite_a"] = int((~fa).sum())
    r["nonfinite_b"] = int((~fb).sum())
    r["new_nonfinite"] = int((fa & ~fb).sum())
    ok = fa & fb
    na, nb = np.where(ok[..., None], a.nits, 0.0), np.where(ok[..., None], b.nits, 0.0)

    d = np.abs(nb - na).max(-1)
    r["identical"] = bool(np.array_equal(a.codes, b.codes) if a.codes is not None else
                          np.array_equal(np.nan_to_num(a.nits), np.nan_to_num(b.nits)) and not r["new_nonfinite"])
    r["pixels_changed"] = int(np.count_nonzero(d))
    r["max_abs_nits"] = float(d.max())
    r["p999_abs_nits"] = float(np.quantile(d, 0.999))
    ya, yb = na @ LUMA[a.primaries], nb @ LUMA[a.primaries]
    r["max_abs_luma_nits"] = float(np.abs(yb - ya).max())
    qa, qb = pq_codes(np.maximum(ya, 0)), pq_codes(np.maximum(yb, 0))
    dq = np.abs(qb - qa)
    r["pq_codes_max"] = float(dq.max())
    r["pq_codes_p999"] = float(np.quantile(dq, 0.999))
    if a.codes is not None:
        r["code_delta_max"] = int(np.abs(b.codes - a.codes).max())

    shift = geometry_shift(qa, qb)
    r["geometry_shift_tiles"] = int(shift.sum())
    if shift.any():
        ty, tx = np.nonzero(shift)
        r["geometry_shift_first"] = [int(ty[0] * TILE), int(tx[0] * TILE)]

    r.update(highlights(ya, yb))

    import flip_evaluator

    ra, rb = a.linear709_scrgb(), b.linear709_scrgb()
    neg = (ra < 0) | (rb < 0)
    r["flip_clamped_negative"] = int(neg.any(-1).sum())
    ra = np.where(ok[..., None], np.maximum(ra, 0), 0).astype(np.float32)
    rb = np.where(ok[..., None], np.maximum(rb, 0), 0).astype(np.float32)
    params = {"ppd": ppd} if ppd else {}
    fmap, fmean, used = flip_evaluator.evaluate(ra, rb, "HDR", applyMagma=False, parameters=params)
    fmap = fmap[..., 0]
    r["flip_mean"] = float(fmean)
    r["flip_median"] = float(np.median(fmap))
    r["flip_p99"] = float(np.quantile(fmap, 0.99))
    r["flip_max"] = float(fmap.max())
    r["flip_params"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in used.items()}

    r["verdict"], r["reasons"] = verdict(r)
    if want_maps:
        r["_maps"] = {"flip": fmap, "pq": dq, "nits": d, "shift": shift}
    return r


def verdict(r: dict) -> tuple[str, list[str]]:
    fails = [f"{g}={r[g]}" for g in FAIL_GATES if r[g]]
    if fails:
        return "FAIL", fails
    t, why = THRESHOLDS, []
    for k in ("flip_mean", "flip_p99", "flip_max", "pq_codes_max", "pq_codes_p999",
              "highlight_centroid_px", "highlight_peak_pq_codes"):
        if r[k] > t[k]:
            why.append(f"{k}={r[k]:.4g}>{t[k]}")
    if r["highlight_iou"] < t["highlight_iou_min"]:
        why.append(f"highlight_iou={r['highlight_iou']:.4f}<{t['highlight_iou_min']}")
    return ("REVIEW", why) if why else ("PASS", [])


# --- drift --------------------------------------------------------------------------------


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(y) == 0:
        return 0.0
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


DRIFT_RHO = 0.8
DRIFT_GROWTH = 2.0


def drift(rows: list[dict], key: str = "flip_mean") -> dict:
    """Error-vs-frame for N consecutive matched frames. Growth is flagged when the error rises
    with frame number (Spearman rho >= 0.8) and the last quarter's mean is >= 2x the first's."""
    y = np.array([r[key] for r in rows], float)
    n = len(y)
    q = max(1, n // 4)
    first, last = float(y[:q].mean()), float(y[-q:].mean())
    rho = spearman(np.arange(n), y)
    slope = float(np.polyfit(np.arange(n), y, 1)[0]) if n >= 2 else 0.0
    growth = last / first if first > 0 else (math.inf if last > 0 else 1.0)
    grows = rho >= DRIFT_RHO and growth >= DRIFT_GROWTH
    return {"metric": key, "frames": n, "spearman_rho": rho, "slope_per_frame": slope,
            "first_quarter_mean": first, "last_quarter_mean": last, "growth": growth, "drift": bool(grows)}


# --- output -------------------------------------------------------------------------------


def write_heatmaps(r: dict, a: Image, out: Path, stem: str) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = r["_maps"]
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.imsave(p := out / f"{stem}-flip.png", m["flip"], cmap="magma", vmin=0, vmax=1)
    paths.append(p)
    plt.imsave(p := out / f"{stem}-pqcodes.png", np.minimum(m["pq"], 4), cmap="inferno", vmin=0, vmax=4)
    paths.append(p)
    ref = np.clip(nits_to_pq(np.nan_to_num(a.luminance)), 0, 1)
    over = np.stack([ref] * 3, -1) * 0.6
    if m["shift"].size:
        big = np.kron(m["shift"], np.ones((TILE, TILE), bool))
        over[: big.shape[0], : big.shape[1]][big] = [1, 0, 1]
    over[(m["pq"] > THRESHOLDS["pq_codes_max"])] = [1, 0.15, 0.1]
    plt.imsave(p := out / f"{stem}-overlay.png", np.clip(over, 0, 1))
    paths.append(p)
    return paths


def plot_drift(rows: list[dict], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["frame"] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for axis, key in zip(ax, ("flip_mean", "flip_p99", "pq_codes_p999")):
        axis.plot(x, [r[key] for r in rows], ".-")
        axis.axhline(THRESHOLDS[key], color="r", lw=0.8, ls="--")
        axis.set_ylabel(key)
    ax[-1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(p := out / "drift.png", dpi=110)
    plt.close(fig)
    return p


SUMMARY_KEYS = ("verdict", "flip_mean", "flip_median", "flip_p99", "flip_max", "max_abs_nits", "p999_abs_nits",
                "pq_codes_max", "pq_codes_p999", "pixels_changed", "new_nonfinite", "geometry_shift_tiles",
                "highlight_iou", "highlight_centroid_px", "peak_delta_nits", "highlight_peak_pq_codes")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", help="exact capture (file), or a folder of frames with --drift")
    ap.add_argument("b", help="perceptual capture (file), or a folder of frames with --drift")
    ap.add_argument("--drift", action="store_true", help="compare same-named files of two folders as a frame sequence")
    ap.add_argument("--color-space", default="", help="for DDS/EXR without meta: scrgb | linear709 | pq2020")
    ap.add_argument("--ppd", type=float, default=None, help="FLIP pixels per degree (default: FLIP's 67)")
    ap.add_argument("--out", type=Path, default=None, help="folder for JSON/CSV and heatmaps (keep off Drive/git)")
    ap.add_argument("--maps", action="store_true", help="write heatmaps (game-derived: private machines only)")
    args = ap.parse_args(argv)

    if not args.drift:
        a, b = load(args.a, args.color_space), load(args.b, args.color_space)
        r = compare(a, b, args.ppd, want_maps=args.maps)
        if args.maps and args.out:
            write_heatmaps(r, a, args.out, Path(args.a).stem)
        r.pop("_maps", None)
        r["notes"] = sorted(set(a.notes + b.notes))
        text = json.dumps(r, indent=1)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{Path(args.a).stem}.json").write_text(text)
        print(text)
        return {"PASS": 0, "REVIEW": 1, "FAIL": 2}[r["verdict"]]

    da, db = Path(args.a), Path(args.b)
    names = sorted(p.name for p in da.iterdir()
                   if (db / p.name).exists() and p.suffix.lower() in (".bin", ".png", ".dds", ".exr", ".npy"))
    rows = []
    for i, name in enumerate(names):
        a, b = load(da / name, args.color_space), load(db / name, args.color_space)
        r = compare(a, b, args.ppd, want_maps=args.maps)
        if args.maps and args.out:
            write_heatmaps(r, a, args.out, Path(name).stem)
        r.pop("_maps", None)
        rows.append({"frame": i, "name": name, **{k: r[k] for k in SUMMARY_KEYS}})
        print(f"{i:4d} {name} {r['verdict']} flip_mean={r['flip_mean']:.5f} pq_max={r['pq_codes_max']:.2f}",
              file=sys.stderr)
    d = {k: drift(rows, k) for k in ("flip_mean", "flip_p99", "pq_codes_p999")}
    worst = max((r["verdict"] for r in rows), key=["PASS", "REVIEW", "FAIL"].index, default="PASS")
    summary = {"frames": len(rows), "worst_verdict": worst, "drift": d,
               "drift_flagged": any(v["drift"] for v in d.values())}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["frame", "name", *SUMMARY_KEYS])
            w.writeheader()
            w.writerows(rows)
        (args.out / "drift.json").write_text(json.dumps(summary, indent=1))
        plot_drift(rows, args.out)
    print(json.dumps(summary, indent=1))
    code = {"PASS": 0, "REVIEW": 1, "FAIL": 2}[worst]
    return max(code, 1) if summary["drift_flagged"] else code


if __name__ == "__main__":
    sys.exit(main())
