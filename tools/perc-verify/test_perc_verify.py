"""Each detector shown to fire on a synthetic HDR scene with a known injected error, and to stay
quiet on errors below the gates. Run: python -m pytest tools/perc-verify -q"""

import json
import struct
import zlib

import numpy as np
import pytest

import perc_verify as pv

H, W = 256, 384


def scene(highlight_at=(60, 300), edge_x=200) -> np.ndarray:
    """Linear BT.709 nits: graded sky, textured ground, a building with hard edges, small
    specular highlights and a sun."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.zeros((H, W, 3))
    sky = 300 + 900 * (1 - y / H)
    img[:] = np.stack([sky * 0.8, sky * 0.9, sky * 1.1], -1)
    ground = y > H * 0.6
    tex = 5 + 60 * rng.random((H, W)) * (0.5 + 0.5 * np.sin(x / 7.0) ** 2)
    img[ground] = np.stack([tex, tex * 0.8, tex * 0.6], -1)[ground]
    bld = (x >= 120) & (x < edge_x) & (y >= 50) & (y < H * 0.6)
    img[bld] = [20.0, 22.0, 30.0]
    windows = bld & ((x.astype(int) // 8) % 2 == 0) & ((y.astype(int) // 10) % 2 == 0)
    img[windows] = [180.0, 160.0, 90.0]
    for cy, cx, peak in ((highlight_at[0], highlight_at[1], 3500.0), (150, 60, 1800.0), (180, 250, 2400.0)):
        r2 = (y - cy) ** 2 + (x - cx) ** 2
        img += (peak * np.exp(-r2 / 3.0))[..., None]
    sun = (y - 25) ** 2 + (x - 340) ** 2 < 36
    img[sun] = [9000.0, 8800.0, 8000.0]
    return img


def as_fp16(nits: np.ndarray) -> pv.Image:
    v = (nits / pv.SCRGB_NITS).astype(np.float16)
    return pv.Image(v.astype(np.float64) * pv.SCRGB_NITS, "bt709", "float16", codes=None, source="synthetic")


def as_pq10(nits709: np.ndarray) -> pv.Image:
    rgb2020 = nits709 @ np.linalg.inv(pv.BT2020_TO_709).T
    codes = np.rint(pv.nits_to_pq(np.maximum(rgb2020, 0)) * 1023).astype(np.int32)
    return pv.pq10_image(codes, "pq2020", "synthetic")


@pytest.fixture(scope="module")
def base():
    return scene()


def test_identical_passes(base):
    r = pv.compare(as_pq10(base), as_pq10(base))
    assert r["identical"] and r["verdict"] == "PASS" and r["flip_max"] == 0


def test_fp16_one_ulp_noise_passes(base):
    a = (base / pv.SCRGB_NITS).astype(np.float16)
    rng = np.random.default_rng(1)
    toward = np.where(rng.random(a.shape) < 0.5, np.float16(np.inf), np.float16(-np.inf))
    noisy = np.where(rng.random(a.shape) < 0.5, np.nextafter(a, toward), a)
    A = pv.Image(a.astype(np.float64) * 80, "bt709", "float16")
    B = pv.Image(noisy.astype(np.float64) * 80, "bt709", "float16")
    r = pv.compare(A, B)
    assert r["pixels_changed"] > 0.5 * H * W
    assert r["verdict"] == "PASS", r["reasons"]
    assert r["geometry_shift_tiles"] == 0 and r["highlight_iou"] >= 0.98


def test_fp32_ulp_before_pq_quantisation_passes(base):
    """The FMad/arcp case: 1-2 fp32 ulp in the shading result, then the HDR10 encode."""
    jitter = base * (1 + np.random.default_rng(2).choice([-2, -1, 0, 1, 2], base.shape) * 2.0**-23)
    r = pv.compare(as_pq10(base), as_pq10(jitter))
    assert r["code_delta_max"] <= 1 and r["verdict"] == "PASS", r["reasons"]


def test_one_pq_code_on_every_pixel_is_review_not_fail(base):
    """Calibration point: a uniform +1 HDR10 code (~1% brighter everywhere) is far more than
    contraction/arcp do; the code-step gates hold it but HDR-FLIP sends it to a human."""
    A = as_pq10(base)
    B = pv.pq10_image(np.clip(A.codes + 1, 0, 1023), "pq2020", "synthetic")
    r = pv.compare(A, B)
    assert r["verdict"] == "REVIEW" and r["pq_codes_max"] <= pv.THRESHOLDS["pq_codes_max"], r["reasons"]
    assert all(k.startswith("flip_") for k in (x.split("=")[0] for x in r["reasons"])), r["reasons"]


def test_nan_pixel_fails(base):
    b = base.copy()
    b[100, 100, 1] = np.nan
    r = pv.compare(as_fp16(base), as_fp16(b))
    assert r["verdict"] == "FAIL" and r["new_nonfinite"] == 1


def test_shifted_highlight_fires(base):
    moved = scene(highlight_at=(60, 303))
    r = pv.compare(as_pq10(base), as_pq10(moved))
    assert r["verdict"] != "PASS"
    assert r["highlight_centroid_px"] > pv.THRESHOLDS["highlight_centroid_px"]
    assert any(x.startswith("highlight_centroid_px") for x in r["reasons"])


def test_one_pixel_edge_shift_fails(base):
    r = pv.compare(as_pq10(base), as_pq10(scene(edge_x=201)))
    assert r["verdict"] == "FAIL" and r["geometry_shift_tiles"] >= 1, r
    assert r["geometry_shift_first"][1] in range(192, 208)


def test_visible_tint_goes_to_review(base):
    b = base.copy()
    b[160:220, 20:120] *= 1.06
    r = pv.compare(as_pq10(base), as_pq10(b))
    assert r["verdict"] == "REVIEW" and r["geometry_shift_tiles"] == 0


def test_highlight_dimmed_fires(base):
    b = base.copy()
    b[17:34, 332:349] *= 0.9
    r = pv.compare(as_pq10(base), as_pq10(b))
    assert r["highlight_peak_pq_codes"] > 1 and r["verdict"] == "REVIEW"


def test_drift_flags_growth_and_not_flat():
    grow = [{"flip_mean": 1e-4 * (1.3**i)} for i in range(16)]
    flat = [{"flip_mean": 1e-4 * (1 + 0.1 * ((i * 7) % 3))} for i in range(16)]
    assert pv.drift(grow)["drift"] and not pv.drift(flat)["drift"]


def png16(codes: np.ndarray, cicp=True) -> bytes:
    """Writes the PNG larp's LARP_CAPTURE writes (capture.rs save_rgb10)."""
    h, w, _ = codes.shape
    raw = b"".join(b"\0" + ((codes[y] << 6) | (codes[y] >> 4)).astype(">u2").tobytes() for y in range(h))

    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
            + (chunk(b"cICP", bytes([9, 16, 0, 1])) if cicp else b"")
            + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))


def test_readers_roundtrip(tmp_path, base):
    A = as_pq10(base)
    (tmp_path / "f.png").write_bytes(png16(A.codes))
    assert np.array_equal(pv.load(tmp_path / "f.png").codes, A.codes)

    v = A.codes
    v = v.astype(np.uint32)
    packed = (v[..., 0] | (v[..., 1] << 10) | (v[..., 2] << 20) | np.uint32(3 << 30)).astype("<u4")
    pitch = W * 4 + 64
    rows = np.zeros((H, pitch), np.uint8)
    rows[:, : W * 4] = packed.view(np.uint8).reshape(H, W * 4)
    (tmp_path / "g.bin").write_bytes(rows.tobytes())
    (tmp_path / "g.json").write_text(json.dumps({"format": "DXGI_FORMAT_R10G10B10A2_UNORM", "width": W,
                                                 "height": H, "row_pitch": pitch, "color_space": "pq2020"}))
    assert np.array_equal(pv.load(tmp_path / "g.bin").codes, A.codes)

    half = np.zeros((H, W, 4), np.float16)
    half[..., :3] = base / 80
    (tmp_path / "h.bin").write_bytes(half.tobytes())
    (tmp_path / "h.json").write_text(json.dumps({"format": 10, "width": W, "height": H, "color_space": "scrgb"}))
    hdr = bytearray(148)
    hdr[:4] = b"DDS "
    struct.pack_into("<III", hdr, 12, H, W, W * 8)
    hdr[84:88] = b"DX10"
    struct.pack_into("<I", hdr, 128, 10)
    (tmp_path / "h.dds").write_bytes(bytes(hdr) + half.tobytes())
    r1, r2 = pv.load(tmp_path / "h.bin"), pv.load(tmp_path / "h.dds", "scrgb")
    assert np.array_equal(r1.nits, r2.nits) and np.allclose(r1.nits, as_fp16(base).nits)
