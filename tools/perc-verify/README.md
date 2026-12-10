# perc-verify

Decides whether a `LARP_PERCEPTUAL` frame (B) differs perceptibly from the exact build's
frame (A), for the perceptual-exactness tier (HOME-3054). One pair, or a drift run of N
consecutive matched frames.

```
pip install flip-evaluator numpy scipy matplotlib OpenEXR
python perc_verify.py A.bin B.bin [--out dir --maps] [--ppd 67]      # exit 0 PASS, 1 REVIEW, 2 FAIL
python perc_verify.py --drift dirA dirB --out dir [--maps]            # same-named files = same frame
python -m pytest tools/perc-verify -q                                 # synthetic validation
```

Captures and everything derived from them (heatmaps, overlays) are game data: keep `--out`
on private machines (windy, a boat, a Capy VM). Never commit them or put them on Drive.
JSON/CSV numbers are fine to share.

## Inputs

| Source | Reader | Notes |
|---|---|---|
| Replay lab, presented frame (HOME-3059 `larp replay`) | `<out>/present/<frame:06>.bin` + `.json` | Primary input. Full-res, as read back. Meta: `format` (DXGI number), `width`, `height`, `row_pitch`, `color_space` (`srgb`/`scrgb`/`pq2020`, the swap chain's), `frame`, `blake3`. Drift mode: `--drift A/present B/present`. |
| Replay lab, title resources (HOME-3058 `card::DumpSink`) | `<kind>-<addr>-<sub>-<variant>.bin` + `.json` | Same fields minus `color_space` (the layer can't know what a target holds): floats are read as scRGB and 10-bit as PQ unless `--color-space` says otherwise, and the JSON notes the assumption. A pre-tonemap scene-colour target is in the title's own units, so its PQ-step and nit numbers are relative; FLIP still applies. |
| larp `LARP_CAPTURE=<dir>` (`crates/larp-gpu/src/capture.rs`) | 16-bit PNG | The presented frame, R10G10B10A2 widened `c<<6 \| c>>4`, cICP 9/16 when HDR is on. **Half size, point-sampled** (every 2nd pixel and row), frames that are powers of two or listed in `LARP_CAPTURE_FRAMES`. fp16 back buffers are not saved by b13. |
| RenderDoc / PIX texture save | DDS (DX10 header) or EXR | R16G16B16A16_FLOAT, R32G32B32A32_FLOAT, R10G10B10A2_UNORM, 8-bit RGBA/BGRA. EXR and float DDS are read as scRGB (1.0 = 80 nits) unless `--color-space` says otherwise. |
| Tests | `.npy` | linear scRGB float. |

Title screenshots (`LARP_SCREENSHOT_DIR`) and `LARP_DUMP_TARGETS` PNGs are tone-mapped or
range-normalised 8-bit pictures, not measurements; don't use them.

## Metrics

- **HDR-FLIP** (NVIDIA `flip-evaluator` 1.7, HDR mode, ACES, exposure range from A): mean,
  median, p99, max. Input is linear BT.709 at scRGB scale (BT.2020 converted; negative
  out-of-709-gamut values clamped, count reported as `flip_clamped_negative`).
- **Absolute error in nits** per channel: max and p99.9, plus max luminance error. Reported, not
  gated: one HDR10 step is 0.0001 nits at black and \~83 nits at 9000 nits, so a nit threshold
  is either blind in shadows or trips on invisible highlight steps.
- **PQ steps** (gated): luminance error in 10-bit PQ code steps, max and p99.9. PQ is built so
  equal steps are roughly equally visible; one step is the HDR10 quantum. For HDR10 inputs also
  `code_delta_max` on the raw codes.
- **Non-finite**: NaN/Inf pixels in B that are finite in A (FAIL).
- **Highlights**: for the brightest 0.1% and 1% of A (threshold t from A, applied to both):
  set overlap with a 2-step hysteresis band, the centroid shift of every highlight blob
  (connected pixels above t, weighted by PQ steps above t; blobs that peak 4+ steps above t),
  blobs present on one side only (shift = inf), and the peak-luminance delta.
- **Geometry shift** (FAIL): 16×16 tiles whose error to A falls by 4× or more when A is offset
  by one pixel in some direction, among tiles with RMS error ≥ 2 PQ steps. That is position or
  coverage moving, which the perceptual tier must never cause (a classifier leak into
  must-be-exact values).

## Thresholds (proposed; strict)

PASS needs all of these; any miss is **REVIEW** (heatmaps go to Rachel's eyes); FAIL gates are
never shippable whatever they look like.

| Gate | Value | Why |
|---|---|---|
| new non-finite pixels | 0 → FAIL | A NaN is a bug, not a perception question. |
| geometry-shift tiles | 0 → FAIL | Position/coverage must stay exact. |
| PQ steps max | ≤ 2 | Contraction/arcp change fp32 results by an ulp or two; after the HDR10 encode that is ≤ 1 step on boundary pixels. 2 leaves room for one step in each image's rounding. |
| PQ steps p99.9 | ≤ 1 | At most 1 in 1000 pixels may move a full step. |
| HDR-FLIP mean | ≤ 0.002 | fp16 1-ulp noise on half the channels gave 0.0013; a uniform +1 HDR10 step gave 0.024 (goes to review). |
| HDR-FLIP p99 | ≤ 0.02 | Localised changes show in the tail, not the mean. |
| HDR-FLIP max | ≤ 0.10 | Any single pixel above 0.1 is looked at. |
| highlight overlap | ≥ 0.98 | Brightest-pixel sets must be the same pixels. |
| highlight centroid shift | ≤ 0.25 px | Highlights must not move. |
| peak luminance | ≤ 1 PQ step | The brightest point must keep its brightness. |

The PQ-step gates carry +0.05 slack for luminance mixing three channel codes. FLIP uses its
default 67 pixels per degree; for Rachel's screen, pass `--ppd` from its size and her viewing
distance (fewer ppd = stricter).

## Drift mode

Per frame the same metrics, written to `frames.csv`, `drift.json` and `drift.png`
(error vs frame). Growth is flagged per metric (FLIP mean, FLIP p99, PQ p99.9) when the error
rises with frame number (Spearman ρ ≥ 0.8) and the last quarter's mean is ≥ 2× the first
quarter's. That is the signature of TAA history, auto-exposure or other temporal feedback
compounding a small per-frame difference. A drift flag makes the run REVIEW at least.

## Validation (synthetic, `test_perc_verify.py`)

A 384×256 HDR scene (graded sky, textured ground, a building with hard edges and lit windows,
three specular highlights up to 3500 nits, a 9000-nit sun) with known injected errors:

| Case | Expected | Detector |
|---|---|---|
| identical | PASS | all zero |
| fp16 1-ulp noise, half the channels | PASS | stays under every gate |
| fp32 ±2 ulp, then HDR10 encode (the FMad/arcp case) | PASS | ≤ 1 code |
| uniform +1 HDR10 step | REVIEW | FLIP only |
| one NaN pixel | FAIL | new_nonfinite |
| highlight moved 3 px | REVIEW | highlight centroid |
| building edge moved 1 px | FAIL | geometry shift |
| 6% brighter patch | REVIEW | PQ steps, FLIP |
| sun 10% dimmer | REVIEW | peak, overlap |
| drift: error ×1.3 per frame vs flat | flagged / not | drift |

Readers are checked by round trip: larp's PNG, R10G10B10A2 raw+meta with row padding,
fp16 raw+meta and fp16 DDS.

## Cost

About 60–75 s and 2.9 GB per 4K pair on a 2-vCPU VM, of which HDR-FLIP is \~52 s (it runs
one pass per exposure, and a 9000-nit scene needs many). Drift runs parallelise per frame.
