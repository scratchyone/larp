# v_cvt_f32_f64: tiny f32 results under FLOAT_MODE 0xC0

These are synthetic programs only. No title code or data was used.

## Setup

Each program is a one-op GFX10 compute program: `v_cvt_f32_f64 v8, v[1:2]` (e32 `0x7e101f01`, plus the VOP3 form), at
console wave32 and wave64. Each lane loads a 64-bit source from a buffer record and stores the result. MODE is 0x1C0
(FLOAT_MODE 0xC0 with DX10_CLAMP set), which is what the translator assumes: f32 denormals off, f64 denormals on,
round to nearest even.

Inputs are the edge values (±0, f64 and f32 denormals, ±2^-126 and its neighbours, ±1, ±inf, NaNs with payloads),
every combination of those, and then N random sources (raw bits, near-binade values, edges).

For each case, two results are compared bit for bit:

- **Lowering**: the larp translation of the program (the real `emit` path), run by an exact DXIL executor over the
  emitted module. The executor follows LLVM's IEEE semantics; its host knobs are f32 FTZ after rounding and fused
  `FMad`.
- **Reference**: an RDNA2 lane model,
  [`rdna2-sem` `v_cvt_f32_f64`](https://github.com/scratchyone/larp/blob/79d8e303b26a4fe230622cab849e05ba39ae1f68/crates/rdna2-sem/src/ops/conv.rs#L293-L303).
  The f32 round mode comes from MODE[1:0] and f32 denormal results from MODE[5]. Tininess is decided after rounding
  with an unbounded exponent
  ([`UNBOUNDED`](https://github.com/scratchyone/larp/blob/79d8e303b26a4fe230622cab849e05ba39ae1f68/crates/rdna2-sem/src/ops/conv.rs#L65-L71)).
  The model was checked against AnyPS5's RDNA2 measurements of this op (see below).

The executor and the diff driver aren't published. The tables below are their output.

A mismatch is classed **unexplained** unless a documented host freedom (DXIL "any" denormal mode, NaN bits) or a
known approximation accounts for it.

## Results

| | cases per form | unexplained, each of e32/e64 × wave32/wave64 |
|---|---:|---:|
| before: lowering on main's conversion code | 20,036 | **216**, all f32 tiny results ([before-lane-20000.md](before-lane-20000.md)) |
| after: this fix | 3,036 | **0** ([after-lane-3000.md](after-lane-3000.md)) |
| after: this fix | 20,036 | **0** ([after-lane-20000.md](after-lane-20000.md)) |
| after: whole program, with VOP3 abs/neg/omod/clamp and EXEC patterns | 3,036 | 0 for plain, abs, neg, clamp and EXEC ([after-wave-3000.md](after-wave-3000.md)) |

Examples from the before table: `0x36a0000000000000` (2^-149) gives `0x0`, lowering `0x1`; `0xb6a0000000000000` gives
`0x80000000`, lowering `0x80000001`; `0x379406a6fae1b9a7` gives `0x0`, lowering `0xa035`.

Remaining non-matches are separate issues that this change neither causes nor fixes:

- One NaN payload case (IEEE=0: the reference passes the truncated payload through; the lowering sets the quiet bit).
- The `omod` forms: an output modifier on a −0 result gives +0 on RDNA2, and the lowering keeps −0. This is the same
  difference as for `v_add_f32` with omod, so it is not specific to this op.

The "before" run used the lowering at a fork commit whose `f64_to_f32_bits`, `f64_pair` and `v_cvt_f32_f64` arm are
byte-identical to larpcity/larp main `712074ef`. The "after" runs apply this fix's commit on top of it.

## Hardware reference (cited, not copied)

AnyPS5 is GPL-2.0, so its tables aren't reproduced here. File:
[`CvtF32F64DirectedRounding.cpp` @ 59176bb9](https://github.com/boykopovar/AnyPS5/blob/59176bb9c9b724da1e66a92259916b329080367f/core/libs/prx/libSceAgcDriver/tests/execution/CvtF32F64DirectedRounding.cpp).
Its commit e48bb23f4a says the values were measured on gfx1031 with a hardware oracle, over 104 f64 inputs in every f32
round and denormal mode.

- FLOAT_MODE 0xC1 (round up, f32 denormals off): 2^-149 gives +0 (L670). 2^-126 − 2^-150 (`0x380fffffe0000000`)
  gives +0 (L684), although rounding up in f32's own grid would give 2^-126. `0x380ffffff0000000` gives 2^-126
  (L688).
- FLOAT_MODE 0xF1 (same rounding, f32 denormals on): 2^-126 − 2^-150 gives 2^-126 (L96).

So flushing is decided on the result rounded to 24 bits with an unbounded exponent, not on the f32-grid result. The
table covers round modes 1–3. For round to nearest even (mode 0, the translator's assumption), the same rule puts the
boundary at 2^-126 − 2^-151 (`0x380ffffff0000000`, a tie that rounds up to 2^-126). That boundary is derived from the
rule, not measured.
