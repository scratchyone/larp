# rdna2-sem

Bit-precise semantics of RDNA2 (GFX10) shader instructions, written once and read two ways:

- **Concrete** (`bv::C`): a reference interpreter on real bits. Use it to run synthetic programs and for exhaustive and random tests.
- **Symbolic** (`bv::S`): hash-consed bit-vector terms. `smt` prints them as SMT-LIB2 (QF_UFBV) for Bitwuzla, Z3, cvc5 and the like.

Each instruction is one Rust function generic over `Bv`, so the interpreter and the SMT text cannot drift apart. `tests/readings.rs` checks that they agree for every registered op.

## Using it

```rust
use rdna2_sem::{bv::{C, S}, ops::{self, LaneIn}, smt};

// Concrete: v_fma_f32 under MODE 0xC0 (f32 denormals flushed, round to nearest even).
let op = ops::find("v_fma_f32").unwrap();
let r = (op.c)(&LaneIn { mode: C::u32(0xC0), src: vec![C::u32(0x3f800000), C::u32(0x40000000), C::u32(0)] });

// Symbolic: the same op as an SMT-LIB2 function of (mode, s0, s1, s2).
let s = (op.s)(&LaneIn { mode: S::var("mode", 32), src: vec![S::var("s0", 32), S::var("s1", 32), S::var("s2", 32)] });
let text = smt::define_fun("v_fma_f32", &[("mode", 32), ("s0", 32), ("s1", 32), ("s2", 32)], s.d.as_ref().unwrap());
```

`cargo run --release -p rdna2-sem --example emit_smt out.smt2` writes every lane op as a `define-fun`. `tools/prove_demo.py` shows Bitwuzla proving properties over all inputs and every MODE, for example `v_fma_f32(a, 1.0, c) == v_add_f32(a, c)`.

## What is exact and what is not

- **Exact:**
  - all integer and bit operations;
  - IEEE-754 add, sub, mul, fma and conversions in every rounding mode;
  - MODE's separate input and output denormal flushing;
  - NaN quieting and the operand-order NaN rule;
  - the DX10 clamp.
- **Uninterpreted functions** (`uf.rs`): what AMD does not define bit for bit, namely the transcendental approximations, memory contents and texture filtering. Special cases around them (NaN, ±0, ±∞, negative inputs, flushing) stay exact. Accuracy bounds are separate axioms.
- **Policy knobs** (`fp::Policy`): choices the ISA guide leaves open, pinned by hardware measurements where they exist.

## Validation

- `tests/softfloat.rs` checks the float core against rustc_apfloat in all four rounding modes.
  - Default run: edge grids and random inputs.
  - `--ignored`: exhaustive binary16 add and mul (2^32 pairs × 4 modes), plus about 4.5×10^7 random fma/f32 cases.
- `tests/readings.rs` checks that the symbolic and concrete readings agree.
- `tests/int_ref.rs`, `tests/farith_ref.rs`, `tests/conv.rs` and `tests/mem_ref.rs` check the integer, float, conversion and memory ops against independent reference code on edge and random inputs. Their exhaustive passes are `#[ignore]`d; run them with `cargo test --release -p rdna2-sem -- --ignored`.
- `tests/wave.rs` and `tests/mem_readings.rs` cover the whole-wave interpreter (EXEC, VCC, SCC, wave64 halves, memory through `memext`).
- `tests/prove.rs` runs the SMT path when a solver is available (`RDNA2_SEM_SOLVER`, e.g. `bitwuzla` or `python3 tools/solve.py`).
- `tests/hw_farith.rs` and `tests/hw_wave.rs` compare against measured RDNA2 results. Those results come from another project's test tables under a different licence, so they are not in this repository: point `RDNA2_SEM_HW_FARITH` / `RDNA2_SEM_HW_WAVE` at files made from a local checkout (`tools/anyps5_wave.py` writes the wave file). Without them the two tests are skipped.
