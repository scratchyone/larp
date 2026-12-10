# egraph-rules: bit-exact prover and synthesiser for DXIL-level rewrite rules

Python 3 + `z3-solver` + `numpy`. Generic compiler tooling; tests and rules are synthetic.

```
python3 prove.py rules.jsonl -o rules-proven.jsonl [--timeout 60000] [--exhaustive 32]
python3 difftest.py 1500 2        # numpy semantics vs SMT semantics on random terms
python3 synth.py ...              # Ruler-style rule synthesis (see synth.py --help)
```

## Rule format (one JSON object per line)

```json
{"id":"int.shl.shl","ty":"i32","lhs":"(shl (shl ?a ?k1) ?k2)","rhs":"(shl ?a (add ?k1 ?k2))",
 "cond":["(const ?k1)","(const ?k2)","(ult (add ?k1 ?k2) 32)"]}
```

* `ty`: root type or list of types (`i1 i8 i16 i32 i64 f16 f32`); each is proven separately.
* Variable types are inferred; give `"vars":{"?k":"i32"}` when they cannot be.
* Conversions take the destination type as a suffix when context doesn't fix it: `(zext.i32 ?a)`, `(fptrunc.f16 ?x)`, `(bitcast.f32 ?i)`.
* Literals: ints (`-1`, `0xffff`), floats (`0.0`, `-0.0`, `inf`, `nan` = default quiet NaN), raw bits (`#x7fc00001`), `true`/`false`.
* Conditions: any `i1` term (must hold and not be poison; `ult` etc. alias `icmp.ult`) or a fact:
  `(const x)` (no constraint, it's for the matcher), `(nonzero x)` (float: not ±0 and not an f32 denormal,
  so `fcmp oeq x 0` is false under any denormal mode), `(finite x)`, `(notnan x)`, `(notinf x)`,
  `(notdenorm x)`, `(not_negzero x)` (not −0 and not a negative f32 denormal), `(nonneg x)`
  (int: signed ≥ 0; float: not NaN, sign bit clear), `(range x lo hi)` (int unsigned / float ordered,
  NaN excluded), `(srange x lo hi)` (signed), `(knownbits x zeros ones)`.

## Semantics (sem_z3.py, mirrored concretely in sem_np.py)

* Values are bitvectors; floats are decoded to SMT FP only inside arithmetic, so −0.0 and NaN bits are exact.
* Integer UB is LLVM poison: shift amount ≥ width, division/remainder by zero, `sdiv INT_MIN -1`.
  A rule must *refine*: wherever lhs is not poison, rhs is not poison and equal. `lhs_may_be_poison` in the output
  flags rules that are only refinements.
* `fdiv frem dx.fmad dx.sqrt rsqrt exp log sin cos tan frc dot2/3/4 legacyF16ToF32 legacyF32ToF16` are
  uninterpreted functions of their input bits (D3D leaves them inexact / contraction-free); a rule can only
  move them as a whole onto provably equal arguments. `fptoui/fptosi` out of range or NaN = UF of the input.
* `dx.fmin/fmax`: IEEE minNum/maxNum (NaN operand yields the other operand bit-exactly); the result for a
  `(+0, −0)` pair is an unknown function of the operands. `dx.saturate`: NaN → +0, and whether −0 stays −0 is
  an unknown global choice. `dx.fabs`: clears the sign bit (payload kept); flushes an f32 denormal input when its
  opcode flushes. `dx.firstbithi` counts from the MSB (DXIL FirstbitHi), −1 for zero.

### Environments (all checked for every rule)

| axis | values |
|---|---|
| f32 denormals | `preserve`; `ftz` (every f32 arithmetic op flushes denormal inputs and outputs to same-sign zero, tininess detected BEFORE rounding, as measured on NVIDIA D3D12 by HOME-3011); `ftz_post` (same, tininess after rounding); `perop` (each opcode independently may flush inputs and, separately, outputs) |
| NaN | `one` (every arithmetic NaN is one unknown bit pattern per type); `payload` (an arithmetic NaN's bits are an unknown function of opcode and input bits) |

f16 denormals are never flushed (DXIL keeps fp16 denormals). larp's DXIL declares no `fp32-denorm-mode`,
so the driver may do either; `REQUIRED` = preserve+ftz+ftz_post with NaN-one (T4's Layer-A bar); `NVIDIA` = ftz with NaN-one (measured: FTZ, NaN results 0x7fffffff).

Verdicts: `proven` (all 8 envs), `proven-required` (REQUIRED; fails a stricter env, see
`failed_envs`), `proven-nvidia` (NVIDIA only), `counterexample` (concrete bits per failing env in `checks[].cex`), `timeout`, `error`.
`nan_payload_exact` says whether the payload envs hold too.
