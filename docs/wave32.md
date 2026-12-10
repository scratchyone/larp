# Console wave64 on 32-lane hosts: today's forms, and split-free wave32 (larp-decomp `wave`)

Base: `stage2-v21.3-shaders-v2` @ 5d1486d. File/line references are to that tree.

## 1. What today's translator does (larp-shader)

A console compute program built for wave64 (`NativeProgram::wave64`) on a host whose waves
are at most 32 lanes (`set_host_max_wave(32)`, NVIDIA) cannot declare `WaveSize(64)`: the
pipeline is refused (E_INVALIDARG). `emit::emit_forms` / `forms` (emit/mod.rs) try these
forms, first success wins (a success is a lowering whose wave size is not 64):

| Form | Where | What it costs | Exact? |
|---|---|---|---|
| **Plain halves** | lower.rs ~3341: `!crosses && (lds == 0 \|\| group <= 32)` | each host wave = one console half (lanes 32k..32k+31) via `wave_base`: an LDS counter, one group barrier + one LDS atomic in the entry block (lower.rs `wave_base`) whenever the thread's console lane is needed | yes, given half-local cross-lane ops (DPP rows, swizzle, permlane16/x16, bpermute per half) |
| **Split LDS** (`split_lds`) | lower.rs ~3360–3450 | group > 32 with LDS: a group barrier before every LDS access where every thread gets there (`lds_meetings`), to keep the console's in-wave LDS order between the two host waves | yes where placed; refused if an access sits where not every thread runs |
| **Exchange** (`exchange`) | lower.rs `exchange_halves` ~6520 | a cross-half value (mask read as data, `v_readlane`, `v_mbcnt`, wide branches) goes through two LDS dwords per console wave: store, **group barrier**, two loads, **group barrier**. `bitcode::opt::optimize_wave_exchanges` (WAVE_BARRIERS) batches consecutive ones and double-buffers to one barrier each | yes, at two (or one) group barriers per exchange |
| **Without early-outs / skips** | `ir::without_early_outs`, `ir::without_skips` | removes per-lane skips so more of the body is "every lane runs" and exchanges are allowed there | yes (skipped code had no active lane) |
| **Local waves, idiom** (`with_local_waves`) | `lower::wave_local` | no exchange: each host wave acts as a wave of its own, exact when wave-wide values are only the allocation idiom (first-lane atomic add of the count, prefix + base) | yes up to append order (same assumption as `AppendOrder` below) |
| **Local waves, any** (`with_local_waves_any`) | mod.rs "Last: every mask and lane read per host wave" | each half gives its own results | **no** (a tile-wide result becomes two half-tile ones; the code says "approximate") |
| **Widen** (`widen`, `structure_wide`) | mod.rs ~990 | per-lane branches around cross-lane code taken by the whole console wave, two group barriers per such branch | yes |
| **Lane pairs** (`lane_pairs`, `bitcode/pairs.rs`) | mod.rs ~796, ~1226 | lowered as for 64-lane waves, then every host thread carries console lanes n and n+32; for one-wave groups (64 threads) whose chosen form kept group barriers in a loop each lane leaves on its own (`LOOP_BARRIER_FORMS`, larpcity#4326: those barriers can deadlock/desync between the two host waves), and by-hash `Rule::LanePairs` | yes; doubles per-thread work and registers |

By-hash rules (`emit/by_hash`) select some of these per program (LocalWaves, LanePairs,
WaveWide, WaveWideMade, ConsoleBranches, OWN_BARRIERS, ALIKE, BATCHED_LANE_READS). larp-decomp
does not read or extend them.

Why barriers at all: on the console a wave's 64 lanes run in lockstep, so the compiler leaves
out barriers between lanes of one wave (in-wave LDS traffic, masks, lane reads). Split into two
host waves of 32, those orders are no longer guaranteed, and the only cross-wave sync in a
group is the group barrier (`GroupMemoryBarrierWithGroupSync`). Every exchange therefore costs
a group barrier, and a barrier is only legal where every thread of the group gets there.

## 2. The split-free plan (larp-decomp `wave`)

Console wave `w` runs as host waves `2w` (lanes 0..31) and `2w+1` (32..63). A value differs
from the console's only if it depends on the other half. `wave::classify::profile` is a taint
over larp-shader's machine SSA: **sources** read across the halves, **sinks** observe a value.

Sources: whole-wave sections (`s_or_saveexec -1` ... restore), `s_bcnt1` of a mask (count),
SCC of a mask op / `s_cmp` of a mask (any), `s_ff1`/other mask bits as data, `v_mbcnt`,
`v_readlane`/`v_writelane`, `v_readfirstlane` of a varying value, `ds_permute_b32`, LDS loads
in groups > 32 with LDS, scalars written in a per-lane region and read where every lane runs.
Half-local (not sources): DPP16/DPP8, `ds_swizzle`, `v_permlane16`/`x16`, `ds_bpermute` per
half, implicit-derivative samples (quads).

Sinks: a block's branch, a store/atomic/export, an EXEC write.

Program class = the most demanding observed source kind: independent < half_local <
ballot_branch < reduction < lane_read < permute < lds_exchange.

`wave::plan` verdicts:
* **plain32**: lane-independent. No barrier, no LDS, no thread relabelling needed at all
  (any thread→wave assignment is unobservable). Today's path still adds the `wave_base`
  counter (barrier + LDS atomic) where it needs the console lane.
* **wave32 + obligations**:
  * `LaneMap` (always), `HalfLocal{reads}` (half-local ops need host wave = one console half
    in lane order, which `wave_base` provides today; T4 may prove quad-only reads need less).
  * `HalfBranch{block}`: a branch the console takes when *some lane of the wave* has the
    condition. Per half it is taken when some lane *of the half* has it. Exact when (a) the
    side taken on "some lane" is a skip (the other successor is the branch's immediate
    post-dominator), (b) every vector instruction in the region runs only in lanes with the
    condition — checked with larp's BDDs in the `structure_wide` form of that one branch,
    where the console's EXEC stays a guard (the plain lane form already assumes the per-lane
    reading, so it cannot be used to prove it), (c) the region has no barrier, scalar memory
    effect, `s_sendmsg`, GDS or whole-wave section, (d) no scalar/mask defined in it is read
    after it. Discharged in `plan` itself.
  * `HalfAtomic{op, assumption}`: a wave total into an integer commutative atomic.
* **refused(reason, sink)**: everything else keeps today's form.

DIR (`wave::retarget`) applies the same rules on a lifted `Function`: flips `wave64`, retypes
ballots to 32 bits, folds `if any(x) { if x {..} }` to `if x {..}`, and keeps an unused
integer atomic of a wave count as the half count.

## 2b. Barrier-free host wave numbering (`LARP_OPT_WAVE_NUMBER`, larp-shader)

Half-local programs need each host wave to be exactly one console half in lane order.
Today's `wave_base` gets that from an LDS counter: every thread zeroes it, **group barrier**,
each wave's first lane adds 32. With `LARP_OPT_WAVE_NUMBER=1` (opt-in, bit 37) and a group of
`n` host waves with `n` a power of two, nobody zeroes the counter: each wave's first lane
adds 1 and the wave takes `(old mod n) * 32`. The `n` waves read `n` consecutive values
`g, g+1, .., g+n-1` (mod 2^32) for whatever `g` the dword held, and those have `n` distinct
residues mod `n` because `n` divides 2^32. So the waves get distinct numbers 0..n-1, every
console thread runs exactly once, and the barrier is gone. Assumption: reading LDS that no
one wrote yields some value (D3D leaves groupshared contents undefined at group start, not
the read undefined behaviour); a driver that folded an atomic on undefined groupshared memory
would break this. Needs a GPU check before it is on by default.

## 3. Assumptions (what the console leaves free)

* `CommutativeAtomic`: different waves' atomics on one address take effect in no fixed order;
  an integer add/and/or/xor/min/max with unused return ends in the same memory for any split
  of a sum into parts (associative and commutative mod 2^32). No float atomics.
* `UnzeroedCounter`: see 2b.
* `AppendOrder`: a first-lane reservation per half reserves two runs of 32 instead of one of
  64. The set of slots over the dispatch is the same; which record sits where changes, as it
  already does between waves on the console. larp-shader's `wave_local` relies on the same.
  A consumer that relied on a wave's 64 records being adjacent would see a difference; no
  such guarantee exists in D3D12 append semantics, but it is an assumption, listed for T4.

## 4. Not covered (refusals, by design)

Reductions whose wave total is stored or branched on (needs a groupshared combine: one barrier
per observation, not zero), lane reads by number across halves, `ds_permute`, LDS shared
between the halves without barriers (needs an address-disjointness proof per barrier epoch;
not implemented), EXEC derived from a wave total.
