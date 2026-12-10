# shader-replace vectorize

A source-to-source pass over `shaders/replace/*.hlsl`. It only makes rewrites that keep every value exact.

- **Redundant clamps (P1).** `min(X, 2147483584u)` becomes `X` when an interval bound proves
  `X <= 0x7fffffc0`, for example `min(e, 2097151u) << 2u` or `((t + 224u) >> 5u) << 2u`. Names declared
  `uint` once and never assigned again are followed to their definitions. A `view_shifts` (t253) dword is
  bounded by the host contract the translator's own bound analysis uses (`opt.rs` `max_u32_bound_with`:
  0, 4, 8 or 12; 0x80 is taken here as the bound).
- **Load vectorization (P2).** Unguarded single-dword `ByteAddressBuffer` reads in one straight-line run of a
  block become one `Load2`/`Load3`/`Load4`, hoisted to just before the first of them. To qualify, they go
  through the same view text and the same base text, and their dword offsets fall within 4. A run ends at:
  - any store, atomic or barrier;
  - `return`, `break`, `continue` or `discard`;
  - a case label;
  - the end of the block;
  - an assignment to any identifier of the view or base.

  Every lane reads the address the original read. A lane no original read (a gap) is allowed only under
  the 0x7fffffc0 clamp, where every address stays below 2^31.
- **`--checked` (not applied to the tree).** This adds windows whose members have different address
  expressions: carry-select bases and `shifted()`/`shifted_by()`. Each one compares the members' byte
  addresses at run time and keeps the scalar reads as the other branch.

```
python3 vectorize.py <in.hlsl> <out.hlsl>          # prints JSON counts
python3 vectorize.py <in.hlsl> <p1.hlsl> --no-p2   # the P1-only reference
python3 audit.py <p1.hlsl> <out.hlsl>              # independent check of every rewrite
DXC=dxc python3 dxil_metrics.py <a.dxil>...        # instructions, raw loads by mask, clamps, live-value peak
```

`audit.py` re-expands every lane to the read it replaced and compares the whole file with the P1-only text.
It also checks where each hoist sits: same depth as its uses, before them, with no assignment, store or
exit in between, and no use under `?:`, `&&` or `||`.
