# corpusq: query the shader corpus in seconds (HOME-3134)

Don't copy created-shaders.bin and write a one-off scanner. Every one of its programs is already decoded into one database on **gtasix-pool-24 (bx_u5sby2z7)**. Ask it from any thread:

```bash
B=~/.capy/work/gtasix-boat     # the pool helper (handoffs/gtasix_boats.md)
$B run 24 "corpusq 'op~^image_gather4_l(_o)?\$ and dim in (2d_array,cube)' --hot"
$B run 24 "corpusq 'op=exp and done and not vm' --stage ps --before 'op=exp and vm' --hot"
$B run 24 "corpusq --fields"          # every column you can filter on
```

A query takes 1 to 20 s. A query needs no lease: it is read-only, uses 2 threads and finishes in seconds. The database belongs to HOME-3134's slots on pool-24. If you plan to run hundreds of queries, claim a slot.

## What's in it

- **Corpus:** the canonical created-shaders.bin, sha256 `bbcd50eb78ea0e8c24975c2d45b961da424addcafbbf19b62ed43ea3f2247e6f` (197,237,324 B, 19,060 containers, 19,060 programs, 0 decode failures). This is the census corpus, and its container index `cidx` matches the census CSVs' `i`.
- **Decoder:** larp-shader's `gfx10` decoder (control-flow-reached instructions, sorted by offset) and `Instruction::fields`, through the example `crates/larp-shader/examples/corpus_dump.rs` on scratchyone/larp `gtasix/HOME-3134/corpusq`.
- **Tables:**
  - `programs`: pid, cidx, hash (first 16 hex of blake3(container), as larp's logs and F11 name it), stage (cs/ps/ms/vs), wave64, vgprs, ninst, PS `db_shader_control`, `ps_input_addr`.
  - `insts`: one row per instruction, 35M rows. It has the op name, encoding and opcode, dst/src0..3 as text plus `*_kind` (sgpr/vgpr/vcc/exec/m0/null/int/lit/float/special) and `*_imm` (the integer value of an inline constant or literal). It also has the modifiers (neg/abs/neg_hi/opsel/opsel_hi/clamp/omod/sdwa/dpp), memory fields (offset, offset0/1, gds, soffset(_kind), addr, rsrc, saddr, sampler, offen, idxen, format, lds, tfe, dmask, dim, unorm, r128, a16, d16, lwe, glc/slc/dlc), export fields (target, en, compr, done, vm), hwreg (hw_id/hw_off/hw_size/setval), effects (wr_vcc, wr_exec, wr_scc, rd_vcc, rd_exec, wr_mode) and the MODE values written (mode_f32_round, mode_f16_round, mode_f32_denorm, mode_f16_denorm; -1 = register-sourced). The SP3 text is the column `text`.
  - `resources`: the descriptors each program reads, by root parameter (kind, root, table offset, register, stride, size), plus its root layout.
  - `hot` / `hot_by_hash`: GPU ms per program hash from the 22 F11 gpu_profile captures in project-home/handoffs/neon-mirror/profiles (their top-30 shader lists only) and from HOME-2984's full frame-6245 timing CSV (every pipeline, summed per program). `hot_ms` is the max over captures.
  - View `x` = insts joined with programs, plus `wave` (32/64). Expressions and `--sql` run over it.

## Expression language

`FIELD OP VALUE` combined with `and`, `or`, `not` and parentheses.
- Operators: `= != < <= > >=`, `~` / `!~` (regex; write it bare: `op~^s_cbranch_vccn?z$`), `in (a,b)`, `not in (...)`, `is null`, `is not null`.
- A bare field means set or non-zero (`done`, `vm`, `clamp`, `glc`, `wr_exec`).
- `*` in `=` is a glob (`op=image_gather4*`). Numbers can be hex (`offset >= 0xC000`). Numeric fields allow arithmetic (`offset & 0xE000 = 0xC000`, `src1_imm >= wave`).

Context (code order inside the program, **not** control flow):
- `--before E` / `--not-before E`: some or no earlier instruction matches E. `--after E` and `--not-after E` do the same for later instructions.
- `--prog-has E` / `--prog-lacks E`: anywhere in the program.
- `--since L [--since-is S] [--between E | --not-between E]`: W is the last earlier instruction matching L. It must exist and match S, and some (or no) instruction strictly between W and the match satisfies E. Example: vccz branches whose VCC came from a v_cmp, with EXEC written after it: `'op~^s_cbranch_vccn?z$' --since wr_vcc --since-is 'op~^v_cmp' --between wr_exec`.

Output and other flags:
- `--stage ps,ms` filters by stage. `--group 'SQL expr'` adds a breakdown (for example `--group "op||' '||dim"`).
- `--hot` adds the F11 join. `--examples N` lists example hashes, hottest first. `--show N` prints the SP3 text of N matches. `--hashes` lists every matching hash.
- `--sql 'SELECT ...'` is the raw escape hatch.

## Caveats

- Ordering is by code offset. "before" and "between" are a linear approximation, not dominance or reachability.
- Hot coverage is partial: the F11 text captures list only their top 30 shaders, and frame 6245 is one frame. A program that is absent from `hot` is not proven cold.
- Data stays on pool-24. **Don't copy the database, the TSVs or the corpus off the boat, and put no hashes of game code anywhere public.** Only counts and hashes go to Drive.

## Rebuild (new corpus or decoder change)

The tools are in `/home/user/work/HOME-3134` on pool-24:
- `larp/` (branch gtasix/HOME-3134/corpusq)
- `build_db.py`
- `bin/corpusq`
- `prof/` (the hot lists)

Rebuild with `cargo build --release -p larp-shader --example corpus_dump`, then `corpus_dump corpus.bin dump`, then `python3 build_db.py dump prof corpus.duckdb <sha256>`. The decode takes about 3.5 min and the load about 4 min. Delete the TSVs afterwards (10 GB).
