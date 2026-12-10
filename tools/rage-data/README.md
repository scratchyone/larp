# rage-data: read the title's own data files

Small Python 3 tools (stdlib only) for looking at RAGE data files from **your own** copy of the
title. Nothing from the game is bundled: no names tables, no layouts of specific structures, no
values. Every name or value these tools print comes from the files you point them at.

| Tool | What it does |
| --- | --- |
| `rpf_carve.py ARCHIVE OUTDIR [--only-magic PSIN]` | Finds the plain zlib streams in an archive, inflates them, and rejoins files split into 64 KiB chunks. Writes `index.csv`. It does not read or decrypt the archive's encrypted table of contents, so files come out unnamed and in archive order. |
| `rage_pso.py xml\|json\|schema FILE` | Decodes new-style PSO files (`PSIN`, `LSCH`, `LENM`, `LSNS`, `LGID`, `LRSC`, `CHKS`) into XML or JSON, or dumps their embedded schema as CSV. |
| `rage_pso.py scan FILES...` | One CSV row per file: root type, size, decode status. |
| `hashnames.py --pso DIR --from FILES... -o names.tsv` | Builds a `hash -> name` list by hashing identifiers harvested from your own files (the exe, carved XML/text, RBF files, any word list you have) and keeping the ones that occur in the PSO schemas. Feed it to `rage_pso.py --names names.tsv`. |
| `visualsettings.py dump\|diff\|apply` | Parses `key value # comment` tables such as the visual settings file, sorts keys into rough groups (quality, distance/LOD, art direction, density-check), diffs two copies, or writes overrides into a copy. |

## New-style PSO layout (as decoded here)

All little-endian except section headers.

* Section: 4-byte tag + big-endian u32 size (header included).
* `PSIN`: table of blocks `{u32 type, u32 size, u64 runtime pointer (0xAA..)}`, ended by
  `pppppppp`, then the block data, each block 16-byte aligned. A block's type is a struct hash, or a
  small number naming a primitive (for arrays of plain values).
* Pointers are `u64`: `block = v & 0xFFFFF` (1-based, 0 is null), `offset = v >> 20`.
* `LSCH`: struct headers (32 bytes: name hash, signature, flags, log2 alignment, size, record
  count) followed by every struct's member records (16 bytes: name hash, offset, type, subtype,
  `ref`, `ext`). Hash `0x100` marks an anonymous element record (the item type of an array or map);
  arrays point to it through `ref`.
* `LENM`: enum headers (24 bytes) followed by `{i64 value, u32 name hash, u32}` entries.
* `LRSC`: the `u64` at section offset `0x18` points to the root block.
* `LSNS` is a string table that is not plain text in the files seen; these tools leave it alone and
  do not need it.
* Member type byte (checked against the exe's own parser tables, which agree on 17.6k of 18k member
  offsets): `01` bool, `05` struct, `07` owned struct pointer, `08` 64-bit hash, `10`-`17`
  s8..u64, `20` f16, `21` f32, `30` vec2, `31` 16-byte vector, `32` packed vec3, `33` Vec3V,
  `34` Vec4V, `35` Mat33V, `36` 4x4 matrix, `40` char[N], `42` char*, `44` atString,
  `4a`/`4b` 32-bit hash string, `4d` namespaced hash (subtype = namespace), `4f` 64-bit hash,
  `50`/`53` fixed array (`ext` = count), `52` atArray (u64 pointer, u16 count, u16 capacity),
  `5c` atArray (u32 count, u32 capacity, u64 pointer), `60`-`64` enum (s8, s16, s32, u8, u16; `ext`
  = enum hash), `65`/`68` bit set (`ref` = bit count, 32/64-bit words), `71` sorted binary map
  (pair array), `73`/`75`/`76`/`77` hash maps/sets (Swiss-table groups of 16 control bytes plus 16
  slots, or plain slot arrays).

Names are case-sensitive Jenkins one-at-a-time hashes of the parser names; namespaces are written
with `__` (`ns__Type`).

## Tests

```
python3 -m unittest test_rage_pso
```

The test builds a small PSO from scratch in memory.
