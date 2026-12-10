#!/usr/bin/env python3
"""build_db.py <dump-dir> <profiles-dir> <out.duckdb> [corpus-sha256]
Loads corpus_dump's TSVs into DuckDB, derives MODE-write columns, and loads the F11 hot lists."""
import sys, os, re, glob, csv, duckdb

dump, profdir, out = sys.argv[1:4]
sha = sys.argv[4] if len(sys.argv) > 4 else ''
if os.path.exists(out):
    os.remove(out)
db = duckdb.connect(out)
db.execute("SET threads=2"); db.execute("SET memory_limit='2500MB'"); db.execute(f"SET temp_directory='{out}.tmp'")

PROG = [('pid', 'INTEGER'), ('cidx', 'INTEGER'), ('sub', 'INTEGER'), ('hash', 'VARCHAR'), ('cbytes', 'INTEGER'),
        ('stage', 'VARCHAR'), ('wave64', 'INTEGER'), ('vgprs', 'INTEGER'), ('code_bytes', 'INTEGER'), ('ninst', 'INTEGER'),
        ('err', 'VARCHAR'), ('db_shader_control', 'BIGINT'), ('ps_input_addr', 'BIGINT')]
INST = [('pid', 'INTEGER'), ('idx', 'INTEGER'), ('off', 'INTEGER'), ('enc', 'VARCHAR'), ('op', 'VARCHAR'), ('opcode', 'INTEGER'),
        ('ndw', 'INTEGER'), ('dst', 'VARCHAR'), ('dst_kind', 'VARCHAR'),
        ('src0', 'VARCHAR'), ('src0_kind', 'VARCHAR'), ('src0_imm', 'BIGINT'),
        ('src1', 'VARCHAR'), ('src1_kind', 'VARCHAR'), ('src1_imm', 'BIGINT'),
        ('src2', 'VARCHAR'), ('src2_kind', 'VARCHAR'), ('src2_imm', 'BIGINT'),
        ('src3', 'VARCHAR'), ('nsrc', 'INTEGER'), ('carry', 'VARCHAR'), ('imm', 'BIGINT'),
        ('neg', 'INTEGER'), ('abs', 'INTEGER'), ('neg_hi', 'INTEGER'), ('opsel', 'INTEGER'), ('opsel_hi', 'INTEGER'),
        ('clamp', 'INTEGER'), ('omod', 'INTEGER'), ('sdwa', 'VARCHAR'), ('dpp', 'VARCHAR'),
        ('offset', 'BIGINT'), ('offset0', 'INTEGER'), ('offset1', 'INTEGER'), ('gds', 'INTEGER'),
        ('soffset', 'VARCHAR'), ('soffset_kind', 'VARCHAR'), ('addr', 'VARCHAR'), ('rsrc', 'VARCHAR'), ('saddr', 'VARCHAR'),
        ('sampler', 'VARCHAR'), ('offen', 'INTEGER'), ('idxen', 'INTEGER'), ('format', 'INTEGER'), ('lds', 'INTEGER'),
        ('tfe', 'INTEGER'), ('dmask', 'INTEGER'), ('dim', 'VARCHAR'), ('unorm', 'INTEGER'), ('r128', 'INTEGER'),
        ('a16', 'INTEGER'), ('d16', 'INTEGER'), ('lwe', 'INTEGER'), ('glc', 'INTEGER'), ('slc', 'INTEGER'), ('dlc', 'INTEGER'),
        ('target', 'INTEGER'), ('en', 'INTEGER'), ('compr', 'INTEGER'), ('done', 'INTEGER'), ('vm', 'INTEGER'),
        ('hw_id', 'INTEGER'), ('hw_off', 'INTEGER'), ('hw_size', 'INTEGER'), ('setval', 'BIGINT'),
        ('wr_vcc', 'INTEGER'), ('wr_exec', 'INTEGER'), ('wr_scc', 'INTEGER'), ('rd_vcc', 'INTEGER'), ('rd_exec', 'INTEGER'),
        ('text', 'VARCHAR')]
RES = [('pid', 'INTEGER'), ('what', 'VARCHAR'), ('kind', 'VARCHAR'), ('root', 'VARCHAR'), ('table_offset_dwords', 'BIGINT'),
       ('register', 'BIGINT'), ('stride', 'BIGINT'), ('dwords_or_sgprs', 'BIGINT'), ('user_data', 'INTEGER'), ('slot', 'INTEGER')]


def csv_src(cols, file):
    spec = ', '.join(f"'{c}': '{t}'" for c, t in cols)
    return f"""read_csv('{file}', delim='\t', header=false, quote='', escape='', nullstr='\\N', columns={{{spec}}})"""


def load(name, cols, file):
    spec = ', '.join(f"'{c}': '{t}'" for c, t in cols)
    db.execute(f"""CREATE TABLE {name} AS SELECT * FROM read_csv('{file}', delim='\t', header=false, quote='', escape='',
                   nullstr='\\N', columns={{{spec}}})""")


load('programs', PROG, f'{dump}/programs.tsv')
load('resources', RES, f'{dump}/resources.tsv')

# MODE (hwreg 1) writes: what each write puts in the f32 round (bits 1:0), f16/f64 round (3:2),
# f32 denorm (5:4) and f16/f64 denorm (7:6) fields. NULL when the write doesn't cover the field;
# -1 when it does but the value is register-sourced (s_setreg_b32).
def field(lo):
    cover = f"(hw_id = 1 AND hw_off <= {lo} AND hw_off + hw_size >= {lo + 2})"
    return f"""CASE
      WHEN op = 's_setreg_imm32_b32' AND {cover} THEN (setval >> ({lo} - hw_off)) & 3
      WHEN op = 's_setreg_b32' AND {cover} THEN -1
      {'' if lo > 3 else f"WHEN op = 's_round_mode' THEN (imm >> {lo}) & 3"}
      {'' if lo < 4 else f"WHEN op = 's_denorm_mode' THEN (imm >> {lo - 4}) & 3"}
    END"""


db.execute(f"""CREATE TABLE insts AS SELECT *,
  (op IN ('s_round_mode','s_denorm_mode') OR (op LIKE 's_setreg%' AND hw_id = 1))::INTEGER AS wr_mode,
  {field(0)} AS mode_f32_round, {field(2)} AS mode_f16_round,
  {field(4)} AS mode_f32_denorm, {field(6)} AS mode_f16_denorm
  FROM {csv_src(INST, f'{dump}/insts.tsv')}""")

# Hot lists: F11 gpu_profile text captures (top-30 shaders / top-30 pipelines) and frame-timing CSVs
# (every pipeline key with ms). One row per (source, stage, hash) with the GPU ms credited to it.
hot = []
for f in sorted(glob.glob(f'{profdir}/*.txt')):
    src = os.path.basename(f)
    sect = None
    for line in open(f, errors='replace'):
        if line.startswith('-- Top') and 'shaders by GPU ms' in line:
            sect = 'shaders'; continue
        if line.startswith('--'):
            sect = None; continue
        if sect == 'shaders':
            m = re.match(r'\s*\d+\s+(\w+)\s+([0-9a-f]{16})\s+(\d+)\s+(\d+)\s+([\d.]+)', line)
            if m:
                hot.append((src, m[1], m[2], float(m[5]), int(m[4])))
for f in sorted(glob.glob(f'{profdir}/*.csv')):
    src = os.path.basename(f)
    acc = {}
    for r in csv.DictReader(open(f)):
        for st, h in re.findall(r'\b(vs|ps|ms|cs|as|hs|ds|gs)\s+([0-9a-f]{16})\b', r.get('key', '')):
            k = (st, h)
            ms, calls = acc.get(k, (0.0, 0))
            acc[k] = (ms + float(r['ms']), calls + int(float(r['calls'])))
    for (st, h), (ms, calls) in acc.items():
        hot.append((src, st, h, ms, calls))
db.execute("CREATE TABLE hot (source VARCHAR, stage VARCHAR, hash VARCHAR, ms DOUBLE, calls INTEGER)")
db.executemany("INSERT INTO hot VALUES (?,?,?,?,?)", hot)
db.execute("""CREATE TABLE hot_by_hash AS SELECT hash, max(ms) AS hot_ms, count(*) AS hot_captures,
              arg_max(source, ms) AS hot_source FROM hot GROUP BY hash""")
db.execute("CREATE TABLE meta (k VARCHAR, v VARCHAR)")
db.executemany("INSERT INTO meta VALUES (?,?)", [('corpus_sha256', sha), ('built', __import__('time').strftime('%Y-%m-%d %H:%M:%S %Z'))])
db.execute("""CREATE VIEW x AS SELECT i.*, p.cidx, p.sub, p.hash, p.stage, p.wave64, p.vgprs, p.ninst,
              CASE WHEN p.wave64 = 1 THEN 64 ELSE 32 END AS wave
              FROM insts i JOIN programs p USING (pid)""")
for q in ["SELECT count(*) FROM programs", "SELECT count(*) FROM programs WHERE err IS NOT NULL", "SELECT count(*) FROM insts",
          "SELECT count(DISTINCT hash) FROM hot", "SELECT count(DISTINCT h.hash) FROM hot h JOIN programs p USING (hash)"]:
    print(q, '->', db.execute(q).fetchone()[0])
db.close()
