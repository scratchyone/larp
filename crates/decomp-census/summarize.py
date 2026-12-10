#!/usr/bin/env python3
"""summarize.py <census-out-dir>: per-stage tables from decomp-census output.

Writes summary.md (role shares per stage, top console ops by DXIL, DXIL per console
instruction) and op_summary.csv (stage, console op, occurrences, DXIL total, DXIL per
occurrence, DXIL by role) into the same directory. Counts only; no shader data.
"""
import csv, sys, os, collections

D = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(D, 'shaders.csv'))))
attr = list(csv.DictReader(open(os.path.join(D, 'attribution.csv'))))
ops = list(csv.DictReader(open(os.path.join(D, 'console_ops.csv'))))
ROLES = ["core", "exec_guard", "old_value_merge", "bitcast", "legacy_mul_guard", "f16_rounding",
         "address_check", "descriptor_handle", "table_page_read", "lane_pairing_wave64",
         "cross_lane_emulation", "loop_limit", "join_phi", "io", "spill", "control", "other", "exact_semantics_emulation", "format_decode", "opt_created"]

ok = [r for r in rows if not r['error']]
stages = sorted({r['stage'] for r in ok})
out = []
out.append(f"# DXIL-origin attribution ({len(rows)} containers, {len(ok)} translated, {len(rows)-len(ok)} errors)\n")
out.append("## Per stage totals\n")
out.append("| stage | shaders | machine ins (decoded) | ir ins | DXIL ins | DXIL/machine | DXIL/ir | Σ ins^1.12 | translate CPU s | invariant slice (pos/clip/cull/depth) |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for s in stages + ['all']:
    rs = [r for r in ok if s == 'all' or r['stage'] == s]
    m = sum(int(r['machine_ins']) for r in rs); c = sum(int(r['ir_ins']) for r in rs); d = sum(int(r['dxil_ins']) for r in rs)
    cp = sum(float(r['cost_proxy']) for r in rs); ms = sum(float(r['translate_ms']) for r in rs)
    sl = sum(int(r.get('invariant_slice_ins') or 0) for r in rs)
    out.append(f"| {s} | {len(rs)} | {m} | {c} | {d} | {d/max(m,1):.2f} | {d/max(c,1):.2f} | {cp:.3g} | {ms/1e3:.1f} | {sl} ({100*sl/max(d,1):.1f}%) |")

role_tot = collections.defaultdict(lambda: collections.Counter())
op_role = collections.defaultdict(lambda: collections.Counter())
kind_role = collections.defaultdict(lambda: collections.Counter())
for a in attr:
    n = int(a['dxil_ins'])
    for s in (a['stage'], 'all'):
        role_tot[s][a['role']] += n
        op_role[(s, a['console_op'])][a['role']] += n
        kind_role[(s, a['role'])][a['dxil_kind']] += n

out.append("\n## Role shares of surviving DXIL instructions (after bitcode::opt)\n")
cols = [r for r in ROLES if any(role_tot[s][r] for s in role_tot)]
out.append("| role | " + " | ".join(stages + ['all']) + " |")
out.append("|---|" + "---|" * (len(stages) + 1))
for r in cols:
    cells = []
    for s in stages + ['all']:
        t = sum(role_tot[s].values())
        cells.append(f"{100*role_tot[s][r]/max(t,1):.1f}% ({role_tot[s][r]})")
    out.append(f"| {r} | " + " | ".join(cells) + " |")

if 'role_core' in rows[0]:
    out.append("\n## Role shares weighted by compile-cost proxy (each shader's roles × ins^0.12)\n")
    out.append("| role | " + " | ".join(stages + ['all']) + " |")
    out.append("|---|" + "---|" * (len(stages) + 1))
    wt = {}
    for s in stages + ['all']:
        rs = [r for r in ok if s == 'all' or r['stage'] == s]
        w = collections.Counter()
        for r in rs:
            k = max(int(r['dxil_ins']), 1) ** 0.12
            for ro in ROLES: w[ro] += int(r.get('role_' + ro, 0) or 0) * k
        wt[s] = w
    for ro in cols:
        out.append(f"| {ro} | " + " | ".join(f"{100*wt[s][ro]/max(sum(wt[s].values()),1):.1f}%" for s in stages + ['all']) + " |")

occ = {(o['stage'], o['console_op']): int(o['occurrences']) for o in ops}
for o in ops:
    occ[('all', o['console_op'])] = occ.get(('all', o['console_op']), 0) + int(o['occurrences'])
with open(os.path.join(D, 'op_summary.csv'), 'w') as f:
    w = csv.writer(f)
    w.writerow(['stage', 'console_op', 'occurrences', 'dxil_ins', 'dxil_per_occurrence'] + ROLES)
    for (s, op), c in sorted(op_role.items(), key=lambda kv: (kv[0][0], -sum(kv[1].values()))):
        t = sum(c.values()); n = occ.get((s, op), 0)
        w.writerow([s, op, n, t, f"{t/n:.2f}" if n else ''] + [c[r] for r in ROLES])

for s in stages + ['all']:
    items = sorted(((k[1], c) for k, c in op_role.items() if k[0] == s), key=lambda x: -sum(x[1].values()))[:25]
    tot = sum(role_tot[s].values())
    out.append(f"\n## {s}: top 25 console ops by surviving DXIL\n")
    out.append("| console op | occurrences | DXIL | share | DXIL/occ | core | top scaffolding roles |")
    out.append("|---|---|---|---|---|---|---|")
    for op, c in items:
        t = sum(c.values()); n = occ.get((s, op), 0)
        sc = ", ".join(f"{r} {v}" for r, v in c.most_common() if r != 'core' and v)[:120]
        out.append(f"| {op} | {n} | {t} | {100*t/max(tot,1):.1f}% | {t/n:.1f} | {c['core']} | {sc} |" if n else
                   f"| {op} | – | {t} | {100*t/max(tot,1):.1f}% | – | {c['core']} | {sc} |")

out.append("\n## Top DXIL kinds per scaffolding role (all stages)\n")
for r in cols:
    k = kind_role[('all', r)].most_common(6)
    out.append(f"- **{r}**: " + ", ".join(f"{a} {b}" for a, b in k))
open(os.path.join(D, 'summary.md'), 'w').write("\n".join(out) + "\n")
print("\n".join(out[:40]))
