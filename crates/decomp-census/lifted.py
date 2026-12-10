#!/usr/bin/env python3
"""lifted.py <census-out-dir> <dxil-dir>: for a decomp-census run built with `decomp`, count
DXIL instructions of reference (<i>.<stage>.dxil) and lifted (<i>.<stage>.lifted.dxil)
files with dxc -dumpbin, then write lifted.md + lifted.csv into the out dir: coverage by
verdict and reason per stage, DXIL and Σ ins^1.12 lifted vs reference, CPU ms by phase.
Counts only. Delete the dxil dir afterwards (it holds translated title shaders)."""
import csv, os, re, sys, subprocess, collections, concurrent.futures as cf
D, X = sys.argv[1], sys.argv[2]
DXC = os.environ.get('DXC', '/home/user/w/dxc/bin/dxc')
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(DXC)), 'lib'))
ins = re.compile(r'^\s+(%\S+ = \w+|store |br |call |ret|switch |unreachable)')
def count(f):
    p = subprocess.run([DXC, '-dumpbin', os.path.join(X, f)], capture_output=True, text=True, env=env)
    return f, sum(1 for l in p.stdout.splitlines() if ins.match(l))
fs = [f for f in os.listdir(X) if f.endswith('.dxil')]
with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
    n = dict(ex.map(count, fs, chunksize=16))
ref, lif = {}, {}
for f, c in n.items():
    i = int(f.split('.')[0])
    (lif if f.endswith('.lifted.dxil') else ref)[i] = c
rows = [r for r in csv.DictReader(open(os.path.join(D, 'shaders.csv')))]
out = csv.writer(open(os.path.join(D, 'lifted.csv'), 'w'))
out.writerow(['i', 'stage', 'verdict', 'reason', 'ref_ins', 'lifted_ins', 'ms_reference', 'ms_lift', 'ms_opt_emit', 'ms_validate'])
st = collections.defaultdict(lambda: collections.Counter()); reasons = collections.defaultdict(collections.Counter)
rules = collections.defaultdict(collections.Counter)
for r in rows:
    if r['error']: continue
    i = int(r['i']); s = r['stage']; v = r.get('verdict', '')
    a, b = ref.get(i), lif.get(i)
    out.writerow([i, s, v, r.get('reason', ''), a, b, r.get('ms_reference'), r.get('ms_lift'), r.get('ms_opt_emit'), r.get('ms_validate')])
    for k in (s, 'all'):
        c = st[k]; c['n'] += 1; c[v] += 1
        if v != 'proven' and v != 'tested': reasons[k][r.get('reason', '')[:80]] += 1
        if a is not None:
            c['ref_all'] += a; c['ref_all_p'] += a ** 1.12
            shipped = b if (b is not None and v in ('proven',)) else a
            c['ship'] += shipped; c['ship_p'] += shipped ** 1.12
        if a is not None and b is not None:
            c['pairs'] += 1; c['ref'] += a; c['lif'] += b; c['ref_p'] += a ** 1.12; c['lif_p'] += b ** 1.12
        for ru in filter(None, (r.get('rule_list') or '').split('|')):
            name = ru.split('(')[0].split(' ')[0]
            rules[k][(name, v)] += 1
        for ph in ('ms_reference', 'ms_lift', 'ms_opt_emit', 'ms_validate'):
            c[ph] += float(r.get(ph) or 0)
L = ['# Lifted path census', '', '| stage | shaders | proven | tested | failed | fallback | lifted pairs | DXIL ref→lifted (pairs) | Σins^1.12 ref→lifted (pairs) | shipped DXIL vs today (proven only) | CPU s ref / lift / opt+emit / validate |', '|---|---|---|---|---|---|---|---|---|---|---|']
for k, c in sorted(st.items(), key=lambda kv: kv[0] == 'all'):
    pr = f"{c['ref']}→{c['lif']} ({c['ref']/max(c['lif'],1):.2f}×)" if c['pairs'] else '–'
    pp = f"{c['ref_p']/max(c['lif_p'],1):.2f}×" if c['pairs'] else '–'
    sh = f"{c['ref_all']/max(c['ship'],1):.3f}× ({c['ref_all_p']/max(c['ship_p'],1):.3f}× proxy)"
    L.append(f"| {k} | {c['n']} | {c['proven']} | {c['tested']} | {c['failed']} | {c['fallback']} | {c['pairs']} | {pr} | {pp} | {sh} | {c['ms_reference']/1e3:.1f} / {c['ms_lift']/1e3:.1f} / {c['ms_opt_emit']/1e3:.1f} / {c['ms_validate']/1e3:.1f} |")
L += ['', '## Top non-shipping reasons (all stages)', '']
for why, k in reasons['all'].most_common(15): L.append(f'- {k}: {why}')
L += ['', '## Rule applications (all stages; rule, verdict of the shader: count)', '']
for (name, v), k in sorted(rules['all'].items(), key=lambda kv: -kv[1])[:40]: L.append(f'- {name} [{v}]: {k}')
open(os.path.join(D, 'lifted.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
