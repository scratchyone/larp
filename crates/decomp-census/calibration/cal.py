#!/usr/bin/env python3
# Native calibration: synthetic HLSL -> dxc DXIL instruction count vs -> SPIR-V -> AMD LLPC (gfx10.3) ISA instruction count.
import os, re, subprocess, glob, sys
H = os.environ.get('CAL_TOOLS', os.path.expanduser('~/.capy/work'))
DXC = f'{H}/dxc/bin/dxc'; LLPC = glob.glob(f'{H}/rga*/utils/amdllpc')[0]
env = dict(os.environ, LD_LIBRARY_PATH=f'{H}/dxc/lib')
ins_re = re.compile(r'^\s+(%\S+ = \w+|store |br |call |ret|switch |unreachable)')
isa_re = re.compile(r'^\t([sv]_\w+|buffer_\w+|tbuffer_\w+|image_\w+|global_\w+|flat_\w+|scratch_\w+|ds_\w+|exp\b)')
NONOP = re.compile(r'^\t(s_waitcnt|s_clause|s_nop|s_inst_prefetch|s_delay_alu|s_code_end|s_waitcnt_\w+)\b')
rows = []
for f in sorted(glob.glob('src/*.hlsl')):
    n = os.path.basename(f)[:-5]; st = n.split('_')[0]
    prof = {'cs': 'cs_6_6', 'ps': 'ps_6_6', 'vs': 'vs_6_6'}[st]
    os.makedirs('out', exist_ok=True)
    r = subprocess.run([DXC, '-T', prof, '-E', 'main', f, '-Fo', f'out/{n}.dxil'], capture_output=True, text=True, env=env)
    if r.returncode: print(n, 'dxc fail', r.stderr[:300]); continue
    d = subprocess.run([DXC, '-dumpbin', f'out/{n}.dxil'], capture_output=True, text=True, env=env).stdout
    dx = sum(1 for l in d.splitlines() if ins_re.match(l))
    r = subprocess.run([DXC, '-T', prof, '-E', 'main', '-spirv', '-fspv-target-env=vulkan1.2', f, '-Fo', f'out/{n}.spv'], capture_output=True, text=True, env=env)
    if r.returncode: print(n, 'spirv fail', r.stderr[:300]); continue
    r = subprocess.run([LLPC, '--gfxip=10.3', '-v', f'out/{n}.spv', '-o', f'out/{n}.elf'], capture_output=True, text=True)
    log = r.stdout + r.stderr
    if 'AMDLLPC SUCCESS' not in log: print(n, 'llpc fail', log[-400:]); continue
    # the final disassembly: lines after the last '_amdgpu_<stage>_main:' label
    lines = log.splitlines(); start = max(i for i, l in enumerate(lines) if re.match(r'^_amdgpu_\w+_main:', l))
    isa = [l for l in lines[start:] if isa_re.match(l)]
    end = next((i for i, l in enumerate(isa) if l.startswith('\ts_endpgm')), len(isa) - 1)
    isa = isa[:end + 1]
    real = [l for l in isa if not NONOP.match(l)]
    rows.append((n, st, dx, len(isa), len(real)))
print('shader,stage,dxil_ins,gfx10_3_isa_ins,isa_ins_excl_waitcnt_clause_nop,dxil_per_isa,dxil_per_isa_excl')
for n, st, dx, a, b in rows: print(f'{n},{st},{dx},{a},{b},{dx/a:.2f},{dx/b:.2f}')
D = sum(r[2] for r in rows); A = sum(r[3] for r in rows); B = sum(r[4] for r in rows)
print(f'ALL,,{D},{A},{B},{D/A:.2f},{D/B:.2f}')
