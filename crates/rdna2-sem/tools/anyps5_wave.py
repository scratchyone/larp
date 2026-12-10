#!/usr/bin/env python3
"""Extracts the whole-wave execution vectors of AnyPS5 (github.com/boykopovar/AnyPS5,
GPL-2.0) from a local checkout into the line format tests/hw_wave.rs reads.

AnyPS5 pins these tests' expectation tables as measured on RDNA2 (gfx1036,
docs/dev/HW_ORACLE.md and docs/dev/debt/*). The output holds their programs,
inputs and measured results; it is test data kept out of this repository (see
tests/hw_wave.rs, which reads $RDNA2_SEM_HW_DATA/anyps5_wave.txt).
Usage: anyps5_wave.py <AnyPS5 checkout> <out.txt>
"""
import os, re, sys

root, out = sys.argv[1], sys.argv[2]
D = os.path.join(root, 'core/libs/prx/libSceAgcDriver/tests/execution/')

def tables(src):
    t = {}
    for m in re.finditer(r'std::array<std::uint32_t,\s*(\d+)>\s+(\w+)\s*\{(.*?)\};', src, re.S):
        t[m.group(2)] = (0, 0, [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(3))])
    for m in re.finditer(r'constexpr std::uint32_t (\w+)\[(\w+)\](?:\[(\w+)\])?\s*=\s*\{(.*?)\};', src, re.S):
        vals = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(4))]
        dim = lambda x: int(x) if x and x.isdigit() else 0
        t[m.group(1)] = (dim(m.group(2)), dim(m.group(3)) or (1 if not m.group(3) else 0), vals)
    return t

def const(src, n, d):
    m = re.search(r'constexpr std::uint32_t ' + n + r' = (\d+);', src)
    return int(m.group(1)) if m else d

runs = []
def emit(f, label, code, lanes, mode, rows, exp, mask=None, nop_at=None, skip_col=None):
    src = open(D + f + '.cpp').read()
    t = tables(src)
    nin, nres = const(src, 'Inputs', 4), const(src, 'Results', 16)
    words = list(t[code][2])
    if nop_at is not None:  # an instruction outside this crate's registered ops, and its column
        words[nop_at // 4] = words[nop_at // 4 + 1] = 0x7e000000
    r, e = t[rows], t[exp]
    ms = t[mask][2][:lanes] if mask else [0xffff] * lanes
    if skip_col is not None:
        ms = [m & ~(1 << skip_col) for m in ms]
    runs.append('\n'.join([
        f'RUN {f}:{label} {lanes} {mode}',
        'CODE ' + ' '.join('%x' % x for x in words),
        f'INPUT {nin} {r[1]} ' + ' '.join('%x' % x for x in r[2][:lanes * r[1]]),
        f'EXPECT {nres} {e[1]} ' + ' '.join('%x' % x for x in e[2][:lanes * e[1]]),
        'MASK ' + ' '.join('%x' % x for x in ms),
        'END']))

# MODE: FLOAT_MODE 0xc0 with DX10_CLAMP, IEEE off (AnyPS5's default for mode-less tests).
for f in ['Dpp16InactiveSource', 'Dpp16RowShareXmask', 'Permlane16', 'DsSwizzle']:
    emit(f, 'w32', 'Wave32Code', 32, 'c0', 'Rows', 'Expected32')
    emit(f, 'w64', 'Wave64Code', 64, 'c0', 'Rows', 'Expected64')
for lanes in (32, 64):
    emit('Dpp8', f'w{lanes}', f'Wave{lanes}Code', lanes, 'c0', 'Rows', f'Expected{lanes}')
    emit('DsSwizzle', f'fft{lanes}', f'FftWave{lanes}Code', lanes, 'c0', 'Rows', f'FftExpected{lanes}')
for f in ['DsPermute', 'SdwaIntegerSelectors', 'Dpp16Operands', 'DppReversedSource1']:
    emit(f, 'w32', 'Code', 32, 'c0', 'Rows', 'Expected')
# Result modifiers. MODE spec: FLOAT_MODE hex, then n = DX10_CLAMP off, i = IEEE on.
emit('F32ResultClamp', 'c0', 'Code', 32, 'c0', 'Rows', 'Expected', mask='Checked')
emit('Dx10Clamp', 'dx10', 'Code', 32, 'c0', 'Rows', 'ExpectedDx10')
emit('Dx10Clamp', 'nodx10', 'Code', 32, 'c0n', 'Rows', 'ExpectedNoDx10')
for m, e in (('c0', 'Expected'), ('f0', 'ExpectedKept'), ('c0i', 'ExpectedIeee'), ('f0i', 'ExpectedIeee')):
    emit('F32OutputModifier', m, 'Code', 32, m, 'Rows', e, mask='Checked')
# IntegerSourceModifiers: 16 source pairs repeated over 32 lanes, FLOAT_MODE 0x00.
src = open(D + 'IntegerSourceModifiers.cpp').read()
t = tables(src)
srcs = t['Sources'][2]
inp = []
for l in range(32):
    inp += [srcs[2 * (l % 16)], srcs[2 * (l % 16) + 1], 0, 0xa5a5a5a5]
for code, exp in (('DppCode', 'DppExpected'), ('SdwaCode', 'SdwaExpected')):
    e = t[exp][2]
    ex = []
    for l in range(32):
        ex += e[16 * (l % 16):16 * (l % 16) + 16]
    runs.append('\n'.join([
        f'RUN IntegerSourceModifiers:{code} 32 00',
        'CODE ' + ' '.join('%x' % x for x in t[code][2]),
        'INPUT 4 4 ' + ' '.join('%x' % x for x in inp),
        'EXPECT 16 16 ' + ' '.join('%x' % x for x in ex),
        'MASK ' + ' '.join(['ffff'] * 32),
        'END']))
open(out, 'w').write('\n'.join(runs) + '\n')
print(len(runs), 'runs')
