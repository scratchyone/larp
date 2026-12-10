#!/usr/bin/env python3
"""Extracts more whole-program execution vectors of AnyPS5 (github.com/boykopovar/AnyPS5, GPL-2.0-only)
from a local checkout, in the RUN/CODE/INPUT/EXPECT/MASK format of tools/anyps5_wave.py. tests/hw_wave.rs reads
the output from $RDNA2_SEM_HW_DATA/anyps5_programs.txt; the data is kept out of this repository.

Only tests whose pull request says the expected words were read back from RDNA2 hardware are taken:
ScalarProgramFlow (#608, gfx1035: EXEC/VCC branches), ScalarSetpc (#607, gfx1035: s_getpc/s_setpc jump tables and
loops), RelativeIndexing (#325, v_movrels/movreld/movrelsd/swap/swaprel) and ScalarRelativeIndexing (#326,
s_movrels/movreld), both "captured on the RDNA2 GPU". None of them sets a float mode; MODE is the harness default.
Usage: anyps5_programs.py <AnyPS5 checkout> <out.txt>
"""
import os, re, sys

root, out = sys.argv[1], sys.argv[2]
D = os.path.join(root, 'core/libs/prx/libSceAgcDriver/tests/execution/')


def words(src, name):
    m = re.search(r'std::array<std::uint32_t,\s*\w+>\s+' + name + r'\s*\{(.*?)\};', src, re.S)
    return [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))]


def table(src, name):
    m = re.search(r'constexpr std::uint32_t ' + name + r'\[[^\]]*\](?:\[[^\]]*\])?\s*=\s*\{(.*?)\};', src, re.S)
    rows = re.findall(r'\{([^{}]*)\}', m.group(1))
    if not rows:
        return [[int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))]]
    return [[int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', r)] for r in rows]


def const(src, n):
    return int(re.search(r'constexpr std::uint32_t ' + n + r' = (\d+);', src).group(1))


runs = []


def emit(label, code, lanes, mode, nin, inp, nres, exp, mask_bits):
    ncols = len(exp[0])
    runs.append('\n'.join([
        f'RUN {label} {lanes} {mode}',
        'CODE ' + ' '.join('%x' % x for x in code),
        f'INPUT {nin} {nin} ' + ' '.join('%x' % x for r in inp for x in r),
        f'EXPECT {nres} {ncols} ' + ' '.join('%x' % x for r in exp for x in r),
        'MASK ' + ' '.join('%x' % m for m in mask_bits),
        'END']))


for f in ('ScalarProgramFlow', 'ScalarSetpc'):
    src = open(D + f + '.cpp').read()
    rows, nres = table(src, 'Rows'), const(src, 'Results')
    for lanes in (32, 64):
        exp = table(src, f'Expected{lanes}')
        emit(f'{f}:w{lanes}', words(src, f'Wave{lanes}Code'), lanes, 'c0', 4, rows[:lanes], nres, exp, [(1 << len(exp[0])) - 1] * lanes)

src = open(D + 'RelativeIndexing.cpp').read()
nres, checked = const(src, 'Results'), const(src, 'Checked')
for lanes in (32, 64):
    inp = [[0x1000 * (t + 1), 0, 0, 0] for t in range(lanes)]
    exp = []
    for t in range(lanes):
        x = 0x1000 * (t + 1)
        exp.append([x + 2, x + 2, x + 1, x + 0x30, x + 0x20, x, x + 7, x + 6, x + 7, x + 5, x + 5,
                    t, x + 0x30, x + 2, x + 0x20, x + 0x30, t, 0, 0][:checked])
    emit(f'RelativeIndexing:w{lanes}', words(src, 'Code'), lanes, 'c0', 4, inp, nres, exp, [(1 << checked) - 1] * lanes)

src = open(D + 'ScalarRelativeIndexing.cpp').read()
e = table(src, 'Expected')[0]
emit('ScalarRelativeIndexing:w32', words(src, 'Code'), 32, 'c0', 4, [[0, 0, 0, 0]] * 32, 16, [e] * 32, [0xffff] * 32)

open(out, 'w').write('\n'.join(runs) + '\n')
print(len(runs), 'runs')
