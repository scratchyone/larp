"""The frame reset's callbacks: every code address registered in the function
that registers a known one (default: larp's reset_sizes callback)."""
import sys, json
from exe import Img, BASE
I = Img(sys.argv[1])
known = int(sys.argv[2], 0) if len(sys.argv) > 2 else 0x26192A0
reg = I.root_func(I.rip_refs(known)[0][0])
b, e = I.func_at(reg)
cbs = []
for i in I.dis(b, e):
    if i.mnemonic == 'lea' and 'rip' in i.op_str:
        t = i.address + i.size + i.disp - BASE
        if I.text[0] <= t < I.text[1] and t > 0x10000: cbs.append(t)
print('registrar %#x, %d callbacks' % (reg, len(cbs)))
json.dump(dict(registrar=reg, callbacks=cbs), open('resetcbs.json', 'w'))
