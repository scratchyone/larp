import sys,struct,re
from exe import *
import os
I=Img(os.environ["EXE"])
rd0=I.secs['.rdata'][0]; rd1=rd0+I.secs['.rdata'][1]
def ann(i):
    s=i.op_str; x=''
    if 'rip' in s:
        t=i.address+i.size+i.disp-BASE; x=' -> %x'%t
        if rd0<=t<rd1: x+=' [%s]'%' '.join('%g'%v for v in struct.unpack_from('<4f',I.mem,t))
    return '  %x %s %s%s'%(i.address-BASE,i.mnemonic,s,x)
def window(f,at,before=6,after=30):
    r=I.func_at(at); b,e=r if r else (f,f+0x400)
    ins=I.dis(b,e)
    k=[n for n,i in enumerate(ins) if i.address-BASE==at]
    if not k: print('?',hex(at)); return
    k=k[0]
    print('--- f%x @%x'%(f,at))
    for i in ins[max(0,k-before):k+after]: print(ann(i))
for arg in sys.argv[1:]:
    f,at=arg.split('@'); window(int(f,16),int(at,16))
