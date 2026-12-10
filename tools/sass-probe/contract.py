import sys,re,subprocess,os
# contract.py <dxil-dir>: per file, fadd/fsub fed by an fmul (direct) or by a legacy-mul select(c, 0, fmul)
rx=re.compile(r'^\s+(%\d+) = (\w+)(?: fast)? (?:float|half) (.*)$')
sel=re.compile(r'^\s+(%\d+) = select i1 %\d+, float (\S+), float (%\d+)')
print("file\tfmul\tfadd\tadd_fed_by_mul\tadd_fed_by_legacy\tmul_multi_use")
for f in sorted(os.listdir(sys.argv[1])):
    t=subprocess.run(['dxc','-dumpbin',os.path.join(sys.argv[1],f)],capture_output=True,text=True).stdout.split('\n')
    kind={}; ops={}; uses={}
    for l in t:
        m=rx.match(l)
        if m:
            v,op,rest=m.groups(); kind[v]=op; ops[v]=re.findall(r'%\d+',rest)
        else:
            s=sel.match(l)
            if s and s.group(2) in ('0.000000e+00',): kind[s.group(1)]='lsel'; ops[s.group(1)]=[s.group(3)]
        for u in re.findall(r'%\d+',l.split('=',1)[1] if '=' in l else l):
            uses[u]=uses.get(u,0)+1
    fm=[v for v,k in kind.items() if k=='fmul']
    adds=[v for v,k in kind.items() if k in('fadd','fsub')]
    by_mul=sum(1 for a in adds if any(kind.get(o)=='fmul' for o in ops[a]))
    by_leg=sum(1 for a in adds if any(kind.get(o)=='lsel' and kind.get(ops[o][0])=='fmul' for o in ops[a]))
    multi=sum(1 for v in fm if uses.get(v,0)>1)
    print(f"{f}\t{len(fm)}\t{len(adds)}\t{by_mul}\t{by_leg}\t{multi}")
