import pefile, numpy as np, bisect, capstone, struct
from capstone import x86
EXE=None
BASE=0x140000000
class Img:
    def __init__(s,path=EXE):
        pe=pefile.PE(path,fast_load=True)
        s.pe=pe
        s.mem=bytearray(pe.get_memory_mapped_image())
        s.secs={x.Name.rstrip(b'\0').decode():(x.VirtualAddress,x.Misc_VirtualSize) for x in pe.sections}
        ta,tl=s.secs['.text']; s.text=(ta,ta+tl)
        pa,pl=pe.OPTIONAL_HEADER.DATA_DIRECTORY[3].VirtualAddress,pe.OPTIONAL_HEADER.DATA_DIRECTORY[3].Size
        a=np.frombuffer(bytes(s.mem[pa:pa+pl]),dtype='<u4').reshape(-1,3)
        s.rf=a  # begin,end,unwind
        s.fb=a[:,0].copy(); s.fe=a[:,1].copy()
        s.md=capstone.Cs(capstone.CS_ARCH_X86,capstone.CS_MODE_64); s.md.detail=True
    def func_at(s,rva):
        i=np.searchsorted(s.fb,rva,side='right')-1
        if i>=0 and s.fb[i]<=rva<s.fe[i]: return int(s.fb[i]),int(s.fe[i])
        return None
    def root_func(s,rva):
        # follow chained unwind info to primary function start
        f=s.func_at(rva)
        if not f: return None
        b,e=f
        i=np.searchsorted(s.fb,b)
        u=int(s.rf[i,2])
        for _ in range(8):
            if u&1: break
            ver=s.mem[u]; flags=ver>>3; cnt=s.mem[u+2]
            if flags&4:  # chained
                off=u+4+((cnt+1)&~1)*2
                b2,e2,u2=struct.unpack_from('<III',s.mem,off)
                b,u=b2,u2
            else: break
        return b
    def dis(s,b,e):
        return list(s.md.disasm(bytes(s.mem[b:e]),BASE+b))
    def u32(s,r): return struct.unpack_from('<I',s.mem,r)[0]
    def f32(s,r): return struct.unpack_from('<f',s.mem,r)[0]
    def calls_to(s,target):
        t0,t1=s.text
        buf=np.frombuffer(bytes(s.mem[t0:t1]),dtype=np.uint8)
        idx=np.nonzero(buf[:-5]==0xE8)[0]
        rel=buf[idx+1].astype(np.int64)|(buf[idx+2].astype(np.int64)<<8)|(buf[idx+3].astype(np.int64)<<16)|(buf[idx+4].astype(np.int64)<<24)
        rel=np.where(rel>=2**31,rel-2**32,rel)
        dst=t0+idx+5+rel
        hit=idx[dst==target]+t0
        idx2=np.nonzero(buf[:-5]==0xE9)[0]
        rel=buf[idx2+1].astype(np.int64)|(buf[idx2+2].astype(np.int64)<<8)|(buf[idx2+3].astype(np.int64)<<16)|(buf[idx2+4].astype(np.int64)<<24)
        rel=np.where(rel>=2**31,rel-2**32,rel)
        dst=t0+idx2+5+rel
        return [int(x) for x in hit],[int(x) for x in idx2[dst==target]+t0]

def _i32arr(s):
    if not hasattr(s,'_t32'):
        t0,t1=s.text
        b=np.frombuffer(bytes(s.mem[t0:t1+8]),dtype=np.uint8).astype(np.int64)
        v=b[:-3]|(b[1:-2]<<8)|(b[2:-1]<<16)|(b[3:]<<24)
        v=np.where(v>=2**31,v-2**32,v)
        s._t32=v
    return s._t32
def rip_refs(s,target):
    """instructions in .text whose RIP-relative operand resolves to target"""
    t0,t1=s.text
    v=_i32arr(s)
    k=np.arange(len(v),dtype=np.int64)+t0
    out=set()
    for extra in range(0,5):
        hits=k[(v+k+4+extra)==target]
        for h in hits:
            h=int(h)
            for back in range(2,8):
                st=h-back
                try: i=next(s.md.disasm(bytes(s.mem[st:st+16]),BASE+st))
                except StopIteration: continue
                if i.size==back+4+extra and 'rip' in i.op_str:
                    # verify
                    for o in i.operands:
                        if o.type==x86.X86_OP_MEM and o.mem.base==x86.X86_REG_RIP and st+i.size+o.mem.disp==target:
                            out.add((st,i.mnemonic+' '+i.op_str))
    return sorted(out)
Img.rip_refs=rip_refs

def _call_index(s):
    if not hasattr(s,'_cidx'):
        t0,t1=s.text
        buf=np.frombuffer(bytes(s.mem[t0:t1]),dtype=np.uint8)
        idx={}
        for op in (0xE8,0xE9):
            ix=np.nonzero(buf[:-5]==op)[0]
            rel=buf[ix+1].astype(np.int64)|(buf[ix+2].astype(np.int64)<<8)|(buf[ix+3].astype(np.int64)<<16)|(buf[ix+4].astype(np.int64)<<24)
            rel=np.where(rel>=2**31,rel-2**32,rel)
            dst=t0+ix+5+rel
            ok=(dst>=t0)&(dst<t1)
            order=np.argsort(dst[ok],kind='stable')
            idx[op]=(dst[ok][order],(ix[ok]+t0)[order])
        s._cidx=idx
    return s._cidx
def calls_to_fast(s,target):
    out=[]
    for op in (0xE8,0xE9):
        d,src=_call_index(s)[op]
        lo=np.searchsorted(d,target); hi=np.searchsorted(d,target,side='right')
        out.append([int(x) for x in src[lo:hi]])
    return out[0],out[1]
Img.calls_to=calls_to_fast
