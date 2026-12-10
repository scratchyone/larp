import ctypes as C, json, sys
from ctypes import wintypes
nv=C.WinDLL('nvapi64.dll')
qi=nv.nvapi_QueryInterface; qi.restype=C.c_void_p; qi.argtypes=[C.c_uint]
def F(i,*a): p=qi(i); assert p, hex(i); return C.WINFUNCTYPE(C.c_int,*a)(p)
US=C.c_uint16*2048
class BIN(C.Structure): _fields_=[('len',C.c_uint32),('data',C.c_uint8*4096)]
class VAL(C.Union): _fields_=[('u32',C.c_uint32),('bin',BIN),('wsz',US),('u64',C.c_uint64),('f32',C.c_float)]
class SET(C.Structure): _fields_=[('version',C.c_uint32),('name',US),('id',C.c_uint32),('type',C.c_uint32),('loc',C.c_uint32),('isCurPre',C.c_uint32),('isPreValid',C.c_uint32),('pre',VAL),('cur',VAL)]
class APP(C.Structure): _fields_=[('version',C.c_uint32),('isPredefined',C.c_uint32),('appName',US),('friendly',US),('launcher',US)]
class PROF(C.Structure): _fields_=[('version',C.c_uint32),('name',US),('gpuSupport',C.c_uint32),('isPredefined',C.c_uint32),('numApps',C.c_uint32),('numSettings',C.c_uint32)]
V=lambda s:C.sizeof(s)|(1<<16)
H=C.c_void_p
Init=F(0x0150e828); Create=F(0x0694d52e,C.POINTER(H)); Load=F(0x375dbd6b,H); Destroy=F(0xdad9cff8,H)
Base=F(0xda8466a0,H,C.POINTER(H)); Glob=F(0x617bff9f,H,C.POINTER(H)); Info=F(0x61cd6fd6,H,H,C.POINTER(PROF))
FindApp=F(0xeee566b2,H,C.c_wchar_p,C.POINTER(H),C.POINTER(APP)); Enum=F(0xae3039da,H,H,C.c_uint32,C.POINTER(C.c_uint32),C.POINTER(SET))
ids=json.load(open(sys.argv[1]))
s2=lambda a:''.join(map(chr,a)).split('\0')[0]
print('Init',Init()); s=H(); print('Create',Create(C.byref(s))); print('Load',Load(s))
LOC={0:'current',1:'global',2:'base',3:'default'}
def dump(label,p):
    pi=PROF(); pi.version=V(PROF); r=Info(s,p,C.byref(pi))
    print(f'\n### {label}: rc={r} name="{s2(pi.name)}" predefined={pi.isPredefined} apps={pi.numApps} settings={pi.numSettings}')
    n=pi.numSettings
    if not n: return
    arr=(SET*n)()
    for x in arr: x.version=V(SET)
    cnt=C.c_uint32(n); r=Enum(s,p,0,C.byref(cnt),arr)
    print('enum rc',r,'count',cnt.value)
    for x in arr[:cnt.value]:
        nm=ids.get(hex(x.id),'') or s2(x.name)
        if x.type==0: v=hex(x.cur.u32); pv=hex(x.pre.u32) if x.isPreValid else '-'
        elif x.type==3: v=repr(s2(x.cur.wsz)); pv='-'
        else: v=f'type{x.type}'; pv='-'
        print(f'  {x.id:#010x} {nm:45s} cur={v:12s} predef={pv:12s} curIsPredef={x.isCurPre} loc={LOC.get(x.loc,x.loc)}')
b=H(); print('Base',Base(s,C.byref(b))); dump('BASE',b)
g=H(); print('Glob',Glob(s,C.byref(g))); dump('GLOBAL(current)',g)
for exe in sys.argv[2:]:
    p=H(); a=APP(); a.version=V(APP); r=FindApp(s,exe,C.byref(p),C.byref(a))
    print(f'\nFindApp {exe}: rc={r} app="{s2(a.appName)}" friendly="{s2(a.friendly)}"')
    if r==0: dump('APP '+exe,p)
Destroy(s)
