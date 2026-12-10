import re,glob,os,statistics,collections,json
D=os.path.expanduser('~/.capy/drive/project-home/handoffs/neon-mirror/profiles')
rows=collections.defaultdict(dict); frames={}
for f in sorted(glob.glob(D+'/*gpu-profile*.txt')):
    t=open(f).read(); n=os.path.basename(f)
    m=re.search(r'Compute dispatches\s+([\d.]+)',t); g=re.search(r'GPU frame: direct queue ([\d.]+) ms busy',t)
    if not g or 'synthetic' in n: continue
    cats={k:float(v) for k,v in re.findall(r'^(Graphics draws|Mesh draws|Compute dispatches|DLSS SR|Frame generation)[^\d]*?\s+([\d.]+)',t,re.M)}
    frames[n]=dict(busy=float(g.group(1)),**cats)
    sec=t.split('-- Top 30 shaders')[1] if '-- Top 30 shaders' in t else ''
    for st,h,psos,calls,tot,avg in re.findall(r'^\s+\d+\s+(\w\w)\s+([0-9a-f]{16})\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)',sec,re.M):
        rows[(st,h)][n]=(float(tot),int(calls))
print(len(frames),'captures')
for n,v in frames.items(): print(n[:60],v)
N=len(frames)
out=[]
for (st,h),d in rows.items():
    ms=[d.get(n,(0,0))[0] for n in frames]
    out.append((statistics.median(ms),statistics.mean(ms),sum(1 for x in ms if x>0),st,h,max(c for _,c in d.values())))
out.sort(reverse=True)
print('stage hash median mean present/N maxcalls')
for r in out[:45]: print(f'{r[3]} {r[4]} med={r[0]:.3f} mean={r[1]:.3f} in={r[2]}/{N} calls<= {r[5]}')
json.dump([dict(stage=r[3],hash=r[4],median_ms=r[0],mean_ms=r[1],present=r[2]) for r in out],open('hotset.json','w'),indent=0)
# PS/VS and MS/PS are double counted; compute by-stage sums of mean
by=collections.defaultdict(float)
for r in out: by[r[3]]+=r[1]
print({k:round(v,3) for k,v in by.items()}, 'n shaders',len(out))
