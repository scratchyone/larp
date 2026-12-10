import re,json,sys
src=open(sys.argv[1]).read()
out=[]
# Setting { key: "...", ... target: field(0x.., Kind::X) or Target::Field{at:..} or OutputSize ... when: When::X
for m in re.finditer(r'Setting \{(.*?)\n    \},',src,re.S):
    b=m.group(1)
    k=re.search(r'key: "([^"]+)"',b).group(1)
    w=re.search(r'when: When::(\w+)',b); w=w.group(1) if w else '?'
    f=re.search(r'field\((0x[0-9a-fA-F]+),\s*Kind::(\w+)\)',b) or re.search(r'Target::Field \{ at: (0x[0-9a-fA-F]+), kind: Kind::(\w+)',b)
    if f: out.append((k,int(f.group(1),16),f.group(2),w))
    o=re.search(r'OutputSize \{ width_at: (0x[0-9a-fA-F]+), height_at: (0x[0-9a-fA-F]+)',b)
    if o: out.append((k+'_w',int(o.group(1),16),'U32',w)); out.append((k+'_h',int(o.group(2),16),'U32',w))
for m in re.finditer(r'untested\("([^"]+)", "[^"]*", "(?:[^"\\]|\\.)*", (0x[0-9a-fA-F]+), Kind::(\w+), .*?When::(\w+)',src):
    out.append((m.group(1),int(m.group(2),16),m.group(3),m.group(4)))
out.sort(key=lambda x:x[1])
json.dump(out,open('fields.json','w'))
print(len(out))
for x in out: print(f"{x[1]:#06x} {x[2]:5} {x[3]:6} {x[0]}")
