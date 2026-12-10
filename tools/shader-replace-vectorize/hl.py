import re
def match_paren(s, i):
    d=0
    for j in range(i,len(s)):
        c=s[j]
        if c=='(': d+=1
        elif c==')':
            d-=1
            if d==0: return j
    return -1
def match_paren_back(s, j):
    d=0
    for i in range(j,-1,-1):
        c=s[i]
        if c==')': d+=1
        elif c=='(':
            d-=1
            if d==0: return i
    return -1
def strip(s):
    s=s.strip()
    while s.startswith('(') and match_paren(s,0)==len(s)-1: s=s[1:-1].strip()
    return s
def split_top(s, op):
    """split s at top-level occurrences of binary op (exact token)"""
    parts=[];d=0;last=0;i=0
    while i<len(s):
        c=s[i]
        if c in '([': d+=1
        elif c in ')]': d-=1
        elif d==0 and s.startswith(op,i):
            # avoid matching >> inside >>= or > inside >>
            prev=s[i-1] if i>0 else ' '; nxt=s[i+len(op)] if i+len(op)<len(s) else ' '
            if op in ('>>','<<') and (nxt in '=<>' or prev in '<>'): i+=1; continue
            if op=='+' and (nxt in '+=' or prev=='+'): i+=1; continue
            parts.append(s[last:i]); last=i+len(op); i+=len(op); continue
        i+=1
    parts.append(s[last:]); return [p.strip() for p in parts]
LOAD=re.compile(r"\.Load(<uint>)?\(")
def find_loads(s):
    out=[]
    for m in LOAD.finditer(s):
        dot=m.start(); a0=m.end()-1; a1=match_paren(s,a0)
        if a1<0: continue
        # receiver
        j=dot-1
        if s[j]==')':
            i=match_paren_back(s,j)
            k=i-1
            while k>=0 and (s[k].isalnum() or s[k]=='_'): k-=1
            r0=k+1
        else:
            k=j
            while k>=0 and (s[k].isalnum() or s[k]=='_'): k-=1
            r0=k+1
        out.append(dict(r0=r0,end=a1+1,recv=s[r0:dot],tmpl=bool(m.group(1)),arg=s[a0+1:a1]))
    return out
