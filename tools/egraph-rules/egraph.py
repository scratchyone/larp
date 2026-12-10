"""Minimal e-graph (hashcons + union-find + e-matching) for rule minimisation."""


class EGraph:
    def __init__(self):
        self.parent = []
        self.memo = {}      # canonical enode -> class
        self.nodes = {}     # class -> set of enodes
        self.pending = []

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def canon(self, en):
        head, kids = en
        return (head, tuple(self.find(k) for k in kids))

    def add_enode(self, en):
        en = self.canon(en)
        if en in self.memo:
            return self.find(self.memo[en])
        c = len(self.parent)
        self.parent.append(c)
        self.memo[en] = c
        self.nodes[c] = {en}
        return c

    def add_term(self, n):
        if n.var is not None:
            return self.add_enode((("var", n.var, n.ty), ()))
        if n.lit is not None:
            return self.add_enode((("lit", n.lit, n.ty), ()))
        kids = tuple(self.add_term(a) for a in n.args)
        return self.add_enode((("op", n.op, n.ty), kids))

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if len(self.nodes[a]) < len(self.nodes[b]):
            a, b = b, a
        self.parent[b] = a
        self.nodes[a] |= self.nodes.pop(b)
        self.pending.append(a)
        return True

    def rebuild(self):
        changed = True
        while changed:
            changed = False
            newmemo = {}
            for en, c in list(self.memo.items()):
                ce = self.canon(en)
                cc = self.find(c)
                if ce in newmemo and self.find(newmemo[ce]) != cc:
                    self.union(newmemo[ce], cc)
                    changed = True
                newmemo[ce] = self.find(cc)
            self.memo = newmemo
        for c in list(self.nodes):
            self.nodes[c] = {self.canon(e) for e in self.nodes[c]}

    def size(self):
        return len(self.memo)

    def ematch(self, pat, c, b):
        """Yield bindings (dict var->class) matching pattern Node at class c."""
        c = self.find(c)
        if pat.var is not None:
            if pat.var in b:
                if self.find(b[pat.var]) == c:
                    yield b
                return
            # type check: some enode in c has that type
            if not any(e[0][2] == pat.ty for e in self.nodes[c]):
                return
            nb = dict(b)
            nb[pat.var] = c
            yield nb
            return
        if pat.lit is not None:
            if (("lit", pat.lit, pat.ty), ()) in self.nodes[c]:
                yield b
            return
        for head, kids in list(self.nodes[c]):
            if head != ("op", pat.op, pat.ty) or len(kids) != len(pat.args):
                continue
            yield from self._match_kids(pat.args, kids, 0, b)

    def _match_kids(self, pats, kids, i, b):
        if i == len(pats):
            yield b
            return
        for nb in self.ematch(pats[i], kids[i], b):
            yield from self._match_kids(pats, kids, i + 1, nb)

    def inst(self, pat, b):
        if pat.var is not None:
            return b[pat.var]
        if pat.lit is not None:
            return self.add_enode((("lit", pat.lit, pat.ty), ()))
        return self.add_enode((("op", pat.op, pat.ty), tuple(self.inst(a, b) for a in pat.args)))


def vars_of(n, acc=None):
    acc = set() if acc is None else acc
    if n.var is not None:
        acc.add(n.var)
    for a in n.args:
        vars_of(a, acc)
    return acc


def equivalent(l, r, rules, iters=3, node_limit=3000):
    """Are l and r provably equal using rules (bidirectional where variables allow)?"""
    g = EGraph()
    a, b = g.add_term(l), g.add_term(r)
    dirs = []
    for x, y in rules:
        vx, vy = vars_of(x), vars_of(y)
        if vy <= vx:
            dirs.append((x, y))
        if vx <= vy:
            dirs.append((y, x))
    for _ in range(iters):
        if g.find(a) == g.find(b):
            return True
        matches = []
        for x, y in dirs:
            if x.var is not None:
                continue
            for c in list(g.nodes):
                for bnd in g.ematch(x, c, {}):
                    matches.append((c, y, bnd))
        if not matches:
            break
        for c, y, bnd in matches:
            g.union(c, g.inst(y, bnd))
            if g.size() > node_limit:
                break
        g.rebuild()
        if g.size() > node_limit:
            break
    return g.find(a) == g.find(b)
