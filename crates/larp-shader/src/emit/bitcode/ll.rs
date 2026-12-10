//! Test support: a module back from the text `dxc -dumpbin` prints of a
//! container this crate wrote (the instructions, types, globals and
//! metadata it emits, nothing more), so that the clean-up can be measured
//! and checked on translations already made, without the console programs
//! they came from.

use std::collections::HashMap;

use super::{Attr, Bin, Cast, Const, Md, Module, Op, Rmw, Term, Ty, TypeDef, V, pred};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Local(String),
    Global(String),
    Meta(String),
    MetaStr(String),
    Word(String),
    Num(String),
    P(char),
}

fn lex(s: &str) -> Vec<Tok> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let quoted = |i: &mut usize| -> String {
        // at the opening quote
        *i += 1;
        let st = *i;
        while b[*i] != b'"' {
            *i += 1;
        }
        let r = s[st..*i].to_string();
        *i += 1;
        r
    };
    let ident = |i: &mut usize| -> String {
        let st = *i;
        while *i < b.len() && (b[*i].is_ascii_alphanumeric() || b"._$-".contains(&b[*i])) {
            *i += 1;
        }
        s[st..*i].to_string()
    };
    while i < b.len() {
        let c = b[i];
        match c {
            b' ' | b'\t' => i += 1,
            b';' => break,
            b'%' | b'@' => {
                i += 1;
                let name = if b[i] == b'"' {
                    quoted(&mut i)
                } else {
                    ident(&mut i)
                };
                out.push(if c == b'%' {
                    Tok::Local(name)
                } else {
                    Tok::Global(name)
                });
            }
            b'!' => {
                i += 1;
                if b[i] == b'"' {
                    out.push(Tok::MetaStr(quoted(&mut i)));
                } else if b[i] == b'{' {
                    out.push(Tok::P('!'));
                } else {
                    out.push(Tok::Meta(ident(&mut i)));
                }
            }
            b'-' | b'0'..=b'9' => {
                let st = i;
                i += 1;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b".+-".contains(&b[i])) {
                    // a sign only right after an exponent's `e`
                    if (b[i] == b'+' || b[i] == b'-') && b[i - 1] != b'e' {
                        break;
                    }
                    i += 1;
                }
                out.push(Tok::Num(s[st..i].to_string()));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => out.push(Tok::Word(ident(&mut i))),
            _ => {
                out.push(Tok::P(c as char));
                i += 1;
            }
        }
    }
    out
}

struct Cur<'a> {
    t: &'a [Tok],
    i: usize,
}

impl Cur<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn next(&mut self) -> Result<Tok, String> {
        let t = self.t.get(self.i).cloned().ok_or("end of line")?;
        self.i += 1;
        Ok(t)
    }
    fn eat_p(&mut self, c: char) -> bool {
        if self.peek() == Some(&Tok::P(c)) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect_p(&mut self, c: char) -> Result<(), String> {
        if self.eat_p(c) {
            Ok(())
        } else {
            Err(format!("expected {c} at {:?}", self.peek()))
        }
    }
    fn eat_w(&mut self, w: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Word(x)) if x == w) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn word(&mut self) -> Result<String, String> {
        match self.next()? {
            Tok::Word(w) => Ok(w),
            t => Err(format!("expected a word, got {t:?}")),
        }
    }
}

struct Reader {
    m: Module,
    named: HashMap<String, Ty>,
    globals: HashMap<String, V>,
    funcs: HashMap<String, V>,
    attrs: HashMap<String, Option<Attr>>,
    locals: HashMap<String, V>,
    blocks: HashMap<String, usize>,
    mds: HashMap<String, Md>,
    /// Phis and their incoming (value text, type, block name), filled in at the end.
    phis: Vec<(V, Ty, Vec<(Tok, String)>)>,
    /// The block of the instruction being read (where a constant
    /// expression it holds is made).
    at: usize,
}

fn int_pred(w: &str) -> Option<u8> {
    Some(match w {
        "eq" => pred::EQ,
        "ne" => pred::NE,
        "ugt" => pred::IUGT,
        "uge" => pred::IUGE,
        "ult" => pred::IULT,
        "ule" => pred::IULE,
        "sgt" => pred::SGT,
        "sge" => pred::SGE,
        "slt" => pred::SLT,
        "sle" => pred::SLE,
        _ => return None,
    })
}

fn float_pred(w: &str) -> Option<u8> {
    Some(match w {
        "false" => 0,
        "oeq" => 1,
        "ogt" => 2,
        "oge" => 3,
        "olt" => 4,
        "ole" => 5,
        "one" => 6,
        "ord" => 7,
        "uno" => 8,
        "ueq" => 9,
        "ugt" => 10,
        "uge" => 11,
        "ult" => 12,
        "ule" => 13,
        "une" => 14,
        "true" => 15,
        _ => return None,
    })
}

impl Reader {
    fn ty(&mut self, c: &mut Cur) -> Result<Ty, String> {
        let mut t = match c.next()? {
            Tok::Word(w) => match w.as_str() {
                "void" => self.m.void(),
                "float" => self.m.float(),
                "double" => self.m.double(),
                "half" => self.m.half(),
                w if w.starts_with('i') => {
                    self.m.int(w[1..].parse().map_err(|_| format!("type {w}"))?)
                }
                w => return Err(format!("type {w}")),
            },
            Tok::Local(n) => *self.named.get(&n).ok_or(format!("type %{n}"))?,
            Tok::P('[') => {
                let Tok::Num(n) = c.next()? else {
                    return Err("array".into());
                };
                if !c.eat_w("x") {
                    return Err("array x".into());
                }
                let e = self.ty(c)?;
                c.expect_p(']')?;
                self.m.array(n.parse().unwrap(), e)
            }
            Tok::P('{') => {
                let mut f = Vec::new();
                if !c.eat_p('}') {
                    loop {
                        f.push(self.ty(c)?);
                        if c.eat_p('}') {
                            break;
                        }
                        c.expect_p(',')?;
                    }
                }
                self.m.ty(TypeDef::Struct(None, f))
            }
            t => return Err(format!("type at {t:?}")),
        };
        loop {
            if c.eat_w("addrspace") {
                c.expect_p('(')?;
                let Tok::Num(n) = c.next()? else {
                    return Err("addrspace".into());
                };
                c.expect_p(')')?;
                c.expect_p('*')?;
                t = self.m.ptr_in(t, n.parse().unwrap());
            } else if c.eat_p('*') {
                t = self.m.ptr(t);
            } else if c.peek() == Some(&Tok::P('(')) {
                c.i += 1;
                let mut params = Vec::new();
                if !c.eat_p(')') {
                    loop {
                        params.push(self.ty(c)?);
                        if c.eat_p(')') {
                            break;
                        }
                        c.expect_p(',')?;
                    }
                }
                t = self.m.func_ty(t, params);
            } else {
                return Ok(t);
            }
        }
    }

    fn constant(&mut self, ty: Ty, c: &mut Cur) -> Result<V, String> {
        let def = self.m.types[ty.0 as usize].clone();
        match c.next()? {
            Tok::Word(w) if w == "undef" => Ok(self.m.undef(ty)),
            Tok::Word(w) if w == "true" || w == "false" => {
                Ok(self.m.int_const(ty, i64::from(w == "true")))
            }
            Tok::Word(w) if w == "zeroinitializer" => match def {
                TypeDef::Int(_) => Ok(self.m.int_const(ty, 0)),
                TypeDef::Float => Ok(self.m.f32(0)),
                TypeDef::Half => Ok(self.m.f16(0)),
                _ => Err("zeroinitializer aggregate".into()),
            },
            Tok::Num(n) => match def {
                TypeDef::Int(bits) => {
                    let x: i64 = if bits == 64 {
                        n.parse::<i64>()
                            .or_else(|_| n.parse::<u64>().map(|u| u as i64))
                            .map_err(|e| e.to_string())?
                    } else {
                        n.parse()
                            .map_err(|e: std::num::ParseIntError| e.to_string())?
                    };
                    // kept sign-extended, as `Module::i32` keeps it
                    let x = if bits < 64 {
                        (x << (64 - bits)) >> (64 - bits)
                    } else {
                        x
                    };
                    Ok(self.m.int_const(ty, x))
                }
                TypeDef::Float => {
                    let f = if let Some(h) = n.strip_prefix("0x") {
                        f64::from_bits(u64::from_str_radix(h, 16).map_err(|e| e.to_string())?)
                    } else {
                        n.parse::<f64>().map_err(|e| e.to_string())?
                    };
                    Ok(self.m.f32((f as f32).to_bits()))
                }
                TypeDef::Half => {
                    let h = n.strip_prefix("0xH").ok_or_else(|| format!("half {n}"))?;
                    Ok(self.m.f16(u16::from_str_radix(h, 16).map_err(|e| e.to_string())?))
                }
                _ => Err(format!("number for {def:?}")),
            },
            Tok::P('{') | Tok::P('[') => {
                let close = if matches!(def, TypeDef::Array(..)) {
                    ']'
                } else {
                    '}'
                };
                let mut fields = Vec::new();
                loop {
                    let ft = self.ty(c)?;
                    fields.push(self.constant(ft, c)?);
                    if c.eat_p(close) {
                        break;
                    }
                    c.expect_p(',')?;
                }
                Ok(self.m.aggregate(ty, &fields))
            }
            // A constant expression (DXC's optimizer folds a fixed place
            // of a group-shared array to one): made as the instruction.
            Tok::Word(w) if w == "getelementptr" => {
                c.eat_w("inbounds");
                c.expect_p('(')?;
                let _src = self.ty(c)?;
                c.expect_p(',')?;
                let (pt, p) = self.typed(c)?;
                let mut idx = Vec::new();
                while c.eat_p(',') {
                    idx.push(self.typed(c)?.1);
                }
                c.expect_p(')')?;
                let TypeDef::Ptr(arr, space) = self.m.types[pt.0 as usize] else {
                    return Err("gep base".into());
                };
                let TypeDef::Array(_, elem) = self.m.types[arr.0 as usize] else {
                    return Err("gep of a non-array".into());
                };
                if idx.len() != 2 {
                    return Err("gep shape".into());
                }
                let ptr = self.m.ptr_in(elem, space);
                Ok(self.m.push(self.at, ptr, Op::Gep(arr, p, idx)))
            }
            t => Err(format!("constant {t:?}")),
        }
    }

    /// A value of type `ty`; `None` for a local not made yet (a phi's).
    fn value(&mut self, ty: Ty, c: &mut Cur) -> Result<V, String> {
        match c.peek().cloned() {
            Some(Tok::Local(n)) => {
                c.i += 1;
                self.locals
                    .get(&n)
                    .copied()
                    .ok_or(format!("%{n} used before it is made"))
            }
            Some(Tok::Global(n)) => {
                c.i += 1;
                self.globals
                    .get(&n)
                    .or(self.funcs.get(&n))
                    .copied()
                    .ok_or(format!("@{n}"))
            }
            _ => self.constant(ty, c),
        }
    }

    fn typed(&mut self, c: &mut Cur) -> Result<(Ty, V), String> {
        let t = self.ty(c)?;
        let v = self.value(t, c)?;
        Ok((t, v))
    }

    fn block(&mut self, name: &str) -> usize {
        if let Some(&b) = self.blocks.get(name) {
            return b;
        }
        let b = self.m.new_block();
        self.blocks.insert(name.into(), b);
        b
    }

    fn label(&mut self, c: &mut Cur) -> Result<usize, String> {
        if !c.eat_w("label") {
            return Err("label".into());
        }
        let Tok::Local(n) = c.next()? else {
            return Err("label name".into());
        };
        Ok(self.block(&n))
    }

    fn inst(&mut self, b: usize, line: &str) -> Result<(), String> {
        // instruction metadata attachments are not kept (none written here)
        let toks = lex(line);
        let mut c = Cur { t: &toks, i: 0 };
        let name = if let Some(Tok::Local(n)) = c.peek().cloned() {
            if c.t.get(1) == Some(&Tok::P('=')) {
                c.i += 2;
                Some(n)
            } else {
                None
            }
        } else {
            None
        };
        let op = c.word()?;
        let bins = [
            ("add", Bin::Add),
            ("fadd", Bin::Add),
            ("sub", Bin::Sub),
            ("fsub", Bin::Sub),
            ("mul", Bin::Mul),
            ("fmul", Bin::Mul),
            ("udiv", Bin::UDiv),
            ("fdiv", Bin::SDiv),
            ("sdiv", Bin::SDiv),
            ("urem", Bin::URem),
            ("shl", Bin::Shl),
            ("lshr", Bin::LShr),
            ("ashr", Bin::AShr),
            ("and", Bin::And),
            ("or", Bin::Or),
            ("xor", Bin::Xor),
        ];
        let casts = [
            ("trunc", Cast::Trunc),
            ("zext", Cast::ZExt),
            ("sext", Cast::SExt),
            ("fptoui", Cast::FpToUi),
            ("fptosi", Cast::FpToSi),
            ("uitofp", Cast::UiToFp),
            ("sitofp", Cast::SiToFp),
            ("fptrunc", Cast::FpTrunc),
            ("fpext", Cast::FpExt),
            ("bitcast", Cast::Bitcast),
        ];
        let v = if let Some(&(_, bin)) = bins.iter().find(|(n, _)| *n == op) {
            while c.eat_w("nuw") || c.eat_w("nsw") || c.eat_w("exact") || c.eat_w("fast") {}
            if c.peek().is_some_and(|t| matches!(t, Tok::Word(w) if w == "nnan" || w == "ninf" || w == "nsz" || w == "arcp")) {
                return Err("fast-math flags".into());
            }
            let (t, a) = self.typed(&mut c)?;
            c.expect_p(',')?;
            let x = self.value(t, &mut c)?;
            Some(self.m.bin(b, bin, a, x))
        } else if let Some(&(_, cast)) = casts.iter().find(|(n, _)| *n == op) {
            let (_, a) = self.typed(&mut c)?;
            if !c.eat_w("to") {
                return Err("cast to".into());
            }
            let to = self.ty(&mut c)?;
            Some(self.m.cast(b, cast, a, to))
        } else {
            match op.as_str() {
                "icmp" | "fcmp" => {
                    let p = c.word()?;
                    let p = if op == "icmp" {
                        int_pred(&p)
                    } else {
                        float_pred(&p)
                    }
                    .ok_or(p)?;
                    let (t, a) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let x = self.value(t, &mut c)?;
                    Some(self.m.cmp(b, p, a, x))
                }
                "select" => {
                    let (_, cnd) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let (_, t) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let (_, f) = self.typed(&mut c)?;
                    Some(self.m.select(b, cnd, t, f))
                }
                "extractvalue" => {
                    let (_, a) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let Tok::Num(n) = c.next()? else {
                        return Err("extract index".into());
                    };
                    if c.eat_p(',') {
                        return Err("nested extract".into());
                    }
                    Some(self.m.extract(b, a, n.parse().unwrap()))
                }
                "call" => {
                    let _ret = self.ty(&mut c)?;
                    let Tok::Global(f) = c.next()? else {
                        return Err("callee".into());
                    };
                    let fv = *self.funcs.get(&f).ok_or(format!("@{f}"))?;
                    c.expect_p('(')?;
                    let mut args = Vec::new();
                    if !c.eat_p(')') {
                        loop {
                            args.push(self.typed(&mut c)?.1);
                            if c.eat_p(')') {
                                break;
                            }
                            c.expect_p(',')?;
                        }
                    }
                    let r = self.m.call(b, fv, args);
                    name.as_ref().map(|_| r)
                }
                "phi" => {
                    let t = self.ty(&mut c)?;
                    let p = self.m.phi(b, t);
                    let mut inc = Vec::new();
                    loop {
                        c.expect_p('[')?;
                        let v = c.next()?;
                        c.expect_p(',')?;
                        let Tok::Local(blk) = c.next()? else {
                            return Err("phi block".into());
                        };
                        c.expect_p(']')?;
                        inc.push((v, blk));
                        if !c.eat_p(',') {
                            break;
                        }
                    }
                    self.phis.push((p, t, inc));
                    Some(p)
                }
                "getelementptr" => {
                    c.eat_w("inbounds");
                    let _src = self.ty(&mut c)?;
                    c.expect_p(',')?;
                    let (pt, p) = self.typed(&mut c)?;
                    let mut idx = Vec::new();
                    while c.eat_p(',') {
                        idx.push(self.typed(&mut c)?.1);
                    }
                    let TypeDef::Ptr(arr, space) = self.m.types[pt.0 as usize] else {
                        return Err("gep base".into());
                    };
                    let TypeDef::Array(_, elem) = self.m.types[arr.0 as usize] else {
                        return Err("gep of a non-array".into());
                    };
                    if idx.len() != 2 {
                        return Err("gep shape".into());
                    }
                    let ty = self.m.ptr_in(elem, space);
                    Some(self.m.push(b, ty, Op::Gep(arr, p, idx)))
                }
                "load" => {
                    let _t = self.ty(&mut c)?;
                    c.expect_p(',')?;
                    let (_, p) = self.typed(&mut c)?;
                    Some(self.m.load(b, p))
                }
                "store" => {
                    let (_, v) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let (_, p) = self.typed(&mut c)?;
                    self.m.store(b, p, v);
                    None
                }
                "atomicrmw" => {
                    let w = c.word()?;
                    let rmw = match w.as_str() {
                        "xchg" => Rmw::Xchg,
                        "add" => Rmw::Add,
                        "sub" => Rmw::Sub,
                        "and" => Rmw::And,
                        "or" => Rmw::Or,
                        "xor" => Rmw::Xor,
                        "max" => Rmw::Max,
                        "min" => Rmw::Min,
                        "umax" => Rmw::UMax,
                        "umin" => Rmw::UMin,
                        _ => return Err(w),
                    };
                    let (_, p) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let (_, v) = self.typed(&mut c)?;
                    Some(self.m.atomic(b, rmw, p, v))
                }
                "cmpxchg" => {
                    let (_, p) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let (_, e) = self.typed(&mut c)?;
                    c.expect_p(',')?;
                    let (t, n) = self.typed(&mut c)?;
                    let i1 = self.m.int(1);
                    let pair = self.m.ty(TypeDef::Struct(None, vec![t, i1]));
                    Some(self.m.push(b, pair, Op::CmpXchg(p, e, n)))
                }
                "br" => {
                    if c.peek() == Some(&Tok::Word("label".into())) {
                        let t = self.label(&mut c)?;
                        self.m.terminate(b, Term::Br(t));
                    } else {
                        let (_, cnd) = self.typed(&mut c)?;
                        c.expect_p(',')?;
                        let t = self.label(&mut c)?;
                        c.expect_p(',')?;
                        let f = self.label(&mut c)?;
                        self.m.terminate(b, Term::CondBr(cnd, t, f));
                    }
                    None
                }
                "ret" => {
                    self.m.terminate(b, Term::Ret);
                    None
                }
                o => return Err(format!("instruction {o}")),
            }
        };
        if let (Some(n), Some(v)) = (name, v) {
            self.locals.insert(n, v);
        }
        Ok(())
    }

    fn declare(&mut self, l: &str) -> Result<(), String> {
        let toks = lex(l);
        let mut c = Cur { t: &toks, i: 1 };
        let ret = self.ty(&mut c)?;
        let Tok::Global(n) = c.next()? else {
            return Err("function name".into());
        };
        c.expect_p('(')?;
        let mut params = Vec::new();
        if !c.eat_p(')') {
            loop {
                params.push(self.ty(&mut c)?);
                if c.eat_p(')') {
                    break;
                }
                c.expect_p(',')?;
            }
        }
        let attr = match c.next() {
            Ok(Tok::P('#')) => match c.next()? {
                Tok::Num(id) => self.attrs.get(&id).copied().flatten(),
                _ => None,
            },
            _ => None,
        };
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let body = l.starts_with("define ");
        let f = self
            .m
            .function(&n, fty, if body { None } else { attr }, body);
        self.funcs.insert(n, f);
        Ok(())
    }

    fn md_node_named(
        &mut self,
        n: &str,
        all: &HashMap<String, String>,
        depth: u32,
    ) -> Result<Md, String> {
        if let Some(&m) = self.mds.get(n) {
            return Ok(m);
        }
        if depth > 64 {
            return Err("metadata cycle".into());
        }
        let rhs = all.get(n).ok_or(format!("!{n}"))?;
        let toks = lex(rhs);
        for t in &toks {
            if let Tok::Meta(d) = t {
                self.md_node_named(d, all, depth + 1)?;
            }
        }
        let mut c = Cur { t: &toks, i: 0 };
        c.expect_p('!')?;
        c.expect_p('{')?;
        let mut ops = Vec::new();
        if !c.eat_p('}') {
            loop {
                ops.push(self.md_operand(&mut c)?);
                if c.eat_p('}') {
                    break;
                }
                c.expect_p(',')?;
            }
        }
        let md = self.m.md_node(ops);
        self.mds.insert(n.to_string(), md);
        Ok(md)
    }

    fn md_operand(&mut self, c: &mut Cur) -> Result<Option<Md>, String> {
        Ok(match c.peek().cloned() {
            Some(Tok::Word(w)) if w == "null" => {
                c.i += 1;
                None
            }
            Some(Tok::Meta(n)) => {
                c.i += 1;
                Some(*self.mds.get(&n).ok_or(format!("!{n} before it is made"))?)
            }
            Some(Tok::MetaStr(s)) => {
                c.i += 1;
                Some(self.m.md_str(&s))
            }
            _ => {
                let (_, v) = self.typed(c)?;
                Some(self.m.md_value(v))
            }
        })
    }
}

/// The module `text` (`dxc -dumpbin` of a translation) describes.
pub(crate) fn read(text: &str) -> Result<Module, String> {
    let mut r = Reader {
        m: Module::default(),
        named: HashMap::new(),
        globals: HashMap::new(),
        funcs: HashMap::new(),
        attrs: HashMap::new(),
        locals: HashMap::new(),
        blocks: HashMap::new(),
        mds: HashMap::new(),
        phis: Vec::new(),
        at: 0,
    };
    let lines: Vec<&str> = text.lines().collect();
    // attribute groups first (declarations name them)
    for l in &lines {
        if let Some(rest) = l.strip_prefix("attributes #") {
            let (id, body) = rest.split_once(" = ").ok_or("attributes")?;
            // `convergent noduplicate` is what DXC's optimizer was given
            // for a lane-dependent operation (`Module::write_for_dxc`),
            // not a barrier.
            let a = if body.contains("noduplicate") && !body.contains("convergent") {
                Some(Attr::NoDuplicate)
            } else if body.contains("readnone") {
                Some(Attr::ReadNone)
            } else if body.contains("readonly") {
                Some(Attr::ReadOnly)
            } else if body.contains("nounwind") {
                Some(Attr::NoUnwind)
            } else {
                None
            };
            r.attrs.insert(id.trim().to_string(), a);
        }
    }
    let mut cur: Option<usize> = None;
    let mut deferred_md: Vec<(String, String)> = Vec::new();
    for l in &lines {
        if l.starts_with(';')
            || l.is_empty()
            || l.starts_with("target ")
            || l.starts_with("attributes")
        {
            if let Some(n) = l.strip_prefix("; <label>:") {
                let n = n.split_whitespace().next().unwrap();
                cur = Some(r.block(n));
            }
            continue;
        }
        if l.starts_with('%') && l.contains(" = type ") {
            let toks = lex(l);
            let Tok::Local(n) = &toks[0] else {
                return Err("type name".into());
            };
            let mut c = Cur { t: &toks, i: 4 };
            let mut f = Vec::new();
            loop {
                f.push(r.ty(&mut c)?);
                if c.eat_p('}') {
                    break;
                }
                c.expect_p(',')?;
            }
            let t = r.m.named_struct(n, f);
            r.named.insert(n.clone(), t);
        } else if l.starts_with('@') {
            let toks = lex(l);
            let Tok::Global(n) = &toks[0] else {
                return Err("global".into());
            };
            let mut c = Cur { t: &toks, i: 2 };
            let mut space = 0;
            let mut constant = false;
            loop {
                match c.next()? {
                    Tok::Word(w) if w == "addrspace" => {
                        c.expect_p('(')?;
                        let Tok::Num(s) = c.next()? else {
                            return Err("space".into());
                        };
                        space = s.parse().unwrap();
                        c.expect_p(')')?;
                    }
                    Tok::Word(w) if w == "global" => break,
                    Tok::Word(w) if w == "constant" => {
                        constant = true;
                        break;
                    }
                    _ => {}
                }
            }
            let t = r.ty(&mut c)?;
            let g = if constant {
                let init = r.constant(t, &mut c)?;
                r.m.constant_global(n, init)
            } else {
                r.m.global(n, t, space)
            };
            r.globals.insert(n.clone(), g);
        } else if l.starts_with("declare ") {
            continue;
        } else if l.starts_with("define ") {
            for d in lines.iter().filter(|d| d.starts_with("declare ")) {
                r.declare(d)?;
            }
            r.declare(l)?;
            cur = Some(r.block("0"));
        } else if l.starts_with('}') {
            cur = None;
        } else if l.starts_with("  ") {
            let b = cur.ok_or("instruction outside a function")?;
            r.at = b;
            r.inst(b, l)?;
        } else if let Some(name) = cur.and(l.split_once(':')).map(|(n, _)| n).filter(|n| {
            !n.is_empty() && n.bytes().all(|b| b.is_ascii_alphanumeric() || b"._$-".contains(&b))
        }) {
            // a block LLVM's passes named (`._crit_edge:`)
            cur = Some(r.block(name));
        } else if l.starts_with('!') {
            let (lhs, rhs) = l.split_once(" = ").ok_or("metadata")?;
            deferred_md.push((lhs[1..].to_string(), rhs.to_string()));
        } else {
            return Err(format!("line {l}"));
        }
    }
    // phis
    for (p, t, inc) in std::mem::take(&mut r.phis) {
        let mut ins = Vec::new();
        for (v, blk) in inc {
            let toks = [v];
            let mut c = Cur { t: &toks, i: 0 };
            let val = r.value(t, &mut c)?;
            ins.push((val, *r.blocks.get(&blk).ok_or("phi block")?));
        }
        r.m.set_phi(p, ins);
    }
    // metadata: numbered nodes, each after the nodes it names
    let numbered: HashMap<String, String> = deferred_md
        .iter()
        .filter(|(l, _)| l.chars().next().is_some_and(|ch| ch.is_ascii_digit()))
        .cloned()
        .collect();
    let mut names: Vec<&String> = numbered.keys().collect();
    names.sort_by_key(|n| n.parse::<u32>().unwrap_or(u32::MAX));
    for n in names {
        r.md_node_named(n, &numbered, 0)?;
    }
    for (lhs, rhs) in &deferred_md {
        if lhs.chars().next().is_some_and(|ch| ch.is_ascii_digit()) {
            continue;
        }
        let toks = lex(rhs);
        let mut nodes = Vec::new();
        for t in toks {
            if let Tok::Meta(n) = t {
                nodes.push(*r.mds.get(&n).ok_or("named metadata")?);
            }
        }
        r.m.named_md(lhs, nodes);
    }
    // block 0 must be the entry: `new_block` made "0" first only if the
    // function came before any branch named another block
    if r.blocks.get("0") != Some(&0) {
        return Err("entry block is not block 0".into());
    }
    let _ = Const::Undef;
    Ok(r.m)
}
