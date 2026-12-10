//! Register pressure of a DXIL module, per field: the bridge's `Liveness`
//! counts a `dx.op` struct result (`ResRet`: five dwords) as live while any
//! field of it is still to be extracted, so where the extracts sit moves its
//! number. Here each extracted field is a value of its own that starts where
//! the call is (as a register of the call's result would), and the struct
//! itself counts nothing; a field never extracted costs nothing.

use crate::bridge::{OpDef, Snapshot, TermDef, TyDef, Val};

fn dwords(s: &Snapshot, t: u32) -> u32 {
    match &s.types[t as usize] {
        TyDef::Void | TyDef::Func(..) => 0,
        TyDef::Int(b) => b.div_ceil(32).max(1),
        TyDef::Half | TyDef::Float | TyDef::Ptr(..) => 1,
        TyDef::Double => 2,
        TyDef::Struct(_, f) => f.iter().map(|&x| dwords(s, x)).sum(),
        TyDef::Array(k, of) => k * dwords(s, *of),
    }
}

/// (most values live at once, most dwords live at once).
pub fn peak(s: &Snapshot) -> (u32, u32) {
    peak_at(s, false)
}

/// [`peak`], and with `explain` what is live where it is reached (stderr).
pub fn peak_at(s: &Snapshot, explain: bool) -> (u32, u32) {
    let n = s.blocks.len();
    let reached: Vec<bool> = s.blocks.iter().map(|b| b.term.is_some()).collect();
    let ni = s.insts.len();
    // the struct each field comes from, and where each value starts
    let mut src: Vec<Option<u32>> = vec![None; ni];
    let mut weight = vec![0u32; ni];
    let mut block_of = vec![usize::MAX; ni];
    for (b, bl) in s.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &i in bl.phis.iter().chain(&bl.body) {
            block_of[i as usize] = b;
        }
    }
    for (b, bl) in s.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &i in bl.phis.iter().chain(&bl.body) {
            let d = &s.insts[i as usize];
            weight[i as usize] = match &s.types[d.ty as usize] {
                TyDef::Struct(..) => 0,
                _ => dwords(s, d.ty),
            };
            if let OpDef::Extract(Val::Inst(x), _) = d.op
                && matches!(s.types[s.insts[x as usize].ty as usize], TyDef::Struct(..))
                && block_of[x as usize] != usize::MAX
            {
                src[i as usize] = Some(x);
            }
        }
    }
    let words = ni.div_ceil(64);
    let set = |v: &mut [u64], i: u32| v[i as usize / 64] |= 1 << (i % 64);
    let clr = |v: &mut [u64], i: u32| v[i as usize / 64] &= !(1 << (i % 64));
    let uses = |d: &OpDef| -> Vec<u32> {
        let mut u = Vec::new();
        let mut p = |v: &Val| {
            if let Val::Inst(x) = v {
                u.push(*x);
            }
        };
        match d {
            OpDef::Bin(_, a, b) | OpDef::Cmp(_, a, b) | OpDef::Store(a, b) | OpDef::AtomicRmw(_, a, b) => {
                p(a);
                p(b)
            }
            OpDef::Cast(_, a) | OpDef::Extract(a, _) | OpDef::Load(a) => p(a),
            OpDef::Select(a, b, c) | OpDef::CmpXchg(a, b, c) => {
                p(a);
                p(b);
                p(c)
            }
            OpDef::Call(_, a) => a.iter().for_each(p),
            OpDef::Gep(_, x, a) => {
                p(x);
                a.iter().for_each(p)
            }
            OpDef::Phi(_) => {}
        }
        u
    };
    // fields of each struct, to start where the struct does
    let mut fields: Vec<Vec<u32>> = vec![Vec::new(); ni];
    for (i, sx) in src.iter().enumerate() {
        if let Some(x) = sx {
            fields[*x as usize].push(i as u32);
        }
    }
    let succ = |b: usize| match s.blocks[b].term {
        Some(TermDef::Br(x)) => vec![x],
        Some(TermDef::CondBr(_, x, y)) => vec![x, y],
        _ => vec![],
    };
    let mut live_in = vec![vec![0u64; words]; n];
    let mut live_out = vec![vec![0u64; words]; n];
    let step = |b: usize, out: &[u64], track: &mut dyn FnMut(&[u64])| -> Vec<u64> {
        let mut cur = out.to_vec();
        if let Some(TermDef::CondBr(Val::Inst(c), ..)) = s.blocks[b].term {
            set(&mut cur, c);
        }
        track(&cur);
        for &i in s.blocks[b].body.iter().rev() {
            if src[i as usize].is_none() {
                clr(&mut cur, i);
            }
            for &f in &fields[i as usize] {
                clr(&mut cur, f);
            }
            for u in uses(&s.insts[i as usize].op) {
                if src[i as usize] == Some(u) {
                    continue;
                }
                if weight[u as usize] > 0 || !fields[u as usize].is_empty() {
                    if weight[u as usize] > 0 {
                        set(&mut cur, u);
                    }
                }
            }
            if src[i as usize].is_some() || weight[i as usize] > 0 {
                set(&mut cur, i);
            }
            track(&cur);
            // the field stays live up to the struct, not just to its extract
            if src[i as usize].is_none() {
                clr(&mut cur, i);
            }
        }
        for &p in &s.blocks[b].phis {
            clr(&mut cur, p);
        }
        cur
    };
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if !reached[b] {
                continue;
            }
            let mut out = vec![0u64; words];
            for x in succ(b) {
                for (o, l) in out.iter_mut().zip(&live_in[x]) {
                    *o |= l;
                }
                for &p in &s.blocks[x].phis {
                    if let OpDef::Phi(inc) = &s.insts[p as usize].op {
                        for (v, from) in inc {
                            if *from == b
                                && let Val::Inst(u) = v
                                && weight[*u as usize] > 0
                            {
                                set(&mut out, *u);
                            }
                        }
                    }
                }
            }
            let inn = step(b, &out, &mut |_| {});
            if inn != live_in[b] || out != live_out[b] {
                live_in[b] = inn;
                live_out[b] = out;
                changed = true;
            }
        }
    }
    let mut best = (0u32, 0u32);
    let mut at: Vec<u64> = Vec::new();
    for b in 0..n {
        if !reached[b] {
            continue;
        }
        let mut track = |v: &[u64]| {
            let mut c = 0;
            let mut d = 0;
            for (w, &x) in v.iter().enumerate() {
                let mut x = x;
                while x != 0 {
                    let t = x.trailing_zeros() as usize;
                    x &= x - 1;
                    c += 1;
                    d += weight[w * 64 + t];
                }
            }
            best.0 = best.0.max(c);
            if d > best.1 {
                at = v.to_vec();
            }
            best.1 = best.1.max(d);
        };
        let out = live_out[b].clone();
        let inn = step(b, &out, &mut track);
        // phis are live from the block's top
        let mut top = inn;
        for &p in &s.blocks[b].phis {
            if weight[p as usize] > 0 {
                set(&mut top, p);
            }
        }
        track(&top);
    }
    if explain {
        let mut kinds = std::collections::BTreeMap::<String, (u32, u32)>::new();
        for (w, &x) in at.iter().enumerate() {
            let mut x = x;
            while x != 0 {
                let t = x.trailing_zeros() as usize;
                x &= x - 1;
                let i = (w * 64 + t) as u32;
                let txt = crate::dump::inst(s, i);
                let mut k = txt.split(" = ").nth(1).unwrap_or("").split(['(', ' ']).take(2).collect::<Vec<_>>().join(" ");
                if let OpDef::Call(_, a) = &s.insts[i as usize].op { k = format!("{k} {}", crate::dump::val(s, a[0])); }
                let e = kinds.entry(format!("{k} @b{}", block_of[i as usize])).or_default();
                e.0 += 1;
                e.1 += weight[i as usize];
            }
        }
        let mut v: Vec<_> = kinds.into_iter().collect();
        v.sort_by(|a, b| b.1.1.cmp(&a.1.1));
        for (k, (c, d)) in v.iter().take(40) {
            eprintln!("    live {d:4} dw {c:4} x {k}");
        }
    }
    best
}
