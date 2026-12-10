//! facts_census <created-shaders.bin> <out.csv> [threads] [every]
//! Runs T2's fact engine and idiom finder on the ISA (machine SSA) of every `every`-th
//! console container (default 8, T6's slice: i % 8 == 0) and writes per shader the
//! occurrences of each scaffolding-bearing op and how many the facts discharge. Reads
//! the corpus only; writes counts only.
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::dag::{NodeId, NodeOp};
use larp_decomp::facts::{self, FFact, Fact};
use larp_decomp::idiom::{self, F16Needs};
use larp_decomp::ir::{Op, Scalar};
use larp_shader::{Container, FourCC, HwStage};

const COLS: &[&str] = &[
    "nodes", "cert_ok", "lm_occ", "lm_native", "lm_sink", "lmad_native", "lm_drop", "lm_none", "lm_s2_native",
    "lm_s2_drop", "mm_occ", "mm_nofix", "mm_sink", "f16_occ", "f16_saves", "f16_nonan", "f16_nonneg", "f16_normal",
    "f16_noovf", "mul24_occ", "mul24_ok", "and_nop", "bfe_shift", "rfl_uniform", "fcmp_fold", "solve_us",
    "lm_nzn", "lm_s1_native", "lm_s1_drop", "lm_s3_native", "lm_s3_drop", "mm_zero_const", "mm_zero_const_loose", "med3_occ", "med3_nonan", "lane_blocks", "lane_n", "lane_k", "lane_net_x100",
];

/// T6's measured legacy-mul guard DXIL per occurrence on the slice (781,643 / 267,862 Cs;
/// 1,876,545 / 646,381 all stages): 2.90.
const GUARD_X100: u64 = 290;

/// Where non-finiteness of `n` comes from: an opaque source's ISA opcode, or the modelled
/// op that makes Inf/NaN from finite args.
fn origin(dag: &larp_decomp::dag::ExprDag, t: &facts::FactTable, marks: &larp_decomp::isa_dag::Marks, n: NodeId) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut cur = n;
    loop {
        if !seen.insert(cur) {
            return "loop-phi".into();
        }
        let node = dag.node(cur);
        match &node.op {
            NodeOp::Input(_) => return marks.source.get(&cur).map_or("<opaque>".to_string(), |s| s.to_string()),
            NodeOp::Phi => {
                match node.args.iter().find(|&&a| !t.get(a).f().finite() || dag.node(a).ty != Scalar::F32) {
                    Some(&a) => cur = a,
                    None => return "phi".into(),
                }
            }
            NodeOp::Ir(op) => {
                if matches!(op, Op::Bitcast) {
                    cur = node.args[0];
                    continue;
                }
                let bad = node.args.iter().find(|&&a| dag.node(a).ty == Scalar::F32 && !t.get(a).f().finite());
                match bad {
                    Some(&a) => cur = a,
                    _ => return format!("{op:?}").split([' ', '{', '(']).next().unwrap_or("?").to_string(),
                }
            }
        }
    }
}

fn row(c: &[u8]) -> Result<(HwStage, Vec<u64>, Vec<String>), String> {
    let c = Container::parse(c).map_err(|e| e.to_string())?;
    let dxil = c.part(FourCC::DXIL).ok_or("no DXIL part")?;
    let native = larp_shader::native_programs(dxil.data)
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or("no program")?;
    let p = larp_shader::spill::build(&native).map_err(|e| e.to_string())?;
    let (dag, marks) = larp_decomp::isa_dag::build(&p);
    let t = std::time::Instant::now();
    let table = facts::solve(&dag);
    let solve_us = t.elapsed().as_micros() as u64;
    if std::env::var_os("CENSUS_TRACE").is_some() {
        eprintln!("nodes {} solve {:.1} ms", dag.nodes.len(), solve_us as f64 / 1e3);
    }
    let cert_ok = u64::from(facts::check(&dag, &table).is_ok());
    let rws = idiom::find(&dag, &table);
    // S2: HOME-2944's unsound ceiling, every opaque float read finite within ±1e6.
    let s2 = |n: NodeId| -> Option<Fact> {
        let node = dag.node(n);
        (matches!(node.op, NodeOp::Ir(Op::Bitcast)) && node.ty == Scalar::F32 && matches!(dag.node(node.args[0]).op, NodeOp::Input(_)))
            .then(|| Fact::F(FFact { nan: false, lo: -1e6, hi: 1e6, nzero: true, pzero: true, mag: 0.0 }))
    };
    let table2 = facts::solve_with(&dag, &s2);
    let rws2 = idiom::find_once(&dag, &table2);
    // S1: only uniform opaque floats (cbuffer constants, user data: checkable once per
    // draw on the CPU, or once per wave) assumed finite.
    let s1 = |n: NodeId| -> Option<Fact> {
        let node = dag.node(n);
        (matches!(node.op, NodeOp::Ir(Op::Bitcast))
            && node.ty == Scalar::F32
            && matches!(dag.node(node.args[0]).op, NodeOp::Input(_))
            && dag.node(node.args[0]).uniform)
            .then(|| Fact::F(FFact { nan: false, lo: -f64::from(f32::MAX), hi: f64::from(f32::MAX), nzero: true, pzero: true, mag: 0.0 }))
    };
    let table1 = facts::solve_with(&dag, &s1);
    // S3: bind-time specialisation proxy: every uniform opaque float is a known nonzero
    // finite value (modelled as positive normal; the sign does not matter for which zero
    // tests drop, only for full native forms, so S3 full counts are an upper bound).
    let s3 = |n: NodeId| -> Option<Fact> {
        let node = dag.node(n);
        (matches!(node.op, NodeOp::Ir(Op::Bitcast))
            && node.ty == Scalar::F32
            && matches!(dag.node(node.args[0]).op, NodeOp::Input(_))
            && dag.node(node.args[0]).uniform)
            .then(|| Fact::F(FFact { nan: false, lo: f64::from(f32::MIN_POSITIVE), hi: f64::from(f32::MAX), nzero: false, pzero: false, mag: f64::from(f32::MIN_POSITIVE) }))
    };
    let table3 = facts::solve_with(&dag, &s3);
    let rws3 = idiom::find_once(&dag, &table3);
    let rws1 = idiom::find_once(&dag, &table1);
    let count = |rs: &[idiom::Rewrite], r: idiom::RuleId| rs.iter().filter(|x| x.rule == r).count() as u64;
    let is_op = |f: &dyn Fn(&Op) -> bool| dag.nodes.iter().filter(|n| matches!(&n.op, NodeOp::Ir(op) if f(op))).count() as u64;
    let lm_occ = is_op(&|o| matches!(o, Op::MulLegacy | Op::MadLegacy { .. }));
    let lm_native = count(&rws, idiom::LM_NATIVE);
    let lm_sink = count(&rws, idiom::LM_SIGN_SINK);
    let lmad = count(&rws, idiom::LMAD_NATIVE);
    let lm_drop = count(&rws, idiom::LM_DROP_A) + count(&rws, idiom::LM_DROP_B);
    let lm_none = lm_occ - lm_native - lm_sink - lmad - lm_drop;
    let s2_native = count(&rws2, idiom::LM_NATIVE) + count(&rws2, idiom::LM_SIGN_SINK) + count(&rws2, idiom::LMAD_NATIVE);
    let s2_drop = count(&rws2, idiom::LM_DROP_A) + count(&rws2, idiom::LM_DROP_B);
    let mm_occ = is_op(&|o| matches!(o, Op::FMax { .. } | Op::FMin { .. }));
    let (mut fo, mut fs, mut fnn, mut fng, mut fnm, mut fov) = (0, 0, 0, 0, 0, 0);
    for &x in &marks.f16_narrow {
        let need = F16Needs::of(&table.get(x).f());
        fo += 1;
        fs += u64::from(need.rne_saves());
        fnn += u64::from(!need.nan);
        fng += u64::from(!need.sign);
        fnm += u64::from(!need.denorm);
        fov += u64::from(!need.overflow);
    }
    // Why the undischarged legacy products stay: per operand that blocks, its class.
    let mut srcs = Vec::new();
    let mut nzn = 0u64;
    let full: std::collections::HashSet<NodeId> = rws
        .iter()
        .filter(|r| matches!(r.rule, idiom::LM_NATIVE | idiom::LM_SIGN_SINK | idiom::LMAD_NATIVE))
        .map(|r| r.node)
        .collect();
    let mut lane: std::collections::HashMap<usize, (u64, std::collections::HashSet<NodeId>)> = Default::default();
    for (i, node) in dag.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        if !matches!(node.op, NodeOp::Ir(Op::MulLegacy | Op::MadLegacy { .. })) || full.contains(&id) {
            continue;
        }
        let (a, b) = (node.args[0], node.args[1]);
        let (fa, fb) = (table.get(a).f(), table.get(b).f());
        let e = lane.entry(marks.block_of.get(&id).copied().unwrap_or(usize::MAX)).or_default();
        e.0 += 1;
        if fa.zeroish() {
            e.1.insert(a);
        }
        if fb.zeroish() {
            e.1.insert(b);
        }
        let nan_a = fb.zeroish() && !fa.finite();
        let nan_b = fa.zeroish() && !fb.finite();
        if !nan_a && !nan_b {
            nzn += 1;
            srcs.push("sign-of-zero".to_string());
        }
        if nan_a {
            srcs.push(origin(&dag, &table, &marks, a));
        }
        if nan_b {
            srcs.push(origin(&dag, &table, &marks, b));
        }
    }
    let (mut lb, mut ln, mut lk, mut lnet) = (0u64, 0u64, 0u64, 0u64);
    for (_, (n, ops)) in &lane {
        lb += 1;
        ln += n;
        lk += ops.len() as u64;
        lnet += (n * GUARD_X100).saturating_sub(100 * (2 * ops.len() as u64 + 2));
    }
    let v = vec![
        dag.nodes.len() as u64,
        cert_ok,
        lm_occ,
        lm_native,
        lm_sink,
        lmad,
        lm_drop,
        lm_none,
        s2_native,
        s2_drop,
        mm_occ,
        count(&rws, idiom::MM_NOFIX),
        count(&rws, idiom::MM_SIGN_SINK),
        fo,
        fs,
        fnn,
        fng,
        fnm,
        fov,
        is_op(&|o| matches!(o, Op::IMul24 { .. } | Op::IMad24 { .. })),
        count(&rws, idiom::MUL24_NATIVE),
        count(&rws, idiom::AND_NOP),
        count(&rws, idiom::BFE_SHIFT),
        count(&rws, idiom::RFL_UNIFORM),
        count(&rws, idiom::FCMP_FOLD),
        solve_us,
        nzn,
        count(&rws1, idiom::LM_NATIVE) + count(&rws1, idiom::LM_SIGN_SINK) + count(&rws1, idiom::LMAD_NATIVE),
        count(&rws1, idiom::LM_DROP_A) + count(&rws1, idiom::LM_DROP_B),
        count(&rws3, idiom::LM_NATIVE) + count(&rws3, idiom::LM_SIGN_SINK) + count(&rws3, idiom::LMAD_NATIVE),
        count(&rws3, idiom::LM_DROP_A) + count(&rws3, idiom::LM_DROP_B),
        count(&rws, idiom::MM_ZERO_CONST),
        {
            let mm: std::collections::HashSet<NodeId> =
                rws.iter().filter(|r| matches!(r.rule, idiom::MM_NOFIX | idiom::MM_SIGN_SINK)).map(|r| r.node).collect();
            (0..dag.nodes.len())
                .filter(|&i| {
                    let id = NodeId(i as u32);
                    idiom::zero_const_operand(&dag, &table, id).is_some() && !mm.contains(&id)
                })
                .count() as u64
        },
        is_op(&|o| matches!(o, Op::FMed3 { .. })),
        count(&rws, idiom::MED3_NONAN),
        lb,
        ln,
        lk,
        lnet,
    ];
    Ok((native.stage, v, srcs))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let every: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(8);
    let only: Option<Vec<usize>> = std::env::var("CENSUS_ONLY").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    let idx: Vec<usize> = (0..cs.len()).filter(|i| only.as_ref().map_or(i % every == 0, |o| o.contains(i))).collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let classes: Mutex<std::collections::BTreeMap<(String, String), u64>> = Mutex::new(Default::default());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&i) = idx.get(k) else { break };
                let t = std::time::Instant::now();
                if std::env::var_os("CENSUS_TRACE").is_some() {
                    eprintln!("start {i}");
                }
                let r = std::panic::catch_unwind(|| row(cs[i]));
                if t.elapsed().as_secs_f64() > 2.0 {
                    eprintln!("slow: {i} {:.1} s", t.elapsed().as_secs_f64());
                }
                let line = match r {
                    Ok(Ok((st, v, srcs))) => {
                        let mut cl = classes.lock().unwrap();
                        for s in srcs {
                            *cl.entry((format!("{st:?}"), s)).or_default() += 1;
                        }
                        format!("{i},{st:?},{},", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
                    }
                    Ok(Err(e)) => format!("{i},,{}{}", ",".repeat(COLS.len()), e.replace([',', '\n'], ";")),
                    Err(_) => format!("{i},,{}panic", ",".repeat(COLS.len())),
                };
                rows.lock().unwrap().push((i, line));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,stage,{},error", COLS.join(",")).unwrap();
    for (_, r) in rows {
        writeln!(f, "{r}").unwrap();
    }
    let mut f = std::fs::File::create(format!("{}.sources.csv", a[2])).unwrap();
    writeln!(f, "stage,blocking_source,count").unwrap();
    for ((st, s), n) in classes.into_inner().unwrap() {
        writeln!(f, "{st},{s},{n}").unwrap();
    }
    eprintln!("{} containers in {:.1} s", idx.len(), t0.elapsed().as_secs_f64());
}
