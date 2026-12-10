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
];

fn row(c: &[u8]) -> Result<(HwStage, Vec<u64>), String> {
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
    let cert_ok = u64::from(facts::check(&dag, &table).is_ok());
    let rws = idiom::find(&dag, &table);
    // S2: HOME-2944's unsound ceiling, every opaque float read finite within ±1e6.
    let s2 = |n: NodeId| -> Option<Fact> {
        let node = dag.node(n);
        (matches!(node.op, NodeOp::Ir(Op::Bitcast)) && node.ty == Scalar::F32 && matches!(dag.node(node.args[0]).op, NodeOp::Input(_)))
            .then(|| Fact::F(FFact { nan: false, lo: -1e6, hi: 1e6, nzero: true, pzero: true }))
    };
    let table2 = facts::solve_with(&dag, &s2);
    let rws2 = idiom::find(&dag, &table2);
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
    ];
    Ok((native.stage, v))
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
    let idx: Vec<usize> = (0..cs.len()).filter(|i| i % every == 0).collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&i) = idx.get(k) else { break };
                let r = std::panic::catch_unwind(|| row(cs[i]));
                let line = match r {
                    Ok(Ok((st, v))) => {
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
    eprintln!("{} containers in {:.1} s", idx.len(), t0.elapsed().as_secs_f64());
}
