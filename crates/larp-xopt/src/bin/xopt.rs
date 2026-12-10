//! xopt: an exact, profile-guided layout optimiser for x86-64 PE images.
//!
//!   xopt scan <image> [--pin <file>] [--profile <prof.json>] [--switches]
//!   xopt layout <image> --out <new> [--profile <prof.json>] [--pin <file>] [--order hot|reverse|all]
//!   xopt validate <old> <new>
//!
//! `--pin` lists function RVAs (hex, one per line, `#` comments) that must
//! stay where they are (code the host patches or hooks). The profile is
//! `cpusample.py profile` output: samples per function and call edges (text).

use larp_xopt::{analyze, layout, pe, rewrite, validate};

use std::collections::{BTreeMap, HashSet};

use anyhow::{Context, Result, bail};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn pins(args: &[String]) -> Result<HashSet<u32>> {
    let mut out = HashSet::new();
    if let Some(p) = arg(args, "--pin") {
        for line in std::fs::read_to_string(&p).with_context(|| p.clone())?.lines() {
            let l = line.split('#').next().unwrap().trim();
            if l.is_empty() {
                continue;
            }
            out.insert(u32::from_str_radix(l.trim_start_matches("0x"), 16).with_context(|| l.to_string())?);
        }
    }
    Ok(out)
}

/// `--split` splits sampled functions by the profile's `b` lines; `--split-test` marks every
/// other block of every other function hot instead (a test of the splitter without a profile).
fn plan_of(args: &[String], order: Vec<u32>) -> Result<rewrite::Plan> {
    let mut heat = std::collections::BTreeMap::new();
    if let Some(p) = arg(args, "--profile") {
        heat = layout::Profile::read(&p)?.heat;
    }
    let split = args.iter().any(|a| a == "--split" || a == "--split-test");
    if args.iter().any(|a| a == "--split-test") {
        let pe = pe::Pe::parse(std::fs::read(&args[1])?)?;
        let an = analyze::analyze(&pe, &HashSet::new())?;
        for (k, f) in an.funcs.iter().enumerate() {
            if k % 2 == 0 {
                for (j, i) in f.insts.iter().enumerate() {
                    if j % 17 == 0 {
                        heat.insert((i.ip() - pe.image_base) as u32, 60);
                    }
                }
            }
        }
    }
    Ok(rewrite::Plan { order, split, heat })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        bail!("usage: xopt scan|layout|validate ...");
    };
    match cmd.as_str() {
        "scan" => {
            let pe = pe::Pe::parse(std::fs::read(&args[1])?)?;
            let an = analyze::analyze(&pe, &pins(&args)?)?;
            let prof = arg(&args, "--profile").map(|p| layout::Profile::read(&p)).transpose()?;
            let mut by: BTreeMap<&str, (usize, u64, u64)> = BTreeMap::new();
            let mut total = (0usize, 0u64, 0u64);
            for f in &an.funcs {
                let w = prof.as_ref().map_or(0, |p| p.samples(f.rf.begin));
                let e = by.entry(f.pin.unwrap_or("movable")).or_default();
                e.0 += 1;
                e.1 += (f.rf.end - f.rf.begin) as u64;
                e.2 += w;
                total.0 += 1;
                total.1 += (f.rf.end - f.rf.begin) as u64;
                total.2 += w;
            }
            println!("{} functions, {} bytes of code in them, {} relocations", total.0, total.1, an.relocs.len());
            if args.iter().any(|a| a == "--switches") {
                let mut v: Vec<_> = an.switches.iter().flat_map(|(b, s)| s.iter().map(move |s| (*b, s))).collect();
                v.sort_by_key(|(b, s)| (*b, s.jmp));
                for (b, s) in v {
                    println!(
                        "  switch func {b:#x} jmp {:#x} table {:#x} entries {} {} {} guards {:x?} index {:x?}",
                        s.jmp,
                        s.table,
                        s.entries,
                        if s.signed { "rel" } else { "rva" },
                        if s.source.is_lea() { "lea" } else { "disp" },
                        s.guards,
                        s.index_table
                    );
                }
            }
            for s in &pe.sections {
                println!("  section {:8} va {:#010x} vsize {:#x} raw {:#x} chars {:#x}", s.name, s.va, s.vsize, s.rsize, s.chars);
            }
            println!("{:45} {:>8} {:>7} {:>12} {:>7} {:>9}", "class", "funcs", "%", "bytes", "%", "%samples");
            let mut rows: Vec<_> = by.into_iter().collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.1.1));
            for (k, (n, b, w)) in rows {
                println!(
                    "{:45} {:>8} {:>6.1}% {:>12} {:>6.1}% {:>8.1}%",
                    k,
                    n,
                    100.0 * n as f64 / total.0 as f64,
                    b,
                    100.0 * b as f64 / total.1 as f64,
                    if total.2 > 0 { 100.0 * w as f64 / total.2 as f64 } else { 0.0 }
                );
            }
        }
        "layout" => {
            let pe = pe::Pe::parse(std::fs::read(&args[1])?)?;
            let out = arg(&args, "--out").context("--out")?;
            let an = analyze::analyze(&pe, &pins(&args)?)?;
            let order = match arg(&args, "--profile") {
                Some(p) => layout::order(&an, &layout::Profile::read(&p)?),
                None => {
                    let mut v: Vec<u32> = an.funcs.iter().filter(|f| f.pin.is_none()).map(|f| f.rf.begin).collect();
                    match arg(&args, "--order").as_deref() {
                        Some("reverse") => v.reverse(),
                        Some("all") | None => {}
                        Some(o) => bail!("unknown --order {o}"),
                    }
                    v
                }
            };
            let rw = rewrite::rewrite(&pe, &an, &plan_of(&args, order)?)?;
            println!("moved {} functions, retargeted {} call sites, skipped {}", rw.moved.len(), rw.retargeted_sites, rw.skipped.len());
            std::fs::write(&out, &rw.pe.data)?;
            let rep = validate::validate(&pe, &pe::Pe::parse(rw.pe.data.clone())?)?;
            print_report(&rep);
            if !rep.failures.is_empty() {
                std::fs::remove_file(&out)?;
                bail!("validation failed; output removed");
            }
        }
        "memtest" => {
            // The load-time path on a file mapped by hand: plan in memory layout, prove, report.
            let file = pe::Pe::parse(std::fs::read(&args[1])?)?;
            let mut mem = vec![0u8; file.size_of_image as usize];
            mem[..file.size_of_headers as usize].copy_from_slice(&file.data[..file.size_of_headers as usize]);
            for s in &file.sections {
                let n = s.rsize.min(s.vsize) as usize;
                mem[s.va as usize..s.va as usize + n].copy_from_slice(&file.data[s.raw as usize..s.raw as usize + n]);
            }
            let old = pe::Pe::from_memory(mem, file.image_base)?;
            let an = analyze::analyze(&old, &pins(&args)?)?;
            let order = match arg(&args, "--profile") {
                Some(p) => layout::order(&an, &layout::Profile::read(&p)?),
                None => an.funcs.iter().filter(|f| f.pin.is_none()).map(|f| f.rf.begin).rev().collect(),
            };
            let rva = (file.size_of_image.div_ceil(1 << 16) << 16) + (1 << 20);
            let l = rewrite::plan_layout(&old, &an, &plan_of(&args, order)?, rva)?;
            let mut new = old.with_code_at(rva, &l.text);
            for (r, b) in &l.patches {
                new.bytes_mut(*r, b.len() as u32).context("patch")?.copy_from_slice(b);
            }
            let rep = validate::validate_with(&old, &new, Some(&l.new_entries))?;
            println!("memory mode: {} moved ({} split hot/cold), {} bytes of new code at rva {rva:#x}", l.moved.len(), l.split, l.text.len());
            print_report(&rep);
            if !rep.failures.is_empty() {
                std::process::exit(1);
            }
        }
        "census" => {
            // What the code is made of: call forms, ISA extensions, vector widths, odd instructions.
            use iced_x86::{FlowControl, OpKind, Register};
            let pe = pe::Pe::parse(std::fs::read(&args[1])?)?;
            let an = analyze::analyze(&pe, &HashSet::new())?;
            let mut c: BTreeMap<String, u64> = BTreeMap::new();
            let mut targets: BTreeMap<u64, u64> = BTreeMap::new();
            let mut n = 0u64;
            for f in &an.funcs {
                for i in &f.insts {
                    n += 1;
                    let mut add = |k: String| *c.entry(k).or_insert(0) += 1;
                    for e in i.cpuid_features() {
                        add(format!("isa {e:?}"));
                    }
                    let fc = i.flow_control();
                    if matches!(fc, FlowControl::IndirectCall | FlowControl::IndirectBranch) {
                        let form = match i.op0_kind() {
                            OpKind::Register => "reg".to_string(),
                            OpKind::Memory if i.is_ip_rel_memory_operand() => {
                                *targets.entry(i.ip_rel_memory_address()).or_insert(0) += 1;
                                "[rip+x]".to_string()
                            }
                            OpKind::Memory => format!("[{:?}+disp]", i.memory_base()),
                            k => format!("{k:?}"),
                        };
                        add(format!("{fc:?} {form}"));
                    }
                    if fc == FlowControl::Call && matches!(i.op0_kind(), OpKind::NearBranch64) {
                        add("Call direct".into());
                    }
                    let mut widest = 0;
                    for k in 0..i.op_count() {
                        if i.op_kind(k) == OpKind::Register {
                            let r = i.op_register(k);
                            if r.is_zmm() { widest = widest.max(512) } else if r.is_ymm() { widest = widest.max(256) } else if r.is_xmm() { widest = widest.max(128) }
                        }
                    }
                    if widest > 0 {
                        add(format!("vector width {widest}"));
                    }
                    let _ = Register::None;
                }
            }
            println!("{n} instructions in {} functions", an.funcs.len());
            let mut v: Vec<_> = c.into_iter().collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1));
            for (k, x) in v.iter().take(80) {
                println!("{x:>12} {:6.2}%  {k}", 100.0 * *x as f64 / n as f64);
            }
            let mut t: Vec<_> = targets.into_iter().collect();
            t.sort_by_key(|x| std::cmp::Reverse(x.1));
            println!("top [rip+x] indirect call/jump slots:");
            for (a, x) in t.iter().take(12) {
                println!("  {:#x} (rva {:#x}): {x}", a, a - pe.image_base);
            }
        }
        "validate" => {
            let a = pe::Pe::parse(std::fs::read(&args[1])?)?;
            let b = pe::Pe::parse(std::fs::read(&args[2])?)?;
            let rep = validate::validate(&a, &b)?;
            print_report(&rep);
            if !rep.failures.is_empty() {
                std::process::exit(1);
            }
        }
        _ => bail!("unknown command {cmd}"),
    }
    Ok(())
}

fn print_report(r: &validate::Report) {
    println!(
        "validate: {} moved functions proven ({} instruction pairs), {} retargeted call sites checked, {} failures",
        r.moved,
        r.instructions_paired,
        r.retargeted_sites,
        r.failures.len()
    );
    for f in r.failures.iter().take(30) {
        println!("  FAIL {f}");
    }
}
