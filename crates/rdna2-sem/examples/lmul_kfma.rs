//! HOME-3147: proves that `FMad(x, k, +0)` and `(x * k) + 0` give the bits of larp's guarded
//! legacy product `select(x == 0 || k == 0, +0, x * k)` for every f32 `x` and every normal
//! constant `k` with `|k| >= 1`, then checks it again exhaustively over all 2^32 `x`.
//!
//! Host models, each a `fp::Ctl` the three forms all run under:
//! - denormals flushed (D3D12 on NVIDIA, measured by HOME-3011/3127) or kept, as one
//!   symbolic bit read by every op alike (a consistent host);
//! - tininess after rounding, before rounding (NVIDIA's fmul, HOME-3127) or in format;
//! - NaN results as the default NaN or the first operand's NaN quieted;
//! - MODE.IEEE symbolic, round to nearest even (D3D12's only f32 mode).
//!
//! Part 2 runs the same claim without the `|k| >= 1` side condition to show it is needed
//! (the unfused form loses an underflowed product's sign), and with a host whose compares
//! keep denormals while its arithmetic flushes them (a mixed host, which D3D12 on NVIDIA is
//! not) to show that assumption is needed too.
//!
//! Part 3: exhaustive concrete check, all 2^32 x for each k in argv (hex bits) and a fixed
//! stratified set, under every consistent host model, with rdna2-sem's concrete reading.
//! Usage: lmul_kfma [--no-smt] [--threads N] [k_hex ...]
use rdna2_sem::bv::{Bv, C, S};
use rdna2_sem::fp::{self, Ctl, NanRule, Policy, Tiny, F32};
use rdna2_sem::prove::{Verdict, equiv};

fn ctl<B: Bv>(den: &B, cmp_den: &B, ieee: &B, policy: Policy) -> (Ctl<B>, Ctl<B>) {
    let c = Ctl {
        round: B::lit(2, fp::rm::RNE),
        den_in: den.clone(),
        den_out: den.clone(),
        ieee: ieee.clone(),
        dx10_clamp: B::f(),
        policy,
    };
    let mut cc = c.clone();
    cc.den_in = cmp_den.clone();
    (c, cc)
}

/// larp's lowering today: `select(x == 0 || k == 0, +0, x * k)`.
fn guarded<B: Bv>(x: &B, k: &B, c: &Ctl<B>, cmp: &Ctl<B>) -> B {
    let z = B::lit(32, 0);
    let (_, xz, _) = fp::compare(F32, x, &z, cmp);
    let (_, kz, _) = fp::compare(F32, k, &z, cmp);
    B::ite(&xz.bor(&kz), &z, &fp::mul(F32, x, k, c))
}
fn unfused<B: Bv>(x: &B, k: &B, c: &Ctl<B>) -> B {
    fp::add(F32, &fp::mul(F32, x, k, c), &B::lit(32, 0), c)
}
fn fused<B: Bv>(x: &B, k: &B, c: &Ctl<B>) -> B {
    fp::fma(F32, x, k, &B::lit(32, 0), c)
}
/// `k` normal with `|k| >= 1`: exponent field in 127..=254.
fn big<B: Bv>(k: &B) -> B {
    let e = k.andi(0x7f80_0000);
    e.uge(&B::lit(32, 0x3f80_0000)).band(&e.ult(&B::lit(32, 0x7f80_0000)))
}
fn normal<B: Bv>(k: &B) -> B {
    let e = k.andi(0x7f80_0000);
    e.ne(&B::lit(32, 0)).band(&e.ne(&B::lit(32, 0x7f80_0000)))
}

fn policies() -> Vec<(&'static str, Policy)> {
    let mut v = Vec::new();
    for (nn, nan) in [("default-nan", NanRule::Default), ("first-nan", NanRule::FirstQuieted)] {
        for (tn, tiny) in [("after", Tiny::AfterRounding), ("before", Tiny::BeforeRounding), ("in-format", Tiny::InFormat)] {
            let name: &'static str = Box::leak(format!("{nn}/tiny-{tn}").into_boxed_str());
            v.push((name, Policy { nan, tiny, fma_tiny: tiny }));
        }
    }
    v
}

fn show(v: &Verdict) -> String {
    match v {
        Verdict::Proven => "PROVEN".into(),
        Verdict::Differs(m) => format!("DIFFERS {}", m.replace('\n', " ")),
        Verdict::Unknown(m) => format!("UNKNOWN {m}"),
    }
}

fn smt_part() -> bool {
    let (x, k, den, ieee) = (S::var("x", 32), S::var("k", 32), S::var("den", 1), S::var("ieee", 1));
    let mut ok = true;
    println!("== part 1: |k| >= 1, consistent host (den symbolic: flushed and kept)");
    for (name, p) in policies() {
        let (c, cc) = ctl(&den, &den, &ieee, p);
        let g = guarded(&x, &k, &c, &cc);
        for (form, t) in [("FMad(x,k,+0)", fused(&x, &k, &c)), ("(x*k)+0", unfused(&x, &k, &c))] {
            let v = equiv(&g, &t, &[big(&k)]);
            ok &= v == Verdict::Proven;
            println!("{name:28} {form:14} {}", show(&v));
        }
    }
    println!("== part 2: the side conditions are needed (DIFFERS expected unless noted)");
    for (name, p) in policies() {
        let (c, cc) = ctl(&den, &den, &ieee, p);
        let g = guarded(&x, &k, &c, &cc);
        let v = equiv(&g, &unfused(&x, &k, &c), &[normal(&k)]);
        println!("{name:28} (x*k)+0, any normal k      {}", show(&v));
        let v = equiv(&g, &fused(&x, &k, &c), &[normal(&k)]);
        println!("{name:28} FMad, any normal k (info)  {}", show(&v));
        let cmp_den = S::var("cmp_den", 1);
        let (c, cc) = ctl(&den, &cmp_den, &ieee, p);
        let g = guarded(&x, &k, &c, &cc);
        let v = equiv(&g, &fused(&x, &k, &c), &[big(&k)]);
        println!("{name:28} FMad, mixed-flush host     {}", show(&v));
    }
    ok
}

fn exhaustive(ks: &[u32], threads: usize) -> bool {
    let pols = policies();
    let mut all_ok = true;
    for &kb in ks {
        let t0 = std::time::Instant::now();
        let bad = std::sync::atomic::AtomicU64::new(0);
        let first = std::sync::Mutex::new(None::<String>);
        std::thread::scope(|s| {
            for t in 0..threads {
                let (bad, first, pols) = (&bad, &first, &pols);
                s.spawn(move || {
                    let k = C::u32(kb);
                    let ctls: Vec<_> = pols
                        .iter()
                        .flat_map(|(n, p)| {
                            [C::t(), C::f()].into_iter().flat_map(move |den| {
                                [C::t(), C::f()].into_iter().map(move |ieee| (*n, ctl(&den, &den, &ieee, *p).0))
                            })
                        })
                        .collect();
                    let mut x = t as u64;
                    while x < 1u64 << 32 {
                        let xv = C::u32(x as u32);
                        for (n, c) in &ctls {
                            let g = guarded(&xv, &k, c, c);
                            for (form, r) in [("fused", fused(&xv, &k, c)), ("unfused", unfused(&xv, &k, c))] {
                                if r.v != g.v {
                                    bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let mut f = first.lock().unwrap();
                                    if f.is_none() {
                                        *f = Some(format!("x={:#010x} {n} {form}: guarded {:#010x} got {:#010x}", x, g.v, r.v));
                                    }
                                }
                            }
                        }
                        x += threads as u64;
                    }
                });
            }
        });
        let n = bad.load(std::sync::atomic::Ordering::Relaxed);
        all_ok &= n == 0;
        println!(
            "k={kb:#010x} ({:e}): all 2^32 x x {} host models x 2 forms: {} mismatches {} ({:.0} s)",
            f32::from_bits(kb),
            pols.len() * 4,
            n,
            first.into_inner().unwrap().unwrap_or_default(),
            t0.elapsed().as_secs_f64()
        );
    }
    all_ok
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut smt = true;
    let mut threads = 1;
    let mut ks: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-smt" => smt = false,
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--no-exhaustive" => ks.push(u32::MAX),
            h => ks.push(u32::from_str_radix(h.trim_start_matches("0x"), 16).unwrap()),
        }
        i += 1;
    }
    let skip_exhaustive = ks.contains(&u32::MAX);
    let mut ok = true;
    if smt {
        ok &= smt_part();
    }
    if !skip_exhaustive {
        if ks.is_empty() {
            // Stratified: ±1, just above 1, 2, 3, just below 2, the largest finite, a
            // large odd mantissa, and powers near the overflow edge.
            ks = vec![
                0x3f80_0000, 0xbf80_0000, 0x3f80_0001, 0x4000_0000, 0x4040_0000, 0x3fff_ffff,
                0x7f7f_ffff, 0xff7f_ffff, 0x4b7f_ffff, 0x7f00_0000, 0xc2a5_5555,
            ];
        }
        ok &= exhaustive(&ks, threads);
    }
    println!("{}", if ok { "ALL OK" } else { "FAILED" });
    std::process::exit(if ok { 0 } else { 1 });
}
