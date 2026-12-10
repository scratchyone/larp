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
//! An independent native model (f64 exact products) checks every x; rdna2-sem's concrete
//! reading checks every `stride`-th x under all 24 host models.
//! Usage: lmul_kfma [--no-smt] [--no-exhaustive] [--threads N] [--stride S] [k_hex ...]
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

fn exhaustive(ks: &[u32], threads: usize, stride: u64) -> bool {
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
                    let mut x = t as u64 * stride;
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
                        x += threads as u64 * stride;
                    }
                });
            }
        });
        let n = bad.load(std::sync::atomic::Ordering::Relaxed);
        all_ok &= n == 0;
        println!(
            "k={kb:#010x} ({:e}): rdna2-sem, 2^32/{stride} x x {} host models x 2 forms: {} mismatches {} ({:.0} s)",
            f32::from_bits(kb),
            pols.len() * 4,
            n,
            first.into_inner().unwrap().unwrap_or_default(),
            t0.elapsed().as_secs_f64()
        );
    }
    all_ok
}


/// An independent model of a consistent D3D12 host (no rdna2-sem code): f32 inputs and
/// results flushed (`ftz`) or not, tininess before rounding, every NaN the same NaN.
mod native {
    const MIN: f64 = 1.1754943508222875e-38;
    fn fl(x: f32, ftz: bool) -> f32 {
        if ftz && x.is_subnormal() { if x.is_sign_negative() { -0.0 } else { 0.0 } } else { x }
    }
    /// Rounds an exact f64 value (an f32 product, or one plus +0) to f32.
    fn round(e: f64, ftz: bool) -> f32 {
        if e.is_nan() {
            return f32::NAN;
        }
        if ftz && e != 0.0 && e.abs() < MIN {
            return if e < 0.0 { -0.0 } else { 0.0 };
        }
        e as f32
    }
    pub fn guarded(x: f32, k: f32, ftz: bool) -> f32 {
        if fl(x, ftz) == 0.0 || fl(k, ftz) == 0.0 { 0.0 } else { mul(x, k, ftz) }
    }
    fn mul(x: f32, k: f32, ftz: bool) -> f32 {
        round(fl(x, ftz) as f64 * fl(k, ftz) as f64, ftz)
    }
    pub fn unfused(x: f32, k: f32, ftz: bool) -> f32 {
        let m = mul(x, k, ftz);
        round(fl(m, ftz) as f64 + 0.0, ftz)
    }
    pub fn fused(x: f32, k: f32, ftz: bool) -> f32 {
        round(fl(x, ftz) as f64 * fl(k, ftz) as f64 + 0.0, ftz)
    }
    pub fn same(a: f32, b: f32) -> bool {
        (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
    }
}

fn native_all(ks: &[u32], threads: usize) -> bool {
    let mut ok = true;
    for &kb in ks {
        let t0 = std::time::Instant::now();
        let k = f32::from_bits(kb);
        let bad: u64 = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    s.spawn(move || {
                        let mut bad = 0u64;
                        let mut x = t as u64;
                        while x < 1u64 << 32 {
                            let xv = f32::from_bits(x as u32);
                            for ftz in [true, false] {
                                let g = native::guarded(xv, k, ftz);
                                if !native::same(g, native::fused(xv, k, ftz)) || !native::same(g, native::unfused(xv, k, ftz)) {
                                    bad += 1;
                                }
                            }
                            x += threads as u64;
                        }
                        bad
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        ok &= bad == 0;
        println!("k={kb:#010x} ({k:e}): native model, all 2^32 x, ftz and ieee, fused and unfused: {bad} mismatches ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    // The same model must see the |k| < 1 counterexample class (unfused, flushed).
    let k = 0.5f32;
    let x = f32::from_bits(0x8080_0000);
    let neg = !native::same(native::guarded(x, k, true), native::unfused(x, k, true));
    println!("control: k=0.5, x={:#010x}: unfused differs from guarded under ftz: {neg}", x.to_bits());
    ok && neg
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut smt = true;
    let mut threads = 1;
    let mut stride: u64 = 1;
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
            "--stride" => {
                i += 1;
                stride = args[i].parse().unwrap();
            }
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
        ok &= native_all(&ks, threads);
        ok &= exhaustive(&ks, threads, stride);
    }
    println!("{}", if ok { "ALL OK" } else { "FAILED" });
    std::process::exit(if ok { 0 } else { 1 });
}
