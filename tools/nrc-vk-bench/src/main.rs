//! nrc-vk-bench: neural radiance cache (hash grid + 48-64-64-64-16 MLP) as
//! fully fused VK_KHR_cooperative_matrix compute kernels.
//!
//!   nrc-vk-bench info                 device, cooperative-matrix shapes, chosen variants
//!   nrc-vk-bench selftest             GPU kernels vs CPU reference (+ finite differences)
//!   nrc-vk-bench converge [opts]      online training on the dynamic synthetic scene
//!   nrc-vk-bench bench [opts]         GPU timings: 1920x1088 query, 128k query, train+Adam

mod gpu;
mod model;
mod scene;

use ash::vk;
use gpu::{Ctx, Kernels, Nrc, bytes, from_bytes};
use model::{Config, N_WEIGHTS, Params};
use scene::{Lighting, Rng, Sample, Scene, V3};
use std::{collections::HashMap, fmt::Write as _, time::Instant};

struct Args {
    mode: String,
    kv: HashMap<String, String>,
}

impl Args {
    fn parse() -> Args {
        let mut it = std::env::args().skip(1);
        let mode = it.next().unwrap_or_else(|| "help".into());
        let mut kv = HashMap::new();
        let rest: Vec<String> = it.collect();
        let mut i = 0;
        while i < rest.len() {
            let k = rest[i].trim_start_matches("--").to_string();
            if i + 1 < rest.len() && !rest[i + 1].starts_with("--") {
                kv.insert(k, rest[i + 1].clone());
                i += 2;
            } else {
                kv.insert(k, "1".into());
                i += 1;
            }
        }
        Args { mode, kv }
    }
    fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        self.kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn list(&self, k: &str, d: &[u32]) -> Vec<u32> {
        self.kv.get(k).map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| d.to_vec())
    }
}

fn targets(scene: &Scene, s: &[Sample], l: &Lighting, noise: f32, rng: &mut Rng) -> Vec<[f32; 4]> {
    s.iter()
        .map(|x| {
            let r = scene.radiance(x, l);
            // optional multiplicative noise, mimicking one-sample path-traced targets
            let k = if noise > 0.0 { (1.0 + noise * rng.normal()).max(0.0) } else { 1.0 };
            [r[0] * k, r[1] * k, r[2] * k, 0.0]
        })
        .collect()
}

fn packed(s: &[Sample]) -> Vec<[u32; 4]> {
    s.iter().map(model::pack).collect()
}

fn rel_l2(pred: &[[f32; 3]], truth: &[V3]) -> (f64, f64) {
    let (mut num, mut den, mut rmse) = (0.0f64, 0.0f64, 0.0f64);
    for (p, t) in pred.iter().zip(truth) {
        for c in 0..3 {
            let d = (p[c] - t[c]) as f64;
            num += d * d;
            den += (t[c] as f64).powi(2);
            rmse += d * d / ((t[c] as f64).powi(2) + 0.01);
        }
    }
    ((num / den).sqrt(), rmse / (3 * pred.len()) as f64)
}

fn open(a: &Args) -> Ctx {
    match Ctx::new(a.kv.get("device").and_then(|v| v.parse().ok())) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

fn print_info(ctx: &Ctx) {
    println!("device        : {}", ctx.name);
    println!("driver        : {}", ctx.driver);
    println!("subgroup size : {} (size control: {})", ctx.subgroup, ctx.size_control);
    println!("shared memory : {} bytes", ctx.shared_max);
    println!("MMA shape     : {0}x{0}x{0} f16 (A, B)", ctx.tile);
    println!("query kernel  : {} subgroups/workgroup, fp16 accumulate available: {}", ctx.sg_query, ctx.acc16);
    println!("train kernel  : {} subgroups/workgroup, fp32 accumulate", ctx.sg_train);
    println!("cooperative matrix shapes:");
    for p in &ctx.coop_props {
        println!("  {p}");
    }
}

fn config(a: &Args, scene: &Scene) -> Config {
    Config::new(scene, a.get("grid-log2", 16u32), 16.0, a.get("finest", 512.0f32))
}

fn selftest(a: &Args) -> bool {
    let ctx = open(a);
    print_info(&ctx);
    let scene = Scene::city();
    let cfg = config(a, &scene);
    let rows = a.get("rows", 2048usize);
    let mut nrc = Nrc::new(&ctx, cfg.clone(), rows, rows);
    let params = Params::init(&cfg, 7);
    nrc.set_params(&ctx, &params);
    let mut rng = Rng::new(11);
    let smp = scene.random_samples(rows, &mut rng);
    let light = scene.lighting(0.1, false);
    let tg = targets(&scene, &smp, &light, 0.0, &mut rng);
    let pk = packed(&smp);
    ctx.upload(&nrc.samples, bytes(&pk));
    ctx.upload(&nrc.queries, bytes(&pk));
    ctx.upload(&nrc.targets, bytes(&tg));
    let mut ok = true;

    let wh64: Vec<f64> = params.w.iter().map(|&x| half::f16::from_f32(x).to_f64()).collect();
    let gh: Vec<[f32; 2]> = params.grid.iter().map(|g| [half::f16::from_f32(g[0]).to_f32(), half::f16::from_f32(g[1]).to_f32()]).collect();
    let traces: Vec<_> = pk.iter().map(|&p| model::forward(&wh64, model::encode(&cfg, &gh, p, true), true)).collect();

    for acc16 in [false, true] {
        if acc16 && !ctx.acc16 {
            continue;
        }
        let k = nrc.kernels(&ctx, acc16, 2, 2);
        ctx.one_shot(|cb| nrc.record_query(&ctx, cb, &k, rows));
        let out = nrc.read_out(&ctx, rows);
        let (mut num, mut den, mut maxe) = (0.0f64, 0.0f64, 0.0f64);
        for (o, t) in out.iter().zip(&traces) {
            for c in 0..3 {
                let r = t.out[c].max(0.0);
                let e = (o[c] as f64 - r).abs();
                num += e * e;
                den += r * r;
                maxe = maxe.max(e);
            }
        }
        let rel = (num / den.max(1e-30)).sqrt();
        let tol = if acc16 { 2e-2 } else { 5e-3 };
        let pass = rel < tol;
        ok &= pass;
        println!("query  acc{}: relative L2 vs CPU reference {:.2e} (max abs {:.2e}) tol {:.0e} -> {}", if acc16 { 16 } else { 32 }, rel, maxe, tol, if pass { "PASS" } else { "FAIL" });
        Nrc::free_kernels(&ctx, k);
    }

    // One training dispatch: partial dW, grid gradient, loss vs CPU.
    let k = nrc.kernels(&ctx, false, 2, 2);
    let groups = nrc.train_groups(&ctx, &k, rows);
    let p = cfg.push(rows as u32);
    ctx.one_shot(|cb| {
        ctx.dispatch(cb, &k.train, &p, groups);
    });
    let part: Vec<f32> = from_bytes(&ctx.download(&nrc.partials, groups as u64 * N_WEIGHTS as u64 * 4));
    let mut dw_gpu = vec![0.0f64; N_WEIGHTS];
    for g in 0..groups as usize {
        for i in 0..N_WEIGHTS {
            dw_gpu[i] += part[g * N_WEIGHTS + i] as f64;
        }
    }
    let gg: Vec<[f32; 2]> = from_bytes(&ctx.download(&nrc.grid_grad, cfg.grid_entries() as u64 * 8));
    let loss_gpu: Vec<f32> = from_bytes(&ctx.download(&nrc.loss, 4));
    let mut dw = vec![0.0f64; N_WEIGHTS];
    let mut dg = vec![[0.0f64; 2]; cfg.grid_entries()];
    let mut loss = 0.0;
    for (i, t) in traces.iter().enumerate() {
        let tgt = [tg[i][0], tg[i][1], tg[i][2]];
        // the train kernel's output is fp32 (not rounded), as in the CPU trace
        loss += model::row_loss(&t.out, tgt);
        model::backward(&cfg, &wh64, pk[i], t, tgt, true, &mut dw, &mut dg);
    }
    let lrel = ((loss_gpu[0] as f64) - loss).abs() / loss;
    let pass = lrel < 5e-3;
    ok &= pass;
    println!("train  loss: GPU {:.6} CPU {:.6} rel {:.2e} -> {}", loss_gpu[0], loss, lrel, if pass { "PASS" } else { "FAIL" });
    for l in 0..4 {
        let (fi, fo) = model::DIMS[l];
        let r = model::W_OFF[l]..model::W_OFF[l] + fi * fo;
        let (mut n, mut d) = (0.0, 0.0);
        for i in r {
            n += (dw_gpu[i] - dw[i]).powi(2);
            d += dw[i].powi(2);
        }
        let rel = (n / d).sqrt();
        let pass = rel < 1e-2;
        ok &= pass;
        println!("train  dW{}: relative L2 vs CPU {:.2e} -> {}", l + 1, rel, if pass { "PASS" } else { "FAIL" });
    }
    let (mut n, mut d) = (0.0, 0.0);
    for (g, c) in gg.iter().zip(&dg) {
        for j in 0..2 {
            n += (g[j] as f64 - c[j]).powi(2);
            d += c[j].powi(2);
        }
    }
    let rel = (n / d).sqrt();
    let pass = rel < 1e-2;
    ok &= pass;
    println!("train  d(grid): relative L2 vs CPU {:.2e} -> {}", rel, if pass { "PASS" } else { "FAIL" });

    // Adam: one optimizer step from the GPU's own gradient.
    let mut p2 = cfg.push(rows as u32);
    p2.lr = 1e-2;
    p2.beta1 = 0.9;
    p2.beta2 = 0.99;
    p2.eps = 1e-10;
    p2.inv_batch = 1.0 / rows as f32;
    p2.bc1 = 1.0 / (1.0 - 0.9);
    p2.bc2 = 1.0 / (1.0 - 0.99);
    p2.n_partials = groups;
    ctx.one_shot(|cb| ctx.dispatch(cb, &k.adam, &p2, ((N_WEIGHTS + cfg.grid_entries()) as u32).div_ceil(256)));
    let wf: Vec<f32> = from_bytes(&ctx.download(&nrc.wf, N_WEIGHTS as u64 * 4));
    let mut maxe = 0.0f64;
    for i in 0..N_WEIGHTS {
        let g = (dw_gpu[i] / rows as f64) as f32;
        let m = 0.1 * g;
        let v = 0.01 * g * g;
        let exp = params.w[i] - 1e-2 * (m / 0.1) / ((v / 0.01).sqrt() + 1e-10);
        maxe = maxe.max((exp - wf[i]).abs() as f64);
    }
    let gz: Vec<f32> = from_bytes(&ctx.download(&nrc.grid_grad, cfg.grid_entries() as u64 * 8));
    let cleared = gz.iter().all(|&x| x == 0.0);
    let pass = maxe < 1e-5 && cleared;
    ok &= pass;
    println!("adam   max |w_gpu - w_cpu| {:.2e}, grid gradient cleared: {} -> {}", maxe, cleared, if pass { "PASS" } else { "FAIL" });
    Nrc::free_kernels(&ctx, k);

    // Finite differences of the (unrounded, f64) CPU model: validates the
    // backward the kernels are checked against.
    let fd_rows = &pk[..64];
    let fd_t = &tg[..64];
    let w64: Vec<f64> = params.w.iter().map(|&x| x as f64).collect();
    // The loss stops the gradient through its denominator (sg(p)^2 + 0.01), so
    // the finite differences hold each row's denominator at the base point.
    let dens: Vec<[f64; 3]> = fd_rows
        .iter()
        .map(|&p| {
            let o = model::forward(&w64, model::encode(&cfg, &params.grid, p, false), false).out;
            [o[0] * o[0] + 0.01, o[1] * o[1] + 0.01, o[2] * o[2] + 0.01]
        })
        .collect();
    let total = |w: &[f64], grid: &[[f32; 2]]| -> f64 {
        fd_rows
            .iter()
            .zip(fd_t)
            .zip(&dens)
            .map(|((&p, t), den)| {
                let o = model::forward(w, model::encode(&cfg, grid, p, false), false).out;
                (0..3).map(|c| (o[c] - t[c] as f64).powi(2) / den[c] / 3.0).sum::<f64>()
            })
            .sum()
    };
    let mut adw = vec![0.0; N_WEIGHTS];
    let mut adg = vec![[0.0; 2]; cfg.grid_entries()];
    for (p, t) in fd_rows.iter().zip(fd_t) {
        let tr = model::forward(&w64, model::encode(&cfg, &params.grid, *p, false), false);
        model::backward(&cfg, &w64, *p, &tr, [t[0], t[1], t[2]], false, &mut adw, &mut adg);
    }
    let mut worst = 0.0f64;
    let mut frng = Rng::new(5);
    for _ in 0..24 {
        let i = (frng.next_u32() as usize) % N_WEIGHTS;
        if adw[i].abs() < 1e-3 {
            continue;
        }
        let h = 1e-4;
        let mut wp = w64.clone();
        wp[i] += h;
        let mut wm = w64.clone();
        wm[i] -= h;
        let fd = (total(&wp, &params.grid) - total(&wm, &params.grid)) / (2.0 * h);
        worst = worst.max((fd - adw[i]).abs() / adw[i].abs().max(1e-6));
    }
    // grid: the entries with the largest gradients
    let mut gi: Vec<usize> = (0..cfg.grid_entries()).filter(|&i| adg[i][0] != 0.0).collect();
    gi.sort_by(|&a, &b| adg[b][0].abs().partial_cmp(&adg[a][0].abs()).unwrap());
    for &i in gi.iter().take(8) {
        let h = 1e-3f32;
        let mut gp = params.grid.clone();
        gp[i][0] += h;
        let mut gm = params.grid.clone();
        gm[i][0] -= h;
        let fd = (total(&w64, &gp) - total(&w64, &gm)) / (2.0 * h as f64);
        worst = worst.max((fd - adg[i][0]).abs() / adg[i][0].abs().max(1e-6));
    }
    let pass = worst < 2e-2;
    ok &= pass;
    println!("cpu    backward vs finite differences: worst relative error {:.2e} -> {}", worst, if pass { "PASS" } else { "FAIL" });
    println!("selftest: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn tonemap(c: [f32; 3]) -> [u8; 3] {
    let f = |x: f32| ((x.max(0.0) / (1.0 + x.max(0.0))).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u8;
    [f(c[0]), f(c[1]), f(c[2])]
}

fn converge(a: &Args) -> bool {
    let ctx = open(a);
    println!("device: {} ({})", ctx.name, ctx.driver);
    let scene = Scene::city();
    let cfg = config(a, &scene);
    let frames = a.get("frames", 60usize);
    let steps = a.get("steps", 4usize);
    let batch = a.get("batch", 8192usize);
    let noise = a.get("noise", 0.0f32);
    let event = a.get("event", frames / 2);
    let eval_n = a.get("eval", 4096usize);
    let sweep = a.get("sweep", 0.25f32);
    let out_dir = a.kv.get("out").cloned();
    let (rw, rh) = (a.get("render-w", 320usize), a.get("render-h", 180usize));
    let max_q = eval_n.max(rw * rh);
    let mut nrc = Nrc::new(&ctx, cfg.clone(), batch, max_q);
    nrc.lr = a.get("lr", 1e-2f32);
    nrc.set_params(&ctx, &Params::init(&cfg, a.get("seed", 1u64)));
    let k = nrc.kernels(&ctx, ctx.acc16, 2, 2);
    let mut rng = Rng::new(a.get("seed", 1u64) ^ 0xABCD);
    let eval = scene.random_samples(eval_n, &mut Rng::new(999));
    let eval_pk = packed(&eval);
    let cam = scene.camera(rw, rh);
    let cam_pk = packed(&cam);
    let render_at: Vec<usize> = a.list("render-at", &[0, 4, 19, event as u32 - 1, event as u32, event as u32 + 3, frames as u32 - 1]).iter().map(|&x| x as usize).collect();
    let mut csv = String::from("frame,dusk,train_loss,eval_rel_l2,eval_rel_mse,frame_ms_wall\n");
    println!("rows/frame {} ({} steps x {}), {:.2}% of 1920x1088; noise {}; lighting event at frame {}", steps * batch, steps, batch, 100.0 * (steps * batch) as f64 / (1920.0 * 1088.0), noise, event);
    println!("{:>5} {:>5} {:>11} {:>11} {:>11}", "frame", "dusk", "train loss", "eval relL2", "eval relMSE");
    let mut last = 0.0;
    for f in 0..frames {
        let t0 = Instant::now();
        let dusk = f >= event;
        let light = scene.lighting(sweep * f as f32 / frames as f32, dusk);
        ctx.one_shot(|cb| unsafe { ctx.dev.cmd_fill_buffer(cb, nrc.loss.buf, 0, vk::WHOLE_SIZE, 0) });
        for _ in 0..steps {
            let s = scene.random_samples(batch, &mut rng);
            let t = targets(&scene, &s, &light, noise, &mut rng);
            ctx.upload(&nrc.samples, bytes(&packed(&s)));
            ctx.upload(&nrc.targets, bytes(&t));
            let cb = alloc_cb(&ctx);
            nrc.record_step(&ctx, cb, &k, batch, None);
            submit(&ctx, cb);
        }
        let loss: Vec<f32> = from_bytes(&ctx.download(&nrc.loss, 4));
        let train_loss = loss[0] as f64 / (steps * batch) as f64;
        ctx.upload(&nrc.queries, bytes(&eval_pk));
        ctx.one_shot(|cb| nrc.record_query(&ctx, cb, &k, eval_n));
        let pred = nrc.read_out(&ctx, eval_n);
        let truth: Vec<V3> = eval.iter().map(|s| scene.radiance(s, &light)).collect();
        let (rl2, rmse) = rel_l2(&pred, &truth);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("{:>5} {:>5} {:>11.4} {:>11.4} {:>11.4}", f, dusk as u8, train_loss, rl2, rmse);
        writeln!(csv, "{f},{},{train_loss:.6},{rl2:.6},{rmse:.6},{ms:.1}", dusk as u8).unwrap();
        last = rl2;
        if let Some(dir) = &out_dir {
            if render_at.contains(&f) {
                ctx.upload(&nrc.queries, bytes(&cam_pk));
                ctx.one_shot(|cb| nrc.record_query(&ctx, cb, &k, rw * rh));
                let img = nrc.read_out(&ctx, rw * rh);
                let mut ppm = format!("P6\n{} {}\n255\n", rw * 2, rh).into_bytes();
                for y in 0..rh {
                    for x in 0..rw * 2 {
                        let i = y * rw + (x % rw);
                        let sky = cam[i].d == [0.0, 0.0, 0.0];
                        let c = if sky {
                            light.sky_col
                        } else if x < rw {
                            scene.radiance(&cam[i], &light)
                        } else {
                            img[i]
                        };
                        ppm.extend_from_slice(&tonemap(c));
                    }
                }
                std::fs::create_dir_all(dir).ok();
                std::fs::write(format!("{dir}/frame{f:03}.ppm"), ppm).unwrap();
            }
        }
    }
    if let Some(dir) = &out_dir {
        std::fs::write(format!("{dir}/converge.csv"), &csv).unwrap();
    }
    Nrc::free_kernels(&ctx, k);
    last.is_finite()
}

fn alloc_cb(ctx: &Ctx) -> vk::CommandBuffer {
    unsafe {
        let cb = ctx.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(ctx.pool).command_buffer_count(1)).unwrap()[0];
        ctx.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        cb
    }
}

fn submit(ctx: &Ctx, cb: vk::CommandBuffer) {
    unsafe {
        ctx.dev.end_command_buffer(cb).unwrap();
        let cbs = [cb];
        ctx.dev.queue_submit(ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
        ctx.dev.queue_wait_idle(ctx.queue).unwrap();
        ctx.dev.free_command_buffers(ctx.pool, &cbs);
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Timing {
    train: f64,
    adam: f64,
    full: f64,
    small: f64,
}

fn time_config(ctx: &Ctx, nrc: &mut Nrc, k: &Kernels, steps: usize, batch: usize, full: usize, small: usize, warmup: usize, iters: usize) -> Timing {
    let (mut tr, mut ad, mut fu, mut sm) = (vec![], vec![], vec![], vec![]);
    let nq = (3 * steps + 3) as u32;
    for i in 0..warmup + iters {
        let cb = alloc_cb(ctx);
        unsafe {
            ctx.dev.cmd_reset_query_pool(cb, ctx.qpool, 0, nq);
        }
        for s in 0..steps {
            let b = 3 * s as u32;
            nrc.record_step(ctx, cb, k, batch, Some((b, b + 1, b + 2)));
        }
        let b = 3 * steps as u32;
        unsafe {
            ctx.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, ctx.qpool, b);
        }
        nrc.record_query(ctx, cb, k, full);
        unsafe {
            ctx.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, ctx.qpool, b + 1);
        }
        nrc.record_query(ctx, cb, k, small);
        unsafe {
            ctx.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, ctx.qpool, b + 2);
        }
        submit(ctx, cb);
        let mut ts = vec![0u64; nq as usize];
        unsafe {
            ctx.dev.get_query_pool_results(ctx.qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
        }
        if i < warmup {
            continue;
        }
        let ms = |a: usize, b: usize| (ts[b].wrapping_sub(ts[a])) as f64 * ctx.ts_period * 1e-6;
        let (mut t, mut d) = (0.0, 0.0);
        for s in 0..steps {
            t += ms(3 * s, 3 * s + 1);
            d += ms(3 * s + 1, 3 * s + 2);
        }
        tr.push(t);
        ad.push(d);
        let b = 3 * steps;
        fu.push(ms(b, b + 1));
        sm.push(ms(b + 1, b + 2));
    }
    Timing { train: median(&mut tr), adam: median(&mut ad), full: median(&mut fu), small: median(&mut sm) }
}

fn bench(a: &Args) -> bool {
    let ctx = open(a);
    print_info(&ctx);
    let scene = Scene::city();
    let cfg = config(a, &scene);
    let (w, h) = (a.get("width", 1920usize), a.get("height", 1088usize));
    let full = w * h;
    let small = a.get("small", 131072usize);
    let steps = a.get("steps", 4usize);
    let batch = a.get("batch", 8192usize);
    let warmup = a.get("warmup", 20usize);
    let iters = a.get("iters", 200usize);
    let qiters = a.list("query-iter", &[1, 2, 4, 8, 16, 32]);
    let titers = a.list("train-iter", &[1, 2, 4, 8]);
    let t_setup = Instant::now();
    let mut nrc = Nrc::new(&ctx, cfg.clone(), batch, full.max(small));
    nrc.set_params(&ctx, &Params::init(&cfg, 1));
    let cam = scene.camera(w, h);
    ctx.upload(&nrc.queries, bytes(&packed(&cam)));
    let mut rng = Rng::new(3);
    let s = scene.random_samples(batch, &mut rng);
    let light = scene.lighting(0.1, false);
    ctx.upload(&nrc.samples, bytes(&packed(&s)));
    ctx.upload(&nrc.targets, bytes(&targets(&scene, &s, &light, 0.0, &mut rng)));
    println!("setup {:.1} s; {}x{} = {} query rows, small query {} rows, training {} x {} rows ({:.2}% of the frame)", t_setup.elapsed().as_secs_f64(), w, h, full, small, steps, batch, 100.0 * (steps * batch) as f64 / full as f64);
    let gflop_q = |rows: usize| rows as f64 * 2.0 * N_WEIGHTS as f64 * 1e-9;
    let gflop_t = gflop_q(batch) * 3.0 * steps as f64;
    let mut report = String::from("acc,query_iter,train_iter,train_ms,adam_ms,query_full_ms,query_small_ms,frame_ms,query_full_tflops,train_tflops\n");
    println!("{:>5} {:>5} {:>5} {:>9} {:>9} {:>10} {:>10} {:>10} {:>9} {:>9}", "acc", "q-it", "t-it", "train", "adam", "query full", "query 128k", "frame", "q TFLOP/s", "t TFLOP/s");
    let mut best: Option<(f64, String)> = None;
    let accs: Vec<bool> = if ctx.acc16 { vec![true, false] } else { vec![false] };
    for &acc in &accs {
        for &qi in &qiters {
            for &ti in &titers {
                let k = nrc.kernels(&ctx, acc, qi, ti);
                let t = time_config(&ctx, &mut nrc, &k, steps, batch, full, small, warmup, iters);
                Nrc::free_kernels(&ctx, k);
                let frame = t.train + t.adam + t.full;
                let line = format!(
                    "{:>5} {:>5} {:>5} {:>9.4} {:>9.4} {:>10.4} {:>10.4} {:>10.4} {:>9.2} {:>9.2}",
                    if acc { "f16" } else { "f32" },
                    qi,
                    ti,
                    t.train,
                    t.adam,
                    t.full,
                    t.small,
                    frame,
                    gflop_q(full) / t.full,
                    gflop_t / t.train
                );
                println!("{line}");
                writeln!(
                    report,
                    "{},{qi},{ti},{:.5},{:.5},{:.5},{:.5},{:.5},{:.2},{:.2}",
                    if acc { "f16" } else { "f32" },
                    t.train,
                    t.adam,
                    t.full,
                    t.small,
                    frame,
                    gflop_q(full) / t.full,
                    gflop_t / t.train
                )
                .unwrap();
                if best.as_ref().is_none_or(|b| frame < b.0) {
                    best = Some((frame, line));
                }
            }
        }
    }
    if let Some((f, l)) = &best {
        println!("best (train+adam+full-screen query): {f:.4} ms\n{l}");
        println!("budget 0.5 ms: {}", if *f < 0.5 { "MET" } else { "NOT MET" });
    }
    if let Some(p) = a.kv.get("csv") {
        std::fs::write(p, report).unwrap();
    }
    true
}

fn main() {
    let a = Args::parse();
    let ok = match a.mode.as_str() {
        "info" => {
            print_info(&open(&a));
            true
        }
        "selftest" => selftest(&a),
        "converge" => converge(&a),
        "bench" => bench(&a),
        _ => {
            println!(
                "usage: nrc-vk-bench <info|selftest|converge|bench> [--device N]\n\
                 selftest: [--rows 2048]\n\
                 converge: [--frames 60 --steps 4 --batch 8192 --noise 0 --event N/2 --eval 4096 --lr 1e-2 --out DIR]\n\
                 bench:    [--width 1920 --height 1088 --small 131072 --steps 4 --batch 8192 --warmup 20 --iters 200\n\
                 \x20          --query-iter 1,2,4,8,16,32 --train-iter 1,2,4,8 --csv FILE]\n\
                 common:   [--grid-log2 16 --finest 512]"
            );
            true
        }
    };
    std::process::exit(if ok { 0 } else { 1 });
}
