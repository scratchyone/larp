// SPDX-License-Identifier: GPL-3.0-or-later
//! Synthetic tape generator: game-shaped frames at any scale (the default
//! mimics a heavy open-world frame: ~8.7k draws, ~3k dispatches, async
//! compute tail, shadow cascades, G-buffer, lighting, TAA ping-pong, post,
//! a LUT bake, a few unknown-access dispatches, some dead work). All
//! synthetic: program ids, addresses and hashes are made up here.
//!
//! Memory content is simulated (an interval map of content hashes), so the
//! tape's `rh` and `oh` hashes are consistent with its dataflow: a tool can
//! check its provable answers against the output-hash ground truth.

use crate::fnv::Fnv;
use crate::spanmap::{Span, SpanMap};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct GenParams {
    pub frames: usize,
    pub first_frame: u64,
    pub draws: usize,
    pub dispatches: usize,
    pub unknown: usize,
    /// larp layer commands per frame (`src:"layer"`, accesses unknown), at the frame's end.
    pub layers: usize,
    pub camera_moving: bool,
    /// Fraction of object constant blocks the CPU rewrites each frame.
    pub dyn_obj_frac: f64,
    pub timestamps: bool,
    pub oh: bool,
    pub seed: u64,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            frames: 8,
            first_frame: 1000,
            draws: 8700,
            dispatches: 3000,
            unknown: 3,
            layers: 1,
            camera_moving: true,
            dyn_obj_frac: 0.1,
            timestamps: true,
            oh: true,
            seed: 1,
        }
    }
}

impl GenParams {
    pub fn small() -> GenParams {
        GenParams {
            frames: 4,
            draws: 60,
            dispatches: 40,
            unknown: 1,
            layers: 0,
            ..GenParams::default()
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Copy)]
struct Res {
    at: u64,
    len: u64,
}
impl Res {
    fn span(&self) -> Span {
        (self.at, self.at + self.len)
    }
    fn sub(&self, off: u64, len: u64) -> Span {
        (self.at + off, self.at + off + len)
    }
}

struct Layout {
    next: u64,
}
impl Layout {
    fn alloc(&mut self, len: u64) -> Res {
        let at = self.next;
        self.next += (len + 0xffff) & !0xffff;
        Res { at, len }
    }
}

struct Spec<'a> {
    l: u64,
    q: &'a str,
    k: &'a str,
    p: Vec<String>,
    shape: Value,
    r: Vec<Span>,
    w: Vec<Span>,
    u: bool,
    rt: Vec<Span>,
    ds: Option<Span>,
    rc: u64,
    dur_ns: u64,
}

struct Gen {
    content: SpanMap<u64>,
    cpu_spans: Vec<Span>,
    lines: Vec<String>,
    next_i: std::collections::HashMap<u64, u64>,
    cursor: [u64; 3],
    p: GenParams,
    f: u64,
}

fn span_hash(content: &SpanMap<u64>, s: u64, e: u64) -> u64 {
    let mut h = Fnv::new();
    content.query_gaps(s, e, |a, b, v| {
        h.u64(a);
        h.u64(b);
        h.u64(v.copied().unwrap_or(0));
    });
    h.finish()
}

impl Gen {
    fn cmd(&mut self, s: Spec) {
        let i = {
            let e = self.next_i.entry(s.l).or_insert(0);
            *e += 1;
            *e - 1
        };
        // Input hash: program, constants, shape, read contents.
        let mut ih = Fnv::new();
        for p in &s.p {
            ih.str(p);
        }
        ih.u64(s.rc);
        ih.str(&s.shape.to_string());
        let mut rh = Vec::new();
        for (ri, &(a, b)) in s.r.iter().enumerate() {
            let h = span_hash(&self.content, a, b);
            ih.u64(h);
            if b - a <= 65536 && self.cpu_spans.iter().any(|&(c, d)| a < d && c < b) {
                rh.push(json!([ri, format!("{h:016x}")]));
            }
        }
        let ih = ih.finish();
        let must = s.k.starts_with("clear") || s.k.starts_with("copy");
        for (wi, &(a, b)) in s.w.iter().enumerate() {
            if must {
                let mut h = Fnv::new();
                h.u64(ih);
                h.u64(wi as u64);
                self.content.assign(a, b, h.finish());
            } else {
                self.content.update(a, b, |old| {
                    let mut h = Fnv::new();
                    h.u64(ih);
                    h.u64(old.copied().unwrap_or(0));
                    Some(h.finish())
                });
            }
        }
        let qs = match s.q {
            "compute" => 1,
            "copy" => 2,
            _ => 0,
        };
        let b = self.cursor[qs];
        self.cursor[qs] += s.dur_ns.max(1);
        let mut o = json!({
            "t":"cmd","f":self.f,"l":s.l,"i":i,"q":s.q,"k":s.k,"src":"title","p":s.p,"shape":s.shape,
            "r":s.r,"w":s.w,"u":s.u,"rc":format!("{:016x}", s.rc),
        });
        let m = o.as_object_mut().unwrap();
        if !s.rt.is_empty() {
            m.insert("rt".into(), json!(s.rt));
        }
        if let Some(d) = s.ds {
            m.insert("ds".into(), json!([d.0, d.1]));
        }
        if must {
            m.insert("wf".into(), json!(s.w));
        }
        if !rh.is_empty() {
            m.insert("rh".into(), json!(rh));
        }
        if self.p.oh && !s.w.is_empty() && s.k != "query" {
            let oh: Vec<Value> =
                s.w.iter()
                    .enumerate()
                    .map(|(wi, &(a, b))| {
                        json!([wi, format!("{:016x}", span_hash(&self.content, a, b))])
                    })
                    .collect();
            m.insert("oh".into(), json!(oh));
        }
        if self.p.timestamps {
            m.insert("ts".into(), json!([b, b + s.dur_ns.max(1)]));
        }
        self.lines.push(o.to_string());
    }

    fn barrier(&mut self, l: u64, q: &str) {
        let i = {
            let e = self.next_i.entry(l).or_insert(0);
            *e += 1;
            *e - 1
        };
        let qs = if q == "compute" { 1 } else { 0 };
        let b = self.cursor[qs];
        self.cursor[qs] += 800;
        let mut o = json!({"t":"cmd","f":self.f,"l":l,"i":i,"q":q,"k":"barrier","src":"title","p":[],"r":[],"w":[],"u":false,
            "bar":{"order":"cs>cs"}});
        if self.p.timestamps {
            o.as_object_mut()
                .unwrap()
                .insert("ts".into(), json!([b, b + 800]));
        }
        self.lines.push(o.to_string());
    }

    fn cpu_write(&mut self, s: u64, e: u64, h: u64) {
        self.content.assign(s, e, h);
    }
}

fn prog(name: &str, n: usize) -> Vec<String> {
    vec![format!("{name}{n:03}")]
}

/// Writes `p.frames` tape files and a meta.json into `dir`.
pub fn generate(dir: &Path, p: &GenParams) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut lay = Layout {
        next: 0x1_0000_0000,
    };
    let screen = 1920u64 * 1088;
    let cam = lay.alloc(256);
    let nobj = (p.draws / 4).max(8);
    let objcb = lay.alloc(nobj as u64 * 256);
    let vb = lay.alloc(64 << 20);
    let tex = lay.alloc(128 << 20);
    let shadow = lay.alloc(2048 * 2048 * 4 * 4);
    let gb: Vec<Res> = (0..4).map(|_| lay.alloc(screen * 8)).collect();
    let depth = lay.alloc(screen * 4);
    let hdr = lay.alloc(screen * 8);
    let hist = [lay.alloc(screen * 8), lay.alloc(screen * 8)];
    let ldr = lay.alloc(screen * 4);
    let scratch = lay.alloc(screen * 4);
    let lut = lay.alloc(32 * 32 * 32 * 8);
    let lutparams = lay.alloc(4096);
    let sim = lay.alloc(((p.dispatches as u64 / 6 + 1) * 32768).max(16 << 20));
    let debug = lay.alloc(1 << 20);
    let query = lay.alloc(4096);
    let cpu_spans = vec![cam.span(), objcb.span(), lutparams.span()];
    let mut g = Gen {
        content: SpanMap::new(),
        cpu_spans: cpu_spans.clone(),
        lines: Vec::new(),
        next_i: Default::default(),
        cursor: [0; 3],
        p: p.clone(),
        f: 0,
    };
    let mut rng = Rng(p.seed);
    // Static assets: content written before the capture.
    g.cpu_write(vb.at, vb.at + vb.len, 1);
    g.cpu_write(tex.at, tex.at + tex.len, 2);
    g.cpu_write(lutparams.at, lutparams.at + lutparams.len, 3);
    g.cpu_write(objcb.at, objcb.at + objcb.len, 4);
    let tail_static_frac = 0.6;
    // A fixed set of objects moves (the CPU rewrites their constants every frame).
    let is_dynamic = |o: usize| {
        let mut h = Fnv::new();
        h.u64(p.seed);
        h.u64(o as u64);
        (h.finish() >> 11) as f64 / (1u64 << 53) as f64 <= p.dyn_obj_frac
    };
    for fi in 0..p.frames {
        let f = p.first_frame + fi as u64;
        g.lines.clear();
        g.next_i.clear();
        g.f = f;
        let t0 = fi as u64 * 33_333_333;
        g.cursor = [t0; 3];
        g.lines.push(
            json!({"t":"frame","f":f,"cpu_ms":33.3,"present_ns":t0 + 33_000_000}).to_string(),
        );
        // CPU writes since the previous tape.
        let mut dirty: Vec<Span> = vec![cam.span()];
        let camh = if p.camera_moving { 100 + f } else { 100 };
        g.cpu_write(cam.at, cam.at + cam.len, camh);
        for o in 0..nobj {
            if is_dynamic(o) {
                let s = objcb.sub(o as u64 * 256, 256);
                g.cpu_write(s.0, s.1, f * 7919 + o as u64);
                dirty.push((s.0 & !0xfff, (s.1 + 0xfff) & !0xfff));
            }
        }
        // The journal is per 4 KiB page: whole pages are dirty, the other
        // blocks in them keep their content.
        g.lines
            .push(json!({"t":"dirty","f":f,"spans":dirty}).to_string());
        let (l_gfx, l_async, l_post) = (fi as u64 * 10 + 1, fi as u64 * 10 + 2, fi as u64 * 10 + 3);
        // ---- list 1 (direct): shadows + gbuffer.
        let cascades = 4;
        let shadow_draws = p.draws * 3 / 10;
        let gb_draws = p.draws - shadow_draws;
        for c in 0..cascades {
            let slice = shadow.sub(c as u64 * 2048 * 2048 * 4, 2048 * 2048 * 4);
            // Far cascades see only static geometry and fixed light constants.
            let static_cascade = c >= 2;
            g.cmd(Spec {
                l: l_gfx,
                q: "direct",
                k: "clear_dsv",
                p: vec![],
                shape: json!(null),
                r: vec![],
                w: vec![slice],
                u: false,
                rt: vec![],
                ds: Some(slice),
                rc: 0,
                dur_ns: 4000,
            });
            for d in 0..shadow_draws / cascades {
                let mut o = (d * 7 + c) % nobj;
                // Far cascades are built from static objects only.
                while static_cascade && is_dynamic(o) {
                    o = (o + 1) % nobj;
                }
                let mut r = vec![
                    vb.sub((o as u64 * 4096) % (vb.len - 65536), 65536),
                    objcb.sub(o as u64 * 256, 256),
                    slice,
                ];
                if !static_cascade {
                    r.push(cam.span());
                }
                g.cmd(Spec {
                    l: l_gfx,
                    q: "direct",
                    k: "draw_indexed",
                    p: prog("shadow_vs", d % 8),
                    shape: json!({"vtx":0,"inst":1,"idx":300 + (d % 50) * 6}),
                    r,
                    w: vec![slice],
                    u: false,
                    rt: vec![],
                    ds: Some(slice),
                    rc: c as u64,
                    dur_ns: 900 + rng.next() % 400,
                });
            }
        }
        for t in &gb {
            g.cmd(Spec {
                l: l_gfx,
                q: "direct",
                k: "clear_rtv",
                p: vec![],
                shape: json!(null),
                r: vec![],
                w: vec![t.span()],
                u: false,
                rt: vec![t.span()],
                ds: None,
                rc: 0,
                dur_ns: 6000,
            });
        }
        g.cmd(Spec {
            l: l_gfx,
            q: "direct",
            k: "clear_dsv",
            p: vec![],
            shape: json!(null),
            r: vec![],
            w: vec![depth.span()],
            u: false,
            rt: vec![],
            ds: Some(depth.span()),
            rc: 0,
            dur_ns: 4000,
        });
        let rts: Vec<Span> = gb.iter().map(|r| r.span()).collect();
        for d in 0..gb_draws {
            let o = d % nobj;
            let mut w = rts.clone();
            w.push(depth.span());
            g.cmd(Spec {
                l: l_gfx,
                q: "direct",
                k: if d % 3 == 0 { "mesh" } else { "draw_indexed" },
                p: vec![format!("gb_vs{:03}", d % 40), format!("gb_ps{:03}", d % 60)],
                shape: json!({"vtx":0,"inst":1,"idx":600 + (d % 90) * 3}),
                r: vec![
                    vb.sub((o as u64 * 4096) % (vb.len - 65536), 65536),
                    objcb.sub(o as u64 * 256, 256),
                    cam.span(),
                    tex.sub((d as u64 % 64) << 20, 1 << 20),
                    depth.span(),
                ],
                w,
                u: false,
                rt: rts.clone(),
                ds: Some(depth.span()),
                rc: 0,
                dur_ns: 800 + rng.next() % 700,
            });
        }
        // ---- list 2 (async compute): LUT bake + the small-dispatch tail.
        g.cursor[1] = t0;
        g.cmd(Spec {
            l: l_async,
            q: "compute",
            k: "dispatch",
            p: prog("lut_bake", 0),
            shape: json!([4, 4, 32]),
            r: vec![lutparams.span()],
            w: vec![lut.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 40_000,
        });
        g.barrier(l_async, "compute");
        let tail = p.dispatches.saturating_sub(10);
        let chain = 6;
        let mut unknown_left = p.unknown;
        for d in 0..tail {
            let link = d % chain;
            let ch = d / chain;
            let static_chain = (ch as f64 / (tail / chain).max(1) as f64) < tail_static_frac;
            let slot = ch as u64 * 32768;
            let src = if link == 0 {
                vb.sub(slot % (vb.len - 32768), 32768)
            } else {
                sim.sub((slot + (link as u64 - 1) * 4096) % (sim.len - 4096), 4096)
            };
            let dst = sim.sub((slot + link as u64 * 4096) % (sim.len - 4096), 4096);
            let mut r = vec![src];
            if !static_chain {
                r.push(cam.span());
            }
            let u = unknown_left > 0 && (d + 1) % (tail / (p.unknown + 1)).max(1) == 0;
            if u {
                unknown_left -= 1;
            }
            let grid = if link % 2 == 0 {
                json!([16, 1, 1])
            } else {
                json!([8, 1, 1])
            };
            g.cmd(Spec {
                l: l_async,
                q: "compute",
                k: "dispatch",
                p: prog("tail_cs", link + 10 * (ch % 7)),
                shape: grid,
                r,
                w: vec![dst],
                u,
                rt: vec![],
                ds: None,
                rc: ch as u64,
                dur_ns: 2200 + rng.next() % 1100,
            });
            // The title fences every dispatch of the tail.
            g.barrier(l_async, "compute");
        }
        let compute_end = g.cursor[1];
        // ---- list 3 (direct, after the async fence): lighting, TAA, post.
        g.cursor[0] = g.cursor[0].max(compute_end);
        let mut r = rts.clone();
        r.extend([depth.span(), shadow.span(), cam.span()]);
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "dispatch",
            p: prog("lighting", 0),
            shape: json!([240, 136, 1]),
            r,
            w: vec![hdr.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 1_800_000,
        });
        g.barrier(l_post, "direct");
        let (cur, prev) = (hist[fi % 2], hist[(fi + 1) % 2]);
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "dispatch",
            p: prog("taa", 0),
            shape: json!([240, 136, 1]),
            r: vec![hdr.span(), prev.span(), cam.span()],
            w: vec![cur.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 400_000,
        });
        g.barrier(l_post, "direct");
        // Dead: the scratch target is cleared, then fully overwritten by a copy before any read.
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "clear_rtv",
            p: vec![],
            shape: json!(null),
            r: vec![],
            w: vec![scratch.span()],
            u: false,
            rt: vec![scratch.span()],
            ds: None,
            rc: 0,
            dur_ns: 5000,
        });
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "copy_resource",
            p: vec![],
            shape: json!(null),
            r: vec![ldr.span()],
            w: vec![scratch.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 20_000,
        });
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "dispatch",
            p: prog("tonemap", 0),
            shape: json!([240, 136, 1]),
            r: vec![cur.span(), lut.span()],
            w: vec![ldr.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 250_000,
        });
        g.barrier(l_post, "direct");
        // Dead across frames: a debug buffer nobody reads, cleared again next frame.
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "clear_uav",
            p: vec![],
            shape: json!(null),
            r: vec![],
            w: vec![debug.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 3000,
        });
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "dispatch",
            p: prog("debug_vis", 0),
            shape: json!([8, 8, 1]),
            r: vec![hdr.span()],
            w: vec![debug.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 15_000,
        });
        g.cmd(Spec {
            l: l_post,
            q: "direct",
            k: "query",
            p: vec![],
            shape: json!(null),
            r: vec![],
            w: vec![query.span()],
            u: false,
            rt: vec![],
            ds: None,
            rc: 0,
            dur_ns: 100,
        });
        for _ in 0..p.layers {
            let i = {
                let e = g.next_i.entry(0).or_insert(0);
                *e += 1;
                *e - 1
            };
            let b = g.cursor[0];
            g.cursor[0] += 30_000;
            let mut o = json!({"t":"cmd","f":f,"l":0,"i":i,"q":"direct","k":"layer: present","src":"layer","p":[],"r":[],"w":[],"u":true});
            if p.timestamps {
                o.as_object_mut()
                    .unwrap()
                    .insert("ts".into(), json!([b, b + 30_000]));
            }
            g.lines.push(o.to_string());
        }
        // Title call order: submits, fence signal and wait (v0.1 lines), then larp's layer list.
        let seq = fi as u64 * 10;
        let list = |l: u64, q: &str, s: u64| {
            json!({"t":"list","f":f,"l":l,"seq":s,"at":0,"q":q}).to_string()
        };
        g.lines
            .push(json!({"t":"submit","f":f,"seq":seq,"q":"direct","lists":[l_gfx]}).to_string());
        g.lines.push(list(l_gfx, "direct", seq));
        g.lines.push(
            json!({"t":"submit","f":f,"seq":seq + 1,"q":"compute","lists":[l_async]}).to_string(),
        );
        g.lines.push(list(l_async, "compute", seq + 1));
        g.lines.push(
            json!({"t":"signal","f":f,"seq":seq + 2,"q":"compute","fence":7,"v":fi + 1})
                .to_string(),
        );
        g.lines.push(
            json!({"t":"wait","f":f,"seq":seq + 3,"q":"direct","fence":7,"v":fi + 1}).to_string(),
        );
        g.lines.push(
            json!({"t":"submit","f":f,"seq":seq + 4,"q":"direct","lists":[l_post]}).to_string(),
        );
        g.lines.push(list(l_post, "direct", seq + 4));
        if p.layers > 0 {
            g.lines.push(
                json!({"t":"submit","f":f,"seq":seq + 5,"q":"direct","lists":[0]}).to_string(),
            );
        }
        g.lines
            .push(json!({"t":"present","span":[ldr.at, ldr.at + ldr.len]}).to_string());
        let path = dir.join(format!("tape-{f}.jsonl.gz"));
        let file = std::fs::File::create(&path).map_err(|e| e.to_string())?;
        let mut z = flate2::write::GzEncoder::new(
            std::io::BufWriter::new(file),
            flate2::Compression::fast(),
        );
        for l in &g.lines {
            writeln!(z, "{l}").map_err(|e| e.to_string())?;
        }
        z.finish().map_err(|e| e.to_string())?;
    }
    let meta = json!({
        "synthetic": true, "generator": "framec gen", "seed": p.seed, "frames": p.frames,
        "timestamps": p.timestamps, "gpu": "synthetic", "resolution": [1920, 1088],
        "cpu_readable": [query.span(), cam.span(), objcb.span(), lutparams.span()],
    });
    std::fs::write(
        dir.join("meta.json"),
        serde_json::to_string_pretty(&meta).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
