//! sl-vk-probe: does everything Rachel's larp uses on D3D12 (DLSS SR preset
//! M / RR preset E through NGX, Streamline DLSS-G 2x + Reflex, HDR10 present,
//! larp's input rings) work on Vulkan, at what cost, with what output?
//! Runs each arm on both APIs with the same synthetic 1920x1080 (1088
//! texture) -> 3840x2160 inputs and writes report.json.

#[cfg(windows)]
mod d3dapp;
mod json;
mod log;
#[cfg(windows)]
mod ngx;
mod scene;
#[cfg(windows)]
mod sl;
#[allow(dead_code)]
mod sl_abi;
mod stats;
#[cfg(windows)]
mod vkapp;
#[cfg(windows)]
mod win;

use json::Json;
use std::path::PathBuf;

pub struct Opts {
    pub sl_dir: PathBuf,
    pub dlss_dir: PathBuf,
    pub out_dir: PathBuf,
    pub dump_dir: Option<PathBuf>,
    pub sl_log: Option<PathBuf>,
    pub render: [u32; 2],
    pub tex_h: u32,
    pub output: [u32; 2],
    pub frame_limit_us: u32,
    pub onscreen: bool,
}

#[cfg(not(windows))]
fn main() {
    println!("sl-vk-probe runs on Windows only (scene self-test below)");
    let f = scene::frame(5, 30.0, 1920, 1080);
    println!("jitter {:?} pos {:?}", f.jitter, f.pos);
}

#[cfg(windows)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let out_dir = PathBuf::from(get("--out").unwrap_or_else(|| ".".into()));
    let _ = std::fs::create_dir_all(&out_dir);
    log::open(&out_dir.join("probe.log"), has("--verbose"));
    let o = Opts {
        sl_dir: PathBuf::from(get("--sl").unwrap_or_else(|| r"C:\larp\streamline".into())),
        dlss_dir: PathBuf::from(get("--dlss").unwrap_or_else(|| r"C:\larp\dlss".into())),
        dump_dir: has("--dump").then(|| out_dir.clone()),
        sl_log: get("--sl-log").map(PathBuf::from),
        out_dir: out_dir.clone(),
        render: [1920, 1080],
        tex_h: 1088,
        output: [3840, 2160],
        frame_limit_us: get("--frame-limit-us").and_then(|v| v.parse().ok()).unwrap_or(33_333),
        onscreen: has("--onscreen"),
    };
    let frames: u32 = get("--frames").and_then(|v| v.parse().ok()).unwrap_or(240);
    let load_ms: f64 = get("--load-ms").and_then(|v| v.parse().ok()).unwrap_or(20.0);
    let only = get("--only");
    say!("sl-vk-probe: sl {} dlss {} out {} frames {frames} load {load_ms} ms", o.sl_dir.display(), o.dlss_dir.display(), o.out_dir.display());

    use vkapp::{Arm, Upscaler};
    let dyn_fps: f32 = get("--dynamic-fps").and_then(|v| v.parse().ok()).unwrap_or(120.0);
    let dynamic = |(n, mut a): (&'static str, Arm), fps: f32| {
        a.dynamic_fps = fps;
        (n, a)
    };
    let arm = |name: &'static str, up: Upscaler, fg: bool, qm: u32, reflex: bool| {
        (name, Arm { upscaler: up, fg, queue_mode: qm, reflex, frames, load_ms, readback_frame: 64.min(frames - 1), hdr: true, dynamic_fps: 0.0 })
    };
    // Ordered so the cheapest questions answer first; every arm runs in its own
    // device/instance/slInit (Streamline allows one init per process, so each
    // SL arm is a child process: see `--arm`).
    let arms = vec![
        arm("vk_rr", Upscaler::Rr, false, 0, false),
        arm("d3d12_rr", Upscaler::Rr, false, 0, false),
        arm("vk_sr", Upscaler::Sr, false, 0, false),
        arm("d3d12_sr", Upscaler::Sr, false, 0, false),
        arm("vk_rr_fg_block", Upscaler::Rr, true, sl::QUEUE_BLOCK_PRESENTING, true),
        arm("vk_rr_fg_noblock", Upscaler::Rr, true, sl::QUEUE_BLOCK_NONE, true),
        arm("d3d12_rr_fg", Upscaler::Rr, true, 0, true),
        dynamic(arm("vk_rr_fg_dynamic", Upscaler::Rr, true, sl::QUEUE_BLOCK_NONE, true), dyn_fps),
        dynamic(arm("d3d12_rr_fg_dynamic", Upscaler::Rr, true, 0, true), dyn_fps),
        arm("vk_reflex_only", Upscaler::None, false, 0, true),
        arm("vk_plain", Upscaler::None, false, 0, false),
        arm("d3d12_plain", Upscaler::None, false, 0, false),
    ];
    if let Some(name) = get("--arm") {
        // child: run one arm, write its json and raw output
        let Some((_, a)) = arms.iter().find(|(n, _)| *n == name) else {
            say!("unknown arm {name}");
            std::process::exit(2);
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| if name.starts_with("vk") { vkapp::run(&o, a) } else { d3dapp::run(&o, a) }));
        let mut rep = match r {
            Ok(Ok(run)) => {
                if let Some(b) = &run.output {
                    let _ = std::fs::write(o.out_dir.join(format!("{name}.out")), b);
                }
                run.report
                    .set("input_hash", Json::from(run.input_hash.map(|h| format!("{h:016x}")).unwrap_or_default()))
                    .set("swap_bytes_hash", Json::from(run.encoded_hash.map(|h| format!("{h:016x}")).unwrap_or_default()))
            }
            Ok(Err(e)) => Json::obj().set("error", Json::from(e)),
            Err(p) => Json::obj().set("panic", Json::from(p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())),
        };
        rep.put("arm", Json::from(name.clone()));
        let _ = std::fs::write(o.out_dir.join(format!("{name}.json")), rep.to_string_pretty());
        say!("{name}: done");
        return;
    }
    // parent: one child process per arm, with a timeout each
    let exe = std::env::current_exe().unwrap();
    let mut all = Json::obj();
    for (name, _) in &arms {
        let plain = name.ends_with("_plain");
        if only.as_deref().map_or(plain, |o| !o.split(',').any(|x| x == *name)) {
            continue;
        }
        say!("arm {name} ...");
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(&args[1..]).arg("--arm").arg(name);
        let t0 = std::time::Instant::now();
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                all.put(name, Json::obj().set("error", Json::from(e.to_string())));
                continue;
            }
        };
        let limit = std::time::Duration::from_secs(90 + frames as u64 / 10);
        let status = loop {
            if let Ok(Some(s)) = child.try_wait() {
                break Some(s);
            }
            if t0.elapsed() > limit {
                let _ = child.kill();
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        };
        let j = std::fs::read_to_string(o.out_dir.join(format!("{name}.json"))).unwrap_or_default();
        say!("arm {name}: {:?} in {:.1} s", status, t0.elapsed().as_secs_f64());
        all.put(name, Json::obj().set("exit", Json::from(format!("{status:?}"))).set("seconds", Json::from(t0.elapsed().as_secs_f64())).set("json_file", Json::from(format!("{name}.json"))).set("bytes", Json::from(j.len() as f64)));
    }
    // cross-API output comparison
    let mut cmp = Json::obj();
    for (a, b) in [("vk_rr", "d3d12_rr"), ("vk_sr", "d3d12_sr")] {
        if let (Ok(x), Ok(y)) = (std::fs::read(o.out_dir.join(format!("{a}.out"))), std::fs::read(o.out_dir.join(format!("{b}.out")))) {
            cmp.put(&format!("{a}_vs_{b}"), stats::compare_rgba16f(&x, &y));
        }
    }
    all.put("output_compare", cmp);
    if !has("--keep") {
        for (name, _) in &arms {
            let _ = std::fs::remove_file(o.out_dir.join(format!("{name}.out")));
        }
    }
    let _ = std::fs::write(o.out_dir.join("summary.json"), all.to_string_pretty());
    say!("done; summary.json + <arm>.json in {}", o.out_dir.display());
}
