//! Diagnostics: the in-game timing lane of the per-shader autotuner
//! (`LARP_TUNE=<pack>`; the pack and the results' format are
//! `handoffs/SCR-1651/PACK.md`'s).
//!
//! In a window of frames (from `LARP_TUNE_FRAME=<n>`, or the next look
//! after a file named `arm` appears in the pack's folder, for
//! `LARP_TUNE_SPAN` frames, default 8), each of the title's dispatches
//! whose program the pack lists, and each vertex and pixel draw whose pixel
//! program it lists, is run again on its own list, right where the title
//! recorded it: with the title's root arguments, tables, targets and shape
//! as the bind left them, once per pipeline (the live one as the
//! reference, then each variant: a dispatch's made from the live root
//! signature with only the bytecode changed, a draw's from the title's
//! pipeline state with only the pixel program changed; vertex and mesh
//! programs are never swapped, and mesh pipelines are not timed yet), in rounds (`LARP_TUNE_WARM`
//! warm-up rounds, default 1, then `LARP_TUNE_REPS`, default 5), each run
//! bracketed by two timestamps. Before the runs every byte the command may
//! write (the frame tape's write set, `crate::draw::State::tape_cmd`: its
//! buffer views' bytes on their host copies, the subresources its texture
//! views, render target views and writing depth view write) is copied aside; before each run and after the last it is
//! copied back, and after each run what it wrote is copied to a read-back
//! buffer and hashed once the list has run, so each variant's output is
//! compared with the reference's of the same round on the frame's own
//! data. Then the title's own dispatch runs as recorded.
//!
//! A program is timed only where the live translation is the pack's
//! reference: the same interface digest ([`interface_digest`], as
//! `larp-tune` computes it) and the same DXIL
//! bytes as `dxil/<reference>.dxil`. Each command of a listed program that
//! is not timed gets a `skip` line saying why.
//!
//! Read-backs of one frame are held to `LARP_TUNE_MB` (default 1024);
//! commands past it wait for the next frame of the window. At most
//! `LARP_TUNE_MOST` commands of one program are timed (default 8, 0: all)
//! and `LARP_TUNE_VARIANTS` variants of one program (default 0: all).
//! Results go to `LARP_TUNE_OUT` (default `<pack>/results.jsonl`).
//!
//! Without `LARP_TUNE`, a dispatch reads one flag ([`on`]); nothing else
//! changes.

pub(crate) mod plan;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::HostList;
use crate::pipeline::host::HostPipeline;
use plan::{Frames, Manifest, Run, Take};

static ON: AtomicBool = AtomicBool::new(false);
static STARTED: OnceLock<()> = OnceLock::new();

/// The lane may act now (a pack is loaded and its window is not over).
#[inline]
pub(crate) fn on() -> bool {
    STARTED.get_or_init(start);
    ON.load(Relaxed)
}

struct Config {
    pack: PathBuf,
    out: PathBuf,
    first: Option<u64>,
    span: u64,
    reps: u32,
    warm: u32,
}

struct Lane {
    config: Config,
    manifest: Manifest,
    /// Per program: its place in the manifest.
    index: HashMap<String, usize>,
    /// Per program: the made pipelines (reference DXIL check done), by
    /// root signature.
    made: HashMap<(String, usize), Made>,
    frames: Frames,
    /// The window's first frame, once known.
    first: Option<u64>,
    /// Commands run, not yet read back.
    jobs: Vec<Job>,
    /// The lane's own count of the title's dispatches per list (when the
    /// tape is off): `cmd`'s second number.
    counts: HashMap<u64, u32>,
    runs: u64,
    skipped: HashMap<String, u64>,
    out: Option<std::io::BufWriter<std::fs::File>>,
    finished: bool,
}

/// A program's pipelines for one live translation, by root signature (a
/// dispatch's) or live pipeline (a draw's): the variants' (`None`: its
/// creation failed), or why none are.
struct Made {
    live: usize,
    pipelines: Result<Vec<Option<ID3D12PipelineState>>, String>,
}

static LANE: Mutex<Option<Lane>> = Mutex::new(None);

fn lock() -> std::sync::MutexGuard<'static, Option<Lane>> {
    LANE.lock().unwrap_or_else(|e| e.into_inner())
}

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn number<T: std::str::FromStr>(name: &str, default: T) -> T {
    var(name).and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn start() {
    let Some(pack) = var("LARP_TUNE").map(PathBuf::from) else { return };
    let manifest = match std::fs::read_to_string(pack.join("manifest.json"))
        .map_err(|e| e.to_string())
        .and_then(|t| Manifest::parse(&t))
    {
        Ok(m) => m.trimmed(number("LARP_TUNE_VARIANTS", 0usize)),
        Err(e) => {
            tracing::warn!(pack = %pack.display(), "LARP_TUNE: the pack's manifest is not read ({e}); the lane is off");
            return;
        }
    };
    let config = Config {
        out: var("LARP_TUNE_OUT").map_or_else(|| pack.join("results.jsonl"), PathBuf::from),
        first: var("LARP_TUNE_FRAME").and_then(|v| v.trim().parse().ok()),
        span: number("LARP_TUNE_SPAN", 8u64).max(1),
        reps: number("LARP_TUNE_REPS", 5u32).max(1),
        warm: number("LARP_TUNE_WARM", 1u32),
        pack,
    };
    let out = std::fs::File::create(&config.out).map(std::io::BufWriter::new);
    let out = match out {
        Ok(out) => out,
        Err(e) => {
            tracing::warn!(out = %config.out.display(), "LARP_TUNE: the results file is not made ({e}); the lane is off");
            return;
        }
    };
    let index = manifest.programs.iter().enumerate().map(|(i, p)| (p.program.clone(), i)).collect();
    tracing::info!(
        pack = %config.pack.display(),
        programs = manifest.programs.len(),
        translator = %manifest.translator,
        first = ?config.first,
        span = config.span,
        "LARP_TUNE: timing lane armed"
    );
    let lane = Lane {
        first: config.first,
        frames: Frames::new(number("LARP_TUNE_MB", 1024u64) << 20, number("LARP_TUNE_MOST", 8u32)),
        config,
        manifest,
        index,
        made: HashMap::new(),
        jobs: Vec::new(),
        counts: HashMap::new(),
        runs: 0,
        skipped: HashMap::new(),
        out: Some(out),
        finished: false,
    };
    *lock() = Some(lane);
    ON.store(true, Relaxed);
}

impl Lane {
    fn line(&mut self, line: &str) {
        if let Some(out) = &mut self.out {
            let _ = writeln!(out, "{line}");
        }
    }

    fn skip(&mut self, program: &str, frame: u64, cmd: (u64, u32), why: &str) {
        let line = plan::skip_line(program, frame, cmd, why);
        self.line(&line);
        *self.skipped.entry(why.to_owned()).or_default() += 1;
    }

    fn in_window(&self, frame: u64) -> bool {
        self.first.is_some_and(|f| frame >= f && frame < f + self.config.span)
    }

    /// Past the window with nothing left to read back: the last line.
    fn maybe_finish(&mut self) {
        let past = self.first.is_some_and(|f| crate::queue::presented() >= f + self.config.span);
        if self.finished || !past || !self.jobs.is_empty() {
            return;
        }
        self.finished = true;
        let mut skipped: Vec<(String, u64)> = self.skipped.iter().map(|(k, v)| (k.clone(), *v)).collect();
        skipped.sort();
        let line = plan::done_line(self.runs, &skipped);
        self.line(&line);
        if let Some(mut out) = self.out.take() {
            let _ = out.flush();
        }
        tracing::info!(runs = self.runs, out = %self.config.out.display(), "LARP_TUNE: timing lane done");
        ON.store(false, Relaxed);
    }
}

/// After each present: the `arm` file starts the window at the next
/// frame; a window that is over ends the lane once its read-backs are in.
pub(crate) fn present() {
    if !ON.load(Relaxed) {
        return;
    }
    let mut g = lock();
    let Some(lane) = g.as_mut() else { return };
    let now = crate::queue::presented();
    if lane.first.is_none() && now % 30 == 0 {
        let arm = lane.config.pack.join("arm");
        if arm.exists() {
            let _ = std::fs::remove_file(&arm);
            lane.first = Some(now + 1);
            tracing::info!(first = now + 1, "LARP_TUNE: armed by file");
        }
    }
    lane.maybe_finish();
    if let Some(out) = &mut lane.out {
        let _ = out.flush();
    }
}

/// Everything the host binds for a translation, all but its DXIL, as 16 hex
/// digits: FNV-1a 64 of the debug form of the `HostShader` with its DXIL
/// emptied. The generator's `HostShader::interface_digest`
/// (`gtasix/SCR-1651/knobs-b13`) computes the same; it is not taken from
/// there because a change to `larp-shader`'s sources changes the
/// translation cache's key (`crate::shader_cache`), and the lane must run
/// on the live build's warm cache.
pub(crate) fn interface_digest(host: &larp_shader::emit::HostShader) -> String {
    let bare = larp_shader::emit::HostShader { dxil: Vec::new(), ..host.clone() };
    plan::fnv16(format!("{bare:?}").as_bytes())
}

// ----------------------------------------------------------------------------
// One command.

/// The title's work a command does, as it is recorded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Work {
    Dispatch([u32; 3]),
    Draw { count: u32, instances: u32, from: u32, first_instance: u32 },
    Indexed { indices: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
}

impl Work {
    /// Its `shape` in the results, as the frame tape writes shapes.
    fn shape(&self) -> String {
        match *self {
            Work::Dispatch([x, y, z]) => format!("[{x},{y},{z}]"),
            Work::Draw { count, instances, .. } => format!("{{\"vtx\":{count},\"inst\":{instances}}}"),
            Work::Indexed { indices, instances, .. } => format!("{{\"idx\":{indices},\"inst\":{instances}}}"),
        }
    }

    /// Records it on `l`.
    ///
    /// # Safety
    /// An open list with everything the work needs set.
    unsafe fn record(&self, l: &ID3D12GraphicsCommandList) {
        // SAFETY: the caller's.
        unsafe {
            match *self {
                Work::Dispatch([x, y, z]) => l.Dispatch(x, y, z),
                Work::Draw { count, instances, from, first_instance } => l.DrawInstanced(count, instances, from, first_instance),
                Work::Indexed { indices, instances, first, base, first_instance } => {
                    l.DrawIndexedInstanced(indices, instances, first, base, first_instance);
                }
            }
        }
    }
}

/// A command as the bind left it, about to be recorded, for [`command`].
pub(crate) struct Command<'a> {
    pub(crate) work: Work,
    /// The tape's description of the command (its write set).
    pub(crate) cmd: crate::tape::Cmd,
    /// The unordered access views of textures its tables name: the title
    /// texture and the view's description (`None`: the texture's own).
    pub(crate) uavs: Vec<(usize, Option<[u32; 10]>)>,
    /// A draw's render targets: the title texture and the view's
    /// description.
    pub(crate) targets: Vec<(usize, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>,
    /// A draw's depth texture, where its view writes it.
    pub(crate) depth: Option<(usize, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
    /// The title's dispatch is run in parts (group base): not timed.
    pub(crate) split: bool,
    /// A draw's pipeline state as the title made it.
    pub(crate) graphics: Option<Arc<crate::pipeline::host::GraphicsState>>,
    pub(crate) p: &'a HostPipeline,
}

/// What one save holds: a host buffer's bytes or a texture subresource's,
/// and where they go in the saved copy and in each run's read-back.
struct Saved {
    what: Source,
    /// Offset in the saved copy and in a run's read-back slot.
    at: u64,
    bytes: u64,
}

enum Source {
    Buffer { buffer: ID3D12Resource, offset: u64 },
    Texture { texture: Arc<crate::resource::HostTexture>, sub: u32, layout: u32, footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64 },
}

/// A command's runs, recorded, waiting for its list to run.
struct Job {
    list: u64,
    submitted: bool,
    program: String,
    variants: Vec<String>,
    frame: u64,
    cmd: (u64, u32),
    shape: String,
    runs: Vec<Run>,
    saves: Vec<SavedShape>,
    slot: u64,
    saved_bytes: u64,
    readback: ID3D12Resource,
    stamps: ID3D12Resource,
    frequency: u64,
}

/// What reading a save back needs: its place and, for a texture, its rows.
struct SavedShape {
    at: u64,
    bytes: u64,
    rows: Option<(u64, u64, u32, u32)>,
}

/// With [`on`]: the title's dispatch or draw on `list`, bound and about to
/// be recorded. Records the lane's runs ahead of it where its program (a
/// dispatch's, a draw's pixel program) is in the pack and the frame is in
/// the window; leaves the list as the bind left it (same pipeline, root
/// arguments and targets untouched).
pub(crate) fn command(list: &HostList, c: Command<'_>) {
    let frame = crate::queue::presented();
    let mut g = lock();
    let Some(lane) = g.as_mut() else { return };
    if !lane.in_window(frame) {
        return;
    }
    let compute = matches!(c.work, Work::Dispatch(_));
    let stage = if compute { c.p.stages.first() } else { c.p.stages.iter().find(|s| s.shader.stage == "pixel") };
    let Some(stage) = stage else { return };
    let program = format!("{}:{}", crate::gpuprof::tag(stage.shader.stage), stage.shader.hash).to_ascii_lowercase();
    let Some(&at) = lane.index.get(&program) else { return };
    let cmd = crate::tape::place(list).unwrap_or_else(|| {
        let n = lane.counts.entry(list.id()).or_insert(0);
        *n += 1;
        (list.id(), *n - 1)
    });
    let refused = if c.split {
        Some("dispatch run in parts (group base)")
    } else if c.cmd.access.unknown {
        Some("write set unknown")
    } else if list.queries().open() {
        Some("a query is open around it")
    } else if !compute && (c.p.mesh || c.p.stages.len() != 2) {
        Some("not a vertex and pixel pipeline (mesh pipelines are not timed yet)")
    } else if !compute && (c.p.rects || c.p.quad_stage || stage.quad) {
        Some("a rectangle or quad mask pipeline")
    } else if !compute && c.graphics.is_none() {
        Some("no pipeline state of the title's")
    } else {
        None
    };
    if let Some(why) = refused {
        return lane.skip(&program, frame, cmd, why);
    }
    // The live translation must be the pack's reference.
    let t = stage.translated();
    let entry = lane.manifest.programs[at].clone();
    let key = if compute { c.p.root.as_raw() as usize } else { c.p.pso.as_raw() as usize };
    let live = std::ptr::from_ref(t) as usize;
    let made_key = (program.clone(), key);
    if lane.made.get(&made_key).is_none_or(|m| m.live != live) {
        let made = if interface_digest(&t.host) == entry.interface {
            let how = match &c.graphics {
                Some(g) if !compute => Make::Graphics { g: g.clone(), vs: c.p.stages[0].translated().host.dxil.clone() },
                _ => Make::Compute,
            };
            make(lane, &entry, &t.host.dxil, &c.p.root, &how)
        } else {
            Err("interface differs from the pack's (another translator or a fallback pipeline)".to_owned())
        };
        lane.made.insert(made_key.clone(), Made { live, pipelines: made });
    }
    let pipelines = match &lane.made[&made_key].pipelines {
        Ok(p) => p.clone(),
        Err(why) => {
            let why = why.clone();
            return lane.skip(&program, frame, cmd, &why);
        }
    };
    let variants: Vec<(String, ID3D12PipelineState)> = entry
        .variants
        .iter()
        .zip(pipelines)
        .filter_map(|(v, p)| Some((v.id.clone(), p?)))
        .collect();
    let saves = match saves_of(list, &c) {
        Ok(s) => s,
        Err(why) => return lane.skip(&program, frame, cmd, &why),
    };
    let slot: u64 = saves.iter().map(|s| s.bytes).sum::<u64>().next_multiple_of(512);
    if slot == 0 {
        return lane.skip(&program, frame, cmd, "writes nothing the lane can save");
    }
    let runs = plan::run_order(variants.len(), lane.config.reps, lane.config.warm);
    let bytes = slot * runs.len() as u64;
    match lane.frames.take(frame, &program, bytes) {
        Take::Yes(_) => {}
        Take::Done | Take::Later => return,
        Take::TooBig => return lane.skip(&program, frame, cmd, "its read-backs are more than LARP_TUNE_MB"),
    }
    let mut pipes = vec![c.p.pso.clone()];
    pipes.extend(variants.iter().map(|(_, p)| p.clone()));
    match record(list, &c, &saves, slot, &runs, &pipes) {
        Ok((readback, stamps)) => {
            let frequency = crate::host::host()
                .and_then(|h| h.queue_clock(if list.is_compute() { crate::queues::COMPUTE } else { crate::queues::GRAPHICS }))
                .map_or(0, |(_, f)| f);
            lane.jobs.push(Job {
                list: list.id(),
                submitted: false,
                program,
                variants: variants.into_iter().map(|(id, _)| id).collect(),
                frame,
                cmd,
                shape: c.work.shape(),
                runs,
                saved_bytes: saves.iter().map(|s| s.bytes).sum(),
                saves: saves
                    .iter()
                    .map(|s| SavedShape {
                        at: s.at,
                        bytes: s.bytes,
                        rows: match &s.what {
                            Source::Texture { footprint, rows, row_bytes, .. } => Some((
                                *row_bytes,
                                u64::from(footprint.Footprint.RowPitch),
                                *rows,
                                footprint.Footprint.Depth,
                            )),
                            Source::Buffer { .. } => None,
                        },
                    })
                    .collect(),
                slot,
                readback,
                stamps,
                frequency,
            });
        }
        Err(why) => {
            lane.frames.give_back(bytes);
            lane.skip(&program, frame, cmd, &why);
        }
    }
}

/// How a variant's pipeline is made: a compute pipeline of the root
/// signature, or the title's graphics state with the live vertex program
/// and the variant's pixel program.
enum Make {
    Compute,
    Graphics { g: Arc<crate::pipeline::host::GraphicsState>, vs: Vec<u8> },
}

/// The variants' pipelines for root signature `root`, after the check
/// that `live` is the pack's reference DXIL; a `pso` line each.
fn make(
    lane: &mut Lane,
    entry: &plan::Program,
    live: &[u8],
    root: &ID3D12RootSignature,
    how: &Make,
) -> Result<Vec<Option<ID3D12PipelineState>>, String> {
    let pack = lane.config.pack.clone();
    let dxil = |id: &str| std::fs::read(pack.join("dxil").join(format!("{id}.dxil")));
    match dxil(&entry.reference) {
        Ok(reference) if reference == live => {}
        Ok(_) => return Err("the live DXIL is not the pack's reference".into()),
        Err(e) => return Err(format!("the reference DXIL is not read ({e})")),
    }
    let host = crate::host::host().ok_or("no host device")?;
    let mut out = Vec::with_capacity(entry.variants.len());
    for v in &entry.variants {
        let started = std::time::Instant::now();
        let made = dxil(&v.id).ok().and_then(|code| match how {
            Make::Compute => {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    // SAFETY: a borrowed pointer the description never releases.
                    pRootSignature: unsafe { std::mem::transmute_copy(root) },
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                };
                // SAFETY: the description's pointers outlive the call.
                unsafe { host.device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.ok()
            }
            Make::Graphics { g, vs } => crate::pipeline::host::tune_graphics(&host.device, g, root, vs, &code).ok(),
        });
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let line = plan::pso_line(&entry.program, &v.id, ms, made.is_some(), &v.knobs);
        lane.line(&line);
        out.push(made);
    }
    Ok(out)
}

/// The subresources `range` names of `texture` and the layout each is in
/// now on `list`, which must be one `role` writes in; each saved at `at`
/// on.
fn texture_saves(
    list: &HostList,
    texture: &Arc<crate::resource::HostTexture>,
    range: plan::UavRange,
    role: plan::Role,
    at: &mut u64,
    out: &mut Vec<Saved>,
) -> Result<(), String> {
    let host = crate::host::host().ok_or("no host device")?;
    // SAFETY: a live texture.
    let td = unsafe { texture.texture.GetDesc() };
    if td.SampleDesc.Count > 1 {
        return Err("writes a multisampled texture".into());
    }
    let [mips, array, planes] = texture.shape();
    let array = if td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { array };
    let subs = plan::uav_subresources(range, mips, array, planes).ok_or("a view outside its texture")?;
    let start = texture.layouts();
    let entries = list.layout_entries(texture);
    for sub in subs {
        let layout = plan::layout_now(sub, mips, array, &start, &entries).ok_or("a written subresource's layout is unknown")?;
        if !plan::writable_layout(role, layout) {
            return Err(format!("a written subresource ({role:?}) is in layout {layout}"));
        }
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        // SAFETY: a live texture's description; outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(&td, sub, 1, *at, Some(&mut footprint), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        }
        if total == 0 || total == u64::MAX {
            return Err("a written subresource has no copyable footprint".into());
        }
        out.push(Saved { what: Source::Texture { texture: texture.clone(), sub, layout, footprint, rows, row_bytes }, at: *at, bytes: total });
        *at = (*at + total).next_multiple_of(512);
    }
    Ok(())
}

/// Every byte the command may write, as host buffer regions and texture
/// subresources, each with its place in a saved copy.
fn saves_of(list: &HostList, c: &Command<'_>) -> Result<Vec<Saved>, String> {
    let mut out = Vec::new();
    let mut at = 0u64;
    let mut texture_spans: Vec<(u64, u64)> = c.cmd.textures.iter().map(|&(_, span, _)| span).collect();
    let host_copy = |r: usize| -> Result<Arc<crate::resource::HostTexture>, String> {
        crate::resource::host_copy(r as crate::object::This).ok_or_else(|| "a written texture has no host copy".to_owned())
    };
    for &(resource, desc) in &c.uavs {
        if let Some((s, n)) = crate::resource::texture_span(resource as crate::object::This) {
            texture_spans.push((s, s + n));
        }
        let texture = host_copy(resource)?;
        // SAFETY: a live texture.
        let td = unsafe { texture.texture.GetDesc() };
        if td.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
            return Err("writes a depth texture through unordered access (its twin)".into());
        }
        let [_, array, _] = texture.shape();
        let three = td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let range = match desc {
            Some(words) => uav_range(&crate::descriptor::host::uav_desc(&words))?,
            None => plan::whole_view(three, array),
        };
        texture_saves(list, &texture, range, plan::Role::Unordered, &mut at, &mut out)?;
    }
    for &(resource, desc) in &c.targets {
        if let Some((s, n)) = crate::resource::texture_span(resource as crate::object::This) {
            texture_spans.push((s, s + n));
        }
        let texture = host_copy(resource)?;
        // SAFETY: a live texture.
        let td = unsafe { texture.texture.GetDesc() };
        let [_, array, _] = texture.shape();
        let range = match desc {
            Some(d) => rtv_range(&d)?,
            None => plan::whole_view(td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D, array),
        };
        texture_saves(list, &texture, range, plan::Role::Target, &mut at, &mut out)?;
    }
    if let Some((resource, desc)) = c.depth {
        if let Some((s, n)) = crate::resource::texture_span(resource as crate::object::This) {
            texture_spans.push((s, s + n));
        }
        let texture = host_copy(resource)?;
        let [_, array, planes] = texture.shape();
        let (range, flags) = match desc {
            Some(d) => dsv_range(&d)?,
            None => (plan::whole_view(false, array), 0),
        };
        // Each plane the view writes (read-only flags: 1 depth, 2 stencil).
        for plane in 0..planes.max(1) {
            if flags & (1 << plane.min(1)) != 0 {
                continue;
            }
            texture_saves(list, &texture, plan::UavRange { plane, ..range }, plan::Role::Depth, &mut at, &mut out)?;
        }
    }
    let mut buffers: Vec<ID3D12Resource> = Vec::new();
    let writes: Vec<(u64, u64)> = c.cmd.access.writes.clone();
    let regions = plan::buffer_regions(&writes, &texture_spans, |start, len| {
        let shadow = crate::shadow::find(start, if len >= u64::MAX / 2 { 1 } else { len })?;
        let offset = shadow.buffer_offset(start);
        let (host_bytes, _) = shadow.host_shape();
        let left = shadow.left(start).min(host_bytes.checked_sub(offset)?);
        let key = shadow.buffer.as_raw() as usize;
        if !buffers.iter().any(|b| b.as_raw() as usize == key) {
            buffers.push(shadow.buffer.clone());
        }
        Some(plan::Held { buffer: key, offset, left })
    })
    .map_err(|start| format!("a written span at {start:#x} has no host buffer"))?;
    for r in regions {
        let buffer = buffers.iter().find(|b| b.as_raw() as usize == r.buffer).cloned().ok_or("lost a buffer")?;
        out.push(Saved { what: Source::Buffer { buffer, offset: r.offset }, at, bytes: r.len });
        at = (at + r.len).next_multiple_of(512);
    }
    Ok(out)
}

/// What an unordered access view of a texture names.
fn uav_range(v: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Result<plan::UavRange, String> {
    let r = |dimension, mip, first_slice, slices, plane| plan::UavRange { dimension, mip, first_slice, slices, plane };
    // SAFETY: the union member of the view's dimension.
    unsafe {
        Ok(match v.ViewDimension.0 {
            plan::UAV_TEXTURE1D => r(plan::UAV_TEXTURE1D, v.Anonymous.Texture1D.MipSlice, 0, 1, 0),
            plan::UAV_TEXTURE1DARRAY => {
                let a = v.Anonymous.Texture1DArray;
                r(plan::UAV_TEXTURE1DARRAY, a.MipSlice, a.FirstArraySlice, a.ArraySize, 0)
            }
            plan::UAV_TEXTURE2D => {
                let a = v.Anonymous.Texture2D;
                r(plan::UAV_TEXTURE2D, a.MipSlice, 0, 1, a.PlaneSlice)
            }
            plan::UAV_TEXTURE2DARRAY => {
                let a = v.Anonymous.Texture2DArray;
                r(plan::UAV_TEXTURE2DARRAY, a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice)
            }
            plan::UAV_TEXTURE3D => r(plan::UAV_TEXTURE3D, v.Anonymous.Texture3D.MipSlice, 0, 1, 0),
            other => return Err(format!("a texture view of dimension {other}")),
        })
    }
}

/// What a render target view names (its dimensions are numbered as
/// unordered access views' are).
fn rtv_range(v: &D3D12_RENDER_TARGET_VIEW_DESC) -> Result<plan::UavRange, String> {
    let r = |dimension, mip, first_slice, slices, plane| plan::UavRange { dimension, mip, first_slice, slices, plane };
    // SAFETY: the union member of the view's dimension.
    unsafe {
        Ok(match v.ViewDimension.0 {
            plan::UAV_TEXTURE1D => r(plan::UAV_TEXTURE1D, v.Anonymous.Texture1D.MipSlice, 0, 1, 0),
            plan::UAV_TEXTURE1DARRAY => {
                let a = v.Anonymous.Texture1DArray;
                r(plan::UAV_TEXTURE1DARRAY, a.MipSlice, a.FirstArraySlice, a.ArraySize, 0)
            }
            plan::UAV_TEXTURE2D => {
                let a = v.Anonymous.Texture2D;
                r(plan::UAV_TEXTURE2D, a.MipSlice, 0, 1, a.PlaneSlice)
            }
            plan::UAV_TEXTURE2DARRAY => {
                let a = v.Anonymous.Texture2DArray;
                r(plan::UAV_TEXTURE2DARRAY, a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice)
            }
            plan::UAV_TEXTURE3D => r(plan::UAV_TEXTURE3D, v.Anonymous.Texture3D.MipSlice, 0, 1, 0),
            other => return Err(format!("a render target view of dimension {other}")),
        })
    }
}

/// What a depth view names, and its read-only flags.
fn dsv_range(v: &D3D12_DEPTH_STENCIL_VIEW_DESC) -> Result<(plan::UavRange, u32), String> {
    let r = |dimension, mip, first_slice, slices| plan::UavRange { dimension, mip, first_slice, slices, plane: 0 };
    // SAFETY: the union member of the view's dimension.
    let range = unsafe {
        match v.ViewDimension.0 {
            1 => r(plan::UAV_TEXTURE1D, v.Anonymous.Texture1D.MipSlice, 0, 1),
            2 => {
                let a = v.Anonymous.Texture1DArray;
                r(plan::UAV_TEXTURE1DARRAY, a.MipSlice, a.FirstArraySlice, a.ArraySize)
            }
            3 => r(plan::UAV_TEXTURE2D, v.Anonymous.Texture2D.MipSlice, 0, 1),
            4 => {
                let a = v.Anonymous.Texture2DArray;
                r(plan::UAV_TEXTURE2DARRAY, a.MipSlice, a.FirstArraySlice, a.ArraySize)
            }
            other => return Err(format!("a depth view of dimension {other}")),
        }
    };
    Ok((range, v.Flags.0 as u32))
}

fn buffer(kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
    let host = crate::host::host().ok_or("no host device")?;
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }
        .map_err(|e| format!("a {size}-byte buffer is not made ({e})"))?;
    let made = made.ok_or("no buffer")?;
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &made);
    Ok(made)
}

/// Which way a copy between the saves and the copy aside goes.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// The command's bytes into `to` at `base` (save, read-back).
    Out,
    /// The saved copy back into the command's bytes (restore).
    In,
}

/// Records the copies of every save between the command's bytes and
/// `other` at `base`, between full barriers, each texture subresource
/// taken to the copy's layout and back.
fn copies(list: &HostList, saves: &[Saved], other: &ID3D12Resource, base: u64, way: Way) {
    let l = &list.list;
    crate::barriers::record_layer(list, &[crate::barriers::FULL], &[]);
    for s in saves {
        // SAFETY: an open list; live resources; ranges inside both (the
        // save's place was sized from them).
        unsafe {
            match &s.what {
                Source::Buffer { buffer, offset } => match way {
                    Way::Out => l.CopyBufferRegion(other, base + s.at, buffer, *offset, s.bytes),
                    Way::In => l.CopyBufferRegion(buffer, *offset, other, base + s.at, s.bytes),
                },
                Source::Texture { texture, sub, layout, footprint, .. } => {
                    let access = if way == Way::Out { crate::barriers::ACCESS_COPY_SOURCE } else { crate::barriers::ACCESS_COPY_DEST };
                    let moved = (!plan::copy_held(*layout, way == Way::In))
                        .then(|| crate::barriers::around(&texture.texture, [*sub, 0, 0, 0, 0, 0], *layout, access));
                    if let Some([there, _]) = &moved {
                        crate::barriers::record_layer(list, &[], std::slice::from_ref(there));
                    }
                    let mut fp = *footprint;
                    fp.Offset = base + s.at;
                    let placed = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(other),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
                    };
                    let indexed = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&texture.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *sub },
                    };
                    match way {
                        Way::Out => l.CopyTextureRegion(&placed, 0, 0, 0, &indexed, None),
                        Way::In => l.CopyTextureRegion(&indexed, 0, 0, 0, &placed, None),
                    }
                    if let Some([_, back]) = &moved {
                        crate::barriers::record_layer(list, &[], std::slice::from_ref(back));
                    }
                }
            }
        }
    }
    crate::barriers::record_layer(list, &[crate::barriers::FULL], &[]);
}

/// Records the runs: the save, then per run the restore, the timestamps
/// around the command with that run's pipeline and the copy of what it
/// wrote to its read-back slot; then the restore, the live pipeline set
/// again, and the timestamps resolved. Answers the read-back buffer, the
/// timestamps' buffer (the list keeps everything it uses).
fn record(
    list: &HostList,
    c: &Command<'_>,
    saves: &[Saved],
    slot: u64,
    runs: &[Run],
    pipes: &[ID3D12PipelineState],
) -> Result<(ID3D12Resource, ID3D12Resource), String> {
    let host = crate::host::host().ok_or("no host device")?;
    let saved = buffer(D3D12_HEAP_TYPE_DEFAULT, slot, D3D12_RESOURCE_STATE_COMMON)?;
    let readback = buffer(D3D12_HEAP_TYPE_READBACK, slot * runs.len() as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let count = 2 * runs.len() as u32;
    let stamps = buffer(D3D12_HEAP_TYPE_READBACK, 8 * u64::from(count), D3D12_RESOURCE_STATE_COPY_DEST)?;
    let mut heap: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain creation.
    unsafe {
        host.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)
            .map_err(|e| format!("no timestamp heap ({e})"))?;
    }
    let heap = heap.ok_or("no timestamp heap")?;
    let l = &list.list;
    for step in plan::script(runs.len()) {
        match step {
            plan::Step::Save => copies(list, saves, &saved, 0, Way::Out),
            plan::Step::Restore => copies(list, saves, &saved, 0, Way::In),
            plan::Step::Run(i) => {
                let q = 2 * i as u32;
                // SAFETY: an open list with the title's bind in place; the
                // pipelines share its root signature.
                unsafe {
                    l.SetPipelineState(&pipes[runs[i].slot]);
                    l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, q);
                    c.work.record(l);
                    l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, q + 1);
                }
            }
            plan::Step::ReadOut(i) => copies(list, saves, &readback, slot * i as u64, Way::Out),
            // SAFETY: an open list; the live pipeline, as the bind set it.
            plan::Step::Live => unsafe {
                l.SetPipelineState(&c.p.pso);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count, &stamps, 0);
            },
        }
    }
    list.keep(&saved);
    list.keep(&heap);
    list.keep(&readback);
    list.keep(&stamps);
    for p in pipes {
        list.keep(p);
    }
    for s in saves {
        match &s.what {
            Source::Buffer { buffer, .. } => list.keep(buffer),
            Source::Texture { texture, .. } => list.keep(&texture.texture),
        }
    }
    Ok((readback, stamps))
}

// ----------------------------------------------------------------------------
// Landing.

/// The title submitted `lists`: their jobs' runs will be on the card.
pub(crate) fn submitted(lists: &[&HostList]) {
    if !ON.load(Relaxed) {
        return;
    }
    let mut g = lock();
    let Some(lane) = g.as_mut() else { return };
    for list in lists {
        let id = list.id();
        for job in lane.jobs.iter_mut().filter(|j| j.list == id) {
            job.submitted = true;
        }
    }
}

/// `list`'s run is over (it landed, or is taken into use again): its jobs
/// are read back; a job of a list never submitted is dropped.
pub(crate) fn landed(list: &HostList) {
    if !ON.load(Relaxed) {
        return;
    }
    let mut g = lock();
    let Some(lane) = g.as_mut() else { return };
    let id = list.id();
    let (mine, rest): (Vec<Job>, Vec<Job>) = std::mem::take(&mut lane.jobs).into_iter().partition(|j| j.list == id);
    lane.jobs = rest;
    for job in mine {
        if job.submitted {
            read_back(lane, &job);
        } else {
            let (program, frame, cmd) = (job.program.clone(), job.frame, job.cmd);
            lane.skip(&program, frame, cmd, "its list was never submitted");
        }
    }
    lane.maybe_finish();
}

/// Maps `buffer` and hands its bytes to `f`.
fn mapped<R>(buffer: &ID3D12Resource, len: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    let mut data = std::ptr::null_mut();
    // SAFETY: a read-back buffer of at least `len` bytes the card is done
    // with; unmapped with no range written.
    unsafe {
        buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: len as usize }), Some(&mut data)).ok()?;
        let r = f(std::slice::from_raw_parts(data.cast::<u8>(), len as usize));
        buffer.Unmap(0, Some(&D3D12_RANGE::default()));
        Some(r)
    }
}

fn read_back(lane: &mut Lane, job: &Job) {
    let n = job.runs.len();
    let stamps: Vec<u64> = mapped(&job.stamps, 16 * n as u64, |b| {
        b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default())).collect()
    })
    .unwrap_or_default();
    let outs: Vec<Option<String>> = mapped(&job.readback, job.slot * n as u64, |b| {
        (0..n)
            .map(|i| {
                let base = job.slot * i as u64;
                let mut h = blake3::Hasher::new();
                for s in &job.saves {
                    let at = (base + s.at) as usize;
                    let bytes = &b[at..(at + s.bytes as usize).min(b.len())];
                    match s.rows {
                        Some((row_bytes, pitch, rows, depth)) => plan::hash_rows(&mut h, bytes, row_bytes, pitch, rows, depth),
                        None => {
                            h.update(bytes);
                        }
                    }
                }
                Some(plan::hash16(&h))
            })
            .collect()
    })
    .unwrap_or_else(|| vec![None; n]);
    let (same, stable) = plan::compare(&job.runs, &outs);
    for (i, run) in job.runs.iter().enumerate() {
        let ns = stamps
            .get(2 * i..2 * i + 2)
            .and_then(|t| plan::ticks_ns(t[0], t[1], job.frequency));
        let variant = (run.slot > 0).then(|| job.variants[run.slot - 1].as_str());
        let line = plan::run_line(&job.program, variant, job.frame, job.cmd, *run, ns, outs[i].as_deref(), same[i], &job.shape);
        lane.line(&line);
        if run.rep.is_some() {
            lane.runs += 1;
        }
    }
    let line = plan::cmd_line(&job.program, job.frame, job.cmd, job.saved_bytes, job.saves.len(), stable);
    lane.line(&line);
}
