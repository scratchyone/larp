//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present.
//!
//! With HDR10 output the title draws no interface composite into the
//! texture it presents: it blends the interface into its linear scene
//! texture ([`HDR_INTERFACE_COMPOSITE`]) and then encodes that texture into
//! the presented one ([`HDR_DISPLAY_OUTPUT`]: tone curve, Rec.2020, PQ,
//! dither). The linear scene is copied in front of the first
//! ([`before_target_draw`]) into a texture of ours kept for that scene
//! texture ([`hdr_scene`]), and `crate::draw` replays the second once
//! more into a texture of the ring with the copy read in place of the
//! scene ([`hdr_replay`], [`hdr_replayed`]): the frame without the
//! interface, in the presented texture's encoding. The title's own order
//! between the two draws orders the copy and the replay; the submissions
//! say whether a replay read a copy of its own frame ([`submitted_hdr_scene`]).
//!
//! For DLSS-G's `UIColorAndAlpha` (`crate::uicolour`), either composite,
//! after the copy in front of it, is drawn once more by `crate::draw` with
//! its under variant (`crate::pipeline::under_pipeline`) into a texture of
//! ours cleared to one ([`under_replay`], [`under_replayed`]): what the
//! composite leaves of what lies under the interface, `1 - alpha`, which
//! the present takes with the frame's colour without the interface
//! ([`Taken::under`]).
//!
//! The hero composite's scissor ([`HERO_COMPOSITE`]) leaves a cinematic's
//! bars unwritten on the texture the title presents; the scissor is kept
//! for the present ([`take_bars`]), which repaints the bars on the frames
//! generated from the texture.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// The title's hero composite where the interface is no plane of the
/// present: the draw that puts the scene into the texture the title
/// presents, before the interface composite. Its scissor leaves the bars
/// of a cinematic's aspect unwritten — they stay the target's clear
/// colour on the title's picture — and the scissor of each such draw
/// into a presented texture is kept for the present ([`take_bars`]),
/// which repaints them on the frames generated from it. The hashes are
/// of frames 9190/10055's captures (F7).
pub(crate) const HERO_COMPOSITE: [&str; 2] = ["7affbd5bbaa830f3", "7c649c422f6208e4"];

/// With HDR10 output: the draw that blends the interface over the title's
/// linear scene texture (`R11G11B10_FLOAT`), which is no texture it
/// presents. The hashes are as `larpcity/larp#2294` found them in play.
pub(crate) const HDR_INTERFACE_COMPOSITE: [&str; 2] = ["88f437208de70cbf", "6cf64d35bc433830"];

/// With HDR10 output: the one triangle that encodes the linear scene
/// texture (with the interface in it) into the texture the title presents.
pub(crate) const HDR_DISPLAY_OUTPUT: [&str; 2] = ["8652ce3974dde3c4", "76cf21306691cd0c"];

/// Where [`HDR_DISPLAY_OUTPUT`]'s pixel stage reads the linear scene: the
/// entry of the view table at this root slot.
pub(crate) const HDR_SCENE_TABLE_SLOT: u8 = 0;
pub(crate) const HDR_SCENE_TABLE_INDEX: usize = 2;

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), and the capture has not been
/// switched off with `LARP_FG_HUDLESS=0` (the escape hatch if the composite
/// detection ever misbehaves on a machine: frame generation then works
/// exactly as it did before this capture existed).
#[inline]
pub(crate) fn wanted() -> bool {
    static OFF: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let off = std::env::var("LARP_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        OFF.store(off, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
        if off {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
    }
    !OFF.load(Ordering::Relaxed)
        && (crate::dlssfg::generated_each() != 0 || (crate::slfg::live() && crate::dlssfg::asked_count() != 0))
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
struct Copied {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    texture: ID3D12Resource,
    /// For an HDR replay ([`hdr_replay`]): the title's linear scene texture
    /// (its address) whose copy the replay read; 0 for a plain copy.
    scene: usize,
    /// What the interface composite of its frame left of what lies under
    /// the interface ([`under_replay`], [`Taken::under`]): set when the
    /// composite is replayed after a plain copy in its list, and at
    /// submission for an HDR replay.
    under: Option<ID3D12Resource>,
}

/// A frame's colour without the interface, as a present takes it
/// ([`presented`]).
pub(crate) struct Taken {
    pub(crate) texture: ID3D12Resource,
    /// Where its frame's interface composite was replayed for it
    /// ([`under_replay`]): what the composite left of what lies under the
    /// interface, `1 - alpha` where it blends the interface as
    /// `out = colour + (1 - alpha) * under` (`crate::uicolour`), in the red
    /// channel of a texture of [`crate::uicolour::UNDER_FORMAT`] of the
    /// composite's target's size, resting in [`INTERFACE_REST`].
    pub(crate) under: Option<ID3D12Resource>,
}

/// The state our replays of the interface composite rest in.
pub(crate) const INTERFACE_REST: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES =
    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

const HUD_RING_SLOTS: usize = 6;

/// One slot of the HUD-less capture ring: kept busy until its copy submission
/// has completed on the host queue (`submitted_fence <= host::finished()`).
struct HudlessSlot {
    texture: ID3D12Resource,
    submitted_fence: u64,
}

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    /// Made to be drawn into (an HDR replay's), not only copied to.
    drawn: bool,
    slots: [HudlessSlot; HUD_RING_SLOTS],
}

fn parse_composite_hashes(value: Option<&str>) -> Option<[String; 2]> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    let mut parts = raw.split(',').map(str::trim).filter(|s| !s.is_empty());
    let a = parts.next()?;
    let b = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some([a.to_ascii_lowercase(), b.to_ascii_lowercase()])
}

/// Optional extra interface-composite hash pair (`LARP_FG_HUDLESS_HASHES=vs,ps`)
/// for testing HDR interface composites without rebuilding.
fn extra_composite_hashes() -> Option<&'static [String; 2]> {
    static EXTRA: OnceLock<Option<[String; 2]>> = OnceLock::new();
    EXTRA
        .get_or_init(|| {
            let parsed = parse_composite_hashes(std::env::var("LARP_FG_HUDLESS_HASHES").ok().as_deref());
            if let Some(pair) = &parsed {
                tracing::info!(hashes = ?pair, "hudless: LARP_FG_HUDLESS_HASHES active");
            }
            parsed
        })
        .as_ref()
}

/// Whether `pipeline`'s stages are those of the shaders `pair` names.
fn draws_with(pipeline: &HostPipeline, a: &str, b: &str) -> bool {
    pipeline.stages.iter().any(|s| s.shader.hash == a) && pipeline.stages.iter().any(|s| s.shader.hash == b)
}

/// Whether `pipeline` is the title's interface composite into the texture
/// it presents ([`INTERFACE_COMPOSITE`], or the pair of
/// `LARP_FG_HUDLESS_HASHES`).
pub(crate) fn is_interface_composite(pipeline: &HostPipeline) -> bool {
    draws_with(pipeline, INTERFACE_COMPOSITE[0], INTERFACE_COMPOSITE[1])
        || extra_composite_hashes().is_some_and(|pair| draws_with(pipeline, &pair[0], &pair[1]))
}

/// Whether `pipeline` is the title's HDR10 display output
/// ([`HDR_DISPLAY_OUTPUT`]).
pub(crate) fn is_hdr_display_output(pipeline: &HostPipeline) -> bool {
    draws_with(pipeline, HDR_DISPLAY_OUTPUT[0], HDR_DISPLAY_OUTPUT[1])
}

/// Whether `pipeline` is the title's HDR10 interface composite
/// ([`HDR_INTERFACE_COMPOSITE`]).
pub(crate) fn is_hdr_interface_composite(pipeline: &HostPipeline) -> bool {
    draws_with(pipeline, HDR_INTERFACE_COMPOSITE[0], HDR_INTERFACE_COMPOSITE[1])
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

/// The scissor rects of the hero composite's draws into each presented
/// texture ([`hero_scissor`]), drained by [`take_bars`] at its present.
static BARS: Mutex<Vec<(usize, RECT)>> = Mutex::new(Vec::new());

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture; the
// hero composite's draws whose scissor was kept, and the presents that
// repaint bars on generated frames.
static HUD_COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;
const HUD_BAR_DRAWS: usize = 7;
const HUD_BAR_FRAMES: usize = 8;
const HUD_HDR_SCENES: usize = 9;
const HUD_HDR_REPLAYS: usize = 10;
const HUD_HDR_UNPAIRED: usize = 11;
/// Interface composites replayed for what they leave under the interface.
const HUD_UNDERS: usize = 12;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents ([`SHOWN`]) and
/// the draw is the title's hero composite ([`HERO_COMPOSITE`]), its
/// scissor is kept for the present ([`take_bars`]); if it is the title's
/// interface composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle,
/// one instance), the target as it is now, the frame without the
/// interface, is copied into a texture of ours, recorded into `list` in
/// front of the draw; the present after the list's submission takes it as
/// the colour without the interface. One copy a list. Other pipelines
/// that draw into a presented texture are named in the log once each with
/// their shader hashes: the interface is in the copy if one of them draws
/// it before the composite, and the hashes say whether the composite's are
/// [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(
    list: &HostList,
    target: This,
    pipeline: &HostPipeline,
    triangle: bool,
    scissors: &[RECT],
) {
    let Some(texture) = crate::resource::host_resource(target) else {
        return;
    };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        if draws_with(pipeline, HDR_INTERFACE_COMPOSITE[0], HDR_INTERFACE_COMPOSITE[1]) {
            capture_hdr_scene(list, target, texture);
        }
        return;
    }
    if HERO_COMPOSITE
        .iter()
        .all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash))
    {
        hero_scissor(shown, scissors);
    }
    let composite = triangle && is_interface_composite(pipeline);
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                hashes = ?hashes,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into the texture the title presents (the scene's \
                 composite does; an interface drawn here before the interface composite would be in the \
                 colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(layout) = list.layout_now(&host_texture) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    };
    let Some(copy) = hudless_texture(texture, id, false) else { return };
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw uses (`before_shown_target` runs after `prepare`, and
    // `targets_used` emits no barriers for title-owned presented textures).
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    list.note_gpu_work();
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown, texture: copy, scene: 0, under: None });
    drop(pending);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

/// Before a draw of the hero composite ([`HERO_COMPOSITE`]) into presented
/// texture `shown` (its address): its scissor, under which a cinematic's
/// aspect leaves the bars unwritten, is kept for the present
/// ([`take_bars`]).
fn hero_scissor(shown: usize, scissors: &[RECT]) {
    if scissors.is_empty() {
        return;
    }
    let mut bars = lock(&BARS);
    let mut added = false;
    for sc in scissors {
        let r = RECT {
            left: sc.left.max(0),
            top: sc.top.max(0),
            right: sc.right,
            bottom: sc.bottom,
        };
        if r.left >= r.right || r.top >= r.bottom {
            continue;
        }
        if bars.iter().any(|(t, s)| *t == shown && *s == r) {
            continue;
        }
        bars.push((shown, r));
        added = true;
    }
    if added {
        HUD_COUNTS[HUD_BAR_DRAWS].fetch_add(1, Ordering::Relaxed);
        // A frame's worth of draws; entries of textures never presented
        // again are let go with the oldest.
        if bars.len() > 128 {
            let n = bars.len() - 128;
            bars.drain(..n);
        }
    }
}

/// The rectangles of presented texture `shown` (its address; `size` its
/// width and height) the hero composite's scissor left unwritten since
/// its last present — a cinematic's bars, which stay the clear colour on
/// the title's picture — for the frames generated from it to repaint.
/// The recorded scissors are drained; empty where they covered the whole
/// texture (no bars).
pub(crate) fn take_bars(shown: usize, size: [u32; 2]) -> Vec<RECT> {
    let scissors = {
        let mut bars = lock(&BARS);
        let mut out = Vec::new();
        bars.retain(|(t, r)| {
            if *t == shown {
                out.push(*r);
                false
            } else {
                true
            }
        });
        out
    };
    if scissors.is_empty() {
        return Vec::new();
    }
    let bars = complement(&scissors, size);
    if !bars.is_empty() {
        HUD_COUNTS[HUD_BAR_FRAMES].fetch_add(1, Ordering::Relaxed);
    }
    bars
}

/// What of `size` ([width, height]) the `scissors` do not cover, as
/// rectangles: the bars. The scissors' union is taken out of the whole
/// texture, rectangle by rectangle; past a bound the answer is none (a
/// scissor set that is not a few rectangles is not a cinematic's).
fn complement(scissors: &[RECT], size: [u32; 2]) -> Vec<RECT> {
    let whole = RECT {
        left: 0,
        top: 0,
        right: size[0] as i32,
        bottom: size[1] as i32,
    };
    let mut free = vec![whole];
    for sc in scissors {
        let cut = RECT {
            left: sc.left.clamp(whole.left, whole.right),
            top: sc.top.clamp(whole.top, whole.bottom),
            right: sc.right.clamp(whole.left, whole.right),
            bottom: sc.bottom.clamp(whole.top, whole.bottom),
        };
        if cut.left >= cut.right || cut.top >= cut.bottom {
            continue;
        }
        let mut next: Vec<RECT> = Vec::with_capacity(free.len() + 3);
        for r in free.drain(..) {
            if cut.right <= r.left
                || cut.left >= r.right
                || cut.bottom <= r.top
                || cut.top >= r.bottom
            {
                next.push(r);
                continue;
            }
            let xl = r.left.max(cut.left);
            let xr = r.right.min(cut.right);
            let yt = r.top.max(cut.top);
            let yb = r.bottom.min(cut.bottom);
            // What of `r` the cut does not cover: the full-height strips
            // beside it, and the strips above and below it between them.
            if cut.left > r.left {
                next.push(RECT {
                    left: r.left,
                    top: r.top,
                    right: xl,
                    bottom: r.bottom,
                });
            }
            if cut.right < r.right {
                next.push(RECT {
                    left: xr,
                    top: r.top,
                    right: r.right,
                    bottom: r.bottom,
                });
            }
            if yt > r.top {
                next.push(RECT {
                    left: xl,
                    top: r.top,
                    right: xr,
                    bottom: yt,
                });
            }
            if yb < r.bottom {
                next.push(RECT {
                    left: xl,
                    top: yb,
                    right: xr,
                    bottom: r.bottom,
                });
            }
        }
        if next.len() > 256 {
            return Vec::new();
        }
        free = next;
    }
    free.retain(|r| r.left < r.right && r.top < r.bottom);
    free
}

/// One of the six textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names and whose last submission fence has completed on the host
/// queue), made like `target` in the swap chain's format (`drawn`: one a
/// draw renders into, an HDR replay's); `None` if `target` is no plain 2D
/// texture of a format that is shown, or all six are in use.
fn hudless_texture(target: &ID3D12Resource, id: u64, drawn: bool) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut ring = lock(&HUD_TEXTURES);
    if ring.as_ref().is_none_or(|t| t.size != size || t.format != format.0 || t.drawn != drawn) {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = if drawn { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_NONE };
        ours.Alignment = 0;
        let slots = (0..HUD_RING_SLOTS)
            .map(|_| {
                Some(HudlessSlot {
                    texture: crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST)?,
                    submitted_fence: 0,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let slots: [HudlessSlot; HUD_RING_SLOTS] = slots.try_into().ok()?;
        *ring = Some(HudlessTextures { size, format: format.0, drawn, slots });
    }
    let slots = &ring.as_ref()?.slots;
    let finished = crate::host::finished();
    // A texture a copy still to be presented names — or whose previous GPU
    // submission has not completed yet — is not written over.
    let pending = lock(&HUD_PENDING);
    let submitted = lock(&HUD_SUBMITTED);
    let busy = |slot: &HudlessSlot| {
        if slot.submitted_fence > finished {
            return true;
        }
        let at = slot.texture.as_raw() as usize;
        pending.iter().chain(submitted.iter()).any(|c| c.texture.as_raw() as usize == at)
    };
    for i in 0..HUD_RING_SLOTS {
        let pick = (id as usize + i) % HUD_RING_SLOTS;
        if !busy(&slots[pick]) {
            return Some(slots[pick].texture.clone());
        }
    }
    drop((pending, submitted));
    HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
    None
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted at `submission_fence` (in submission order, before the
/// present that follows it).
pub(crate) fn submitted(id: u64, submission_fence: u64) {
    if id == 0 {
        return;
    }
    let copied = {
        let mut pending = lock(&HUD_PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let tex_addr = copied.texture.as_raw() as usize;
        if submission_fence != 0 {
            let mut ring = lock(&HUD_TEXTURES);
            if let Some(slot) = ring
                .as_mut()
                .and_then(|r| r.slots.iter_mut().find(|s| s.texture.as_raw() as usize == tex_addr))
            {
                slot.submitted_fence = slot.submitted_fence.max(submission_fence);
            }
        }
        let mut copied = copied;
        if copied.scene != 0 {
            let Some(replayed) = take_fresh(copied.scene) else {
                // The replay read a copy no list submitted before it made for
                // this frame (its interface composite was not drawn, or not
                // copied): it is no frame without the interface of this one.
                HUD_COUNTS[HUD_HDR_UNPAIRED].fetch_add(1, Ordering::Relaxed);
                return;
            };
            copied.under = replayed.then(|| under_of(copied.scene)).flatten();
        }
        let mut submitted = lock(&HUD_SUBMITTED);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

/// The copies of the title's linear HDR scene textures in front of their
/// interface composite: one texture of ours for each scene texture (by its
/// host texture's address), with that texture's size and format.
struct HdrScene {
    source: usize,
    size: [u32; 2],
    format: i32,
    texture: ID3D12Resource,
}

static HDR_SCENES: Mutex<Vec<HdrScene>> = Mutex::new(Vec::new());

/// The scene textures whose copy a submitted list made since the last
/// submitted display output that read them ([`submitted_hdr_scene`]).
static HDR_FRESH: Mutex<Fresh> = Mutex::new(Fresh(Vec::new()));

/// Scene textures (by address) copied by a list submitted since the last
/// submitted display output that read them, in submission order: a replay
/// pairs with a copy of its own frame exactly when its scene is here at
/// its list's submission, whatever order the lists were recorded in.
struct Fresh(Vec<(usize, bool)>);

impl Fresh {
    /// A list that copied `scene` is submitted; `interface`: it replayed
    /// the interface composite for what it leaves under the interface too.
    fn made(&mut self, scene: usize, interface: bool) {
        if scene == 0 {
            return;
        }
        self.0.retain(|&(s, _)| s != scene);
        if self.0.len() >= HDR_SCENES_KEPT {
            self.0.remove(0);
        }
        self.0.push((scene, interface));
    }

    /// A list whose replay read `scene` is submitted: whether a copy made
    /// for it since the last such list was submitted before it (and with
    /// it, whether its interface composite was replayed); used up.
    fn take(&mut self, scene: usize) -> Option<bool> {
        let at = self.0.iter().position(|&(s, _)| s == scene)?;
        Some(self.0.remove(at).1)
    }

    /// A list whose display output read `scene` is submitted (replayed or
    /// not): the copy made before it is this frame's, used up.
    fn read(&mut self, scene: usize) {
        if scene != 0 {
            self.0.retain(|&(s, _)| s != scene);
        }
    }
}

/// Scene textures kept a copy of at once: a resize makes the title's anew.
const HDR_SCENES_KEPT: usize = 4;

/// Whether a copy of `size`/`format` can be made of a texture of this
/// shape (`dimension` the resource dimension, `slices` its depth or array
/// size, `samples` its sample count): a 2D texture of one slice and one
/// sample, of which mip 0 is copied.
fn hdr_scene_copyable(dimension: i32, slices: u16, samples: u32) -> bool {
    dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 && slices == 1 && samples == 1
}

/// Our copy of the linear scene texture `source` (resting in the
/// pixel-shader-resource state): the one kept for it, if it is of its size
/// and format, else one made now (`make`) where `make` is true.
fn hdr_scene(source: &ID3D12Resource, make: bool) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { source.GetDesc() };
    if !hdr_scene_copyable(desc.Dimension.0, desc.DepthOrArraySize, desc.SampleDesc.Count) {
        return None;
    }
    let (at, size, format) = (source.as_raw() as usize, [desc.Width as u32, desc.Height], desc.Format.0);
    let mut scenes = lock(&HDR_SCENES);
    if let Some(kept) = scenes.iter().find(|k| k.source == at && k.size == size && k.format == format) {
        return Some(kept.texture.clone());
    }
    if !make {
        return None;
    }
    let mut ours = desc;
    ours.MipLevels = 1;
    ours.Flags = D3D12_RESOURCE_FLAG_NONE;
    ours.Alignment = 0;
    let texture = crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)?;
    scenes.retain(|k| k.source != at);
    if scenes.len() >= HDR_SCENES_KEPT {
        scenes.remove(0);
    }
    scenes.push(HdrScene { source: at, size, format, texture: texture.clone() });
    Some(texture)
}

/// Before the title's HDR interface composite into its linear scene
/// texture `target` (`texture` its host texture): mip 0 of the texture as
/// it is now, the scene without the interface, is copied into ours for it
/// ([`hdr_scene`]). One copy a list, and none in a list that already
/// replayed a display output (the replay would read the copy of a later
/// frame).
fn capture_hdr_scene(list: &HostList, target: This, texture: &ID3D12Resource) {
    if list.hdr_scene() != 0 || list.hdr_read() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(copy) = hdr_scene(texture, true) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the linear HDR scene texture cannot be copied; no colour without the \
                 interface is made with HDR10 output (said once)"
            );
        }
        return;
    };
    let layout = list.layout_now_first(&host_texture);
    if layout == crate::barriers::LAYOUT_UNDEFINED {
        // Taken back to no layout after the copy, the scene would be lost.
        return;
    }
    let [to, back] = crate::barriers::around(texture, [0; 6], layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    let at = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let (into, from) = (at(&copy), at(texture));
    // SAFETY: an open list; mip 0 of the source is in a copy-source layout
    // in it, ours goes from its resting state to a copy's destination and
    // back; same size and format.
    unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(
            &copy,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.list.CopyTextureRegion(&into, 0, 0, 0, &from, None);
        list.list.ResourceBarrier(&[crate::host::transition(
            &copy,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )]);
    }
    drop((std::mem::ManuallyDrop::into_inner(into.pResource), std::mem::ManuallyDrop::into_inner(from.pResource)));
    list.note_gpu_work();
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy);
    list.hold(Box::new(host_texture));
    list.mark_hdr_scene(texture.as_raw() as usize);
    HUD_COUNTS[HUD_HDR_SCENES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            mips = desc.MipLevels,
            "frame generation: the linear HDR scene is copied in front of the title's HDR interface composite \
             (first time)"
        );
    }
}

/// An HDR replay being recorded ([`hdr_replay`]): our copy of the scene
/// for the replay to read in place of the title's, and the texture of the
/// ring it draws into (in the copy-destination state, as the ring's rest).
pub(crate) struct HdrReplay {
    pub(crate) scene: ID3D12Resource,
    pub(crate) output: ID3D12Resource,
    id: u64,
    shown: usize,
    source: usize,
}

/// After the title's HDR display output into `target` in `list`, which read
/// its linear scene from `source`: what a replay of it without the
/// interface reads and draws into, if `target` is a texture the title
/// presents, a copy of `source` is kept ([`hdr_scene`]), the list replayed
/// none yet, and a texture of the ring is free. The list is marked as
/// reading `source` either way, so the copy made before it is not taken
/// by a later frame's replay.
pub(crate) fn hdr_replay(list: &HostList, target: This, source: &ID3D12Resource) -> Option<HdrReplay> {
    let at = source.as_raw() as usize;
    list.mark_hdr_read(at);
    let texture = crate::resource::host_resource(target)?;
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return None;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let scene = hdr_scene(source, false)?;
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let output = hudless_texture(texture, id, true)?;
    Some(HdrReplay { scene, output, id, shown, source: at })
}

/// The replay of [`hdr_replay`] is recorded into `list`: the present after
/// the list's submission takes its output as the colour without the
/// interface, if a list submitted before it copied the scene it read
/// ([`submitted_hdr_scene`]).
pub(crate) fn hdr_replayed(list: &HostList, replay: HdrReplay) {
    list.keep(&replay.output);
    list.keep(&replay.scene);
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| replay.id.saturating_sub(c.id) < 16);
    pending.push(Copied {
        id: replay.id,
        target: replay.shown,
        texture: replay.output,
        scene: replay.source,
        under: None,
    });
    drop(pending);
    list.mark_hudless(replay.id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    HUD_COUNTS[HUD_HDR_REPLAYS].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "frame generation: the title's HDR display output is replayed without the interface into the colour \
             without the interface (first time)"
        );
    }
}

/// A host list is being submitted, in submission order: `made`, the
/// scene texture whose copy it recorded ([`capture_hdr_scene`], 0: none),
/// counts from here for the replays submitted after it; call before
/// [`submitted`] of the list's copy.
pub(crate) fn submitted_hdr_scene(made: usize, interface: bool) {
    lock(&HDR_FRESH).made(made, interface);
}

/// After [`submitted`] of a host list's copy: `read`, the scene texture
/// its display output read (0: none), has its copy used up.
pub(crate) fn submitted_hdr_read(read: usize) {
    lock(&HDR_FRESH).read(read);
}

/// Whether a list submitted since the last display output that read
/// `scene` copied it; used up.
fn take_fresh(scene: usize) -> Option<bool> {
    lock(&HDR_FRESH).take(scene)
}

/// Our textures for what the interface composite leaves of what lies
/// under the interface ([`under_replay`]): one for each texture the
/// composite draws into (by its host texture's address), of its size.
struct Under {
    target: usize,
    size: [u32; 2],
    texture: ID3D12Resource,
}

static UNDERS: Mutex<Vec<Under>> = Mutex::new(Vec::new());

/// Textures the composite draws into kept one of ours for at once: the
/// linear HDR scene, or the two the title presents in turn; a resize
/// makes them anew.
const UNDERS_KEPT: usize = 4;

/// Ours for `target` (a texture the composite draws into), made at the
/// first (of [`crate::uicolour::UNDER_FORMAT`] and its size, as a render
/// target, resting in [`INTERFACE_REST`]).
fn under_texture(target: &ID3D12Resource) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let (at, size) = (target.as_raw() as usize, [desc.Width as u32, desc.Height]);
    let mut unders = lock(&UNDERS);
    if let Some(kept) = unders.iter().find(|k| k.target == at && k.size == size) {
        return Some(kept.texture.clone());
    }
    let ours = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: crate::uicolour::UNDER_FORMAT,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let texture = crate::dlssfg::texture(&ours, INTERFACE_REST)?;
    unders.retain(|k| k.target != at);
    if unders.len() >= UNDERS_KEPT {
        unders.remove(0);
    }
    unders.push(Under { target: at, size, texture: texture.clone() });
    Some(texture)
}

/// Ours kept for the texture at `target` (its address).
fn under_of(target: usize) -> Option<ID3D12Resource> {
    lock(&UNDERS).iter().find(|k| k.target == target).map(|k| k.texture.clone())
}

/// A replay of the interface composite being recorded ([`under_replay`]):
/// the texture it draws into, and whether it is the HDR composite's.
pub(crate) struct UnderReplay {
    pub(crate) texture: ID3D12Resource,
    hdr: bool,
}

/// After a draw of `pipeline` into `target` alone in `list` (`triangle`:
/// one triangle, one instance): if it is the title's interface composite
/// in front of which the list copied the frame without the interface
/// (the HDR composite after the copy of the linear scene,
/// [`capture_hdr_scene`]; or the composite into a texture the title
/// presents after the copy of that texture, [`before_target_draw`]), what
/// the composite's replay with its under variant (`crate::pipeline::
/// under_pipeline`) draws into, a texture of ours for `target`
/// ([`under_texture`]). None for any other draw, or where the list
/// already replayed it.
pub(crate) fn under_replay(list: &HostList, target: This, pipeline: &HostPipeline, triangle: bool) -> Option<UnderReplay> {
    let texture = crate::resource::host_resource(target)?;
    let at = texture.as_raw() as usize;
    let hdr = if is_hdr_interface_composite(pipeline) {
        if list.hdr_scene() != at || list.hdr_interface() {
            return None;
        }
        true
    } else if triangle && is_interface_composite(pipeline) {
        let id = list.hudless();
        if id == 0 || !lock(&HUD_PENDING).iter().any(|c| c.id == id && c.target == at && c.scene == 0 && c.under.is_none()) {
            return None;
        }
        false
    } else {
        return None;
    };
    Some(UnderReplay { texture: under_texture(texture)?, hdr })
}

/// The replay of [`under_replay`] is recorded into `list`: the frame's
/// colour without the interface carries it to the present
/// ([`Taken::under`]): a plain copy at once, an HDR replay at its
/// submission ([`submitted`]).
pub(crate) fn under_replayed(list: &HostList, replay: UnderReplay) {
    list.keep(&replay.texture);
    HUD_COUNTS[HUD_UNDERS].fetch_add(1, Ordering::Relaxed);
    if replay.hdr {
        list.mark_hdr_interface();
    } else {
        let id = list.hudless();
        if let Some(copied) = lock(&HUD_PENDING).iter_mut().find(|c| c.id == id) {
            copied.under = Some(replay.texture);
        }
    }
    static ONCE: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    if !ONCE[usize::from(replay.hdr)].swap(true, Ordering::Relaxed) {
        tracing::info!(
            hdr = replay.hdr,
            "frame generation: the title's interface composite is replayed once more for what it leaves under the \
             interface, its alpha (first time)"
        );
    }
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<Taken> {
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let mut submitted = lock(&HUD_SUBMITTED);
    let first = submitted.iter().position(|c| c.target == shown_addr).map(|i| submitted.remove(i));
    submitted.retain(|c| c.target != shown_addr);
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        tracing::info!(
            copies = take(HUD_COPIES),
            tagged = take(HUD_TAGGED),
            missing = take(HUD_MISSING),
            composites = take(HUD_COMPOSITES),
            again = take(HUD_AGAIN),
            others = take(HUD_OTHERS),
            busy = take(HUD_BUSY),
            bar_draws = take(HUD_BAR_DRAWS),
            bar_frames = take(HUD_BAR_FRAMES),
            hdr_scenes = take(HUD_HDR_SCENES),
            hdr_replays = take(HUD_HDR_REPLAYS),
            hdr_unpaired = take(HUD_HDR_UNPAIRED),
            unders = take(HUD_UNDERS),
            "frame generation: hudless copies, last ten seconds"
        );
    }
    first.map(|c| Taken { under: c.under, texture: c.texture })
}

#[cfg(test)]
mod composite_hash_tests {
    use super::parse_composite_hashes;

    #[test]
    fn parses_two_comma_separated_hashes() {
        assert_eq!(
            parse_composite_hashes(Some(" 8652CE3974DDE3C4 , 76cf21306691cd0c ")),
            Some(["8652ce3974dde3c4".to_owned(), "76cf21306691cd0c".to_owned()])
        );
        assert_eq!(parse_composite_hashes(None), None);
        assert_eq!(parse_composite_hashes(Some("")), None);
        assert_eq!(parse_composite_hashes(Some("onlyone")), None);
        assert_eq!(parse_composite_hashes(Some("a,b,c")), None);
    }
}

#[cfg(test)]
mod hdr_tests {
    use super::{Fresh, HDR_DISPLAY_OUTPUT, HDR_INTERFACE_COMPOSITE, INTERFACE_COMPOSITE, hdr_scene_copyable};
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D};

    const SCENE: usize = 0x1000;
    const OTHER: usize = 0x2000;

    /// Submission order of one frame: the list with the interface
    /// composite's copy, then the one with the display output's replay.
    fn frame(fresh: &mut Fresh, copied: bool) -> bool {
        if copied {
            fresh.made(SCENE, false);
        }
        let paired = fresh.take(SCENE).is_some();
        fresh.read(SCENE);
        paired
    }

    #[test]
    fn a_replay_pairs_with_the_copy_submitted_before_it() {
        let mut fresh = Fresh(Vec::new());
        assert!(frame(&mut fresh, true));
        assert!(frame(&mut fresh, true));
    }

    #[test]
    fn a_replay_without_a_copy_of_its_frame_is_not_tagged() {
        let mut fresh = Fresh(Vec::new());
        assert!(!frame(&mut fresh, false));
        assert!(frame(&mut fresh, true));
        // The interface composite was not copied this frame: the copy of
        // the frame before is not taken again.
        assert!(!frame(&mut fresh, false));
    }

    #[test]
    fn a_display_output_not_replayed_uses_up_its_frames_copy() {
        let mut fresh = Fresh(Vec::new());
        fresh.made(SCENE, false);
        // No free ring texture: the output was not replayed, but read.
        fresh.read(SCENE);
        assert!(!frame(&mut fresh, false));
    }

    #[test]
    fn recording_order_does_not_matter_only_submission_order() {
        // The replay's list was recorded first (on another thread), the
        // copy's list after it; they are submitted copy first.
        let mut fresh = Fresh(Vec::new());
        fresh.made(SCENE, false);
        assert!(fresh.take(SCENE).is_some());
        // Submitted the other way round, the replay is not paired.
        let mut fresh = Fresh(Vec::new());
        assert!(fresh.take(SCENE).is_none());
        fresh.read(SCENE);
        fresh.made(SCENE, false);
        assert!(!fresh.0.is_empty());
    }

    #[test]
    fn scene_textures_are_paired_apart() {
        let mut fresh = Fresh(Vec::new());
        fresh.made(OTHER, false);
        assert!(fresh.take(SCENE).is_none());
        fresh.made(SCENE, false);
        assert!(fresh.take(SCENE).is_some());
        assert!(fresh.take(OTHER).is_some());
        fresh.made(0, false);
        assert!(fresh.0.is_empty());
    }

    #[test]
    fn a_replay_knows_whether_its_frames_interface_was_replayed() {
        let mut fresh = Fresh(Vec::new());
        fresh.made(SCENE, true);
        assert_eq!(fresh.take(SCENE), Some(true));
        fresh.made(SCENE, false);
        assert_eq!(fresh.take(SCENE), Some(false));
        // A later copy of the same scene stands for the frame, as it is.
        fresh.made(SCENE, true);
        fresh.made(SCENE, false);
        assert_eq!(fresh.take(SCENE), Some(false));
        assert_eq!(fresh.take(SCENE), None);
    }

    #[test]
    fn copies_are_of_plain_2d_textures() {
        let d2 = D3D12_RESOURCE_DIMENSION_TEXTURE2D.0;
        assert!(hdr_scene_copyable(d2, 1, 1));
        assert!(!hdr_scene_copyable(d2, 2, 1));
        assert!(!hdr_scene_copyable(d2, 1, 4));
        assert!(!hdr_scene_copyable(D3D12_RESOURCE_DIMENSION_TEXTURE3D.0, 1, 1));
    }

    #[test]
    fn hdr_passes_are_not_the_sdr_composite() {
        for hash in HDR_INTERFACE_COMPOSITE.iter().chain(&HDR_DISPLAY_OUTPUT) {
            assert!(!INTERFACE_COMPOSITE.contains(hash));
            assert_eq!(hash.len(), 16);
        }
        assert_ne!(HDR_INTERFACE_COMPOSITE, HDR_DISPLAY_OUTPUT);
    }
}
