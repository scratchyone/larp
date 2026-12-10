//! `LARP_DEPTH_REUSE=verify` (diagnostics builds): the restore path drawn
//! beside the title's pass, never in its place, and compared with it bit for
//! bit.
//!
//! For each depth view, three planes of the texture's description are kept
//! ([`Planes`]): `build`, `restored` and `kept`. A pass that starts with a
//! whole clear of a view of the texture's first subresource gets:
//! - `build` cleared as the title cleared, and each draw whose key the
//!   view's pass before had too drawn into it again right after the title's
//!   draw (the static subset, in the title's order);
//! - when a kept plane stands for this start: `kept` copied into `restored`,
//!   and each draw whose key is not among the kept ones drawn into it again
//!   (the restore path's draws).
//!
//! At the pass's end, if [`super::decide`] says the pass could have reused
//! the kept plane, the title's texture and `restored` are copied into
//! read-back buffers; once their submission has run they are compared
//! ([`poll`]) and the result counted and logged. Then `build` becomes the
//! kept plane for the next frame with the keys drawn into it.
//!
//! The title's texture is only read (a copy, in the layout barriers the
//! pass recorder uses, `crate::barriers::read_first`); the extra draws go
//! into planes of ours, and the title's targets are set again after them.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Class, Decision, Kept, Pass, Start, decide, statics};
use crate::host::HostList;

/// A draw as the host recorded it, to record again into a plane of ours.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Replay {
    Draw(u32, u32, u32, u32),
    Indexed(u32, u32, u32, i32, u32),
    Mesh(u32),
}

struct Plane {
    texture: ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
}

impl Plane {
    fn to(&mut self, list: &HostList, state: D3D12_RESOURCE_STATES) {
        if self.state != state {
            // SAFETY: an open list and a plane of ours in `self.state`.
            unsafe { list.list.ResourceBarrier(&[crate::host::transition(&self.texture, self.state, state)]) };
            self.state = state;
        }
    }
}

/// A view's planes, each with its texture's description.
pub(crate) struct Planes {
    desc: D3D12_RESOURCE_DESC,
    build: Plane,
    restored: Plane,
    kept: Plane,
}

// SAFETY: D3D12 resources are free-threaded; the description is plain data.
unsafe impl Send for Planes {}

fn plane(desc: &D3D12_RESOURCE_DESC) -> Option<Plane> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut desc = *desc;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    desc.Alignment = 0;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            &mut made,
        )
    }
    .ok()?;
    let texture = made?;
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &texture);
    Some(Plane { texture, state: D3D12_RESOURCE_STATE_DEPTH_WRITE })
}

impl Planes {
    fn of(desc: &D3D12_RESOURCE_DESC) -> Option<Planes> {
        Some(Planes { desc: *desc, build: plane(desc)?, restored: plane(desc)?, kept: plane(desc)? })
    }
}

/// What a view's passes leave the next one.
#[derive(Default)]
struct Memory {
    /// None while a pass has them.
    planes: Option<Planes>,
    /// The keys of the pass before.
    before: HashSet<u64>,
    /// What `kept` holds, if anything.
    kept: Option<Kept>,
    /// A compare found a difference: no more verifying (and never reuse).
    differed: bool,
}

static VIEWS: Mutex<Option<HashMap<usize, Memory>>> = Mutex::new(None);

fn views<R>(f: impl FnOnce(&mut HashMap<usize, Memory>) -> R) -> R {
    let mut v = VIEWS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    f(v.get_or_insert_with(HashMap::new))
}

/// Counts: passes verified, passes whose bits matched, passes that
/// differed, passes built (a kept plane made), passes that could not be
/// verified (no replay of a draw, other subresource, refused).
pub(crate) static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const VERIFIED: usize = 0;
const SAME: usize = 1;
const DIFFERED: usize = 2;
const BUILT: usize = 3;
const NOT_VERIFIABLE: usize = 4;

/// A pass being drawn twice more.
pub(crate) struct Verify {
    pub(crate) view: usize,
    record: crate::descriptor::RtvRecord,
    planes: Planes,
    start: Start,
    candidates: HashSet<u64>,
    kept: Option<Kept>,
    restoring: bool,
    built: HashSet<u64>,
    broken: bool,
}

impl Verify {
    /// The title cleared depth view `record` (its key `view`) wholly to
    /// `start` with `flags`, `depth`, `stencil` on `list`: the pass that
    /// follows is verified, if it can be.
    pub(crate) fn begin(
        list: &HostList,
        view: usize,
        record: &crate::descriptor::RtvRecord,
        start: Start,
        (flags, depth, stencil): (u32, f32, u8),
    ) -> Option<Verify> {
        let refused = || {
            COUNTS[NOT_VERIFIABLE].fetch_add(1, Ordering::Relaxed);
            None
        };
        let texture = crate::resource::host_resource(record.resource)?;
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let dsv = record.depth_desc();
        let first_subresource = dsv.as_ref().is_none_or(|d| {
            d.ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2D && unsafe { d.Anonymous.Texture2D.MipSlice } == 0
        });
        if !first_subresource || desc.SampleDesc.Count != 1 || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            return refused();
        }
        let (mut planes, candidates, kept) = views(|v| {
            let m = v.entry(view).or_default();
            if m.differed {
                return None;
            }
            let fits = m.planes.as_ref().is_none_or(|p| {
                p.desc.Width == desc.Width && p.desc.Height == desc.Height && p.desc.Format == desc.Format
            });
            if !fits {
                m.planes = None;
                m.kept = None;
            }
            let planes = match m.planes.take() {
                Some(p) => p,
                None => Planes::of(&desc)?,
            };
            Some((planes, m.before.clone(), m.kept.clone().filter(|k| k.start == start)))
        })?;
        let host = crate::host::host()?;
        planes.build.to(list, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        let handle = host.dsv(&planes.build.texture, dsv.as_ref());
        // SAFETY: an open list, a fresh view of a plane of ours.
        unsafe {
            list.list.ClearDepthStencilView(handle, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, None);
        }
        let restoring = kept.is_some();
        if restoring {
            planes.kept.to(list, D3D12_RESOURCE_STATE_COPY_SOURCE);
            planes.restored.to(list, D3D12_RESOURCE_STATE_COPY_DEST);
            // SAFETY: an open list; two planes of one description.
            unsafe { list.list.CopyResource(&planes.restored.texture, &planes.kept.texture) };
            planes.restored.to(list, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        }
        Some(Verify { view, record: *record, planes, start, candidates, kept, restoring, built: HashSet::new(), broken: false })
    }

    /// A draw with `key` and `class` was recorded into the title's view;
    /// `replay` records it again. Whether it drew into a plane of ours (the
    /// caller sets the title's targets again).
    pub(crate) fn draw(&mut self, list: &HostList, key: u64, class: Class, unknown: bool, replay: Option<Replay>) -> bool {
        match class {
            Class::Neutral => return false,
            Class::No(_) => {
                self.broken = true;
                return false;
            }
            Class::Write(_) => {}
        }
        let Some(replay) = replay else {
            self.broken = true;
            return false;
        };
        let Some(host) = crate::host::host() else {
            self.broken = true;
            return false;
        };
        let dsv = self.record.depth_desc();
        let mut drew = false;
        let mut again = |plane: &Plane| {
            let handle = host.dsv(&plane.texture, dsv.as_ref());
            // SAFETY: an open list with the draw's state set; a fresh view of
            // a plane of ours in DEPTH_WRITE.
            unsafe {
                list.list.OMSetRenderTargets(0, None, false, Some(&handle));
                match replay {
                    Replay::Draw(v, i, f, fi) => list.list.DrawInstanced(v, i, f, fi),
                    Replay::Indexed(n, i, f, b, fi) => list.list.DrawIndexedInstanced(n, i, f, b, fi),
                    Replay::Mesh(x) => list.list7.DispatchMesh(x, 1, 1),
                }
            }
            drew = true;
        };
        if !unknown && self.candidates.contains(&key) {
            again(&self.planes.build);
            self.built.insert(key);
        }
        if self.restoring && !self.kept.as_ref().is_some_and(|k| !unknown && k.statics.contains(&key)) {
            again(&self.planes.restored);
        }
        drew
    }

    /// The pass ended (`pass`: as the census has it; none if it has
    /// nothing): compare, keep `build`, and give the planes back.
    pub(crate) fn end(mut self, list: Option<&HostList>, pass: Option<&Pass>) {
        let view = self.view;
        let (Some(list), Some(pass)) = (list, pass) else {
            views(|v| {
                let m = v.entry(view).or_default();
                m.planes = Some(self.planes);
                m.kept = None;
            });
            return;
        };
        let usable = !self.broken && pass.start == self.start && pass.qualifies().is_ok();
        if usable
            && self.restoring
            && matches!(decide(self.kept.as_ref(), pass), Decision::Reuse { .. })
            && let Some(texture) = crate::resource::host_resource(self.record.resource)
        {
            self.planes.restored.to(list, D3D12_RESOURCE_STATE_COPY_SOURCE);
            compare_later(list, view, texture, &self.planes.restored.texture, &self.planes.desc);
        }
        let mut kept = None;
        if usable {
            let s = statics(&self.candidates, pass);
            // The plane holds the draws it was given: those must be the
            // statics (the candidates the pass drew whose class wrote).
            if !s.is_empty() && s == self.built {
                std::mem::swap(&mut self.planes.build, &mut self.planes.kept);
                kept = pass.qualifies().ok().map(|op| Kept { start: self.start, op, statics: s });
                COUNTS[BUILT].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            COUNTS[NOT_VERIFIABLE].fetch_add(1, Ordering::Relaxed);
        }
        let before = pass.keys();
        views(|v| {
            let m = v.entry(view).or_default();
            m.planes = Some(self.planes);
            m.before = before;
            m.kept = kept;
        });
    }
}

/// Two read-back buffers of one plane's bytes, compared once `ordinal`'s
/// submission has run.
struct Compare {
    list: u64,
    ordinal: Option<u64>,
    view: usize,
    title: ID3D12Resource,
    ours: ID3D12Resource,
    rows: u32,
    row: u64,
    pitch: u64,
    /// The bits of a texel that are depth (D24: the low 24 of 32).
    mask: u32,
    texel: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Compare {}

static PENDING: Mutex<Vec<Compare>> = Mutex::new(Vec::new());

fn pending() -> std::sync::MutexGuard<'static, Vec<Compare>> {
    PENDING.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn compare_later(list: &HostList, view: usize, title: &ID3D12Resource, ours: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) {
    let (texel, mask) = match desc.Format {
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => (2, 0xffff),
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => (4, 0x00ff_ffff),
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => {
            (4, u32::MAX)
        }
        _ => {
            COUNTS[NOT_VERIFIABLE].fetch_add(1, Ordering::Relaxed);
            return;
        }
    };
    let Some(host) = crate::host::host() else { return };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row, mut total) = (0u32, 0u64, 0u64);
    // SAFETY: a texture description; one subresource (plane 0).
    unsafe {
        host.device.GetCopyableFootprints(desc, 0, 1, 0, Some(&raw mut fp), Some(&raw mut rows), Some(&raw mut row), Some(&raw mut total));
    };
    let buffer = || {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made) }
            .ok()?;
        made
    };
    let (Some(a), Some(b)) = (buffer(), buffer()) else { return };
    let copy = |into: &ID3D12Resource, from: &ID3D12Resource| {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointers the locations do not release.
            pResource: unsafe { std::mem::transmute_copy(into) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(from) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the source in a copy source layout or state.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &src, None) };
    };
    // The title's texture: from the depth write layout its pass left it in
    // and back.
    const DEPTH_WRITE: u32 = 0x10;
    let moved = crate::barriers::read_first(title, DEPTH_WRITE, true);
    if let Some([read, _]) = &moved {
        crate::barriers::record_textures(&list.list, std::slice::from_ref(read));
    }
    copy(&a, title);
    if let Some([_, back]) = &moved {
        crate::barriers::record_textures(&list.list, std::slice::from_ref(back));
    }
    copy(&b, ours);
    list.keep(&a);
    list.keep(&b);
    pending().push(Compare {
        list: list.id(),
        ordinal: None,
        view,
        title: a,
        ours: b,
        rows,
        row,
        pitch: u64::from(fp.Footprint.RowPitch),
        mask,
        texel,
    });
}

/// `list` goes to the card in the submission started last
/// (`crate::host::started`).
pub(crate) fn submitted(list: &HostList) {
    let id = list.id();
    let ordinal = crate::host::started();
    for c in pending().iter_mut().filter(|c| c.list == id && c.ordinal.is_none()) {
        c.ordinal = Some(ordinal);
    }
}

/// Compares what has run; logs each difference and stops verifying (and
/// reusing) that view.
pub(crate) fn poll() {
    let finished = crate::host::finished();
    let ready: Vec<Compare> = {
        let mut p = pending();
        let (ready, wait): (Vec<Compare>, Vec<Compare>) =
            p.drain(..).partition(|c| c.ordinal.is_some_and(|o| o <= finished));
        *p = wait;
        ready
    };
    for c in ready {
        let differing = differing(&c);
        COUNTS[VERIFIED].fetch_add(1, Ordering::Relaxed);
        match differing {
            Some(0) => {
                COUNTS[SAME].fetch_add(1, Ordering::Relaxed);
            }
            Some(n) => {
                COUNTS[DIFFERED].fetch_add(1, Ordering::Relaxed);
                tracing::warn!(view = format_args!("{:#x}", c.view), texels = n, "depth reuse verify: the restore path's depth differs");
                views(|v| v.entry(c.view).or_default().differed = true);
            }
            None => {
                COUNTS[NOT_VERIFIABLE].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn differing(c: &Compare) -> Option<u64> {
    let map = |b: &ID3D12Resource| {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours whose copy has run.
        unsafe { b.Map(0, None, Some(&mut data)) }.ok()?;
        (!data.is_null()).then_some(data.cast::<u8>().cast_const())
    };
    let (a, b) = (map(&c.title)?, map(&c.ours)?);
    let mut n = 0u64;
    for y in 0..u64::from(c.rows) {
        // SAFETY: rows of `row` bytes `pitch` apart inside both buffers.
        let (ra, rb) = unsafe {
            (
                std::slice::from_raw_parts(a.add((y * c.pitch) as usize), c.row as usize),
                std::slice::from_raw_parts(b.add((y * c.pitch) as usize), c.row as usize),
            )
        };
        if ra == rb {
            continue;
        }
        let t = c.texel as usize;
        for (x, y) in ra.chunks_exact(t).zip(rb.chunks_exact(t)) {
            let word = |s: &[u8]| s.iter().rev().fold(0u32, |w, &b| w << 8 | u32::from(b));
            n += u64::from(word(x) & c.mask != word(y) & c.mask);
        }
    }
    // SAFETY: mapped above.
    unsafe {
        c.title.Unmap(0, None);
        c.ours.Unmap(0, None);
    }
    Some(n)
}

/// The frame line's verify part.
pub(crate) fn line() -> String {
    let c = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    format!(
        "verified {} (same {}, differed {}), kept planes built {}, not verifiable {}, compares waiting {}",
        c(VERIFIED),
        c(SAME),
        c(DIFFERED),
        c(BUILT),
        c(NOT_VERIFIABLE),
        pending().len()
    )
}
