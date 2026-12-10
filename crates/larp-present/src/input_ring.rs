//! Frame generation's input ring on `larp-rhi`: a port of `larp-gpu`
//! `dlssfg`'s `InputRing` / `input_copies` / the copies in `dispatched`.
//! Eight slots of depth and motion-vector copies, so frame N+1's copy never
//! overwrites frame N's tagged buffers while DLSS-G or MVFG still reads them.
//!
//! Vulkan's non-blocking DLSS-G present (`eBlockNoClientQueues`, V3) adds
//! one rule: a slot may be rewritten only after a GPU wait on Streamline's
//! `inputsProcessingCompletionFence` at the value V3 read after the present
//! that tagged it. V3 hands that wait to the slot ([`InputCopies::reuse_after`]),
//! and the submit that records the next copy into the slot waits on
//! [`InputCopies::reuse_wait`]. On D3D12 nothing is set and nothing waits.
//!
//! `pick_ring_slot` is `larp-gpu/src/dlssfg.rs`'s own text (checked by a test).

use std::sync::{Arc, Mutex};

use anyhow::Result;
use larp_rhi::*;

/// Multi-frame ring of depth/MV copies (8 slots > 5 Streamline-kept presents +
/// pending/submitted frames).
pub const INPUT_RING_SLOTS: usize = 8;

/// One slot: our copies of a frame's depth and motion vectors.
pub struct InputCopies<D: Device> {
    pub depth: D::Texture,
    pub vectors: D::Texture,
    made_for: [(u32, u32, Format); 2],
    reuse: Mutex<Option<(Arc<D::Timeline>, u64)>>,
}

impl<D: Device> InputCopies<D> {
    /// The slot may next be written only after `timeline` reaches `value`.
    pub fn reuse_after(&self, timeline: Arc<D::Timeline>, value: u64) {
        *self.reuse.lock().unwrap_or_else(|e| e.into_inner()) = Some((timeline, value));
    }

    /// Whether the slot was made for textures like these (`made_for`).
    pub fn fits(&self, depth: &TextureDesc, vectors: &TextureDesc) -> bool {
        self.made_for == [key(depth), key(vectors)]
    }

    /// What the submit writing this slot must wait on, if anything.
    pub fn reuse_wait(&self) -> Option<(Arc<D::Timeline>, u64)> {
        self.reuse.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

pub struct InputRing<D: Device> {
    made_for: [(u32, u32, Format); 2],
    slots: Vec<Arc<InputCopies<D>>>,
    next: usize,
}

fn pick_ring_slot(strong_counts: &[usize], next: &mut usize) -> usize {
    let len = strong_counts.len();
    debug_assert!(len > 0);
    let start = *next % len;
    for offset in 0..len {
        let idx = (start + offset) % len;
        if strong_counts[idx] <= 1 {
            *next = (idx + 1) % len;
            return idx;
        }
    }
    *next = (start + 1) % len;
    start
}

fn key(d: &TextureDesc) -> (u32, u32, Format) {
    (d.width, d.height, d.format)
}

impl<D: Device> InputRing<D> {
    /// `input_copies`: a free slot of the ring if it fits the title's two
    /// textures, else a new ring for them (its first slot). A slot is free
    /// when no one else holds it (its `Arc`).
    pub fn copies(ring: &mut Option<Self>, dev: &D, list: &mut D::List, depth: &TextureDesc, vectors: &TextureDesc) -> Result<Arc<InputCopies<D>>> {
        let k = [key(depth), key(vectors)];
        if let Some(r) = ring.as_mut().filter(|r| r.made_for == k && !r.slots.is_empty()) {
            let counts: Vec<usize> = r.slots.iter().map(Arc::strong_count).collect();
            let pick = pick_ring_slot(&counts, &mut r.next);
            return Ok(r.slots[pick].clone());
        }
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the feature.
        let like = |d: &TextureDesc| TextureDesc { mips: 1, usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST, ..*d };
        let mut slots = Vec::with_capacity(INPUT_RING_SLOTS);
        for _ in 0..INPUT_RING_SLOTS {
            let d = dev.create_texture(&like(depth), larp_rhi::Placement::Committed)?;
            let v = dev.create_texture(&like(vectors), larp_rhi::Placement::Committed)?;
            for t in [&d, &v] {
                list.barriers(&[], &[], &[crate::planes::whole::<D>(t, Layout::Undefined, Layout::ShaderResource)]);
            }
            slots.push(Arc::new(InputCopies { depth: d, vectors: v, made_for: k, reuse: Mutex::new(None) }));
        }
        let first = slots[0].clone();
        *ring = Some(InputRing { made_for: k, slots, next: 1 % INPUT_RING_SLOTS });
        Ok(first)
    }

    /// The copies `dispatched` records: the title's depth and vectors (in a
    /// layout a copy may read, `from`) into the slot, which rests in
    /// `ShaderResource` before and after.
    #[allow(clippy::too_many_arguments)]
    pub fn record_copy(
        list: &mut D::List,
        copies: &InputCopies<D>,
        depth: &D::Texture,
        depth_desc: &TextureDesc,
        vectors: &D::Texture,
        vectors_desc: &TextureDesc,
        from: Layout,
    ) {
        let bar = |t, a, b| crate::planes::whole::<D>(t, a, b);
        list.barriers(
            &[],
            &[],
            &[
                bar(&copies.depth, Layout::ShaderResource, Layout::CopyDest),
                bar(&copies.vectors, Layout::ShaderResource, Layout::CopyDest),
                bar(depth, from, Layout::CopySource),
                bar(vectors, from, Layout::CopySource),
            ],
        );
        let d = TexRegion::whole(depth_desc, 0, 0);
        let v = TexRegion::whole(vectors_desc, 0, 0);
        list.copy_texture(depth, d, &copies.depth, d);
        list.copy_texture(vectors, v, &copies.vectors, v);
        list.barriers(
            &[],
            &[],
            &[
                bar(&copies.depth, Layout::CopyDest, Layout::ShaderResource),
                bar(&copies.vectors, Layout::CopyDest, Layout::ShaderResource),
                bar(depth, Layout::CopySource, from),
                bar(vectors, Layout::CopySource, from),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_ring_slot_is_larp_gpus() {
        let gpu = include_str!("../../larp-gpu/src/dlssfg.rs");
        let ours = include_str!("input_ring.rs");
        let item = |t: &str| {
            let at = t.find("fn pick_ring_slot(").expect("pick_ring_slot");
            let end = t[at..].find("\n}\n").expect("end") + at;
            t[at..end].to_owned()
        };
        assert_eq!(item(ours), item(gpu));
        assert!(gpu.contains("const INPUT_RING_SLOTS: usize = 8;"));
    }

    #[test]
    fn input_ring_skips_held_slots_before_wrapping() {
        let mut next = 0;
        let counts = [2, 2, 1, 2, 1, 1];
        assert_eq!(pick_ring_slot(&counts, &mut next), 2);
        assert_eq!(next, 3);
        assert_eq!(pick_ring_slot(&counts, &mut next), 4);
        assert_eq!(next, 5);
        let all_held = [2, 2, 2, 2, 2, 2];
        assert_eq!(pick_ring_slot(&all_held, &mut next), 5);
        assert_eq!(next, 0);
    }
}
