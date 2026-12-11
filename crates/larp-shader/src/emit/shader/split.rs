//! The split of a mesh program as [`Shader::finish`] finishes it
//! (`super::super::mesh_split`). Outside every kept translation's key:
//! `shader.rs` reaches this file only through its key-neutral regions
//! (`crate::strip_key_neutral`), each of which does nothing while no split
//! is wanted.

use std::cell::{Cell, RefCell};

use super::super::bitcode::opt::{SPLIT_INDEX_SLOT, SPLIT_INDEX_SPACE};
use super::{ROOT_CBV_SPACE, Shader, SigElement, flags};

/// A mesh program's vertex and index programs (`super::super::mesh_split`).
pub(crate) struct SplitStages {
    pub vs: Vec<u8>,
    pub cs: Vec<u8>,
    pub lanes: u32,
    pub max_prims: u32,
}

/// What [`splitting`] gives for each mesh program finished: its position
/// class and its split.
pub(crate) type Finished = (Option<[u8; 32]>, Result<SplitStages, &'static str>);

thread_local! {
    /// While set, every mesh program finished on this thread is also split.
    static SPLIT_WANTED: Cell<bool> = const { Cell::new(false) };
    /// While set, the program being finished is a split stage: it keeps every
    /// float operation's own rounding, as the mesh program it comes from.
    static EXACT_FP: Cell<bool> = const { Cell::new(false) };
    /// Each mesh program finished while a split is wanted, in order.
    static SPLIT_OUT: RefCell<Vec<Finished>> = const { RefCell::new(Vec::new()) };
}

const _: () = assert!(SPLIT_INDEX_SPACE == ROOT_CBV_SPACE);

/// Runs `f` with every mesh program finished on this thread split too:
/// `f`'s result, and each mesh program finished, in order.
pub(crate) fn splitting<T>(f: impl FnOnce() -> T) -> (T, Vec<Finished>) {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SPLIT_WANTED.with(|w| w.set(self.0));
        }
    }
    let _reset = Reset(SPLIT_WANTED.with(|w| w.replace(true)));
    let before = SPLIT_OUT.with(|o| o.borrow().len());
    let r = f();
    let out = SPLIT_OUT.with(|o| o.borrow_mut().split_off(before));
    (r, out)
}

/// Whether the program being finished is a split stage (see [`EXACT_FP`]).
pub(super) fn exact_fp() -> bool {
    EXACT_FP.with(Cell::get)
}

/// At the start of [`Shader::finish`]: when a split is wanted and `s` is a
/// mesh program, records its position class and its split.
pub(super) fn note_finish(s: &Shader) {
    if s.mesh.is_none() || !SPLIT_WANTED.with(Cell::get) {
        return;
    }
    let ids: Vec<u32> = (0..s.outputs.len() as u32)
        .filter(|&k| matches!(s.outputs[k as usize].kind, 3 | 6 | 7) || s.outputs[k as usize].name.starts_with("SV_Depth"))
        .collect();
    let class = s.m.position_class(&ids);
    let split = split_stages(s);
    SPLIT_OUT.with(|o| o.borrow_mut().push((class, split)));
}

/// [`Shader::finish`] of a split stage.
fn finish_exact(s: Shader) -> Vec<u8> {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            EXACT_FP.with(|w| w.set(self.0));
        }
    }
    let _reset = Reset(EXACT_FP.with(|w| w.replace(true)));
    s.finish()
}

/// The vertex and index programs of the mesh program `s`, or why it does
/// not split. A program refused as lowered is tried again as cleaned up
/// (as [`Shader::finish`] cleans a mesh program up): what the clean-up
/// proves, such as a waterfall loop over an index every thread has alike
/// going round once, then holds for the split too.
fn split_stages(s: &Shader) -> Result<SplitStages, &'static str> {
    let first = split_of(s);
    if first.is_ok() {
        return first;
    }
    let mut cleaned = s.clone();
    cleaned.m.preserve_fp_contraction = true;
    cleaned.m.is_compute = true;
    cleaned.m.is_mesh_or_pixel = true;
    cleaned.m.optimise(super::super::shader_opt() & super::super::bitcode::opt::MODULE);
    split_of(&cleaned).or(first)
}

fn split_of(s: &Shader) -> Result<SplitStages, &'static str> {
    let [lanes, y, z] = s.threads.ok_or("a mesh program without a group size")?;
    if y != 1 || z != 1 {
        return Err("a group of more than one row");
    }
    let mesh = s.mesh.ok_or("not a mesh program")?;
    if s.root_uavs.iter().any(|r| r.0 == SPLIT_INDEX_SLOT) {
        return Err("the mesh program uses the index buffer's root slot");
    }
    let inputs = super::super::pixel_inputs();
    if let Some(inputs) = &inputs {
        for i in inputs {
            // render target and viewport array indices, the primitive's id
            if matches!(i.kind, 4 | 5 | 10) {
                return Err("the pixel stage reads a primitive's system value");
            }
            if s.prims.iter().any(|p| p.index == i.index && p.name.eq_ignore_ascii_case(&i.name)) {
                return Err("the pixel stage reads a per-primitive output");
            }
        }
    }
    let mut base = s.clone();
    if let Some(inputs) = &inputs {
        base.cut_outputs(inputs);
    }
    let mut vs = base.clone();
    vs.m.mesh_vertex_program(lanes, if super::super::host_uses_wave32() { 32 } else { 64 })?;
    vs.mesh = None;
    vs.threads = None;
    vs.pixel = false;
    vs.prims.clear();
    vs.inputs = vec![SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }];
    vs.lds_dwords = 0;
    vs.wave_size = None;
    let mut cs = base;
    cs.m.mesh_index_program(lanes, mesh.max_primitives)?;
    cs.mesh = None;
    cs.inputs.clear();
    cs.outputs.clear();
    cs.prims.clear();
    // The index buffer: a root UAV, declared after the mesh program's own
    // (its handle is made by `mesh_index_program`).
    let h = cs.main;
    cs.root_uavs.push((SPLIT_INDEX_SLOT, h));
    cs.flags |= flags::RAW_BUFFERS;
    Ok(SplitStages {
        vs: finish_exact(vs),
        cs: finish_exact(cs),
        lanes,
        max_prims: mesh.max_primitives,
    })
}
