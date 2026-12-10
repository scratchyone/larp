//! A NIR-style mid-level IR for translated console shaders: typed vector
//! SSA values, `dx.op` intrinsics as an enum, recovered idioms, and control
//! flow as structured regions. It lifts the lowering's exact per-lane form of
//! a GFX10 program (through `larp-shader`'s `midir` bridge), optimizes it,
//! and lowers it to DXIL (back through the bridge) and to SPIR-V.

pub use larp_shader::emit::midir_bridge as bridge;

pub mod dump;
pub mod dxil;
pub mod idiom;
pub mod ir;
pub mod lift;
pub mod linear;
pub mod live;
pub mod passes;
pub mod spirv;
pub mod structurize;
#[cfg(test)]
mod tests;
pub mod vector;

use bridge::Bridge;

/// What the pipeline did to one program.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub structure: structurize::Report,
    pub passes: passes::Stats,
    pub vector: vector::Stats,
    pub idioms: idiom::Found,
    /// The optimized tree before vector recovery, and after it (for SPIR-V).
    pub scalar: Option<ir::Func>,
    pub vector_tree: Option<ir::Func>,
}

/// Which passes run (`LARP_MIDIR_PASSES`: `fold,number,dead,remat,sink,vector`).
/// By default all but `sink`: on one corpus program (`20ed134d`) sinking
/// changes the value a lane read gets in one of 12 interpreter runs, not yet
/// understood, for no measurable pressure gain (-0.2%).
pub fn enabled(name: &str) -> bool {
    match std::env::var("LARP_MIDIR_PASSES") {
        Ok(v) => v.split(',').any(|x| x.trim() == name || x.trim() == "all"),
        Err(_) => name != "sink",
    }
}

/// How the clean-up trades instructions for registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// No rematerialization: fewest instructions.
    Size,
    /// Rematerialize cheap values next to their uses: fewer values live at once.
    Pressure,
    /// Both, and keep `Pressure` only where it lowers the peak by at least
    /// 3% of the registers for at most 6% more instructions.
    Auto,
}

/// Registers [`pressure_pass`] as larp-shader's `midir-pressure` step, which
/// runs on compute programs when `LARP_OPT_MIDIR_PRESSURE=1`.
pub fn install() {
    bridge::register_pressure(pressure_pass);
}

/// [`Mode::Pressure`] over a cleaned-up module. A program the pipeline
/// refuses, or that panics in it, keeps the code it came with.
pub fn pressure_pass(b: &mut Bridge<'_>) -> bool {
    let orig = code(b);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(b, Mode::Pressure))) {
        Ok(Ok(_)) => true,
        _ => {
            b.replace_code(orig.0, orig.1);
            false
        }
    }
}

/// The code of the module behind `bridge`, to put back.
fn code(b: &Bridge<'_>) -> (Vec<bridge::InstDef>, Vec<bridge::BlockDef>) {
    let s = b.snapshot();
    (s.insts, s.blocks)
}

/// [`roundtrip`] in a [`Mode`]; for `Auto`, which one it kept.
pub fn run(bridge: &mut Bridge<'_>, mode: Mode) -> Result<(Outcome, Mode), String> {
    match mode {
        Mode::Size | Mode::Pressure => Ok((roundtrip(bridge, mode == Mode::Pressure)?, mode)),
        Mode::Auto => {
            let orig = code(bridge);
            let size = roundtrip(bridge, false)?;
            let (si, sp) = (bridge.reached_insts(), live::peak(&bridge.snapshot()).1);
            let small = code(bridge);
            bridge.replace_code(orig.0, orig.1);
            let press = roundtrip(bridge, true)?;
            let (pi, pp) = (bridge.reached_insts(), live::peak(&bridge.snapshot()).1);
            if pp * 100 <= sp * 97 && pi * 100 <= si * 106 {
                Ok((press, Mode::Pressure))
            } else {
                bridge.replace_code(small.0, small.1);
                Ok((size, Mode::Size))
            }
        }
    }
}

/// Lifts the module behind `bridge`, structures it, and lowers it back.
pub fn roundtrip(bridge: &mut Bridge<'_>, pressure: bool) -> Result<Outcome, String> {
    let (mut f, cfg) = lift::lift(bridge.snapshot());
    let structure = structurize::structurize(&mut f, &cfg)?;
    let mut st = passes::Stats::default();
    if enabled("fold") {
        passes::fold(&mut f, &mut st);
    }
    if enabled("number") {
        passes::number(&mut f, &mut st);
        passes::fold(&mut f, &mut st);
    }
    if enabled("dead") {
        passes::dead(&mut f, &mut st);
    }
    if pressure && enabled("remat") {
        passes::remat(&mut f, &mut st);
    }
    if enabled("sink") {
        passes::sink(&mut f, &mut st);
    }
    if std::env::var_os("MIDIR_TREE").is_some() {
        let _ = std::fs::write(format!("tree-{}.txt", if pressure { "pressure" } else { "size" }), dump::tree(&f));
    }
    let idioms = idiom::find(&f);
    let scalar = f.clone();
    let vstats = if enabled("vector") { vector::vectorize(&mut f) } else { vector::Stats::default() };
    let mut d = f.clone();
    vector::scalarize(&mut d);
    dxil::lower(&mut d, bridge)?;
    Ok(Outcome { structure, passes: st, vector: vstats, idioms, scalar: Some(scalar), vector_tree: Some(f) })
}
