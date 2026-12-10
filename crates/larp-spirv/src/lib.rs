//! SPIR-V 1.6 for console compute programs, through Vulkan's buffer device
//! addresses: an opt-in prototype, a crate of its own so that nothing of
//! `larp-shader` changes (its DXIL output and the key of every kept
//! translation stay as they are). It reads `larp-shader`'s public IR.
//!
//! Stage 1 of `docs/vulkan-unified-memory-rfc.md`: the same lane form the
//! DXIL lowering starts from (`larp_shader::structure`), emitted as one
//! `GLCompute` entry point in which title memory is addressed by pointer
//! (`PhysicalStorageBuffer64`): an access is the title address the program
//! computed, plus one push-constant offset, cast and loaded, in place of the
//! DXIL path's descriptor analysis or 64 KiB page-directory walk
//! (`larp-shader` `emit/lower.rs` `memory`). A console wave of 32 is a host
//! subgroup of 32, so lane operations are subgroup operations; packed and
//! mixed f16 arithmetic uses native `OpTypeFloat 16`.
//!
//! The IR is built as `larp_shader::ir::build` builds it for the host the
//! process says it is (`larp_shader::emit::set_host_max_wave`): set 32 lanes
//! first, as a Vulkan host running console waves in subgroups of 32 is.
//!
//! The pipeline that runs a module needs: Vulkan 1.3 (SPIR-V 1.6),
//! `bufferDeviceAddress`, `shaderFloat16`, `shaderInt64`, subgroup
//! basic/vote/ballot/shuffle in compute, and the stage created with
//! `requiredSubgroupSize` 32 and `REQUIRE_FULL_SUBGROUPS`. Its push
//! constants are `va_base` (u64, offset 0: device address minus title
//! address), the title addresses of the view heap (offset 8) and the sampler
//! heap (16), the title address of the program's code (24, what
//! `s_getpc_b64` reads), then the program's user SGPRs, one u32 each from
//! offset 32.
//! Image instructions read descriptor set 0 (`compute/image.rs`), runtime
//! arrays indexed by heap slot.
//!
//! What it does not translate yet, each refused with its reason: wave64
//! programs, 1D, multisampled and image atomics, descriptors the program builds
//! in registers (static samplers), 16-bit (d16/a16) image and typed accesses,
//! scratch, GDS, and the instructions no listed
//! case covers.

mod builder;
mod compute;
mod opt;
#[cfg(test)]
mod tests;

use larp_shader::ShaderError;
use larp_shader::native::{HwStage, NativeProgram};
use larp_shader::{Container, FourCC};

/// Counts for one translated program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    /// Machine instructions lowered.
    pub gfx10_insts: usize,
    /// Instructions of the entry point's function, labels and variables included.
    pub spirv_function_insts: usize,
    /// Loads, stores and atomics through a title-memory pointer.
    pub direct_accesses: usize,
    /// LDS accesses.
    pub lds_accesses: usize,
    /// Subgroup operations (lane reads, ballots, votes).
    pub subgroup_ops: usize,
    /// Operations on native f16 values.
    pub native_f16: usize,
    pub blocks: usize,
    pub loops: usize,
    /// Values that cross blocks, kept in function variables.
    pub crossing_values: usize,
    /// Writes of the float mode (MODE rounding and denormal fields), each checked to keep
    /// the mode the entry point declares.
    pub mode_writes: usize,
    /// Typed buffer accesses (format decoded at run time).
    pub typed_accesses: usize,
    /// Of those, the ones whose format is known when translated (lowered for it alone).
    pub typed_static: usize,
    /// Image instructions (descriptor arrays indexed by heap slot).
    pub image_ops: usize,
    /// Instructions lowered approximately (`v_div_scale`/`v_div_fixup` as one
    /// host division, `v_cvt_pkrtz` rounding to nearest).
    pub approximations: usize,
}

/// A translated compute program.
#[derive(Debug, Clone)]
pub struct Spirv {
    /// The module's words.
    pub words: Vec<u32>,
    /// `numthreads`.
    pub local_size: [u32; 3],
    /// User SGPRs in the push constants (after `va_base`).
    pub user_sgprs: u8,
    /// Samplers the program builds from constants (S# words), for the host to make into
    /// set 0 binding 11 in this order.
    pub static_samplers: Vec<[u32; 4]>,
    pub stats: Stats,
}

impl Spirv {
    pub fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// The console's float mode as entry-point float controls (`SPV_KHR_float_controls`, core
/// since SPIR-V 1.4): f32 denormals flushed, f16 denormals kept, rounding to nearest even.
/// Each needs the device's `VkPhysicalDeviceFloatControlsProperties` member of the same name;
/// all are on by default. With one off, that behaviour is the device's default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub shader_denorm_flush_to_zero_float32: bool,
    pub shader_denorm_preserve_float16: bool,
    pub shader_rounding_mode_rte_float32: bool,
    pub shader_rounding_mode_rte_float16: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            shader_denorm_flush_to_zero_float32: true,
            shader_denorm_preserve_float16: true,
            shader_rounding_mode_rte_float32: true,
            shader_rounding_mode_rte_float16: true,
        }
    }
}

static SCAFFOLD_MODEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Byte offset in the push constants of the scaffolding model's six table addresses
/// ([`set_scaffold_model`]): view lists, view records, view shifts, page directory, page
/// copies, faults.
pub const MODEL_PUSH_OFFSET: u32 = 128;

/// A measurement model, off by default (process-wide, read when a program is translated):
/// put back in front of every descriptor and raw title-memory access the lookups the DXIL
/// path makes (a table's list entry, its in-heap decode, the view record and its shift; the
/// 64 KiB page directory entry, the missing-page fault note, the page's copy), as dependent
/// loads through six tables whose addresses follow the user SGPRs at
/// [`MODEL_PUSH_OFFSET`]. The program reads the same bytes when the tables map every slot and
/// page to itself (identity lists, records holding the title's own descriptors, zero shifts,
/// a directory of every page to copy 0 at its own offset and copy 0 at title address 0).
/// For measuring on one compiler what the direct path removes; never for running the title.
pub fn set_scaffold_model(on: bool) {
    SCAFFOLD_MODEL.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn scaffold_model() -> bool {
    SCAFFOLD_MODEL.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`compute_program`] of the compute program in a console shader container.
pub fn compute(container: &[u8]) -> Result<Spirv, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = larp_shader::native_programs(dxil.data)?
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a compute program",
        })?;
    compute_program(&native)
}

/// The SPIR-V of a compute program, as the hardware runs its code (no
/// per-program rules, no spilled user-data rewrite: a spilled table is
/// memory like any other).
pub fn compute_program(native: &NativeProgram) -> Result<Spirv, ShaderError> {
    compute_program_with(native, &Options::default())
}

/// [`compute_program`] with the float controls `options` allows.
pub fn compute_program_with(
    native: &NativeProgram,
    options: &Options,
) -> Result<Spirv, ShaderError> {
    let larp_shader::native::StageIo::Cs(cs) = &native.io else {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a program that is not compute",
        });
    };
    let p = larp_shader::ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = larp_shader::structure::without_live_quads(|| larp_shader::structure::structure(&p))?;
    let unsupported =
        |(offset, what): (usize, &'static str)| ShaderError::Unsupported { offset, what };
    let e = compute::Emit::new(native, &p, &st).map_err(|w| unsupported((0, w)))?;
    let (words, stats, static_samplers) = e.run(options).map_err(unsupported)?;
    Ok(Spirv {
        words,
        local_size: cs.threads,
        user_sgprs: cs.user_sgprs(),
        static_samplers,
        stats,
    })
}
