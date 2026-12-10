//! Memory instructions: scalar memory (SMEM), buffers (MUBUF/MTBUF), global/flat,
//! the local data share (DS), images (MIMG) and exports (EXP).
//!
//! Address computation, range checks, data-format conversion and operand
//! marshalling are exact; memory contents are uninterpreted (a write log over an
//! uninterpreted initial content, [`store::ByteMem`]), and so are the texture
//! unit's filtering and ray-intersection results ([`image`]).
//!
//! Every entry point is whole-wave and value-based: the caller (the wave
//! interpreter) fetches the operands an instruction names, passes their values
//! and the old values of its destination registers, and writes back the new
//! values returned. Nothing here reads or writes EXEC, SGPRs or VGPRs itself.
//!
//! Ordering: an instruction takes effect completely at issue, in program order, so
//! `s_waitcnt` has nothing to model. Within one instruction lanes take effect in
//! [`Policy::lane_order`] (the guide leaves same-address order open).

use crate::bv::Bv;

pub mod buffer;
pub mod ds;
pub mod export;
pub mod flat;
pub mod format;
pub mod image;
pub mod smem;
pub mod store;

pub use store::ByteMem;

/// Hardware choices the RDNA2 guide leaves open. [`Policy::RDNA2`] is the model's
/// claim; every field is a recorded assumption until measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    /// Order in which the lanes of one instruction reach memory.
    pub lane_order: LaneOrder,
    /// Alignment of global and DS accesses (SH_MEM_CONFIG alignment_mode, a driver
    /// setting).
    pub align: Align,
    /// Alignment of untyped buffer accesses. Measured (Leonida docs/buffer_bounds.md,
    /// gfx1036): a dword access at an address that is not a multiple of 4 is rounded.
    pub buffer_align: Align,
    /// Integer narrowing in format conversions (32-bit VGPR value to an 8/16-bit
    /// UINT/SINT field, and 32-bit fields read with d16).
    pub int_narrow: IntNarrow,
    /// The upper half of the last VGPR of a d16 format load of an odd number of
    /// components.
    pub d16_odd_hi: D16Odd,
    /// Range of LDS addresses that read and write (others read 0, writes dropped).
    pub lds_bound: LdsBound,
    /// Bounds of `s_buffer_load`, and what an out-of-range dword reads.
    pub smem_oob: SmemOob,
    /// MUBUF accesses through a V# whose format field is 0 (INVALID) act as an
    /// unbound resource (guide 8.1.4: the format is then not replaced by the
    /// opcode's implied format).
    pub invalid_format_unbound: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneOrder {
    Ascending,
    Descending,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    /// Byte-exact addresses (alignment_mode UNALIGNED, what Mesa and PAL set).
    Unaligned,
    /// Low address bits cleared to the smaller of the access size and 4
    /// (alignment_mode DWORD).
    Dword,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntNarrow {
    Clamp,
    Truncate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D16Odd {
    Keep,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdsBound {
    /// [0, lds_size): the workgroup's allocation (guide 10.4.3: M0 is not used by
    /// indexed DS operations).
    Size,
    /// [0, min(M0, lds_size)) (guide 9.6's wording).
    SizeAndM0,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmemOob {
    /// A dword at byte offset `o` is out of range when `o + 4 > limit` (measured), with `limit`
    /// = num_records when stride is 0, else num_records × stride; it reads 0.
    ZeroPastLimit,
    /// No range check.
    Unchecked,
}

impl Policy {
    pub const RDNA2: Policy = Policy {
        lane_order: LaneOrder::Ascending,
        align: Align::Unaligned,
        buffer_align: Align::Dword,
        int_narrow: IntNarrow::Clamp,
        d16_odd_hi: D16Odd::Keep,
        lds_bound: LdsBound::Size,
        smem_oob: SmemOob::ZeroPastLimit,
        invalid_format_unbound: true,
    };
}

impl Default for Policy {
    fn default() -> Self {
        Policy::RDNA2
    }
}

/// The wave-wide inputs every vector memory instruction reads.
#[derive(Debug, Clone)]
pub struct WaveIn<B: Bv> {
    /// 32 or 64.
    pub lanes: u32,
    /// `lanes` bits.
    pub exec: B,
    /// 32 bits.
    pub m0: B,
}

impl<B: Bv> WaveIn<B> {
    pub fn active(&self, lane: u32) -> B {
        self.exec.bit(lane)
    }
}

/// A memory space an [`Effect`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Space {
    Global,
    Lds,
    Image,
}

/// One lane's write, in program order: the per-lane effect log.
#[derive(Debug, Clone)]
pub struct Effect<B: Bv> {
    pub op: &'static str,
    pub lane: u32,
    pub space: Space,
    /// Whether the write happens (exec, range checks), 1 bit.
    pub en: B,
    /// Global/LDS: the byte address. Image: the texel key (resource base, mip,
    /// x, y, z/slice, sample).
    pub addr: Vec<B>,
    /// The bytes written (little-endian) or the raw texel.
    pub data: B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsupported(pub &'static str);

/// Everything memory instructions read and write.
#[derive(Debug, Clone)]
pub struct MemState<B: Bv> {
    /// Device memory: 64-bit byte addresses (buffers, global, SMEM).
    pub global: ByteMem<B>,
    /// The workgroup's LDS: 32-bit byte addresses.
    pub lds: ByteMem<B>,
    /// The workgroup's LDS allocation in bytes.
    pub lds_size: u32,
    pub images: image::TexelMem<B>,
    pub exports: Vec<export::Export<B>>,
    pub effects: Vec<Effect<B>>,
    pub policy: Policy,
}

pub const UF_GLOBAL: &str = "mem_global";
pub const UF_LDS: &str = "mem_lds";

impl<B: Bv> MemState<B> {
    pub fn new(lds_size: u32, policy: Policy) -> Self {
        MemState {
            global: ByteMem::new(UF_GLOBAL, 64),
            lds: ByteMem::new(UF_LDS, 32),
            lds_size,
            images: image::TexelMem::new(),
            exports: Vec::new(),
            effects: Vec::new(),
            policy,
        }
    }

    pub(crate) fn order(&self, lanes: u32) -> Vec<u32> {
        match self.policy.lane_order {
            LaneOrder::Ascending => (0..lanes).collect(),
            LaneOrder::Descending => (0..lanes).rev().collect(),
        }
    }

    pub(crate) fn align_buffer(&self, addr: &B, size: u32) -> B {
        Self::aligned(self.policy.buffer_align, addr, size)
    }

    pub(crate) fn align(&self, addr: &B, size: u32) -> B {
        Self::aligned(self.policy.align, addr, size)
    }

    fn aligned(a: Align, addr: &B, size: u32) -> B {
        match a {
            Align::Unaligned => addr.clone(),
            Align::Dword => {
                let a = size.min(4) as u128;
                addr.and(&addr.k(!(a - 1)))
            }
        }
    }

    pub(crate) fn write_global(&mut self, op: &'static str, lane: u32, en: &B, addr: &B, data: &B) {
        self.global.write(en, addr, data);
        self.effects.push(Effect {
            op,
            lane,
            space: Space::Global,
            en: en.clone(),
            addr: vec![addr.clone()],
            data: data.clone(),
        });
    }

    pub(crate) fn write_lds(&mut self, op: &'static str, lane: u32, en: &B, addr: &B, data: &B) {
        self.lds.write(en, addr, data);
        self.effects.push(Effect {
            op,
            lane,
            space: Space::Lds,
            en: en.clone(),
            addr: vec![addr.clone()],
            data: data.clone(),
        });
    }
}

/// How far an opcode's meaning is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Def {
    /// Addressing, range checks, conversions and marshalling exact; contents are
    /// the memory model's.
    Exact,
    /// Exact around the named uninterpreted results.
    Uf(&'static [&'static str]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Smem,
    Buffer,
    Tbuffer,
    Global,
    Ds,
    Image,
    Exp,
}

/// One memory opcode this module defines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemOp {
    pub name: &'static str,
    pub class: Class,
    pub def: Def,
}

/// Every memory opcode defined here.
pub fn ops() -> Vec<MemOp> {
    let mut v = Vec::new();
    let mut add = |names: Vec<String>, class: Class, def: fn(&str) -> Def| {
        for n in names {
            let n: &'static str = Box::leak(n.into_boxed_str());
            v.push(MemOp {
                name: n,
                class,
                def: def(n),
            });
        }
    };
    add(smem::names(), Class::Smem, |_| Def::Exact);
    add(buffer::names(false), Class::Buffer, buffer::def);
    add(buffer::names(true), Class::Tbuffer, buffer::def);
    add(flat::names(), Class::Global, |_| Def::Exact);
    add(ds::names(), Class::Ds, |_| Def::Exact);
    add(image::names(), Class::Image, image::def);
    add(vec!["exp".to_string()], Class::Exp, |_| Def::Exact);
    v
}

pub fn find(name: &str) -> Option<MemOp> {
    ops().into_iter().find(|o| o.name == name)
}

/// Read-modify-write atomic operations shared by buffer, global, image and DS
/// atomics (32- or 64-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Atomic {
    Swap,
    /// Memory takes `src` when it equals `cmp`.
    CmpSwap,
    Add,
    Sub,
    /// Subtract clamped at 0 (buffer/global_atomic_csub).
    Csub,
    /// Reverse subtract (DS only): data − mem.
    Rsub,
    Smin,
    Umin,
    Smax,
    Umax,
    And,
    Or,
    Xor,
    Inc,
    Dec,
}

impl Atomic {
    pub fn parse(s: &str) -> Option<Atomic> {
        Some(match s {
            "swap" | "wrxchg" => Atomic::Swap,
            "cmpswap" | "cmpst" => Atomic::CmpSwap,
            "add" => Atomic::Add,
            "sub" => Atomic::Sub,
            "csub" => Atomic::Csub,
            "rsub" => Atomic::Rsub,
            "smin" | "min_i" => Atomic::Smin,
            "umin" | "min_u" => Atomic::Umin,
            "smax" | "max_i" => Atomic::Smax,
            "umax" | "max_u" => Atomic::Umax,
            "and" => Atomic::And,
            "or" => Atomic::Or,
            "xor" => Atomic::Xor,
            "inc" => Atomic::Inc,
            "dec" => Atomic::Dec,
            _ => return None,
        })
    }

    /// The new memory value from the old one, the data operand and (CmpSwap) the
    /// compare value, per the guide's pseudocode.
    pub fn apply<B: Bv>(self, old: &B, data: &B, cmp: Option<&B>) -> B {
        match self {
            Atomic::Swap => data.clone(),
            Atomic::CmpSwap => B::ite(&old.eq(cmp.unwrap()), data, old),
            Atomic::Add => old.add(data),
            Atomic::Sub => old.sub(data),
            Atomic::Csub => B::ite(&old.ult(data), &old.zero_like(), &old.sub(data)),
            Atomic::Rsub => data.sub(old),
            Atomic::Smin => B::ite(&data.slt(old), data, old),
            Atomic::Umin => B::ite(&data.ult(old), data, old),
            Atomic::Smax => B::ite(&data.sgt(old), data, old),
            Atomic::Umax => B::ite(&data.ugt(old), data, old),
            Atomic::And => old.and(data),
            Atomic::Or => old.or(data),
            Atomic::Xor => old.xor(data),
            Atomic::Inc => B::ite(&old.uge(data), &old.zero_like(), &old.addi(1)),
            Atomic::Dec => B::ite(&old.is_zero().bor(&old.ugt(data)), data, &old.subi(1)),
        }
    }
}

/// Joins dwords (low first) into one value.
pub(crate) fn join<B: Bv>(d: &[B]) -> B {
    let mut v = d[0].clone();
    for x in &d[1..] {
        v = x.concat(&v);
    }
    v
}
