//! DXIL-origin attribution (feature `attrib`, measurement only).
//!
//! Every instruction the bitcode module makes is tagged with the console instruction
//! being lowered and the role its code plays there (core semantics or a kind of
//! scaffolding). When a module is written, the tags of the instructions it still holds
//! (what the clean-up left) are counted, so a census can read where the DXIL of a
//! translation came from. Without the feature every function here is a no-op and the
//! module carries no tags: the output is the same either way.

/// What an instruction's code is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Role {
    Core = 0,
    ExecGuard,
    OldValueMerge,
    Bitcast,
    LegacyMulGuard,
    F16Rounding,
    AddressCheck,
    Descriptor,
    TableRead,
    LanePairing,
    CrossLane,
    LoopLimit,
    Join,
    Io,
    Spill,
    Control,
    Other,
    ExactEmulation,
    FormatDecode,
}

pub const ROLES: [&str; 19] = [
    "core",
    "exec_guard",
    "old_value_merge",
    "bitcast",
    "legacy_mul_guard",
    "f16_rounding",
    "address_check",
    "descriptor_handle",
    "table_page_read",
    "lane_pairing_wave64",
    "cross_lane_emulation",
    "loop_limit",
    "join_phi",
    "io",
    "spill",
    "control",
    "other",
    "exact_semantics_emulation",
    "format_decode",
];

#[cfg(feature = "attrib")]
mod on {
    use super::Role;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    thread_local! {
        static OP: Cell<u32> = const { Cell::new(0) };
        static ROLE: Cell<u8> = const { Cell::new(0) };
        static NAMES: RefCell<(Vec<String>, HashMap<String, u32>)> = RefCell::new((vec!["<prologue>".into()], HashMap::new()));
        static LAST: RefCell<Vec<(u32, String, u32)>> = const { RefCell::new(Vec::new()) };
        static SLICE: Cell<[u64; 256]> = const { Cell::new([0; 256]) };
    }

    pub fn set_op(name: &str) {
        let id = NAMES.with(|n| {
            let mut n = n.borrow_mut();
            if let Some(&i) = n.1.get(name) {
                return i;
            }
            let i = n.0.len() as u32;
            n.0.push(name.to_owned());
            n.1.insert(name.to_owned(), i);
            i
        });
        OP.with(|o| o.set(id));
    }

    pub fn op_name(id: u32) -> String {
        NAMES.with(|n| n.borrow().0[id as usize].clone())
    }

    pub struct RoleGuard(u8);
    impl Drop for RoleGuard {
        fn drop(&mut self) {
            ROLE.with(|r| r.set(self.0));
        }
    }

    pub fn role(r: Role) -> RoleGuard {
        RoleGuard(ROLE.with(|c| c.replace(r as u8)))
    }

    /// The role, unless one is already set (an outer helper names the scaffolding).
    pub fn role_if_core(r: Role) -> RoleGuard {
        RoleGuard(ROLE.with(|c| {
            let prev = c.get();
            if prev == Role::Core as u8 {
                c.set(r as u8);
            }
            prev
        }))
    }

    /// An instruction made outside the tagging builders (the clean-up's own).
    pub const UNTAGGED: u32 = u32::MAX - 1;

    pub fn tag() -> u32 {
        (OP.with(Cell::get) << 8) | u32::from(ROLE.with(Cell::get))
    }

    pub fn reset() {
        OP.with(|o| o.set(0));
        ROLE.with(|r| r.set(0));
    }

    /// Counts per (tag, DXIL kind) of the module written last on this thread.
    pub fn record(counts: Vec<(u32, String, u32)>) {
        LAST.with(|l| *l.borrow_mut() = counts);
    }

    /// Instructions in the backward data slice of the invariant outputs (position, clip,
    /// cull, depth) of the module written last on this thread.
    /// Counted by role (index 255: made by the clean-up, untagged).
    pub fn record_slice(n: [u64; 256]) {
        SLICE.with(|c| c.set(n));
    }

    pub fn take_slice() -> [u64; 256] {
        SLICE.with(|c| c.replace([0; 256]))
    }

    pub fn take() -> Vec<(u32, String, u32)> {
        LAST.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
}

#[cfg(feature = "attrib")]
pub use on::*;

#[cfg(not(feature = "attrib"))]
mod off {
    use super::Role;
    pub struct RoleGuard;
    #[inline(always)]
    pub fn set_op(_: &str) {}
    #[inline(always)]
    pub fn role(_: Role) -> RoleGuard {
        RoleGuard
    }
    #[inline(always)]
    pub fn role_if_core(_: Role) -> RoleGuard {
        RoleGuard
    }
    #[inline(always)]
    pub fn reset() {}
}

#[cfg(not(feature = "attrib"))]
pub use off::*;
