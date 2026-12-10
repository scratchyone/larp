//! The scaffolding model ([`crate::set_scaffold_model`]): the DXIL path's lookups put back in
//! front of the direct accesses, as dependent loads through tables the host fills, so one
//! compiler can measure what the direct path removes. Off by default; never for the title.
//!
//! Tables (device addresses at push offset [`crate::MODEL_PUSH_OFFSET`], in order):
//! 0 view lists (u32 per view slot: the slot, or bit 31 for "bytes in the heap view"),
//! 1 view records (32 bytes a slot: the descriptor the program reads),
//! 2 view shifts (u32 per slot, bytes added to the record's address),
//! 3 page directory (u32 pair per 64 KiB title page: copy, first page of it; copy !0: missing),
//! 4 page copies (u64 title address per copy),
//! 5 fault notes (u32 per note, 4,096 notes).

use super::{Emit, Id};
use crate::builder::{self as sb, op};

/// The view slot the DXIL path reads in-heap bytes through (`shader.rs` `heap_view_slot`):
/// any slot past the title's; the identity tables never set bit 31.
const HEAP_VIEW_SLOT: u32 = 606_784;
/// The directory's pages (`memory.rs` `MEMORY_PAGES`, 128 GiB).
const MEMORY_PAGES: u32 = 1 << 21;
const FAULT_NOTES: u32 = 4096;

impl Emit<'_> {
    fn model_table(&mut self, k: u32) -> Id {
        let (five, kk) = (self.c_u32(5), self.c_u32(k));
        let at = self.i(op::ACCESS_CHAIN, self.t.push_u64, &[self.push, five, kk]);
        self.i(op::LOAD, self.t.u64_, &[at])
    }

    /// `n` dwords at device address `at` (not a title address).
    fn device_load(&mut self, at: Id, n: u8) -> Id {
        let ty = [self.t.u32_, self.t.v2u32, self.t.v3u32, self.t.v4u32][usize::from(n - 1)];
        let p = self.i(op::CONVERT_U_TO_PTR, self.t.psb[usize::from(n - 1)], &[at]);
        let id = self.m.id();
        self.body.put(op::LOAD, &[ty, id, p, sb::MEMORY_ALIGNED, 4]);
        id
    }

    fn table_entry(&mut self, table: u32, index: Id, bytes: u64, n: u8) -> Id {
        let base = self.model_table(table);
        let i = self.zext64(index);
        let b = self.c_u64(bytes);
        let o = self.i(op::I_MUL, self.t.u64_, &[i, b]);
        let at = self.add64(base, o);
        self.device_load(at, n)
    }

    /// A view slot through its table's list, as `Lower::heap_slot` and `in_heap` do.
    pub(super) fn model_slot(&mut self, slot: Id) -> Id {
        let entry = self.table_entry(0, slot, 4, 1);
        let k31 = self.c_u32(31);
        let flag = self.u(op::SHIFT_RIGHT_LOGICAL, entry, k31);
        let in_heap = self.nonzero(flag);
        let heap_view = self.c_u32(HEAP_VIEW_SLOT);
        self.sel(self.t.u32_, in_heap, heap_view, entry)
    }

    /// The title address a descriptor dword at title address `addr` is read from under the
    /// model: its slot through the list, then the slot's record plus its shift. Returned as a
    /// title address (less `va_base`) for the caller's direct load.
    pub(super) fn model_descriptor(&mut self, addr: Id) -> Id {
        let pu64 = self.t.push_u64;
        let one = self.c_u32(1);
        let at = self.i(op::ACCESS_CHAIN, pu64, &[self.push, one]);
        let heap = self.i(op::LOAD, self.t.u64_, &[at]);
        let off = self.i(op::I_SUB, self.t.u64_, &[addr, heap]);
        let k5 = self.c_u64(5);
        let idx = self.i(op::SHIFT_RIGHT_LOGICAL, self.t.u64_, &[off, k5]);
        let idx = self.i(op::U_CONVERT, self.t.u32_, &[idx]);
        let slot = self.model_slot(idx);
        let shift = self.table_entry(2, slot, 4, 1);
        let records = self.model_table(1);
        let s64 = self.zext64(slot);
        let k32 = self.c_u64(32);
        let rec = self.i(op::I_MUL, self.t.u64_, &[s64, k32]);
        let rec = self.add64(records, rec);
        let k31 = self.c_u64(31);
        let within = self.i(op::BITWISE_AND, self.t.u64_, &[off, k31]);
        let rec = self.add64(rec, within);
        let sh = self.zext64(shift);
        let rec = self.add64(rec, sh);
        self.i(op::I_SUB, self.t.u64_, &[rec, self.va_base])
    }

    /// Title address `addr` through the 64 KiB page directory, as `Lower::memory`: the page's
    /// entry, a fault note when it is missing (then reads through copy 0), its copy's address.
    pub(super) fn model_page(&mut self, addr: Id) -> Id {
        let k16 = self.c_u64(16);
        let page = self.i(op::SHIFT_RIGHT_LOGICAL, self.t.u64_, &[addr, k16]);
        let page = self.i(op::U_CONVERT, self.t.u32_, &[page]);
        let last = self.c_u32(MEMORY_PAGES - 1);
        let page = self.ext(self.t.u32_, crate::builder::glsl::U_MIN, &[page, last]);
        let e = self.table_entry(3, page, 8, 2);
        let copy = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[e, 0]);
        let first = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[e, 1]);
        let none = self.c_u32(u32::MAX);
        let missing = self.cmp(op::I_EQUAL, copy, none);
        let s = self.begin_if(missing);
        let mask = self.c_u32(FAULT_NOTES - 1);
        let note = self.u(op::BITWISE_AND, page, mask);
        let faults = self.model_table(5);
        let n = self.zext64(note);
        let k4 = self.c_u64(4);
        let o = self.i(op::I_MUL, self.t.u64_, &[n, k4]);
        let at = self.add64(faults, o);
        let p = self.i(op::CONVERT_U_TO_PTR, self.t.psb[0], &[at]);
        self.body.put(op::STORE, &[p, page, sb::MEMORY_ALIGNED, 4]);
        self.end_if(s, &[]);
        let zero = self.c_u32(0);
        let copy = self.sel(self.t.u32_, missing, zero, copy);
        let base = self.table_entry(4, copy, 8, 2);
        let base = self.i(op::BITCAST, self.t.u64_, &[base]);
        let f = self.zext64(first);
        let f = self.i(op::SHIFT_LEFT_LOGICAL, self.t.u64_, &[f, k16]);
        let ffff = self.c_u64(0xFFFF);
        let low = self.i(op::BITWISE_AND, self.t.u64_, &[addr, ffff]);
        let a = self.add64(base, f);
        self.add64(a, low)
    }
}
