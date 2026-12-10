//! Typed buffer accesses (`buffer_*_format_*`, `tbuffer_*`) through a pointer: the format
//! decoded at run time, as the console's buffer unit does, from the descriptor's FORMAT and
//! DST_SEL fields (V# dword 3: DST_SEL_X..W bits 0-11, FORMAT bits 12-18, as Mesa's `sid.h`
//! lays out GFX10), or from the instruction's format for `tbuffer`.
//!
//! Formats are GFX10's unified buffer formats (numbers and channel order as `emit/lower.rs`
//! `buffer_format` has them, after LLVM's `UfmtGFX10` and Mesa's `ac_formats.c`): a constant
//! table, indexed by the format, gives each one's channel widths and numeric kind.

use super::{Emit, Why};
use crate::builder::{self as sb, Id, glsl, op, storage};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm = 0,
    Snorm = 1,
    Uscaled = 2,
    Sscaled = 3,
    Uint = 4,
    Sint = 5,
    Float = 6,
}

/// Each GFX10 buffer format from 1 up: channel widths from the lowest bits, numeric kind.
fn formats() -> Vec<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    FAMILIES
        .iter()
        .flat_map(|&(bits, ns)| ns.iter().map(move |&n| (bits, n)))
        .collect()
}

/// The table entry of a format: widths in 6-bit fields from bit 0, the numeric kind at bit 24,
/// the channel count at bit 27; 0 for none.
fn entry(bits: &[u32], n: Numeric) -> u32 {
    let mut e = 0;
    for (k, &w) in bits.iter().enumerate() {
        e |= w << (6 * k);
    }
    e | (n as u32) << 24 | (bits.len() as u32) << 27
}

/// A typed access's format: known when the program is translated, or read at run time.
#[derive(Clone, Copy)]
pub(super) enum Fmt {
    Known(u32),
    Run(Id),
}

/// A known format's channel widths and kind; `None` for the invalid format.
fn known(f: u32) -> Option<(&'static [u32], Numeric)> {
    let i = (f as usize).checked_sub(1)?;
    formats().get(i).copied()
}

impl Emit<'_> {
    /// The format table as a private array, made once.
    fn format_table(&mut self) -> Id {
        if let Some(t) = self.format_table {
            return t;
        }
        let mut entries = vec![0u32; 128];
        for (i, (bits, n)) in formats().into_iter().enumerate() {
            entries[i + 1] = entry(bits, n);
        }
        let ids: Vec<Id> = entries.iter().map(|&e| self.c_u32(e)).collect();
        let len = self.c_u32(128);
        let arr = self.m.type_array(self.t.u32_, len);
        let init = self.m.constant_composite(arr, &ids);
        let ptr = self.m.type_pointer(storage::PRIVATE, arr);
        let var = self.m.global_variable_init(ptr, storage::PRIVATE, init);
        self.m.name(var, "buffer_formats");
        self.format_table = Some(var);
        self.interface_extra.push(var);
        var
    }

    pub(super) fn field(&mut self, x: Id, at: u32, width: u32) -> Id {
        let s = self.c_u32(at);
        let t = self.u(op::SHIFT_RIGHT_LOGICAL, x, s);
        let m = self.c_u32(((1u64 << width) - 1) as u32);
        self.u(op::BITWISE_AND, t, m)
    }

    /// `x`'s low `w` bits (`w` 1-32 at run time) sign-extended.
    fn sext_w(&mut self, x: Id, w: Id) -> Id {
        let t32 = self.c_u32(32);
        let k = self.u(op::I_SUB, t32, w);
        let m = self.c_u32(31);
        let k = self.u(op::BITWISE_AND, k, m);
        let t = self.u(op::SHIFT_LEFT_LOGICAL, x, k);
        self.u(op::SHIFT_RIGHT_ARITHMETIC, t, k)
    }

    /// The format's layout: (entry, total bits, numeric kind, channel count).
    /// The format table's entry of `format` (its low 7 bits).
    pub(super) fn format_entry(&mut self, format: Id) -> Id {
        let table = self.format_table();
        let m = self.c_u32(127);
        let f = self.u(op::BITWISE_AND, format, m);
        let pu = self.m.type_pointer(storage::PRIVATE, self.t.u32_);
        let at = self.i(op::ACCESS_CHAIN, pu, &[table, f]);
        self.i(op::LOAD, self.t.u32_, &[at])
    }

    fn layout(&mut self, format: Id) -> (Id, Id, Id, Id) {
        let e = self.format_entry(format);
        let mut total = self.c_u32(0);
        for k in 0..4 {
            let w = self.field(e, 6 * k, 6);
            total = self.u(op::I_ADD, total, w);
        }
        let numeric = self.field(e, 24, 3);
        let count = self.field(e, 27, 3);
        (e, total, numeric, count)
    }

    /// A typed load of `n` channels of the element at `at` (title address, under `cond`).
    /// Returns the channels as the registers receive them (DST_SEL applied). A format known
    /// when the program is translated (`tbuffer`, or a descriptor made of constants) is
    /// lowered for that format alone; a format read from the descriptor at run time takes a
    /// branch for formats of whole 32-bit channels and calls one shared decoding function
    /// for the rest.
    pub(super) fn typed_load(
        &mut self,
        format: Fmt,
        dst_sel: Id,
        at: Id,
        cond: Id,
        n: u8,
    ) -> Result<Vec<Id>, Why> {
        self.stats.typed_accesses += 1;
        let z = self.c_u32(0);
        let (channels, default_w, cond) = match format {
            Fmt::Known(f) => {
                self.stats.typed_static += 1;
                let Some((bits, numeric)) = known(f) else {
                    return Ok(vec![z; usize::from(n)]);
                };
                let (channels, default_w) = self.known_load(bits, numeric, at, cond);
                (channels, default_w, cond)
            }
            Fmt::Run(format) => {
                let (e, total, _, count) = self.layout(format);
                let valid = self.cmp(op::I_NOT_EQUAL, e, z);
                let cond = self.and(cond, valid);
                let three = self.c_u64(3);
                let not3 = self.i(op::NOT, self.t.u64_, &[three]);
                let aligned = self.i(op::BITWISE_AND, self.t.u64_, &[at, not3]);
                let mut words = Vec::new();
                for k in 0..4u32 {
                    let c = if k == 0 {
                        cond
                    } else {
                        let lim = self.c_u32(32 * k);
                        let needs = self.cmp(op::U_GREATER_THAN, total, lim);
                        self.and(cond, needs)
                    };
                    let a = if k == 0 {
                        aligned
                    } else {
                        let d = self.c_u64(4 * u64::from(k));
                        self.add64(aligned, d)
                    };
                    words.push(self.load_if(Some(c), a, 1, &[z])[0]);
                }
                // Under a dword: the element's bits from its byte.
                let lo = self.i(op::U_CONVERT, self.t.u32_, &[at]);
                let three32 = self.c_u32(3);
                let byte = self.u(op::BITWISE_AND, lo, three32);
                let sh = self.u(op::SHIFT_LEFT_LOGICAL, byte, three32);
                let t32 = self.c_u32(32);
                let small = self.cmp(op::U_LESS_THAN, total, t32);
                let shifted = self.u(op::SHIFT_RIGHT_LOGICAL, words[0], sh);
                words[0] = self.sel(self.t.u32_, small, shifted, words[0]);
                let numeric = self.field(e, 24, 3);
                let default_w = self.default_w(numeric);
                // Whole 32-bit channels are the words themselves (channels past the format's
                // read as 0, the fourth as 1); other formats go through the decoder.
                let w0 = self.field(e, 0, 6);
                let whole = self.cmp(op::I_EQUAL, w0, t32);
                let four = self.c_u32(4);
                let has_w = self.cmp(op::I_EQUAL, count, four);
                let w3 = self.sel(self.t.u32_, has_w, words[3], default_w);
                let fast = self.i(
                    op::COMPOSITE_CONSTRUCT,
                    self.t.v4u32,
                    &[words[0], words[1], words[2], w3],
                );
                let slow = self.not(whole);
                let scope = self.begin_if(slow);
                let unpack = self.unpack_fn();
                let decoded = self.i(
                    op::FUNCTION_CALL,
                    self.t.v4u32,
                    &[unpack, e, words[0], words[1], words[2], words[3]],
                );
                let v = self.end_if(scope, &[(self.t.v4u32, decoded, fast)])[0];
                let channels: Vec<Id> = (0..4)
                    .map(|c| self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[v, c]))
                    .collect();
                (channels, default_w, cond)
            }
        };
        // DST_SEL: 0 zero, 1 one, 4-7 a channel; out of range, every register reads 0.
        let chv = self.i(op::COMPOSITE_CONSTRUCT, self.t.v4u32, &channels);
        let lo = self.i(op::COMPOSITE_CONSTRUCT, self.t.v4u32, &[z, default_w, z, z]);
        let three = self.c_u32(3);
        let four = self.c_u32(4);
        let mut out = Vec::new();
        for k in 0..u32::from(n) {
            let s = self.field(dst_sel, 3 * k, 3);
            let i = self.u(op::BITWISE_AND, s, three);
            let from_ch = self.i(op::VECTOR_EXTRACT_DYNAMIC, self.t.u32_, &[chv, i]);
            let from_lo = self.i(op::VECTOR_EXTRACT_DYNAMIC, self.t.u32_, &[lo, i]);
            let is_ch = self.cmp(op::U_GREATER_THAN_EQUAL, s, four);
            let v = self.sel(self.t.u32_, is_ch, from_ch, from_lo);
            out.push(self.sel(self.t.u32_, cond, v, z));
        }
        Ok(out)
    }

    /// What a channel the format lacks reads as in the fourth place: 1 for integer formats,
    /// 1.0 for the rest.
    fn default_w(&mut self, numeric: Id) -> Id {
        let four = self.c_u32(Numeric::Uint as u32);
        let five = self.c_u32(Numeric::Sint as u32);
        let a = self.cmp(op::I_EQUAL, numeric, four);
        let b = self.cmp(op::I_EQUAL, numeric, five);
        let int_kind = self.or(a, b);
        let one = self.c_u32(1);
        let one_f = self.c_u32(1.0f32.to_bits());
        self.sel(self.t.u32_, int_kind, one, one_f)
    }

    /// The four channels of a known format's element at `at` (zeros where `cond` is false),
    /// and what a missing fourth channel reads as.
    fn known_load(&mut self, bits: &[u32], numeric: Numeric, at: Id, cond: Id) -> (Vec<Id>, Id) {
        let total: u32 = bits.iter().sum();
        let z = self.c_u32(0);
        let three = self.c_u64(3);
        let not3 = self.i(op::NOT, self.t.u64_, &[three]);
        let aligned = self.i(op::BITWISE_AND, self.t.u64_, &[at, not3]);
        let dwords = total.div_ceil(32) as u8;
        let zeros = vec![z; usize::from(dwords)];
        let mut words = self.load_if(Some(cond), aligned, dwords, &zeros);
        if total < 32 {
            let lo = self.i(op::U_CONVERT, self.t.u32_, &[at]);
            let three32 = self.c_u32(3);
            let byte = self.u(op::BITWISE_AND, lo, three32);
            let sh = self.u(op::SHIFT_LEFT_LOGICAL, byte, three32);
            words[0] = self.u(op::SHIFT_RIGHT_LOGICAL, words[0], sh);
        }
        let int = matches!(numeric, Numeric::Uint | Numeric::Sint);
        let default_w = self.c_u32(if int { 1 } else { 1.0f32.to_bits() });
        let mut channels = Vec::new();
        let mut at_bit = 0;
        for c in 0..4 {
            let Some(&w) = bits.get(c) else {
                channels.push(if c == 3 { default_w } else { z });
                continue;
            };
            let word = words[(at_bit / 32) as usize];
            let shifted = if at_bit % 32 == 0 {
                word
            } else {
                let s = self.c_u32(at_bit % 32);
                self.u(op::SHIFT_RIGHT_LOGICAL, word, s)
            };
            let raw = if w == 32 {
                shifted
            } else {
                let m = self.c_u32((1u32 << w) - 1);
                self.u(op::BITWISE_AND, shifted, m)
            };
            channels.push(self.known_in(raw, w, numeric));
            at_bit += w;
        }
        (channels, default_w)
    }

    /// `x`'s low `w` bits (a constant width) sign-extended.
    fn sext_known(&mut self, x: Id, w: u32) -> Id {
        if w == 32 {
            return x;
        }
        let k = self.c_u32(32 - w);
        let t = self.u(op::SHIFT_LEFT_LOGICAL, x, k);
        self.u(op::SHIFT_RIGHT_ARITHMETIC, t, k)
    }

    /// One channel's raw bits `x` of a known width and kind, as the register receives it.
    fn known_in(&mut self, x: Id, w: u32, numeric: Numeric) -> Id {
        match numeric {
            Numeric::Uint => x,
            Numeric::Sint => self.sext_known(x, w),
            Numeric::Uscaled => {
                let f = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[x]);
                self.as_u(f)
            }
            Numeric::Sscaled => {
                let s = self.sext_known(x, w);
                let f = self.i(op::CONVERT_S_TO_F, self.t.f32_, &[s]);
                self.as_u(f)
            }
            Numeric::Unorm => {
                let f = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[x]);
                let top = self.c_f32(((1u64 << w) - 1) as f32);
                let q = self.f(op::F_DIV, f, top);
                self.as_u(q)
            }
            Numeric::Snorm => {
                let s = self.sext_known(x, w);
                let f = self.i(op::CONVERT_S_TO_F, self.t.f32_, &[s]);
                let top = self.c_f32(((1u64 << (w - 1)) - 1) as f32);
                let q = self.f(op::F_DIV, f, top);
                let m1 = self.c_f32(-1.0);
                let r = self.ext(self.t.f32_, glsl::F_MAX, &[q, m1]);
                self.as_u(r)
            }
            Numeric::Float => match w {
                32 => x,
                _ => {
                    let bits = if w == 16 {
                        x
                    } else {
                        let up = self.c_u32(15 - w);
                        self.u(op::SHIFT_LEFT_LOGICAL, x, up)
                    };
                    let h = self.half(bits, false);
                    let f = self.i(op::F_CONVERT, self.t.f32_, &[h]);
                    self.as_u(f)
                }
            },
        }
    }

    /// The shared decoder of formats read at run time: (table entry, the element's four
    /// dwords, the first shifted down to the element) to the four channels' values.
    fn unpack_fn(&mut self) -> Id {
        if let Some(f) = self.unpack_fn {
            return f;
        }
        let u = self.t.u32_;
        let f = self.helper(self.t.v4u32, &[u, u, u, u, u], |e, p| {
            let (entry, words) = (p[0], &p[1..5]);
            let numeric = e.field(entry, 24, 3);
            let count = e.field(entry, 27, 3);
            let default_w = e.default_w(numeric);
            let z = e.c_u32(0);
            let one = e.c_u32(1);
            let m31 = e.c_u32(31);
            let t32 = e.c_u32(32);
            let mut at_bit = e.c_u32(0);
            let mut channels = Vec::new();
            for c in 0..4u32 {
                let w = e.field(entry, 6 * c, 6);
                let word_index = e.field(at_bit, 5, 2);
                let word = e.i(op::COMPOSITE_CONSTRUCT, e.t.v4u32, words);
                let word = e.i(op::VECTOR_EXTRACT_DYNAMIC, e.t.u32_, &[word, word_index]);
                let bit = e.u(op::BITWISE_AND, at_bit, m31);
                let t = e.u(op::SHIFT_RIGHT_LOGICAL, word, bit);
                let is32 = e.cmp(op::I_EQUAL, w, t32);
                let wm = e.u(op::BITWISE_AND, w, m31);
                let mask = e.u(op::SHIFT_LEFT_LOGICAL, one, wm);
                let mask = e.u(op::I_SUB, mask, one);
                let all = e.c_u32(u32::MAX);
                let mask = e.sel(e.t.u32_, is32, all, mask);
                let raw = e.u(op::BITWISE_AND, t, mask);
                let value = e.convert_in(raw, w, numeric);
                let cc = e.c_u32(c);
                let present = e.cmp(op::U_LESS_THAN, cc, count);
                let missing = if c == 3 { default_w } else { z };
                channels.push(e.sel(e.t.u32_, present, value, missing));
                at_bit = e.u(op::I_ADD, at_bit, w);
            }
            e.i(op::COMPOSITE_CONSTRUCT, e.t.v4u32, &channels)
        });
        self.m.name(f, "typed_unpack");
        self.unpack_fn = Some(f);
        f
    }

    /// One channel's raw bits `x` (width `w`) as the register receives it.
    fn convert_in(&mut self, x: Id, w: Id, numeric: Id) -> Id {
        let one = self.c_u32(1);
        let wm1 = self.u(op::I_SUB, w, one);
        let m31 = self.c_u32(31);
        let wm1 = self.u(op::BITWISE_AND, wm1, m31);
        let s = self.sext_w(x, w);
        let fu = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[x]);
        let fs = self.i(op::CONVERT_S_TO_F, self.t.f32_, &[s]);
        // unorm: x / (2^w - 1)
        let wm = self.u(op::BITWISE_AND, w, m31);
        let top = self.u(op::SHIFT_LEFT_LOGICAL, one, wm);
        let top = self.u(op::I_SUB, top, one);
        let topf = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[top]);
        let unorm = self.f(op::F_DIV, fu, topf);
        // snorm: max(s / (2^(w-1) - 1), -1)
        let stop = self.u(op::SHIFT_LEFT_LOGICAL, one, wm1);
        let stop = self.u(op::I_SUB, stop, one);
        let stopf = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[stop]);
        let q = self.f(op::F_DIV, fs, stopf);
        let m1 = self.c_f32(-1.0);
        let snorm = self.ext(self.t.f32_, glsl::F_MAX, &[q, m1]);
        // float: 32 bits as they are, 16 a half, 11 and 10 a half without sign or low mantissa.
        let t32 = self.c_u32(32);
        let fifteen = self.c_u32(15);
        let up = self.u(op::I_SUB, fifteen, w);
        let up = self.u(op::BITWISE_AND, up, m31);
        let t16 = self.c_u32(16);
        let is16 = self.cmp(op::I_EQUAL, w, t16);
        let z = self.c_u32(0);
        let up = self.sel(self.t.u32_, is16, z, up);
        let hbits = self.u(op::SHIFT_LEFT_LOGICAL, x, up);
        let h = self.half(hbits, false);
        let hf = self.i(op::F_CONVERT, self.t.f32_, &[h]);
        let hf = self.as_u(hf);
        let is32 = self.cmp(op::I_EQUAL, w, t32);
        let float = self.sel(self.t.u32_, is32, x, hf);
        let kinds = [
            (Numeric::Unorm, self.as_u(unorm)),
            (Numeric::Snorm, self.as_u(snorm)),
            (Numeric::Uscaled, self.as_u(fu)),
            (Numeric::Sscaled, self.as_u(fs)),
            (Numeric::Uint, x),
            (Numeric::Sint, s),
        ];
        let mut v = float;
        for (k, value) in kinds {
            let kc = self.c_u32(k as u32);
            let is = self.cmp(op::I_EQUAL, numeric, kc);
            v = self.sel(self.t.u32_, is, value, v);
        }
        v
    }

    /// A typed store of `n` register channels at `at` under `cond`. Formats under a dword are
    /// stored with two atomics on the dword holding them (clear, then set), so neighbours in
    /// the same dword written by other lanes are kept. Known formats are encoded for that
    /// format alone; formats read at run time as `typed_load` decodes them.
    pub(super) fn typed_store(
        &mut self,
        format: Fmt,
        at: Id,
        cond: Id,
        data: &[Id],
    ) -> Result<(), Why> {
        self.stats.typed_accesses += 1;
        let z = self.c_u32(0);
        let (words, total, cond) = match format {
            Fmt::Known(f) => {
                self.stats.typed_static += 1;
                let Some((bits, numeric)) = known(f) else {
                    return Ok(());
                };
                let total: u32 = bits.iter().sum();
                let mut words = [z; 4];
                let mut at_bit = 0;
                for (c, &w) in bits.iter().enumerate() {
                    let x = data.get(c).copied().unwrap_or(z);
                    let v = self.known_out(x, w, numeric);
                    let v = if w == 32 {
                        v
                    } else {
                        let m = self.c_u32((1u32 << w) - 1);
                        self.u(op::BITWISE_AND, v, m)
                    };
                    let k = (at_bit / 32) as usize;
                    words[k] = if at_bit % 32 == 0 {
                        v
                    } else {
                        let s = self.c_u32(at_bit % 32);
                        let placed = self.u(op::SHIFT_LEFT_LOGICAL, v, s);
                        self.u(op::BITWISE_OR, words[k], placed)
                    };
                    at_bit += w;
                }
                let three = self.c_u64(3);
                let not3 = self.i(op::NOT, self.t.u64_, &[three]);
                let aligned = self.i(op::BITWISE_AND, self.t.u64_, &[at, not3]);
                if total >= 32 {
                    let dwords = (total / 32) as usize;
                    let scope = self.begin_if(cond);
                    self.store(aligned, &words[..dwords]);
                    self.end_if(scope, &[]);
                    return Ok(());
                }
                let total = self.c_u32(total);
                (words, total, cond)
            }
            Fmt::Run(format) => {
                let (e, total, _, count) = self.layout(format);
                let valid = self.cmp(op::I_NOT_EQUAL, e, z);
                let cond = self.and(cond, valid);
                let mut d = [z; 4];
                for (k, x) in data.iter().take(4).enumerate() {
                    d[k] = *x;
                }
                // Whole 32-bit channels are stored as they are; other formats are encoded by
                // the shared encoder.
                let mut fast = Vec::new();
                for (c, &x) in d.iter().enumerate() {
                    let cc = self.c_u32(c as u32);
                    let present = self.cmp(op::U_LESS_THAN, cc, count);
                    fast.push(self.sel(self.t.u32_, present, x, z));
                }
                let fast = self.i(op::COMPOSITE_CONSTRUCT, self.t.v4u32, &fast);
                let t32 = self.c_u32(32);
                let w0 = self.field(e, 0, 6);
                let whole = self.cmp(op::I_EQUAL, w0, t32);
                let slow = self.not(whole);
                let scope = self.begin_if(slow);
                let pack = self.pack_fn();
                let encoded = self.i(
                    op::FUNCTION_CALL,
                    self.t.v4u32,
                    &[pack, e, d[0], d[1], d[2], d[3]],
                );
                let v = self.end_if(scope, &[(self.t.v4u32, encoded, fast)])[0];
                let mut words = [z; 4];
                for (k, w) in words.iter_mut().enumerate() {
                    *w = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[v, k as u32]);
                }
                (words, total, cond)
            }
        };
        let one = self.c_u32(1);
        let m31 = self.c_u32(31);
        let t32 = self.c_u32(32);
        let small = self.cmp(op::U_LESS_THAN, total, t32);
        let whole = self.not(small);
        let three = self.c_u64(3);
        let not3 = self.i(op::NOT, self.t.u64_, &[three]);
        let aligned = self.i(op::BITWISE_AND, self.t.u64_, &[at, not3]);
        // Whole dwords.
        if !matches!(format, Fmt::Known(_)) {
            for k in 0..4u32 {
                let lim = self.c_u32(32 * k);
                let needs = self.cmp(op::U_GREATER_THAN, total, lim);
                let c = self.and(cond, whole);
                let c = self.and(c, needs);
                let a = if k == 0 {
                    aligned
                } else {
                    let d = self.c_u64(4 * u64::from(k));
                    self.add64(aligned, d)
                };
                let scope = self.begin_if(c);
                self.store(a, &[words[k as usize]]);
                self.end_if(scope, &[]);
            }
        }
        // Under a dword.
        let lo = self.i(op::U_CONVERT, self.t.u32_, &[at]);
        let three32 = self.c_u32(3);
        let byte = self.u(op::BITWISE_AND, lo, three32);
        let sh = self.u(op::SHIFT_LEFT_LOGICAL, byte, three32);
        let tm = self.u(op::BITWISE_AND, total, m31);
        let field = self.u(op::SHIFT_LEFT_LOGICAL, one, tm);
        let field = self.u(op::I_SUB, field, one);
        let field = self.u(op::SHIFT_LEFT_LOGICAL, field, sh);
        let keep = self.u_un(op::NOT, field);
        let set = self.u(op::SHIFT_LEFT_LOGICAL, words[0], sh);
        let c = self.and(cond, small);
        let scope = self.begin_if(c);
        let p = self.pointer(aligned, 1);
        let dev = self.c_u32(sb::SCOPE_DEVICE);
        let none = self.c_u32(sb::SEMANTICS_NONE);
        self.i(op::ATOMIC_AND, self.t.u32_, &[p, dev, none, keep]);
        self.i(op::ATOMIC_OR, self.t.u32_, &[p, dev, none, set]);
        self.stats.direct_accesses += 2;
        self.end_if(scope, &[]);
        Ok(())
    }

    /// A register channel `x` as the raw bits of a channel of a known width and kind (not
    /// yet masked to the width).
    fn known_out(&mut self, x: Id, w: u32, numeric: Numeric) -> Id {
        let f = self.as_f(x);
        match numeric {
            Numeric::Uint | Numeric::Sint => x,
            Numeric::Uscaled => self.i(op::CONVERT_F_TO_U, self.t.u32_, &[f]),
            Numeric::Sscaled => self.i(op::CONVERT_F_TO_S, self.t.u32_, &[f]),
            Numeric::Unorm => {
                let (z, o) = (self.c_f32(0.0), self.c_f32(1.0));
                let c = self.ext(self.t.f32_, glsl::N_CLAMP, &[f, z, o]);
                let top = self.c_f32(((1u64 << w) - 1) as f32);
                let s = self.f(op::F_MUL, c, top);
                let s = self.ext(self.t.f32_, glsl::ROUND_EVEN, &[s]);
                self.i(op::CONVERT_F_TO_U, self.t.u32_, &[s])
            }
            Numeric::Snorm => {
                let (m1, o) = (self.c_f32(-1.0), self.c_f32(1.0));
                let c = self.ext(self.t.f32_, glsl::N_CLAMP, &[f, m1, o]);
                let top = self.c_f32(((1u64 << (w - 1)) - 1) as f32);
                let s = self.f(op::F_MUL, c, top);
                let s = self.ext(self.t.f32_, glsl::ROUND_EVEN, &[s]);
                self.i(op::CONVERT_F_TO_S, self.t.u32_, &[s])
            }
            Numeric::Float => match w {
                32 => x,
                _ => {
                    let h = self.i(op::F_CONVERT, self.t.f16_, &[f]);
                    let zh = self.m.constant(self.t.f16_, 0);
                    let p = self.i(op::COMPOSITE_CONSTRUCT, self.t.v2f16, &[h, zh]);
                    let hb = self.as_u(p);
                    if w == 16 {
                        hb
                    } else {
                        let down = self.c_u32(15 - w);
                        self.u(op::SHIFT_RIGHT_LOGICAL, hb, down)
                    }
                }
            },
        }
    }

    /// The shared encoder of formats read at run time: (table entry, four register channels)
    /// to the element's dwords.
    fn pack_fn(&mut self) -> Id {
        if let Some(f) = self.pack_fn {
            return f;
        }
        let u = self.t.u32_;
        let f = self.helper(self.t.v4u32, &[u, u, u, u, u], |e, p| {
            let (entry, data) = (p[0], &p[1..5]);
            let numeric = e.field(entry, 24, 3);
            let count = e.field(entry, 27, 3);
            let z = e.c_u32(0);
            let one = e.c_u32(1);
            let m31 = e.c_u32(31);
            let t32 = e.c_u32(32);
            let mut words = [z; 4];
            let mut at_bit = e.c_u32(0);
            for c in 0..4u32 {
                let w = e.field(entry, 6 * c, 6);
                let bits = e.convert_out(data[c as usize], w, numeric);
                let cc = e.c_u32(c);
                let present = e.cmp(op::U_LESS_THAN, cc, count);
                let bits = e.sel(e.t.u32_, present, bits, z);
                let is32 = e.cmp(op::I_EQUAL, w, t32);
                let wm = e.u(op::BITWISE_AND, w, m31);
                let mask = e.u(op::SHIFT_LEFT_LOGICAL, one, wm);
                let mask = e.u(op::I_SUB, mask, one);
                let all = e.c_u32(u32::MAX);
                let mask = e.sel(e.t.u32_, is32, all, mask);
                let bits = e.u(op::BITWISE_AND, bits, mask);
                let bit = e.u(op::BITWISE_AND, at_bit, m31);
                let placed = e.u(op::SHIFT_LEFT_LOGICAL, bits, bit);
                let word_index = e.field(at_bit, 5, 2);
                for (k, wd) in words.iter_mut().enumerate() {
                    let kc = e.c_u32(k as u32);
                    let is = e.cmp(op::I_EQUAL, word_index, kc);
                    let or = e.u(op::BITWISE_OR, *wd, placed);
                    *wd = e.sel(e.t.u32_, is, or, *wd);
                }
                at_bit = e.u(op::I_ADD, at_bit, w);
            }
            e.i(op::COMPOSITE_CONSTRUCT, e.t.v4u32, &words)
        });
        self.m.name(f, "typed_pack");
        self.pack_fn = Some(f);
        f
    }
    /// A register channel `x` as the raw bits of a channel of width `w`.
    fn convert_out(&mut self, x: Id, w: Id, numeric: Id) -> Id {
        let one = self.c_u32(1);
        let m31 = self.c_u32(31);
        let f = self.as_f(x);
        let wm = self.u(op::BITWISE_AND, w, m31);
        let top = self.u(op::SHIFT_LEFT_LOGICAL, one, wm);
        let top = self.u(op::I_SUB, top, one);
        let topf = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[top]);
        let (z, o, m1) = (self.c_f32(0.0), self.c_f32(1.0), self.c_f32(-1.0));
        let cu = self.ext(self.t.f32_, glsl::N_CLAMP, &[f, z, o]);
        let su = self.f(op::F_MUL, cu, topf);
        let su = self.ext(self.t.f32_, glsl::ROUND_EVEN, &[su]);
        let unorm = self.i(op::CONVERT_F_TO_U, self.t.u32_, &[su]);
        let wm1 = self.u(op::I_SUB, w, one);
        let wm1 = self.u(op::BITWISE_AND, wm1, m31);
        let stop = self.u(op::SHIFT_LEFT_LOGICAL, one, wm1);
        let stop = self.u(op::I_SUB, stop, one);
        let stopf = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[stop]);
        let cs = self.ext(self.t.f32_, glsl::N_CLAMP, &[f, m1, o]);
        let ss = self.f(op::F_MUL, cs, stopf);
        let ss = self.ext(self.t.f32_, glsl::ROUND_EVEN, &[ss]);
        let snorm = self.i(op::CONVERT_F_TO_S, self.t.u32_, &[ss]);
        let us = self.i(op::CONVERT_F_TO_U, self.t.u32_, &[f]);
        let sscaled = self.i(op::CONVERT_F_TO_S, self.t.u32_, &[f]);
        // float: 32 bits as they are, else the half's bits (shifted down for 11 and 10).
        let h = self.i(op::F_CONVERT, self.t.f16_, &[f]);
        let zh = self.m.constant(self.t.f16_, 0);
        let p = self.i(op::COMPOSITE_CONSTRUCT, self.t.v2f16, &[h, zh]);
        let hb = self.as_u(p);
        let fifteen = self.c_u32(15);
        let down = self.u(op::I_SUB, fifteen, w);
        let down = self.u(op::BITWISE_AND, down, m31);
        let t16 = self.c_u32(16);
        let is16 = self.cmp(op::I_EQUAL, w, t16);
        let zu = self.c_u32(0);
        let down = self.sel(self.t.u32_, is16, zu, down);
        let hb = self.u(op::SHIFT_RIGHT_LOGICAL, hb, down);
        let t32 = self.c_u32(32);
        let is32 = self.cmp(op::I_EQUAL, w, t32);
        let float = self.sel(self.t.u32_, is32, x, hb);
        let kinds = [
            (Numeric::Unorm, unorm),
            (Numeric::Snorm, snorm),
            (Numeric::Uscaled, us),
            (Numeric::Sscaled, sscaled),
            (Numeric::Uint, x),
            (Numeric::Sint, x),
        ];
        let mut v = float;
        for (k, value) in kinds {
            let kc = self.c_u32(k as u32);
            let is = self.cmp(op::I_EQUAL, numeric, kc);
            v = self.sel(self.t.u32_, is, value, v);
        }
        v
    }
}
