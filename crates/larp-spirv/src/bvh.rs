//! The console's ray-tracing node test, `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`,
//! read straight from title memory through the window: one 64-bit add per node, no page
//! directory, no fault notes (the DXIL path's `Lower::memory` look per node).
//!
//! The arithmetic is larp-shader's `emit/intersect.rs` op for op (same operand order, same
//! compares, same FMin/FMax), every float add, subtract and multiply decorated NoContraction,
//! so the driver may not fuse what DXIL's flag-free operations keep apart. [`larp_shader::bvh`]
//! says what the instruction computes.
//!
//! Covered: descriptors the program builds from numbers (dwords 1 and 3 constant, a ray-tracing
//! structure's type): the D3D12 path's `BvhNodes::Memory`. A descriptor loaded from a table
//! (`BvhNodes::Resource`) is refused for now.

use super::{Emit, Why};
use crate::builder::{Id, glsl, op};
use larp_shader::bvh;
use larp_shader::gfx10::{Fields, Operand};
use larp_shader::ir::{Inst, Reg};


struct Ray {
    extent: Id,
    origin: [Id; 3],
    direction: [Id; 3],
    inverse: [Id; 3],
}

impl Emit<'_> {
    /// A float add, subtract or multiply the driver may not contract.
    fn exact(&mut self, opcode: u16, a: Id, b: Id) -> Id {
        let r = self.f(opcode, a, b);
        self.no_contract.insert(r);
        r
    }

    /// The f32 in the bits `x` with a denormal flushed to the zero of its sign:
    /// `exp(x) == 0 ? x & sign : x`.
    fn ftz_bits(&mut self, x: Id) -> Id {
        let em = self.c_u32(0x7F80_0000);
        let e = self.u(op::BITWISE_AND, x, em);
        let z = self.c_u32(0);
        let den = self.cmp(op::I_EQUAL, e, z);
        let sm = self.c_u32(0x8000_0000);
        let sg = self.u(op::BITWISE_AND, x, sm);
        let r = self.sel(self.t.u32_, den, sg, x);
        self.as_f(r)
    }

    fn fmin(&mut self, a: Id, b: Id) -> Id {
        // DXIL FMin (op 36): IEEE minNum, a NaN operand yields the other.
        self.ext(self.t.f32_, glsl::N_MIN, &[a, b])
    }

    fn fmax(&mut self, a: Id, b: Id) -> Id {
        self.ext(self.t.f32_, glsl::N_MAX, &[a, b])
    }

    pub(super) fn bvh(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let mut x = Vec::new();
        for a in addr {
            if let Operand::Vector { dwords, .. } = *a {
                for k in 0..dwords {
                    x.push(self.operand(inst, a, k)?);
                }
            }
        }
        if x.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let Operand::Scalar { code, .. } = *rsrc else {
            return Err("a ray-tracing structure descriptor not in SGPRs");
        };
        let constant = |e: &Self, k: u8| inst.read(Reg::S(code + k)).and_then(|v| e.constants.get(&v).copied());
        let (Some(word1), Some(word3)) = (constant(self, 1), constant(self, 3)) else {
            return Err("a ray-tracing structure descriptor from a table");
        };
        if word3 >> 28 != bvh::DESCRIPTOR_TYPE {
            return Err("a ray-tracing structure descriptor from a table");
        }
        if word3 & bvh::RETURN_BARYCENTRICS == 0 {
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let sort = word1 & bvh::BOX_SORT != 0;
        let word0 = self.operand(inst, rsrc, 0)?;
        let word1 = self.operand(inst, rsrc, 1)?;
        let pointer = x[0];
        let pointer_high = if wide { x[1] } else { self.c_u32(0) };
        // D3D12 (NVIDIA) flushes f32 denormal inputs of FMin/FMax, compares and FAbs; NVIDIA
        // Vulkan keeps them (G5, HOME-3069). The ray's floats reach those raw, so they are
        // flushed once here, sign kept (HOME-3127 `exact_spirv::ftz`). Every other float the
        // test reads goes through arithmetic first, which flushes on both.
        let f: Vec<Id> = x[1 + usize::from(wide)..].iter().map(|&v| self.ftz_bits(v)).collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let olds: Vec<Id> = (0..4u8)
            .map(|k| match inst.read(Reg::V(dst + k)) {
                Some(o) => self.data(o),
                None => Ok(self.c_u32(0)),
            })
            .collect::<Result<_, _>>()?;
        let scope = g.map(|c| self.begin_if(c));
        // The node's title address: the descriptor's base (dword 0 and the low byte of
        // dword 1, in 256-byte units) plus (pointer >> 3) << 6.
        let byte = self.c_u32(0xff);
        let base_high = self.u(op::BITWISE_AND, word1, byte);
        let base = self.addr64(word0, base_high);
        let k8 = self.c_u64(8);
        let base = self.i(op::SHIFT_LEFT_LOGICAL, self.t.u64_, &[base, k8]);
        let p = self.addr64(pointer, pointer_high);
        let (k3, k6) = (self.c_u64(3), self.c_u64(6));
        let p = self.i(op::SHIFT_RIGHT_LOGICAL, self.t.u64_, &[p, k3]);
        let p = self.i(op::SHIFT_LEFT_LOGICAL, self.t.u64_, &[p, k6]);
        let node = self.add64(base, p);
        let node = if self.model { self.model_page(node) } else { node };

        let c7 = self.c_u32(7);
        let c6 = self.c_u32(6);
        let c4 = self.c_u32(4);
        let kind = self.u(op::BITWISE_AND, pointer, c7);
        let pair = self.u(op::BITWISE_AND, pointer, c6);
        let is_box = self.cmp(op::I_EQUAL, pair, c4);
        let is_triangle = self.cmp(op::U_LESS_THAN, kind, c4);
        // Kinds 6 and 7: a triangle miss, as the DXIL path.
        let miss: Vec<Id> = bvh::MISS.iter().map(|m| self.c_u32(m.to_bits())).collect();
        let s = self.begin_if(is_box);
        let boxes = self.bvh_boxes(node, kind, &ray, sort);
        let pairs: Vec<(Id, Id, Id)> = (0..4).map(|k| (self.t.u32_, boxes[k], miss[k])).collect();
        let after_box = self.end_if(s, &pairs);
        let s = self.begin_if(is_triangle);
        let tri = self.bvh_triangle(node, kind, &ray);
        let pairs: Vec<(Id, Id, Id)> = (0..4).map(|k| (self.t.u32_, tri[k], after_box[k])).collect();
        let result = self.end_if(s, &pairs);
        let result = match scope {
            Some(s) => {
                let pairs: Vec<(Id, Id, Id)> = (0..4).map(|k| (self.t.u32_, result[k], olds[k])).collect();
                self.end_if(s, &pairs)
            }
            None => result,
        };
        self.stats.image_ops += 1;
        for (k, &w) in result.iter().enumerate() {
            if let Some(v) = inst.write(Reg::V(dst + k as u8)) {
                self.define(super::Key::Data(v), w);
            }
        }
        Ok(())
    }

    /// `count` dwords of the node from byte `offset` (+ `extra`), four at a time.
    fn node_words(&mut self, node: Id, extra: Option<Id>, offset: u32, count: u32) -> Vec<Id> {
        let mut at = node;
        if let Some(e) = extra {
            let e = self.zext64(e);
            at = self.add64(at, e);
        }
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let off = self.c_u64(u64::from(offset + 4 * start));
            let a = self.add64(at, off);
            out.extend(self.load(a, n as u8));
        }
        out
    }

    fn bvh_boxes(&mut self, node: Id, kind: Id, ray: &Ray, sort: bool) -> [Id; 4] {
        let children = self.node_words(node, None, 0, 4);
        let c5 = self.c_u32(5);
        let wide = self.cmp(op::I_EQUAL, kind, c5);
        let undef: Vec<Id> = (0..24).map(|_| self.c_f32(0.0)).collect();
        // 32-bit floats: 24 dwords from byte 16.
        let s = self.begin_if(wide);
        let words = self.node_words(node, None, 16, 24);
        let floats: Vec<Id> = words.iter().map(|&w| self.as_f(w)).collect();
        let pairs: Vec<(Id, Id, Id)> = (0..24).map(|n| (self.t.f32_, floats[n], undef[n])).collect();
        let after_wide = self.end_if(s, &pairs);
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half of a dword first.
        let half = self.not(wide);
        let s = self.begin_if(half);
        let words = self.node_words(node, None, 16, 12);
        let halves: Vec<Id> = (0..24)
            .map(|n| {
                let h = self.half(words[n / 2], n % 2 == 1);
                self.i(op::F_CONVERT, self.t.f32_, &[h])
            })
            .collect();
        let pairs: Vec<(Id, Id, Id)> = (0..24).map(|n| (self.t.f32_, halves[n], after_wide[n])).collect();
        let coords = self.end_if(s, &pairs);
        // The inverse direction held finite (maximum then minimum, as the DXIL path).
        let (most, least) = (self.c_f32(f32::MAX), self.c_f32(-f32::MAX));
        let inverse = ray.inverse.map(|x| {
            let x = self.fmax(x, least);
            self.fmin(x, most)
        });
        let none = self.c_u32(bvh::NONE);
        let infinity = self.c_f32(f32::INFINITY);
        let fzero = self.c_f32(0.0);
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.exact(op::F_SUB, bx[a], ray.origin[a]);
                let low = self.exact(op::F_MUL, low, inverse[a]);
                let high = self.exact(op::F_SUB, bx[3 + a], ray.origin[a]);
                let high = self.exact(op::F_MUL, high, inverse[a]);
                near[a] = self.fmin(low, high);
                far[a] = self.fmax(low, high);
            }
            let enter = self.fmax(near[0], near[1]);
            let enter = self.fmax(enter, near[2]);
            let leave = self.fmin(far[0], far[1]);
            let leave = self.fmin(leave, far[2]);
            let from = self.fmax(enter, fzero);
            let through = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, leave, from);
            let before = self.cmp(op::F_ORD_LESS_THAN, enter, ray.extent);
            let bits = self.as_u(bx[0]);
            let mask = self.c_u32(0x7FFF_FFFF);
            let abs = self.u(op::BITWISE_AND, bits, mask);
            let inf = self.c_u32(0x7F80_0000);
            let off = self.cmp(op::U_GREATER_THAN, abs, inf);
            let on = self.not(off);
            let hit = self.and(through, before);
            let hit = self.and(hit, on);
            ids[n] = self.sel(self.t.u32_, hit, children[n], none);
            distances[n] = self.sel(self.t.f32_, hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.cmp(op::F_ORD_LESS_THAN, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.sel(self.t.f32_, swap, db, da);
                distances[b] = self.sel(self.t.f32_, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.sel(self.t.u32_, swap, ib, ia);
                ids[b] = self.sel(self.t.u32_, swap, ia, ib);
            }
        }
        ids
    }

    fn bvh_triangle(&mut self, node: Id, kind: Id, ray: &Ray) -> [Id; 4] {
        let id = self.node_words(node, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (self.c_u32(2), self.c_u32(3), self.c_u32(12), self.c_u32(15));
        let shift = self.u(op::SHIFT_LEFT_LOGICAL, kind, k3);
        let id = self.u(op::SHIFT_RIGHT_LOGICAL, id, shift);
        let i = self.u(op::BITWISE_AND, id, k3);
        let j = self.u(op::SHIFT_RIGHT_LOGICAL, id, k2);
        let j = self.u(op::BITWISE_AND, j, k3);
        let first = self.u(op::I_SUB, k3, i);
        let first = self.u(op::I_SUB, first, j);
        let first = self.u(op::BITWISE_AND, first, k3);
        let (k0, k1) = (self.c_u32(0), self.c_u32(1));
        let maps: [Id; 4] = std::array::from_fn(|n| self.c_u32(bvh::vertex_map(n as u32)));
        let is0 = self.cmp(op::I_EQUAL, kind, k0);
        let is1 = self.cmp(op::I_EQUAL, kind, k1);
        let is2 = self.cmp(op::I_EQUAL, kind, k2);
        let map = self.sel(self.t.u32_, is2, maps[2], maps[3]);
        let map = self.sel(self.t.u32_, is1, maps[1], map);
        let map = self.sel(self.t.u32_, is0, maps[0], map);
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.u(op::SHIFT_LEFT_LOGICAL, n, k2);
            let vertex = self.u(op::SHIFT_RIGHT_LOGICAL, map, nibble);
            let vertex = self.u(op::BITWISE_AND, vertex, k15);
            let byte = self.u(op::I_MUL, vertex, k12);
            let words = self.node_words(node, Some(byte), 0, 3);
            let r: Vec<Id> = (0..3)
                .map(|a| {
                    let f = self.as_f(words[a]);
                    self.exact(op::F_SUB, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        let fzero = self.c_f32(0.0);
        let size = ray.direction.map(|d| self.ext(self.t.f32_, glsl::F_ABS, &[d]));
        let xy = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, size[0], size[1]);
        let xz = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, size[0], size[2]);
        let yz = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, size[1], size[2]);
        let z0 = self.and(xy, xz);
        let not_xy = self.not(xy);
        let z1 = self.and(not_xy, yz);
        let pick = |e: &mut Self, q: [Id; 3], n: usize| {
            let rest = e.sel(e.t.f32_, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            e.sel(e.t.f32_, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.cmp(op::F_ORD_LESS_THAN, dz, fzero);
        let axes = |e: &mut Self, q: [Id; 3]| {
            let (x, y) = (pick(e, q, 1), pick(e, q, 2));
            [
                e.sel(e.t.f32_, backwards, y, x),
                e.sel(e.t.f32_, backwards, x, y),
                pick(e, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.exact(op::F_MUL, d[0], sz);
        let sy = self.exact(op::F_MUL, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.exact(op::F_MUL, sx, r[2]);
            let x = self.exact(op::F_SUB, r[0], x);
            let y = self.exact(op::F_MUL, sy, r[2]);
            let y = self.exact(op::F_SUB, r[1], y);
            let z = self.exact(op::F_MUL, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        let cross = |e: &mut Self, p: Id, q: Id, r: Id, s: Id| {
            let a = e.exact(op::F_MUL, p, q);
            let b = e.exact(op::F_MUL, r, s);
            e.exact(op::F_SUB, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |e: &mut Self, p: u16| {
            let a = e.cmp(p, u, fzero);
            let b = e.cmp(p, v, fzero);
            let d = e.cmp(p, w, fzero);
            let a = e.or(a, b);
            e.or(a, d)
        };
        let behind = any(self, op::F_ORD_LESS_THAN);
        let before = any(self, op::F_ORD_GREATER_THAN);
        let outside = self.and(behind, before);
        let inside = self.not(outside);
        let det = self.exact(op::F_ADD, v, w);
        let det = self.exact(op::F_ADD, u, det);
        let t = self.exact(op::F_MUL, u, az);
        let t2 = self.exact(op::F_MUL, v, bz);
        let t = self.exact(op::F_ADD, t, t2);
        let t2 = self.exact(op::F_MUL, w, cz);
        let t = self.exact(op::F_ADD, t, t2);
        let front = self.cmp(op::F_ORD_GREATER_THAN, det, fzero);
        let front_ahead = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, t, fzero);
        let front = self.and(front, front_ahead);
        let back = self.cmp(op::F_ORD_LESS_THAN, det, fzero);
        let back_ahead = self.cmp(op::F_ORD_LESS_THAN_EQUAL, t, fzero);
        let back = self.and(back, back_ahead);
        let ahead = self.or(front, back);
        let hit = self.and(inside, ahead);
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let m = self.c_f32(bvh::MISS[n]);
            let f = self.sel(self.t.f32_, hit, out[n], m);
            self.as_u(f)
        })
    }
}
