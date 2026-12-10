//! Image instructions through descriptor arrays indexed by where the descriptor lies.
//!
//! An image descriptor (T#) or sampler (S#) is loaded by the program from a table in the
//! title's descriptor heap (`s_load_dwordx8` / `x4` from an address it computed). Its slot is
//! (address - heap address) / slot size: 32 bytes for views, 16 for samplers, the sizes the
//! layer gives its heaps (`larp-gpu` `descriptor`). That slot is the index into the host's
//! descriptor arrays (set 0), which a descriptor buffer (`VK_EXT_descriptor_buffer`) fills
//! slot for slot as the title writes its heap (V1-abi §3c): binding 0 every sampled image,
//! binding 1 every storage image (each image shape and numeric type is its own variable,
//! aliased on the binding; the host writes each slot's view as its T#'s type), binding 2 the
//! samplers. The heap addresses arrive as push constants beside `va_base`. Samplers the
//! program builds from constants (static samplers) are set 1 binding 0 (the pipeline's
//! embedded samplers), in the order `Spirv::static_samplers` lists them.
//!
//! Covered: `image_load`/`_mip` (a fetch), `image_store`/`_mip`, `image_sample_lz`/`_l`,
//! `image_sample_c_lz`/`_c_l`, `image_sample`/`_b`/`_c`/`_c_b` (implicit level: compute
//! derivatives over quads of four consecutive lanes, `DerivativeGroupLinearKHR`), `image_gather4_lz`/`_c_lz`, `image_get_resinfo`, of 1D, 1D
//! array, 2D, 2D array, cube (as its six-layer 2D array, the coordinates the program
//! computes) and 3D images. The host views are float views: a title format of integers would read through a
//! float view's bits (not yet told apart by the T#'s format).

use super::{Emit, Key, Why};
use crate::builder::{self as sb, Id, cap, decoration, op, storage};
use larp_shader::gfx10::{Fields, NULL, Operand};
use larp_shader::ir::{Inst, Reg};

/// The host's image arrays: sampled (fetch, sample, gather, size) or storage (store), by shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Class {
    Sampled2d = 0,
    Sampled2dArray = 1,
    Sampled3d = 2,
    Storage2d = 3,
    Storage2dArray = 4,
    Storage3d = 5,
    Sampled1d = 6,
    Sampled1dArray = 7,
    Storage1d = 8,
    Storage1dArray = 9,
}

/// The numeric type of an image array: float views, and the integer views (title formats
/// of unsigned or signed integers), which Vulkan reads only through arrays of that type.
/// An integer array's binding is its float class's plus 16 (unsigned) or 32 (signed).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Num {
    Float = 0,
    Uint = 1,
    Sint = 2,
}

const SAMPLER_BINDING: u32 = 2;
/// Every sampled image of every shape and numeric type (aliased variables, V1-abi §3c).
const SAMPLED_BINDING: u32 = 0;
/// Every storage image (aliased variables).
const STORAGE_BINDING: u32 = 1;
/// Samplers the program builds from constants (a root signature's static samplers): the host
/// makes them from [`crate::Spirv::static_samplers`], in that order.
const STATIC_SAMPLER_BINDING: u32 = 0;
/// The set of the static samplers (embedded immutable samplers, one set per pipeline).
const STATIC_SAMPLER_SET: u32 = 1;

enum Kind {
    Load {
        mip: bool,
    },
    Store {
        mip: bool,
    },
    Sample {
        cmp: bool,
        lod: bool,
    },
    /// Level from the quad's derivatives (`VK_KHR_compute_shader_derivatives`, quads of four
    /// consecutive lanes as the console's), with a bias operand or not.
    Implicit {
        cmp: bool,
        bias: bool,
    },
    Gather {
        cmp: bool,
    },
    Info,
}

impl Emit<'_> {
    /// The image type and descriptor array of a class of float views, made once.
    fn image_array(&mut self, class: Class) -> (Id, Id) {
        self.image_array_of(class, Num::Float)
    }

    /// The image type and descriptor array of a class and numeric type, made once.
    fn image_array_of(&mut self, class: Class, num: Num) -> (Id, Id) {
        if let Some(&x) = self.image_arrays.get(&(class, num)) {
            return x;
        }
        let (dim, arrayed, sampled) = match class {
            Class::Sampled2d => (1, false, 1),
            Class::Sampled2dArray => (1, true, 1),
            Class::Sampled3d => (2, false, 1),
            Class::Storage2d => (1, false, 2),
            Class::Storage2dArray => (1, true, 2),
            Class::Storage3d => (2, false, 2),
            Class::Sampled1d => (0, false, 1),
            Class::Sampled1dArray => (0, true, 1),
            Class::Storage1d => (0, false, 2),
            Class::Storage1dArray => (0, true, 2),
        };
        if dim == 0 {
            self.m.capability(if sampled == 1 {
                cap::SAMPLED_1D
            } else {
                cap::IMAGE_1D
            });
        }
        self.m.capability(cap::RUNTIME_DESCRIPTOR_ARRAY);
        if sampled == 2 {
            self.m.capability(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
        let ty = match num {
            Num::Float => self.t.f32_,
            Num::Uint => self.t.u32_,
            Num::Sint => self.m.type_int(32, true),
        };
        let img = self.m.type_image(ty, dim, arrayed, sampled);
        let arr = self.m.type_runtime_array(img);
        let ptr = self.m.type_pointer(storage::UNIFORM_CONSTANT, arr);
        let var = self.m.global_variable(ptr, storage::UNIFORM_CONSTANT);
        self.m.decorate(var, decoration::DESCRIPTOR_SET, &[0]);
        let binding = if sampled == 2 { STORAGE_BINDING } else { SAMPLED_BINDING };
        self.m.decorate(var, decoration::BINDING, &[binding]);
        let suffix = match num {
            Num::Float => "",
            Num::Uint => "_uint",
            Num::Sint => "_sint",
        };
        self.m.name(
            var,
            &format!("{}{suffix}", format!("{class:?}").to_lowercase()),
        );
        self.interface_extra.push(var);
        self.image_arrays.insert((class, num), (img, var));
        (img, var)
    }

    fn sampler_array(&mut self, binding: u32) -> (Id, Id) {
        if let Some(&x) = self.sampler_arrays.get(&binding) {
            return x;
        }
        self.m.capability(cap::RUNTIME_DESCRIPTOR_ARRAY);
        let ty = self.m.type_sampler();
        let arr = self.m.type_runtime_array(ty);
        let ptr = self.m.type_pointer(storage::UNIFORM_CONSTANT, arr);
        let var = self.m.global_variable(ptr, storage::UNIFORM_CONSTANT);
        let set = if binding == SAMPLER_BINDING { 0 } else { STATIC_SAMPLER_SET };
        self.m.decorate(var, decoration::DESCRIPTOR_SET, &[set]);
        self.m.decorate(var, decoration::BINDING, &[binding]);
        self.m.name(
            var,
            if binding == SAMPLER_BINDING {
                "samplers"
            } else {
                "static_samplers"
            },
        );
        self.interface_extra.push(var);
        self.sampler_arrays.insert(binding, (ty, var));
        (ty, var)
    }

    /// The heap slot of the descriptor in the registers `op` names: where the scalar load
    /// that made its first dword read it from, less the heap's address (push constant
    /// `member`), over the slot size (`1 << shift`).
    fn slot(&mut self, inst: &Inst, op_: &Operand, member: u32, shift: u32) -> Result<Id, Why> {
        let Operand::Scalar { code, .. } = *op_ else {
            return Err("a descriptor not in scalar registers");
        };
        if code == NULL {
            return Err("a null descriptor");
        }
        let v = inst.read(Reg::S(code)).ok_or("an unread descriptor")?;
        let Some(&(first, k)) = self.origins.get(&v) else {
            return Err(if member == 2 {
                "a sampler built in registers from values not constant"
            } else {
                "an image descriptor built in registers"
            });
        };
        // The whole descriptor as the load left it (no dword edited in registers).
        let Operand::Scalar { dwords, .. } = *op_ else {
            unreachable!()
        };
        for d in 1..dwords {
            let same = inst
                .read(Reg::S(code + d))
                .and_then(|x| self.origins.get(&x))
                .is_some_and(|&(f, j)| f == first && j == k + d);
            if !same {
                return Err(if member == 2 {
                    "an edited sampler descriptor"
                } else {
                    "an edited image descriptor (T# dwords changed in registers)"
                });
            }
        }
        let lo = self.get(Key::AddrLo(first))?;
        let hi = self.get(Key::AddrHi(first))?;
        let a = self.addr64(lo, hi);
        let a = if k == 0 {
            a
        } else {
            let d = self.c_u64(4 * u64::from(k));
            self.add64(a, d)
        };
        let pu64 = self.t.push_u64;
        let m = self.c_u32(member);
        let at = self.i(op::ACCESS_CHAIN, pu64, &[self.push, m]);
        let heap = self.i(op::LOAD, self.t.u64_, &[at]);
        let d = self.i(op::I_SUB, self.t.u64_, &[a, heap]);
        let sh = self.c_u64(u64::from(shift));
        let d = self.i(op::SHIFT_RIGHT_LOGICAL, self.t.u64_, &[d, sh]);
        let slot = self.i(op::U_CONVERT, self.t.u32_, &[d]);
        Ok(if self.model && member == 1 { self.model_slot(slot) } else { slot })
    }

    fn image_of(&mut self, class: Class, slot: Id) -> Id {
        self.image_of_num(class, Num::Float, slot)
    }

    fn image_of_num(&mut self, class: Class, num: Num, slot: Id) -> Id {
        let (img, var) = self.image_array_of(class, num);
        let p = self.m.type_pointer(storage::UNIFORM_CONSTANT, img);
        let at = self.i(op::ACCESS_CHAIN, p, &[var, slot]);
        self.i(op::LOAD, img, &[at])
    }

    /// Whether the image descriptor in the registers `rsrc` names is of a title format of
    /// unsigned, or of signed, integers: its FORMAT (T# dword 1 bits 20-28, GFX10's unified
    /// formats, the buffer formats' numbering below 128) through the format table.
    fn integer_view(&mut self, inst: &Inst, rsrc: &Operand) -> Result<(Id, Id), Why> {
        let d1 = self.operand(inst, rsrc, 1)?;
        let fmt = self.field(d1, 20, 9);
        let e = self.format_entry(fmt);
        let limit = self.c_u32(128);
        let listed = self.cmp(op::U_LESS_THAN, fmt, limit);
        let numeric = self.field(e, 24, 3);
        let (four, five) = (self.c_u32(4), self.c_u32(5));
        let u = self.cmp(op::I_EQUAL, numeric, four);
        let s = self.cmp(op::I_EQUAL, numeric, five);
        Ok((self.and(listed, u), self.and(listed, s)))
    }

    /// `make` for the float, unsigned or signed array, whichever the view's format picks,
    /// each in a branch of its own (only the array that holds the view is touched); the
    /// results (four dwords) joined.
    fn by_view(
        &mut self,
        (u, s): (Id, Id),
        make: &mut dyn FnMut(&mut Self, Num) -> Option<Id>,
    ) -> Option<Id> {
        let not_u = self.not(u);
        let not_s = self.not(s);
        let float = self.and(not_u, not_s);
        let only_s = self.and(not_u, s);
        let mut joined: Option<Id> = None;
        for (num, c) in [(Num::Float, float), (Num::Uint, u), (Num::Sint, only_s)] {
            let scope = self.begin_if(c);
            let r = make(self, num);
            let otherwise = joined.unwrap_or_else(|| self.m.constant_null(self.t.v4u32));
            let out = match r {
                Some(r) => Some(self.end_if(scope, &[(self.t.v4u32, r, otherwise)])[0]),
                None => {
                    self.end_if(scope, &[]);
                    None
                }
            };
            if r.is_some() {
                joined = out;
            }
        }
        joined
    }

    pub(super) fn image(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name.starts_with("image_bvh") {
            return self.bvh(inst, g);
        }
        if *tfe || *lwe {
            return Err("an image access with TFE or LWE");
        }
        let kind = match name {
            "image_load" => Kind::Load { mip: false },
            "image_load_mip" => Kind::Load { mip: true },
            "image_store" => Kind::Store { mip: false },
            "image_store_mip" => Kind::Store { mip: true },
            "image_sample_lz" => Kind::Sample {
                cmp: false,
                lod: false,
            },
            "image_sample_l" => Kind::Sample {
                cmp: false,
                lod: true,
            },
            "image_sample_c_lz" => Kind::Sample {
                cmp: true,
                lod: false,
            },
            "image_sample_c_l" => Kind::Sample {
                cmp: true,
                lod: true,
            },
            "image_sample" => Kind::Implicit {
                cmp: false,
                bias: false,
            },
            "image_sample_b" => Kind::Implicit {
                cmp: false,
                bias: true,
            },
            "image_sample_c" => Kind::Implicit {
                cmp: true,
                bias: false,
            },
            "image_sample_c_b" => Kind::Implicit {
                cmp: true,
                bias: true,
            },
            "image_gather4_lz" => Kind::Gather { cmp: false },
            "image_gather4_c_lz" => Kind::Gather { cmp: true },
            "image_get_resinfo" => Kind::Info,
            _ => return Err(name),
        };
        // GFX10 dims: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array.
        let (coords, shape) = match dim {
            0 => (1usize, 3u8),
            1 => (2, 0),
            2 => (3, 2),
            3 | 5 => (3, 1),
            4 => (2, 4),
            _ => return Err("a multisampled image"),
        };
        if *unorm
            && matches!(
                kind,
                Kind::Sample { .. } | Kind::Implicit { .. } | Kind::Gather { .. }
            )
        {
            return Err("unnormalized sampling coordinates");
        }
        self.stats.image_ops += 1;
        let slot = self.slot(inst, rsrc, 1, 5)?;
        // The address dwords, in order.
        let mut a = Vec::new();
        for o in addr {
            let n = match *o {
                Operand::Vector { dwords, .. } => dwords,
                _ => 1,
            };
            for k in 0..n {
                a.push(self.operand(inst, o, k)?);
            }
        }
        if *a16 {
            // 16-bit address components, two to a dword, after the 32-bit ones (bias and
            // depth reference keep 32 bits).
            let pre = match kind {
                Kind::Sample { cmp, .. } | Kind::Gather { cmp } => usize::from(cmp),
                Kind::Implicit { cmp, bias } => usize::from(cmp) + usize::from(bias),
                _ => 0,
            };
            let float = matches!(
                kind,
                Kind::Sample { .. } | Kind::Implicit { .. } | Kind::Gather { .. }
            );
            let mut wide = a[..pre.min(a.len())].to_vec();
            for &d in a.iter().skip(pre) {
                for hi in [false, true] {
                    let x = if float {
                        let h = self.half(d, hi);
                        let f = self.i(op::F_CONVERT, self.t.f32_, &[h]);
                        self.as_u(f)
                    } else {
                        let x = if hi {
                            let s = self.c_u32(16);
                            self.u(op::SHIFT_RIGHT_LOGICAL, d, s)
                        } else {
                            d
                        };
                        let m = self.c_u32(0xFFFF);
                        self.u(op::BITWISE_AND, x, m)
                    };
                    wide.push(x);
                }
            }
            a = wide;
        }
        if *d16 && matches!(kind, Kind::Info) {
            return Err("a 16-bit image size query");
        }
        let need = coords
            + match kind {
                Kind::Load { mip } | Kind::Store { mip } => usize::from(mip),
                Kind::Sample { cmp, lod } => usize::from(cmp) + usize::from(lod),
                Kind::Implicit { cmp, bias } => usize::from(cmp) + usize::from(bias),
                Kind::Gather { cmp } => usize::from(cmp),
                Kind::Info => 1 - coords,
            };
        if a.len() < need {
            return Err("an image address shorter than its kind");
        }
        let channels: Vec<u32> = (0..4).filter(|c| dmask >> c & 1 != 0).collect();
        let v4f = self.m.type_vector(self.t.f32_, 4);
        let reg = first_vector(data).ok_or("an image data register")?;
        let lod_op = sb::IMAGE_OPERANDS_LOD;
        match kind {
            Kind::Store { mip } => {
                let class = [
                    Class::Storage2d,
                    Class::Storage2dArray,
                    Class::Storage3d,
                    Class::Storage1d,
                    Class::Storage1dArray,
                ][usize::from(shape)];
                let view = self.integer_view(inst, rsrc)?;
                let c = self.ivec(&a[..coords]);
                let z = self.c_f32(0.0);
                let mut texel = [z; 4];
                for (k, &ch) in channels.iter().enumerate() {
                    texel[ch as usize] = if *d16 {
                        // Two 16-bit channels to a dword.
                        let x = self.operand(inst, data, (k / 2) as u8)?;
                        let h = self.half(x, k % 2 == 1);
                        self.i(op::F_CONVERT, self.t.f32_, &[h])
                    } else {
                        let x = self.operand(inst, data, k as u8)?;
                        self.as_f(x)
                    };
                }
                let t = self.i(op::COMPOSITE_CONSTRUCT, v4f, &texel);
                let scope = g.map(|g| self.begin_if(g));
                self.by_view(view, &mut |e, num| {
                    let img = e.image_of_num(class, num, slot);
                    let t = match num {
                        Num::Float => t,
                        Num::Uint => e.i(op::BITCAST, e.t.v4u32, &[t]),
                        Num::Sint => {
                            let i32_ = e.m.type_int(32, true);
                            let v4i = e.m.type_vector(i32_, 4);
                            e.i(op::BITCAST, v4i, &[t])
                        }
                    };
                    let mut ops = vec![img, c, t];
                    if mip {
                        ops.extend([lod_op, a[coords]]);
                    }
                    e.body.put(op::IMAGE_WRITE, &ops);
                    None
                });
                if let Some(s) = scope {
                    self.end_if(s, &[]);
                }
                return Ok(());
            }
            Kind::Info => {
                self.m.capability(cap::IMAGE_QUERY);
                let class = [
                    Class::Sampled2d,
                    Class::Sampled2dArray,
                    Class::Sampled3d,
                    Class::Sampled1d,
                    Class::Sampled1dArray,
                ][usize::from(shape)];
                let img = self.image_of(class, slot);
                let vt = [self.t.u32_, self.t.v2u32, self.t.v3u32][coords - 1];
                let size = self.i(op::IMAGE_QUERY_SIZE_LOD, vt, &[img, a[0]]);
                let levels = self.i(op::IMAGE_QUERY_LEVELS, self.t.u32_, &[img]);
                let mut all = Vec::new();
                for c in 0..coords as u32 {
                    all.push(if coords == 1 {
                        size
                    } else {
                        self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[size, c])
                    });
                }
                while all.len() < 3 {
                    all.push(self.c_u32(1));
                }
                all.push(levels);
                let words: Vec<Id> = channels.iter().map(|&c| all[c as usize]).collect();
                return self.image_out(inst, reg, &words, g);
            }
            _ => {}
        }
        // Reads: computed under the guard.
        let class = [
            Class::Sampled2d,
            Class::Sampled2dArray,
            Class::Sampled3d,
            Class::Sampled1d,
            Class::Sampled1dArray,
        ][usize::from(shape)];
        // A fetch reads the array its view's format picks (`by_view`); the rest read floats.
        let fetch_view = match kind {
            Kind::Load { .. } => Some(self.integer_view(inst, rsrc)?),
            _ => None,
        };
        let img = if fetch_view.is_some() {
            0
        } else {
            self.image_of(class, slot)
        };
        let sampled = match kind {
            Kind::Sample { .. } | Kind::Implicit { .. } | Kind::Gather { .. } => {
                let s_op = sampler.as_ref().ok_or("a sampler operand")?;
                let (s_slot, binding) = match self.static_sampler(inst, s_op) {
                    Some(i) => (self.c_u32(i), STATIC_SAMPLER_BINDING),
                    None => (self.slot(inst, s_op, 2, 4)?, SAMPLER_BINDING),
                };
                let (sty, svar) = self.sampler_array(binding);
                let p = self.m.type_pointer(storage::UNIFORM_CONSTANT, sty);
                let at = self.i(op::ACCESS_CHAIN, p, &[svar, s_slot]);
                let s = self.i(op::LOAD, sty, &[at]);
                Some(s)
            }
            _ => None,
        };
        let results = channels.len().max(if matches!(kind, Kind::Gather { .. }) {
            4
        } else {
            0
        });
        let regs = if *d16 { results.div_ceil(2) } else { results };
        let olds: Vec<Id> = (0..regs)
            .map(|k| match inst.read(nth_v(reg, k as u8)) {
                Some(o) => self.data(o),
                None => Ok(self.c_u32(0)),
            })
            .collect::<Result<_, _>>()?;
        // Operands first, then the guarded read itself.
        let (coord, dref, lod) = match kind {
            Kind::Load { mip } => {
                let c = self.ivec(&a[..coords]);
                let l = if mip { a[coords] } else { self.c_u32(0) };
                (c, None, l)
            }
            Kind::Sample { cmp, lod } => {
                let at = usize::from(cmp);
                let c = self.fvec(&a[at..at + coords]);
                let d = cmp.then(|| self.as_f(a[0]));
                let l = if lod {
                    self.as_f(a[at + coords])
                } else {
                    self.c_f32(0.0)
                };
                (c, d, l)
            }
            Kind::Implicit { cmp, bias } => {
                let at = usize::from(cmp) + usize::from(bias);
                let c = self.fvec(&a[at..at + coords]);
                let d = cmp.then(|| self.as_f(a[usize::from(bias)]));
                let b = if bias {
                    self.as_f(a[0])
                } else {
                    self.c_f32(0.0)
                };
                self.derivatives = true;
                (c, d, b)
            }
            Kind::Gather { cmp } => {
                let at = usize::from(cmp);
                let c = self.fvec(&a[at..at + coords]);
                let d = cmp.then(|| self.as_f(a[0]));
                (c, d, self.c_u32(0))
            }
            _ => unreachable!(),
        };
        let component = channels.first().copied().unwrap_or(0);
        let k_comp = self.c_u32(component);
        let scope = g.map(|g| self.begin_if(g));
        // Combined in the block that samples, as SPIR-V requires.
        let sampled = match sampled {
            Some(s) => {
                let (img_ty, _) = self.image_array(class);
                let sit = self.m.type_sampled_image(img_ty);
                Some(self.i(op::SAMPLED_IMAGE, sit, &[img, s]))
            }
            None => None,
        };
        let texel = match kind {
            Kind::Load { .. } => {
                let view = fetch_view.expect("a fetch's view");
                let raw = self
                    .by_view(view, &mut |e, num| {
                        let img = e.image_of_num(class, num, slot);
                        let ty = match num {
                            Num::Float => v4f,
                            Num::Uint => e.t.v4u32,
                            Num::Sint => {
                                let i32_ = e.m.type_int(32, true);
                                e.m.type_vector(i32_, 4)
                            }
                        };
                        let r = e.i(op::IMAGE_FETCH, ty, &[img, coord, lod_op, lod]);
                        Some(if num == Num::Uint {
                            r
                        } else {
                            e.i(op::BITCAST, e.t.v4u32, &[r])
                        })
                    })
                    .expect("a fetch's texel");
                self.i(op::BITCAST, v4f, &[raw])
            }
            Kind::Sample { .. } => {
                let si = sampled.expect("sampled");
                match dref {
                    None => self.i(
                        op::IMAGE_SAMPLE_EXPLICIT_LOD,
                        v4f,
                        &[si, coord, lod_op, lod],
                    ),
                    Some(d) => {
                        let r = self.i(
                            op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                            self.t.f32_,
                            &[si, coord, d, lod_op, lod],
                        );
                        let z = self.c_f32(0.0);
                        let one = self.c_f32(1.0);
                        self.i(op::COMPOSITE_CONSTRUCT, v4f, &[r, z, z, one])
                    }
                }
            }
            Kind::Implicit { bias, .. } => {
                let si = sampled.expect("sampled");
                let mut ops = vec![si, coord];
                if let Some(d) = dref {
                    ops.push(d);
                }
                if bias {
                    ops.extend([sb::IMAGE_OPERANDS_BIAS, lod]);
                }
                match dref {
                    None => self.i(op::IMAGE_SAMPLE_IMPLICIT_LOD, v4f, &ops),
                    Some(_) => {
                        let r = self.i(op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t.f32_, &ops);
                        let z = self.c_f32(0.0);
                        let one = self.c_f32(1.0);
                        self.i(op::COMPOSITE_CONSTRUCT, v4f, &[r, z, z, one])
                    }
                }
            }
            Kind::Gather { .. } => {
                let si = sampled.expect("sampled");
                match dref {
                    None => self.i(op::IMAGE_GATHER, v4f, &[si, coord, k_comp]),
                    Some(d) => self.i(op::IMAGE_DREF_GATHER, v4f, &[si, coord, d]),
                }
            }
            _ => unreachable!(),
        };
        let gather = matches!(kind, Kind::Gather { .. });
        let picks: Vec<u32> = if gather {
            vec![0, 1, 2, 3]
        } else {
            channels.clone()
        };
        let mut words = Vec::new();
        for &c in &picks {
            let f = self.i(op::COMPOSITE_EXTRACT, self.t.f32_, &[texel, c]);
            words.push(self.as_u(f));
        }
        // 16-bit results: two to a dword, each the f32 rounded to f16.
        let words = if *d16 {
            let v2h = self.t.v2f16;
            let zero = self.m.constant(self.t.f16_, 0);
            words
                .chunks(2)
                .map(|pair| {
                    let halves: Vec<Id> = pair
                        .iter()
                        .map(|&w| {
                            let f = self.as_f(w);
                            self.i(op::F_CONVERT, self.t.f16_, &[f])
                        })
                        .collect();
                    let hi = halves.get(1).copied().unwrap_or(zero);
                    let p = self.i(op::COMPOSITE_CONSTRUCT, v2h, &[halves[0], hi]);
                    self.i(op::BITCAST, self.t.u32_, &[p])
                })
                .collect()
        } else {
            words
        };
        let words = match scope {
            Some(s) => {
                let pairs: Vec<(Id, Id, Id)> = words
                    .iter()
                    .zip(&olds)
                    .map(|(&w, &o)| (self.t.u32_, w, o))
                    .collect();
                self.end_if(s, &pairs)
            }
            None => words,
        };
        self.image_out(inst, reg, &words, None)
    }

    /// The index of a sampler the program builds from constants, made once per distinct one.
    fn static_sampler(&mut self, inst: &Inst, op_: &Operand) -> Option<u32> {
        let Operand::Scalar { code, .. } = *op_ else {
            return None;
        };
        let mut words = [0u32; 4];
        for (d, w) in words.iter_mut().enumerate() {
            let v = inst.read(Reg::S(code + d as u8))?;
            *w = *self.constants.get(&v)?;
        }
        Some(
            match self.static_samplers.iter().position(|s| *s == words) {
                Some(i) => i as u32,
                None => {
                    self.static_samplers.push(words);
                    self.static_samplers.len() as u32 - 1
                }
            },
        )
    }

    fn image_out(&mut self, inst: &Inst, reg: Reg, words: &[Id], g: Option<Id>) -> Result<(), Why> {
        for (k, &w) in words.iter().enumerate() {
            let r = nth_v(reg, k as u8);
            let x = match (g, inst.read(r)) {
                (Some(gc), Some(o)) => {
                    let old = self.data(o)?;
                    self.sel(self.t.u32_, gc, w, old)
                }
                _ => w,
            };
            if let Some(v) = inst.write(r) {
                self.define(Key::Data(v), x);
            }
        }
        Ok(())
    }

    fn ivec(&mut self, a: &[Id]) -> Id {
        match a.len() {
            1 => a[0],
            2 => self.i(op::COMPOSITE_CONSTRUCT, self.t.v2u32, a),
            _ => self.i(op::COMPOSITE_CONSTRUCT, self.t.v3u32, &a[..3]),
        }
    }

    fn fvec(&mut self, a: &[Id]) -> Id {
        let f: Vec<Id> = a.iter().map(|&x| self.as_f(x)).collect();
        match f.len() {
            1 => f[0],
            2 => self.i(op::COMPOSITE_CONSTRUCT, self.t.v2f32, &f),
            _ => {
                let v3 = self.m.type_vector(self.t.f32_, 3);
                self.i(op::COMPOSITE_CONSTRUCT, v3, &f[..3])
            }
        }
    }
}

fn first_vector(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        _ => None,
    }
}

fn nth_v(r: Reg, k: u8) -> Reg {
    match r {
        Reg::V(v) => Reg::V(v + k),
        other => other,
    }
}
