// SPDX-License-Identifier: GPL-3.0-or-later
//! The memory instructions in the whole-wave interpreter: an [`Ext`] that fetches
//! a memory instruction's operands from the [`Wave`], calls [`crate::mem`]
//! and writes the returned destination dwords back. Every memory instruction
//! completes at issue, in program order; `MemState::effects` is the per-lane log
//! of writes in that order.

use larp_shader::gfx10::{Encoding, Fields, Instruction, Operand};

use crate::bv::Bv;
use crate::mem::{self, MemState, WaveIn};
use crate::wave::{Ext, LitKind, Reading, Unsupported, Wave, code, scalar_src};

/// Memory, LDS, images and exports for [`crate::wave::run_ext`].
pub struct MemExt<B: Bv> {
    pub st: MemState<B>,
}

impl<B: Bv> MemExt<B> {
    pub fn new(st: MemState<B>) -> Self {
        MemExt { st }
    }
}

fn err(e: mem::Unsupported) -> Unsupported {
    Unsupported(e.0.to_string())
}

fn vreg(o: &Operand) -> Result<(usize, u32), Unsupported> {
    match o {
        Operand::Vector { reg, dwords } => Ok((*reg as usize, *dwords as u32)),
        _ => Err(Unsupported(format!("vector operand {o:?}"))),
    }
}

/// `n` dwords of VGPRs from `r` in lane `l`.
fn vdw<B: Reading>(w: &Wave<B>, r: usize, n: usize, l: u32) -> Result<Vec<B>, Unsupported> {
    (0..n).map(|k| w.v(r + k, l)).collect()
}

fn write_back<B: Reading>(w: &mut Wave<B>, r: usize, new: &[Vec<B>]) -> Result<(), Unsupported> {
    for (l, dws) in new.iter().enumerate() {
        for (k, x) in dws.iter().enumerate() {
            w.set_v(r + k, l as u32, x.clone())?;
        }
    }
    Ok(())
}

fn sregs<B: Reading, const N: usize>(w: &Wave<B>, o: &Operand) -> Result<[B; N], Unsupported> {
    match o {
        Operand::Scalar { code: c, .. } => {
            let v: Vec<B> = (0..N)
                .map(|k| {
                    if (*c as usize + k) < 128 {
                        w.s(c + k as u8)
                    } else {
                        B::zero(32)
                    }
                })
                .collect();
            Ok(v.try_into().unwrap_or_else(|_| unreachable!()))
        }
        _ => Err(Unsupported(format!("scalar resource {o:?}"))),
    }
}

impl<B: Reading> Ext<B> for MemExt<B> {
    fn exec(
        &mut self,
        w: &mut Wave<B>,
        inst: &Instruction,
        f: &Fields,
    ) -> Option<Result<(), Unsupported>> {
        let name = inst.name()?;
        let wi = WaveIn {
            lanes: w.lanes,
            exec: w.exec(),
            m0: w.m0(),
        };
        let r = match f {
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                ..
            } => (|| {
                let Some(Operand::Scalar { code: d, .. }) = data else {
                    return Err(Unsupported(format!("{name}: no SDATA")));
                };
                let Operand::Scalar { code: b, dwords } = base else {
                    return Err(Unsupported("SBASE".into()));
                };
                let base: Vec<B> = (0..*dwords).map(|k| w.s(b + k)).collect();
                let so = match soffset {
                    Operand::Scalar { code: c, .. } if *c == code::NULL => B::zero(32),
                    o => scalar_src(w, o, 32, LitKind::Unsigned)?,
                };
                let out = mem::smem::smem(&self.st, name, &base, *offset, &so).map_err(err)?;
                for (k, x) in out.into_iter().enumerate() {
                    w.set_s(d + k as u8, &x)?;
                }
                Ok(())
            })(),
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offset,
                offen,
                idxen,
                format,
                lds,
                tfe,
                cache,
            } => (|| {
                let bf = mem::buffer::BufFields {
                    offset: *offset,
                    offen: *offen,
                    idxen: *idxen,
                    glc: cache.glc,
                    slc: cache.slc,
                    dlc: cache.dlc,
                    lds: *lds,
                    tfe: *tfe,
                    format: *format,
                };
                let n =
                    mem::buffer::vdata_dwords(name, &bf).ok_or_else(|| Unsupported(name.into()))?;
                let m = mem::buffer::vaddr_dwords(&bf);
                let (dr, _) = match data {
                    Some(d) => vreg(d)?,
                    None => (0, 0),
                };
                let (ar, _) = if m > 0 { vreg(addr)? } else { (0, 0) };
                let rs: [B; 4] = sregs(w, rsrc)?;
                let so = scalar_src(w, soffset, 32, LitKind::Unsigned)?;
                let lanes = (0..w.lanes)
                    .map(|l| {
                        Ok(mem::buffer::BufLane {
                            vaddr: vdw(w, ar, m, l)?,
                            vdata: vdw(w, dr, n, l)?,
                        })
                    })
                    .collect::<Result<Vec<_>, Unsupported>>()?;
                let out = mem::buffer::buffer(&mut self.st, &wi, name, &bf, &rs, &so, &lanes)
                    .map_err(err)?;
                write_back(w, dr, &out)
            })(),
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                offset,
                lds,
                cache,
            } if inst.encoding == Encoding::Global => (|| {
                let sa = match saddr {
                    Some(Operand::Scalar { code: c, .. }) if *c != code::NULL && *c != 0x7f => {
                        Some(sregs::<B, 2>(
                            w,
                            &Operand::Scalar {
                                code: *c,
                                dwords: 2,
                            },
                        )?)
                    }
                    _ => None,
                };
                let ff = mem::flat::FlatFields {
                    offset: *offset,
                    saddr: sa.is_some(),
                    glc: cache.glc,
                    slc: cache.slc,
                    dlc: cache.dlc,
                    lds: *lds,
                };
                let (na, nd, nv) =
                    mem::flat::shape(name, &ff).ok_or_else(|| Unsupported(name.into()))?;
                let reg = |o: &Option<Operand>| {
                    o.as_ref()
                        .map(vreg)
                        .transpose()
                        .map(|x| x.map_or(0, |(r, _)| r))
                };
                let (ar, dr, vr) = (reg(addr)?, reg(data)?, reg(dst)?);
                let lanes = (0..w.lanes)
                    .map(|l| {
                        Ok(mem::flat::FlatLane {
                            vaddr: vdw(w, ar, na, l)?,
                            vdata: vdw(w, dr, nd, l)?,
                            vdst: vdw(w, vr, nv, l)?,
                        })
                    })
                    .collect::<Result<Vec<_>, Unsupported>>()?;
                let out = mem::flat::global(&mut self.st, &wi, name, &ff, sa.as_ref(), &lanes)
                    .map_err(err)?;
                if nv > 0 {
                    write_back(w, vr, &out)
                } else {
                    Ok(())
                }
            })(),
            Fields::Ds {
                dst,
                addr,
                data,
                offset0,
                offset1,
                gds,
            } => (|| {
                let df = mem::ds::DsFields {
                    offset0: *offset0,
                    offset1: *offset1,
                    gds: *gds,
                };
                let (n0, n1, nv) = mem::ds::shape(name).ok_or_else(|| Unsupported(name.into()))?;
                let ar = match addr {
                    Some(a) => vreg(a)?.0,
                    None => 0,
                };
                let d0 = data.first().map(vreg).transpose()?.map_or(0, |x| x.0);
                let d1 = data.get(1).map(vreg).transpose()?.map_or(0, |x| x.0);
                let vr = dst.as_ref().map(vreg).transpose()?.map_or(0, |x| x.0);
                let lanes = (0..w.lanes)
                    .map(|l| {
                        Ok(mem::ds::DsLane {
                            addr: if addr.is_some() {
                                w.v(ar, l)?
                            } else {
                                B::zero(32)
                            },
                            data0: vdw(w, d0, n0, l)?,
                            data1: vdw(w, d1, n1, l)?,
                            vdst: vdw(w, vr, nv, l)?,
                        })
                    })
                    .collect::<Result<Vec<_>, Unsupported>>()?;
                let out = mem::ds::ds(&mut self.st, &wi, name, &df, &lanes).map_err(err)?;
                if nv > 0 {
                    write_back(w, vr, &out)
                } else {
                    Ok(())
                }
            })(),
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                dmask,
                dim,
                unorm,
                r128,
                a16,
                d16,
                tfe,
                lwe,
                cache,
            } => (|| {
                let imf = mem::image::ImgFields {
                    dmask: *dmask,
                    dim: *dim,
                    unorm: *unorm,
                    r128: *r128,
                    a16: *a16,
                    d16: *d16,
                    tfe: *tfe,
                    lwe: *lwe,
                    glc: cache.glc,
                    slc: cache.slc,
                    dlc: cache.dlc,
                };
                let n =
                    mem::image::vdata_dwords(name, &imf).ok_or_else(|| Unsupported(name.into()))?;
                let (dr, _) = vreg(data)?;
                let rs: [B; 8] = if *r128 {
                    let r4: [B; 4] = sregs(w, rsrc)?;
                    [
                        r4[0].clone(),
                        r4[1].clone(),
                        r4[2].clone(),
                        r4[3].clone(),
                        B::zero(32),
                        B::zero(32),
                        B::zero(32),
                        B::zero(32),
                    ]
                } else {
                    sregs(w, rsrc)?
                };
                let sp: Option<[B; 4]> = sampler.as_ref().map(|s| sregs(w, s)).transpose()?;
                let lanes = (0..w.lanes)
                    .map(|l| {
                        let mut a = Vec::new();
                        for o in addr {
                            let (r, n) = vreg(o)?;
                            a.extend(vdw(w, r, n as usize, l)?);
                        }
                        Ok(mem::image::ImgLane {
                            addr: a,
                            vdata: vdw(w, dr, n, l)?,
                        })
                    })
                    .collect::<Result<Vec<_>, Unsupported>>()?;
                let out =
                    mem::image::image(&mut self.st, &wi, name, &imf, &rs, sp.as_ref(), &lanes)
                        .map_err(err)?;
                write_back(w, dr, &out)
            })(),
            Fields::Exp {
                target,
                src,
                compr,
                done,
                vm,
            } => (|| {
                let en = (0..4).fold(0u8, |m, i| m | (src[i].is_some() as u8) << i);
                let ef = mem::export::ExpFields {
                    target: *target,
                    en,
                    compr: *compr,
                    done: *done,
                    vm: *vm,
                };
                let field = |i: usize| -> Result<Option<Vec<B>>, Unsupported> {
                    match &src[i] {
                        Some(o) => {
                            let (r, _) = vreg(o)?;
                            Ok(Some(
                                (0..w.lanes)
                                    .map(|l| w.v(r, l))
                                    .collect::<Result<Vec<_>, _>>()?,
                            ))
                        }
                        None => Ok(None),
                    }
                };
                let vsrc = if *compr {
                    [field(0)?.or(field(1)?), field(2)?.or(field(3)?), None, None]
                } else {
                    [field(0)?, field(1)?, field(2)?, field(3)?]
                };
                mem::export::export(&mut self.st, &wi, &ef, vsrc);
                Ok(())
            })(),
            _ => return None,
        };
        Some(r)
    }
}
