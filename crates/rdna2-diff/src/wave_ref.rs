//! The reference for a whole synthetic program: rdna2-sem's whole-wave
//! interpreter (`rdna2_sem::wave`) runs the same machine code, with the
//! harness's buffer accesses served from the lane records (each lane's
//! `buffer_load_dword`/`buffer_store_dword` at `offen` address `lane × 64`
//! reads or writes its own record, active lanes only) and the scalar loads of
//! descriptors taken as no-ops (the reference never reads the descriptor).
//! `s_buffer_load_dwordx8` (the scalar programs) reads lane 0's record.
//!
//! So EXEC, VCC, SCC, modifiers, DPP and SDWA all come from rdna2-sem, not from
//! the harness.

use larp_shader::gfx10::{Encoding, Fields, Instruction, Operand};
use rdna2_sem::bv::C;
use rdna2_sem::wave::{self, Ext, Unsupported, Wave};

use crate::prog::RECORD_DWORDS;

struct Records<'a> {
    rec: &'a mut [[u32; RECORD_DWORDS]],
    /// Index of the wave's lane 0 among the records.
    base: usize,
}

impl Ext<C> for Records<'_> {
    fn exec(&mut self, w: &mut Wave<C>, inst: &Instruction, f: &Fields) -> Option<Result<(), Unsupported>> {
        let name = inst.name()?;
        match (inst.encoding, f) {
            (Encoding::Smem, Fields::Smem { data, .. }) if name.starts_with("s_load") => {
                let _ = data;
                Some(Ok(()))
            }
            (Encoding::Smem, Fields::Smem { data: Some(Operand::Scalar { code, dwords }), offset, .. })
                if name.starts_with("s_buffer_load") =>
            {
                let r = &self.rec[self.base];
                for k in 0..*dwords as usize {
                    let x = r.get(*offset as usize / 4 + k).copied().unwrap_or(0);
                    if let Err(e) = w.set_s(code + k as u8, &C::u32(x)) {
                        return Some(Err(e));
                    }
                }
                Some(Ok(()))
            }
            (Encoding::Mubuf, Fields::Buffer { data: Some(Operand::Vector { reg, .. }), addr: Operand::Vector { reg: a, .. }, offset, offen: true, idxen: false, .. }) => {
                let exec = w.exec_u();
                for l in 0..w.lanes {
                    if exec >> l & 1 == 0 {
                        continue;
                    }
                    let at = w.vu(*a as usize, l) as usize + *offset as usize;
                    let (lane, dw) = (at / (4 * RECORD_DWORDS), at % (4 * RECORD_DWORDS) / 4);
                    let Some(r) = self.rec.get_mut(lane) else { return Some(Err(Unsupported(format!("address {at:#x} past the records")))) };
                    let res = match name {
                        "buffer_load_dword" => w.set_v(*reg as usize, l, C::u32(r[dw])),
                        "buffer_store_dword" => {
                            r[dw] = w.vu(*reg as usize, l);
                            Ok(())
                        }
                        _ => Err(Unsupported(format!("{name} in the reference's record access"))),
                    };
                    if let Err(e) = res {
                        return Some(Err(e));
                    }
                }
                Some(Ok(()))
            }
            _ => None,
        }
    }
}

/// Runs `code` as the group's waves (`threads` lanes, `wave64` or 32 per wave),
/// v0 = the thread's index, over `rec` (one record per thread), under MODE `mode`.
pub fn run(code: &[u32], wave64: bool, threads: usize, mode: u32, rec: &mut [[u32; RECORD_DWORDS]]) -> Result<(), String> {
    let lanes = if wave64 { 64 } else { 32 };
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    for base in (0..threads).step_by(lanes) {
        let n = (threads - base).min(lanes) as u32;
        let mut w = Wave::<C>::new(lanes as u32, 32, mode);
        let exec = if n == 64 { !0u64 } else { (1u64 << n) - 1 };
        w.set_exec(&C::new(lanes as u32, u128::from(exec)));
        for l in 0..n {
            w.set_v(0, l, C::u32(base as u32 + l)).map_err(|e| e.to_string())?;
        }
        let mut ext = Records { rec: &mut *rec, base };
        wave::run_ext(&mut w, &bytes, 0, 100_000, &mut ext).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}
