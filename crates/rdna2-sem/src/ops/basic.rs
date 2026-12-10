// SPDX-License-Identifier: GPL-3.0-or-later
//! A first handful of opcodes, one per shape, as the pattern for the family modules.
//! The float ones moved to `farith`, the integer ones (`v_add_nc_u32`,
//! `v_cndmask_b32`) to `int`.

use super::Op;

pub fn ops() -> Vec<Op> {
    Vec::new()
}
