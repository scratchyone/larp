// SPDX-License-Identifier: GPL-3.0-or-later
//! framec: offline whole-frame dataflow IR and analyses over larp frame
//! tapes. Generic: reads whatever a
//! user's own capture recorded; nothing title-specific lives here.

pub mod dead;
pub mod fnv;
pub mod ir;
pub mod locality;
pub mod report;
pub mod sched;
pub mod spanmap;
pub mod structure;
pub mod synth;
pub mod t1;
pub mod tape;
pub mod timing;
