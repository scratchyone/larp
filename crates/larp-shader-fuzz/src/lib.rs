// SPDX-License-Identifier: GPL-3.0-or-later
//! Synthetic GFX10 (RDNA2) console shader programs for testing translators.
//!
//! No title code or data lives here. [`profile`] measures shape statistics
//! (counts only) of the user's own programs, read by [`corpus`].
//! [`encode`] is the inverse of larp's GFX10 decoder, checked against it on
//! every call and against LLVM's AMDGPU disassembler offline.

pub mod corpus;
pub mod encode;
pub mod profile;
