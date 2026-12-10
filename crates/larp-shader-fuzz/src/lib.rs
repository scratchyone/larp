// SPDX-License-Identifier: GPL-3.0-or-later
//! Synthetic GFX10 (RDNA2) console shader programs for testing translators.
//!
//! No title code or data lives here. [`profile`] measures shape statistics
//! (counts only) of the user's own programs, read by [`corpus`].

pub mod corpus;
pub mod profile;
