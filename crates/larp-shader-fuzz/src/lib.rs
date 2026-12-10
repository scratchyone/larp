//! Synthetic GFX10 (RDNA2) console shader programs for testing translators.
//!
//! No title code or data lives here. [`profile`] measures shape statistics
//! (counts only) on the user's own programs; the generator follows such a
//! profile, or a built-in generic one, to make random but valid programs;
//! the differential harness runs two translators on them and compares.

pub mod check;
pub mod container;
pub mod corpus;
pub mod diff;
pub mod encode;
pub mod profile;
pub mod shape;
pub mod synth;
