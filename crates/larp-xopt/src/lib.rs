//! Exact, profile-guided layout optimisation of a title's x86-64 code.
//!
//! The title's code was compiled and laid out for the console's processor.
//! This crate moves the functions a sampled profile finds hot next to each
//! other, in call-chain order, byte for byte (the `rewrite` module), and
//! proves for each moved function, by translation validation that reads
//! only the old and new images (`validate`), that it runs the same
//! instructions on the same data. It works on any x86-64 PE image and knows
//! nothing about a particular title.

pub mod analyze;
pub mod layout;
pub mod pe;
pub mod rewrite;
pub mod switch;
pub mod validate;
