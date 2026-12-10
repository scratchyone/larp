//! Reduced programs from the synthetic GFX10 fuzzer (HOME-3040, `larp-shader-fuzz`): generated
//! code only, no title data. Each translated to a refusal it should not have.

/// A compute program (fuzzer seed 100289, reduced) whose waterfall and per-lane loops join
/// descriptor copies in phis that `resource::propagate_copies` once flipped between a copy
/// and their own value every round, until "copies that do not settle".
#[test]
fn copies_through_looping_phis_settle() {
    let container = include_bytes!("fuzz_repros/seed100289-reduced.dxbc");
    larp_shader::emit::set_host_max_wave(32);
    if let Err(e) = larp_shader::emit::translate(container) {
        assert!(!e.to_string().contains("copies that do not settle"), "{e}");
    }
}
