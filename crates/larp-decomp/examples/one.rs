//! one <container file>: the checker on one container, timed by phase (LiftEmit, then SelfCheck).
use larp_decomp::check::{LiftEmit, Policy, SelfCheck, translate_measured_with};

fn main() {
    let path = std::env::args().nth(1).expect("container");
    let c = std::fs::read(path).unwrap();
    larp_shader::emit::set_host_max_wave(32);
    let policy = Policy::default();
    for (name, lift) in [("lift", true), ("self", false)] {
        let t = std::time::Instant::now();
        let m = if lift {
            translate_measured_with(&c, &mut LiftEmit, &policy)
        } else {
            translate_measured_with(&c, &mut SelfCheck, &policy)
        };
        eprintln!(
            "{name}: {} {} | ref {:.0} lift {:.0} emit {:.0} validate {:.0} (smt {:.0} diff {:.0}) total {:.0} ms",
            m.verdict.label(),
            m.verdict.reason().chars().take(120).collect::<String>(),
            m.ms_reference, m.ms_lift, m.ms_opt_emit, m.ms_validate, m.ms_smt, m.ms_diff,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}
