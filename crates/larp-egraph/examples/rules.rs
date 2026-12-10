//! rules [all]: the rule set as JSON lines for the SMT prover (`all`: every tier).
fn main() {
    let all = std::env::args().any(|a| a == "all");
    let t = larp_egraph::rules::Tiers { nan_canonical: all, ieee_denorm: all, contraction: all };
    print!("{}", larp_egraph::rules::spec_jsonl(&t));
}
