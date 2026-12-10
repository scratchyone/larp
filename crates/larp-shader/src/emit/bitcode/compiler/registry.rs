//! Every optimisation switch by name, with the bit `LARP_SHADER_OPT` gives
//! it (a `u64`: bits 0 to 63). The table is checked when the crate
//! compiles: two entries with one bit, or one name, a bit of [`opt::ALL`]
//! or [`opt::OPT_IN`] no entry names, or an opt-in entry without its
//! switch, do not build. A new pass takes [`FREE_BIT`] and adds its entry
//! here.
//!
//! `LARP_SHADER_PASSES` edits the set `LARP_SHADER_OPT` gives (every
//! default pass when it is unset) by name: a comma- or space-separated list
//! of `+name` (or `name`) to add, `-name` to remove, applied in order;
//! `all`, `module` (the default passes over the module) and `none` name
//! groups. For example `LARP_SHADER_PASSES=-hoist,-cfg` or
//! `LARP_SHADER_PASSES=none,+dead,+fold`. An opt-in pass (one of
//! [`opt::OPT_IN`]) is on when its `LARP_OPT_*` switch is, or when
//! `LARP_SHADER_PASSES` or `LARP_SHADER_OPT` names it.

use super::super::opt;

/// What a switch changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// A pass over the finished module ([`opt::MODULE`]).
    Module,
    /// A choice the lowering makes as it emits the module.
    Lowering,
    /// A pass over the written DXIL.
    Output,
}

/// One registered switch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PassInfo {
    pub name: &'static str,
    pub bit: u64,
    pub stage: Stage,
    /// For an opt-in pass (off by default, not in [`opt::ALL`]): the
    /// environment variable that turns it on.
    pub opt_in: Option<&'static str>,
    /// Which of that variable's values turn the pass on.
    pub on: fn(&str) -> bool,
}

const fn module(name: &'static str, bit: u64) -> PassInfo {
    PassInfo {
        name,
        bit,
        stage: Stage::Module,
        opt_in: None,
        on: switch_on,
    }
}

const fn lowering(name: &'static str, bit: u64) -> PassInfo {
    PassInfo {
        name,
        bit,
        stage: Stage::Lowering,
        opt_in: None,
        on: switch_on,
    }
}

/// An opt-in pass, on when `switch` is `1`, `on` or `true`.
const fn opt_in(name: &'static str, bit: u64, stage: Stage, switch: &'static str) -> PassInfo {
    opt_in_when(name, bit, stage, switch, switch_on)
}

const fn opt_in_when(
    name: &'static str,
    bit: u64,
    stage: Stage,
    switch: &'static str,
    on: fn(&str) -> bool,
) -> PassInfo {
    PassInfo {
        name,
        bit,
        stage,
        opt_in: Some(switch),
        on,
    }
}

/// `LARP_OPT_CS_COARSEN`: a switch value, or the groups to merge (`2`, `4`).
fn coarsen_on(value: &str) -> bool {
    switch_on(value) || matches!(value.trim(), "2" | "4")
}

/// Every switch, in bit order.
pub(crate) const PASSES: &[PassInfo] = &[
    // Dead-code elimination.
    module("dead", opt::DEAD),
    // Constants folded, identities removed.
    module("fold", opt::FOLD),
    // One instruction for one value.
    module("reuse", opt::REUSE),
    // What a branch taken says about its condition.
    module("facts", opt::FACTS),
    // One read for one place within a block.
    module("loads", opt::LOADS),
    // Wave64 first-lane reads without the half exchange.
    lowering("first-lane", opt::FIRST),
    // One read for one place of a buffer the program cannot change.
    module("fixed", opt::FIXED),
    // Contiguous raw buffer loads merged into wide loads.
    module("coalesce", opt::COALESCE),
    // Carries of adds that cannot wrap.
    module("wrap", opt::WRAP),
    // Redundant legacy-multiply zero guards.
    module("finite-mul", opt::FINITE_MUL),
    // One instruction for a value several blocks compute.
    module("hoist", opt::HOIST),
    // Control-flow simplification and guarded facts.
    module("cfg", opt::CFG),
    // Split-wave and TGSM barrier reduction.
    module("wave-barriers", opt::WAVE_BARRIERS),
    // Hardware RNE f32-to-f16.
    lowering("f16-hw-nearest", opt::F16_HW_NEAREST),
    // Bitwise and fcmp identities, -0.0 sinks.
    module("bit-alg", opt::BIT_ALG),
    // Native Ubfe/Ibfe.
    lowering("native-bfe", opt::NATIVE_BFE),
    // Native half and i16 operations.
    lowering("native-16bit", opt::NATIVE_16BIT),
    // Phi and select bitcast-carrier retyping.
    module("bitcast-carriers", opt::BITCAST_CARRIERS),
    // Min-cut bitcast-carrier retyping.
    module("mincut-retype", opt::MINCUT_RETYPE),
    // Deep guarded demand and native DXIL fusion.
    module("guarded-fuse", opt::GUARDED_FUSE),
    // Hot mesh and pixel optimisations.
    module("ms-ps-hot", opt::MS_PS_HOT),
    // Hot compute optimisations.
    module("cs-hot", opt::CS_HOT),
    // Structural mesh and pixel PSO optimisations.
    module("mesh-pso-opt", opt::MESH_PSO_OPT),
    // Mesh and pixel rematerialisation.
    module("ms-ps-remat", opt::MS_PS_REMAT),
    // Mesh and pixel uniform lane reads.
    module("ms-ps-uniform", opt::MS_PS_UNIFORM),
    // A read just past a dominating read of the same view widens that read.
    module("widen-loads", opt::WIDEN_LOADS),
    // Mesh programs declare the output counts they request.
    module("mesh-counts", opt::MESH_COUNTS),
    // Title memory pages looked up once per aligned node.
    module("pages", opt::PAGES),
    // Tables' constants through root constant buffer views.
    opt_in(
        "root-cbv",
        opt::ROOT_CBV,
        Stage::Lowering,
        "LARP_OPT_ROOT_CBV",
    ),
    // Group barriers keep a UAV fence only where it orders UAV accesses.
    module("barrier-fences", opt::BARRIER_FENCES),
    // Float facts of depth compares and signed-zero max fixups.
    module("finite-src", opt::FINITE_SRC),
    // Lane conditions written for the lanes that reach them.
    lowering("lane-reach", opt::LANE_REACH),
    // Guarded runs of selects as branches.
    opt_in(
        "guard-regions",
        opt::GUARD_REGIONS,
        Stage::Module,
        "LARP_OPT_GUARD_REGIONS",
    ),
    // Register pressure: cheap values made again or moved to their uses.
    module("live-range", opt::LIVE_RANGE),
    // Loop induction variables merged; compares the loop count settles.
    module("scev", opt::SCEV),
    // Compute groups of 32 threads run two (or four) to a host group.
    opt_in_when(
        "cs-coarsen",
        opt::CS_COARSEN,
        Stage::Lowering,
        "LARP_OPT_CS_COARSEN",
        coarsen_on,
    ),
    // DXC's LLVM optimizer over the written DXIL, in process.
    opt_in("dxc-o3", opt::DXC_O3, Stage::Output, "LARP_OPT_DXC_O3"),
    // Host waves of a console wave64 group numbered without a group barrier.
    opt_in("wave-number", opt::WAVE_NUMBER, Stage::Lowering, "LARP_OPT_WAVE_NUMBER"),
    // Title-memory page lookups shared by accesses from one base.
    opt_in("mem-groups", opt::MEM_GROUPS, Stage::Lowering, "LARP_OPT_MEM_GROUPS"),
    // Descriptor handles made once where their table load is, not per using block.
    opt_in("desc-hoist", opt::DESC_HOIST, Stage::Lowering, "LARP_OPT_DESC_HOIST"),
];

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The bits of every entry, refusing a shared bit or name at compile time.
const fn registered(passes: &[PassInfo]) -> u64 {
    let mut seen = 0u64;
    let mut i = 0;
    while i < passes.len() {
        let bit = passes[i].bit;
        assert!(bit.count_ones() == 1, "a pass switch is one bit");
        assert!(seen & bit == 0, "two passes share one LARP_SHADER_OPT bit");
        let mut j = 0;
        while j < i {
            assert!(
                !same(passes[i].name, passes[j].name),
                "two passes share one name"
            );
            j += 1;
        }
        assert!(!same(passes[i].name, "all"), "`all` names a group");
        assert!(!same(passes[i].name, "none"), "`none` names a group");
        assert!(!same(passes[i].name, "module"), "`module` names a group");
        assert!(
            passes[i].opt_in.is_some() == (bit & opt::OPT_IN != 0),
            "a pass is opt-in (in opt::OPT_IN, with its switch) or in opt::ALL"
        );
        seen |= bit;
        i += 1;
    }
    seen
}

/// Every registered bit.
pub(crate) const REGISTERED: u64 = registered(PASSES);
const _: () = assert!(
    opt::ALL & opt::OPT_IN == 0,
    "a pass is on by default or opt-in, not both"
);
const _: () = assert!(
    REGISTERED == opt::KNOWN,
    "every bit of opt::ALL and opt::OPT_IN is registered by name"
);
const _: () = {
    let mut module_bits = 0;
    let mut i = 0;
    while i < PASSES.len() {
        if matches!(PASSES[i].stage, Stage::Module) && PASSES[i].opt_in.is_none() {
            module_bits |= PASSES[i].bit;
        }
        i += 1;
    }
    assert!(
        module_bits == opt::MODULE,
        "opt::MODULE is the default module-stage entries"
    );
};
const _: () = {
    let mut module_bits = 0;
    let mut i = 0;
    while i < PASSES.len() {
        if matches!(PASSES[i].stage, Stage::Module) && PASSES[i].opt_in.is_some() {
            module_bits |= PASSES[i].bit;
        }
        i += 1;
    }
    assert!(
        module_bits == opt::OPT_IN_MODULE,
        "opt::OPT_IN_MODULE is the opt-in module-stage entries"
    );
};
// The bits `LARP_SHADER_OPT` has always given these two.
const _: () = assert!(opt::CS_HOT == 1 << 21 && opt::MESH_PSO_OPT == 1 << 22);

/// The lowest bit no pass has: the one a new pass takes.
pub(crate) const FREE_BIT: u64 = 1 << (!REGISTERED).trailing_zeros();
const _: () = assert!(
    FREE_BIT != 0 && REGISTERED & FREE_BIT == 0,
    "a free bit is left"
);

/// The opt-in passes whose switch `value` (the environment, by variable
/// name) turns on (`1`, `on` or `true`, trimmed, unless the entry says
/// otherwise).
pub(crate) fn opt_ins(value: impl Fn(&str) -> Option<String>) -> u64 {
    PASSES
        .iter()
        .filter_map(|p| Some((p, value(p.opt_in?)?)))
        .filter(|(p, v)| (p.on)(v))
        .fold(0, |bits, (p, _)| bits | p.bit)
}

/// Whether a `LARP_OPT_*` switch's value turns its pass on.
pub(crate) fn switch_on(value: &str) -> bool {
    let v = value.trim();
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

/// The entry named `name`.
pub(crate) fn find(name: &str) -> Option<&'static PassInfo> {
    PASSES.iter().find(|p| p.name == name)
}

/// The name of each bit set in `mask`, in bit order.
pub(crate) fn names(mask: u64) -> Vec<&'static str> {
    PASSES
        .iter()
        .filter(|p| mask & p.bit != 0)
        .map(|p| p.name)
        .collect()
}

/// `mask` edited by `spec` (see the module's documentation), and the words
/// of `spec` that name nothing (left out).
pub(crate) fn apply(mut mask: u64, spec: &str) -> (u64, Vec<String>) {
    let mut unknown = Vec::new();
    for word in spec.split(|c: char| c == ',' || c.is_whitespace()) {
        let word = word.trim();
        if word.is_empty() {
            continue;
        }
        let (on, name) = match word.as_bytes()[0] {
            b'+' => (true, &word[1..]),
            b'-' => (false, &word[1..]),
            _ => (true, word),
        };
        let bits = match name {
            "all" => opt::ALL,
            "module" => opt::MODULE,
            "none" => {
                mask = 0;
                continue;
            }
            _ => match find(name) {
                Some(p) => p.bit,
                None => {
                    unknown.push(word.to_string());
                    continue;
                }
            },
        };
        if on {
            mask |= bits;
        } else {
            mask &= !bits;
        }
    }
    (mask & opt::KNOWN, unknown)
}
