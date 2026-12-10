//! The harness's own checks, with stand-in meanings written here (they are not
//! rdna2-sem's definitions): a right meaning matches in every form, a wrong
//! one is caught, and the scalar path carries SCC both ways.

use rdna2_diff::run::{self, Class};
use rdna2_sem::bv::{Bv, C, S};
use rdna2_sem::ops::{Def, LaneIn, LaneOut, Op, Ty};

fn add_carry<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let a = i.src[0].zext(33);
    let b = i.src[1].zext(33);
    let s = a.add(&b);
    LaneOut::both(s.extract(31, 0), s.bit(32))
}

fn wrong_xor<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].bor(&i.src[1]))
}

fn op(name: &'static str, src: &'static [Ty], dst: Ty, sd: bool, c: fn(&LaneIn<C>) -> LaneOut<C>, s: fn(&LaneIn<S>) -> LaneOut<S>) -> Op {
    Op { name, src, dst: Some(dst), sd, def: Def::Exact, float_mods: false, c, s }
}

fn classes(op: &Op) -> Vec<(String, std::collections::BTreeMap<Class, u64>, Option<String>)> {
    let cases = run::cases(op, 2000, 7);
    run::forms(op).into_iter().map(|f| {
        let r = run::check(op, f, &cases, 2);
        (f.label(), r.counts, r.error)
    }).collect()
}

#[test]
fn a_right_meaning_matches_in_every_form() {
    let s_add = op("s_add_u32", &[Ty::B32, Ty::B32], Ty::B32, true, add_carry::<C>, add_carry::<S>);
    let v_add = op("v_add_co_u32", &[Ty::B32, Ty::B32], Ty::B32, true, add_carry::<C>, add_carry::<S>);
    for o in [s_add, v_add] {
        let got = classes(&o);
        assert!(!got.is_empty(), "{}: no forms", o.name);
        for (form, counts, err) in got {
            assert_eq!(err, None, "{} {form}", o.name);
            assert_eq!(counts.keys().collect::<Vec<_>>(), vec![&Class::Match], "{} {form}: {counts:?}", o.name);
        }
    }
}

#[test]
fn a_wrong_meaning_is_caught() {
    let o = op("v_xor_b32", &[Ty::B32, Ty::B32], Ty::B32, false, wrong_xor::<C>, wrong_xor::<S>);
    for (form, counts, err) in classes(&o) {
        assert_eq!(err, None, "{form}");
        assert!(counts.get(&Class::Unexplained).copied().unwrap_or(0) > 1000, "{form}: {counts:?}");
    }
}
