//! Differential of translations with list words from user data (`lower::table_words`)
//! against the same programs without, on the CPU interpreter (`bitcode::interp`): both read
//! user data as the host fills it (`interp::with_user_model`: a list word the host gives is
//! the dword the run's `t<SLOT_TABLES>` holds at that entry of the table's list), and every
//! run must do the same.
//!
//! `TW_CORPUS=<created-shaders.bin> TW_HOT=<hash16 lines> | TW_EVERY=<n> cargo test -p
//! larp-shader table_words_differential -- --ignored --nocapture` (a local corpus: nothing of
//! it is in the repo).

use std::cell::RefCell;
use std::rc::Rc;

use super::bitcode::interp;

/// The records of `seeds` runs of the module the translation of `raw` makes, with list words
/// from user data `on`; and the translation's user data. None where it does not translate.
fn runs(raw: &[u8], on: bool, seeds: u64, limit: usize) -> Option<(Vec<interp::Record>, usize)> {
    let host = super::lower::with_table_words(on, || super::translate(raw)).ok()?;
    let words = host
        .user_data
        .iter()
        .filter(|u| u.root == crate::RootType::Other(super::USER_TABLE_WORD))
        .count();
    let got: Rc<RefCell<Vec<interp::Record>>> = Rc::default();
    let user = host.user_data.clone();
    let sink = Rc::clone(&got);
    super::shader::OBSERVE.with(|o| {
        *o.borrow_mut() = Some(Box::new(move |m| {
            let records = (0..seeds).map(|seed| interp::with_user_model(user.clone(), || interp::run(m, seed, limit))).collect();
            *sink.borrow_mut() = records;
        }))
    });
    let again = super::lower::with_table_words(on, || super::translate(raw));
    super::shader::OBSERVE.with(|o| o.borrow_mut().take());
    let again = again.ok()?;
    assert_eq!(again.dxil, host.dxil, "a translation that differs run to run");
    let records = got.take();
    Some((records, words))
}

#[test]
#[ignore]
fn table_words_differential() {
    let Ok(corpus) = std::env::var("TW_CORPUS") else {
        eprintln!("TW_CORPUS unset: nothing to check");
        return;
    };
    let seeds: u64 = std::env::var("TW_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let limit: usize = std::env::var("TW_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let every: usize = std::env::var("TW_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let hot: Option<Vec<String>> = std::env::var("TW_HOT")
        .ok()
        .map(|p| std::fs::read_to_string(p).unwrap().split_whitespace().map(str::to_owned).collect());
    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);
    let bytes = std::fs::read(corpus).unwrap();
    let mut o = 8;
    let mut picked = Vec::new();
    let mut i = 0usize;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let h = blake3::hash(raw).to_hex()[..16].to_owned();
        let take = match &hot {
            Some(hot) => hot.contains(&h),
            None => i % every == 0,
        };
        if take {
            picked.push((i, h, raw));
        }
        i += 1;
    }
    let (mut programs, mut compared, mut differ, mut unfinished, mut words) = (0, 0usize, 0usize, 0usize, 0usize);
    let mut bad = Vec::new();
    for (i, h, raw) in picked {
        let Some((on, n)) = runs(raw, true, seeds, limit) else {
            continue;
        };
        if n == 0 {
            continue;
        }
        let Some((off, _)) = runs(raw, false, seeds, limit) else {
            eprintln!("{i} {h}: translates with list words only");
            bad.push(h);
            continue;
        };
        programs += 1;
        words += n;
        let mut seeds_bad = Vec::new();
        for (seed, (a, b)) in off.iter().zip(&on).enumerate() {
            if !a.finished || !b.finished {
                unfinished += 1;
            } else {
                compared += 1;
                if a.effects != b.effects {
                    differ += 1;
                    seeds_bad.push(seed);
                }
            }
        }
        if !seeds_bad.is_empty() {
            eprintln!("{i} {h}: {} list words, runs differ for seeds {seeds_bad:?}", n);
            bad.push(h);
        }
    }
    eprintln!(
        "table words differential: {programs} programs with {words} list words, {compared} runs compared, \
         {differ} differ, {unfinished} unfinished"
    );
    assert!(bad.is_empty(), "differ: {bad:?}");
}
