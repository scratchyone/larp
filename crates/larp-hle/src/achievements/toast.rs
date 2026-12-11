//! The toast shown when an achievement unlocks: a dark card with a gold
//! trophy badge, "Achievement unlocked", the achievement's name and what
//! it was for, sliding in at the bottom right corner for a few seconds
//! (`larp_gpu::overlay::show_toast`). Unlocks that come together show one
//! after another. Painted with GDI like the menu's new look.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::ledger::Info;
use crate::settings::look::{BODY_FACE, Canvas, Font, Rgb, TITLE_FACE};

/// How long one toast shows, slides included.
const SHOWING: Duration = Duration::from_millis(6000);
/// The pause between two toasts.
const BETWEEN: Duration = Duration::from_millis(350);

const CARD: Rgb = (0x17, 0x15, 0x1D);
const CARD_ALPHA: f32 = 0.94;
const EDGE: Rgb = (0x3A, 0x33, 0x45);
const GOLD: Rgb = (0xF4, 0xC4, 0x4E);
const GOLD_DEEP: Rgb = (0xC9, 0x8A, 0x1E);
const TROPHY: Rgb = (0x2A, 0x1C, 0x05);
const WHITE: Rgb = (0xFF, 0xFF, 0xFF);
const DIM: Rgb = (0xB4, 0xAE, 0xBF);

/// The card's size at the 1080-line reference.
const W: f32 = 520.0;
const H: f32 = 108.0;
const RADIUS: f32 = 16.0;

/// What a toast says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Words {
    pub(crate) heading: String,
    pub(crate) name: String,
    pub(crate) detail: String,
    pub(crate) gamerscore: Option<String>,
}

/// The words for achievement `id`, named by `info` when the names file has
/// it (an unlocked secret one is named: it is no secret any more).
pub(crate) fn words(id: &str, info: Option<&Info>) -> Words {
    let t = larp_core::i18n::text;
    let named = info.filter(|i| !i.name.is_empty());
    Words {
        heading: t("achievements.toast.unlocked").to_uppercase(),
        name: named.map_or_else(
            || larp_core::i18n::format("achievements.unnamed", &[&id]),
            |i| i.name.clone(),
        ),
        detail: named
            .map(|i| i.description.clone())
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| t("achievements.toast.kept").to_owned()),
        gamerscore: info.and_then(|i| i.gamerscore).map(|g| format!("{g} G")),
    }
}

static QUEUE: Mutex<(VecDeque<Words>, bool)> = Mutex::new((VecDeque::new(), false));

/// Shows the toast for `id` once those before it have shown.
pub(crate) fn unlocked(id: &str, info: Option<Info>) {
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    q.0.push_back(words(id, info.as_ref()));
    if q.1 {
        return;
    }
    q.1 = true;
    drop(q);
    let spawned = std::thread::Builder::new()
        .name("larp achievement toast".into())
        .spawn(|| {
            loop {
                let next = {
                    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    let next = q.0.pop_front();
                    if next.is_none() {
                        q.1 = false;
                    }
                    next
                };
                let Some(words) = next else { return };
                let words = Arc::new(words);
                let number = larp_gpu::overlay::show_toast(
                    Arc::new(move |w, h| paint(&words, w, h)),
                    SHOWING,
                );
                std::thread::sleep(SHOWING);
                larp_gpu::overlay::hide_toast_if(number);
                std::thread::sleep(BETWEEN);
            }
        });
    if spawned.is_err() {
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).1 = false;
    }
}

/// Verdana's `gasp` table asks for no grey smoothing from 9 to 16 pixels
/// per em, and GDI obeys it even when asked for antialiased text: the
/// letters come out black and white, with jagged stems. 17 is the least
/// size it smooths.
const SMOOTH_BODY_PX: u32 = 17;

/// `px`, at least [`SMOOTH_BODY_PX`] (body text is Verdana).
fn smooth_body_px(px: u32) -> u32 {
    px.max(SMOOTH_BODY_PX)
}

/// The card's rounded outline as a signed distance (negative inside).
fn card_distance(x: f32, y: f32, w: f32, h: f32, r: f32) -> f32 {
    let (qx, qy) = (
        (x - w / 2.0).abs() - (w / 2.0 - r),
        (y - h / 2.0).abs() - (h / 2.0 - r),
    );
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    outside + qx.max(qy).min(0.0) - r
}

/// The card for an output `width` x `height`: its size and RGBA pixels.
pub(crate) fn paint(words: &Words, width: u32, height: u32) -> Option<(u32, u32, Vec<[u8; 4]>)> {
    let k = (height as f32 / 1080.0).clamp(0.6, 3.0);
    let (w, h) = ((W * k).round(), (H * k).round());
    if w as u32 + 8 > width || h as u32 + 8 > height {
        return None;
    }
    let (wi, hi) = (w as u32, h as u32);
    let chinese = larp_core::i18n::language().starts_with("zh");
    let mut c = Canvas::new(wi, hi, chinese)?;
    let s = |v: f32| v * k;
    let px = |v: f32| (v * k).round().max(8.0) as u32;
    let r = s(RADIUS);

    // The ground, the whole picture (its corners cut by the alpha below), a
    // faint light at the top and a hairline edge.
    c.rect(0.0, 0.0, w, h, CARD, 1.0, true);
    for y in 0..(h * 0.5) as u32 {
        let t = 1.0 - y as f32 / (h * 0.5);
        c.rect(
            0.0,
            y as f32,
            w,
            y as f32 + 1.0,
            (0x2C, 0x27, 0x36),
            0.55 * t * t,
            true,
        );
    }
    let edge = s(1.2).max(1.0);
    c.shape((0.0, 0.0, w, h), EDGE, 1.0, true, |x, y| {
        (card_distance(x, y, w, h, r) + edge / 2.0).abs() - edge / 2.0
    });

    // The badge: a gold disc with a deeper rim, a trophy on it.
    let (bx, by, br) = (s(20.0) + s(36.0), h / 2.0, s(36.0));
    c.disc(bx, by, br, GOLD_DEEP);
    c.disc(bx, by, br - s(3.0), GOLD);
    c.shape(
        (bx - br, by - br, bx + br, by),
        (0xFF, 0xE3, 0x8E),
        0.35,
        true,
        |x, y| {
            ((x - bx).powi(2) + (y - by).powi(2)).sqrt() - (br - s(3.0)) + (y - by).max(0.0) * 100.0
        },
    );
    let cup_top = by - s(15.0);
    let cup_r = s(12.0);
    c.rect(
        bx - cup_r,
        cup_top,
        bx + cup_r,
        cup_top + s(8.0),
        TROPHY,
        1.0,
        true,
    );
    c.shape(
        (bx - cup_r, cup_top, bx + cup_r, cup_top + s(8.0) + cup_r),
        TROPHY,
        1.0,
        true,
        |x, y| {
            let cy = cup_top + s(8.0);
            let d = ((x - bx).powi(2) + (y - cy).powi(2)).sqrt() - cup_r;
            if y < cy { (x - bx).abs() - cup_r } else { d }
        },
    );
    for side in [-1.0f32, 1.0] {
        c.ring(
            bx + side * (cup_r + s(1.0)),
            cup_top + s(7.0),
            s(5.0),
            s(2.6),
            TROPHY,
        );
    }
    c.rect(
        bx - cup_r + s(2.0),
        cup_top + s(2.0),
        bx + cup_r - s(2.0),
        cup_top + s(6.0),
        GOLD,
        1.0,
        true,
    );
    c.line(
        (bx, cup_top + s(18.0)),
        (bx, cup_top + s(25.0)),
        s(4.0),
        TROPHY,
    );
    c.rect(
        bx - s(9.0),
        cup_top + s(25.0),
        bx + s(9.0),
        cup_top + s(30.0),
        TROPHY,
        1.0,
        true,
    );

    // The words.
    let x0 = bx + br + s(20.0);
    let right = w - s(22.0);
    let heading: Font = (TITLE_FACE, px(17.0), 400);
    let name: Font = (TITLE_FACE, px(31.0), 400);
    let detail: Font = (BODY_FACE, smooth_body_px(px(17.0)), 400);
    let mut heading_end = right;
    if let Some(g) = &words.gamerscore {
        c.text_right(right, s(28.0), g, heading, GOLD);
        heading_end -= c.width(g, heading) + s(16.0);
    }
    let shown = c.fitted(&words.heading, heading, heading_end - x0);
    c.text(x0, s(28.0), &shown, heading, GOLD);
    let shown = c.fitted(&words.name, name, right - x0);
    c.text(x0, s(58.0), &shown, name, WHITE);
    let shown = c.fitted(&words.detail, detail, right - x0);
    c.text(x0, s(86.0), &shown, detail, DIM);

    // Solid inside the rounded card, smoothed at its edge, clear outside.
    let mut rgba = c.finish();
    for y in 0..hi {
        for x in 0..wi {
            let cover =
                (0.5 - card_distance(x as f32 + 0.5, y as f32 + 0.5, w, h, r)).clamp(0.0, 1.0);
            rgba[(y * wi + x) as usize][3] = (255.0 * CARD_ALPHA * cover).round() as u8;
        }
    }
    Some((wi, hi, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_what_it_can_and_says_it_was_kept_otherwise() {
        let info = Info {
            name: "Trust".into(),
            description: "Complete a mission.".into(),
            locked_description: String::new(),
            secret: true,
            gamerscore: Some(20),
        };
        let w = words("12", Some(&info));
        assert_eq!(
            (w.name.as_str(), w.detail.as_str(), w.gamerscore.as_deref()),
            ("Trust", "Complete a mission.", Some("20 G"))
        );
        let w = words("12", None);
        assert!(w.name.contains("12"), "{}", w.name);
        assert!(!w.detail.is_empty());
        assert_eq!(w.gamerscore, None);
    }

    #[test]
    fn body_text_is_never_at_a_size_verdana_draws_unsmoothed() {
        for px in [8, 9, 12, 15, 16] {
            assert_eq!(smooth_body_px(px), SMOOTH_BODY_PX);
        }
        assert_eq!(smooth_body_px(34), 34);
    }

    #[test]
    fn the_cards_corners_are_clear_and_its_middle_solid() {
        let w = W.round();
        assert!(card_distance(0.5, 0.5, w, H, RADIUS) > 0.5);
        assert!(card_distance(w / 2.0, H / 2.0, w, H, RADIUS) < -10.0);
        assert!(card_distance(w / 2.0, 0.5, w, H, RADIUS) < 0.0);
    }

    #[test]
    fn paints_a_card_with_clear_corners() {
        let words = words("7", None);
        let Some((w, h, px)) = paint(&words, 1920, 1080) else {
            return;
        };
        assert_eq!((w, h), (W.round() as u32, H.round() as u32));
        assert_eq!(px[0][3], 0, "the corner is clear");
        let mid = px[(h / 2 * w + w / 2) as usize];
        assert_eq!(mid[3], (255.0 * CARD_ALPHA).round() as u8);
        assert!(paint(&words, 300, 200).is_none(), "no room, no card");
    }
}
