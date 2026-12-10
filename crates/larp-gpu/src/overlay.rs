//! Panels of text the layer draws over the frame it presents: the settings
//! menu (`larp_hle::settings`) in the middle, the performance panel
//! ([`perf`]) in a top corner, and the pipelines' progress
//! (`crate::pipeline`) in the middle of the top, each shown and hidden on
//! its own.
//! Drawn on the host side, at the output size, after the title's frame is
//! copied into the swap chain's buffer.
//!
//! A panel is drawn into pixels on the processor once per change of its
//! content, into an upload buffer of its own, and each present while it
//! shows either copies that buffer into the back buffer
//! (`CopyTextureRegion`, opaque) or, for a picture with its own alpha (a
//! painted one, and the performance panel's see-through backdrop,
//! [`CornerStyle`]), blends it over the frame with one scissored triangle;
//! on either path a picture reaches the swap chain by (`Host::present`, and
//! frame generation's own presents). With none shown, the present reads one
//! flag and nothing else is done; nothing runs on the recording threads.

mod font;
pub mod perf;
mod painted;
pub mod panels;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value fixed elsewhere (by the environment).
    Fixed,
    /// "Takes effect at once".
    Now,
    /// "Takes effect at the next start".
    Later,
    /// A colour of its own (the performance panel's memory pools).
    Rgb([u8; 3]),
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The panel's title row.
    Title,
    /// The row the cursor is on.
    Selected,
    /// A thin row with a line across.
    Rule,
    /// A bar graph across the row, oldest bar first, the newest against
    /// the right margin: each bar's height (255 the row's) and colour.
    /// Its spans are not drawn.
    Bars(Vec<(u8, Tone)>),
    /// A row of two lines' height whose first span is drawn at twice the
    /// size (each of its characters takes two columns); the other spans
    /// stand on its baseline.
    Head,
    /// A thin bar across the row, `thick` pixels high before scaling, a
    /// pixel below the row's top: a dim track, the parts laid on it from
    /// the left (each's length in 65,535ths of the track, and its colour),
    /// and a light mark across the row's height at `mark` (the same
    /// scale). The row is three pixels higher than the bar. Its spans are
    /// not drawn.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide (what is
/// past the edge is cut).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// The columns kept clear between a row's left text and a value held
/// against its right edge, by [`Panel::fit`].
const FIT_GAP: u16 = 2;

impl Panel {
    /// Widens the panel to what its rows need, at least `least` columns, and
    /// moves every span held against the right edge (its last column the
    /// edge's) out with it. A row needs a span that ends past the edge, and
    /// a value at the edge [`FIT_GAP`] columns clear of the text before it.
    /// The panels lay their values against a width their English labels fit
    /// in; translated labels run longer ("não nomeada por nenhum pool" is 27
    /// columns of a 30-column panel), and a fixed width drew them under their
    /// values. A head row's first span takes two columns a character.
    pub fn fit(mut self, least: u16) -> Self {
        let edge = self.columns;
        let width = |row: &Row, i: usize| {
            let big = if row.band == Band::Head && i == 0 { 2 } else { 1 };
            larp_core::i18n::display_width(&row.spans[i].text) as u16 * big
        };
        let mut wanted = edge.max(least);
        for row in &self.rows {
            if matches!(row.band, Band::Bars(_) | Band::Meter { .. } | Band::Rule) {
                continue;
            }
            let mut spans: Vec<(u16, u16)> =
                (0..row.spans.len()).map(|i| (row.spans[i].column, row.spans[i].column + width(row, i))).collect();
            spans.sort_unstable();
            let mut reach = 0u16;
            for (start, end) in spans {
                if end == edge && start > 0 && reach > 0 {
                    // Moved out by what it lacks, it ends that far past the edge.
                    wanted = wanted.max(edge + (reach + FIT_GAP).saturating_sub(start));
                } else {
                    wanted = wanted.max(end);
                }
                reach = reach.max(end);
            }
        }
        let moved = wanted - edge;
        if moved > 0 {
            for row in &mut self.rows {
                for i in 0..row.spans.len() {
                    if row.spans[i].column + width(row, i) == edge && row.spans[i].column > 0 {
                        row.spans[i].column += moved;
                    }
                }
            }
        }
        self.columns = wanted;
        self
    }
}

/// How the corner's panel is drawn: against the output's right edge or its
/// left, and closer set (the performance panel's compact strip). Its
/// backdrop is see-through (`BACKDROP_ALPHA`) where the back buffer's
/// format can be blended over, and opaque where it cannot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct CornerStyle {
    pub(crate) right: bool,
    pub(crate) compact: bool,
}

/// A place a panel is drawn at, each with a panel of its own: the middle
/// of the output (the menu's, [`show`]), a top corner
/// ([`show_in_corner`]) and the middle of its top ([`show_at_top`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
}

const PLACES: [Place; 3] = [Place::Middle, Place::Corner, Place::Top];

/// A place's panel: whether it shows, and the panel with its number (one
/// more at each show, over all places).
struct Slot {
    shown: AtomicBool,
    panel: Mutex<Option<(u64, Content)>>,
    /// The number of the panel it was last shown with after being hidden:
    /// a picture of an older panel is one of an earlier showing, not drawn.
    since: AtomicU64,
}

/// Paints a picture for an output `width` x `height`: its size and its
/// pixels (RGBA in display values, rows top to bottom; the alpha is how
/// solid each pixel is over the frame), or none if it does not fit.
pub type Painter = std::sync::Arc<dyn Fn(u32, u32) -> Option<(u32, u32, Vec<[u8; 4]>)> + Send + Sync>;

/// What a place shows: a panel of text, or a picture painted by its owner.
#[derive(Clone)]
enum Content {
    Panel(Panel),
    /// The corner's panel, and how it is drawn.
    Corner(Panel, CornerStyle),
    Painted(Painter),
}

static SLOTS: [Slot; 3] =
    [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None), since: AtomicU64::new(0) } }; 3];
/// Whether any panel shows: the one thing the present reads while none does.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Held while a place's flag and [`SHOWN`] change together, so that one
/// place hiding does not clear [`SHOWN`] while the other is being shown.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, panel: Panel) {
    put_content(place, Content::Panel(panel));
}

fn put_content(place: Place, panel: Content) {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.panel.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, panel));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    shown_from(slot, number);
    SHOWN.store(true, Ordering::Release);
}

/// `slot` shown, with the panel numbered `number` (under [`CHANGING`]).
fn shown_from(slot: &Slot, number: u64) {
    if !slot.shown.load(Ordering::Acquire) {
        slot.since.store(number, Ordering::Release);
    }
    slot.shown.store(true, Ordering::Release);
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)), Ordering::Release);
}

/// Shows `panel` in the middle from the next present on, in place of the
/// one shown there.
pub fn show(panel: Panel) {
    put(Place::Middle, panel);
}

/// Shows in the middle, from the next present on, the picture `painter`
/// paints for the output (called again on each show and output change).
pub fn show_painted(painter: Painter) {
    put_content(Place::Middle, Content::Painted(painter));
}

/// Shows no panel in the middle from the next present on.
pub fn hide() {
    take_away(Place::Middle);
}

/// Shows in the corner, from the next present on, the picture `painter` paints.
pub(crate) fn show_painted_in_corner(painter: Painter) {
    put_content(Place::Corner, Content::Painted(painter));
}

/// Shows `panel` in a top corner, drawn as `style` asks, from the next
/// present on, in place of the one shown there.
pub(crate) fn show_in_corner(panel: Panel, style: CornerStyle) {
    put_content(Place::Corner, Content::Corner(panel, style));
}

/// Shows no panel in the corner from the next present on.
pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

/// Shows `panel` in the middle of the top from the next present on, in
/// place of the one shown there.
pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, panel);
}

/// Shows no panel at the top from the next present on.
pub(crate) fn hide_top() {
    take_away(Place::Top);
}

/// A one-line note in the middle of the top, unless a panel shows there
/// (the pipelines' progress): the number to hide it by ([`hide_top_if`]).
pub(crate) fn toast_at_top(text: &str) -> Option<u64> {
    let slot = &SLOTS[Place::Top as usize];
    let mut panel = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    if slot.shown.load(Ordering::Acquire) {
        return None;
    }
    let columns = larp_core::i18n::display_width(text) as u16;
    let toast = Panel { columns, rows: vec![Row { band: Band::Plain, spans: vec![Span { column: 0, text: text.to_owned(), tone: Tone::Value }] }] }
        .fit(columns);
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *panel = Some((number, Content::Panel(toast)));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    shown_from(slot, number);
    SHOWN.store(true, Ordering::Release);
    Some(number)
}

/// Hides the top's panel if it is still the one numbered `number`.
pub(crate) fn hide_top_if(number: u64) {
    let slot = &SLOTS[Place::Top as usize];
    let panel = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    if panel.as_ref().is_some_and(|(n, _)| *n == number) {
        take_away(Place::Top);
    }
}

/// The number of the top's panel while it shows.
#[cfg(test)]
pub(crate) fn top_shown() -> Option<u64> {
    let slot = &SLOTS[Place::Top as usize];
    let panel = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.load(Ordering::Acquire).then(|| panel.as_ref().map(|(n, _)| *n)).flatten()
}

/// Whether a panel is to be drawn.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A cell of the grid before scaling: the smoothed glyph (10 x 18) and a
/// pixel of space on either side and below it.
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Rows' heights before scaling, and the panel's margin.
const ROW_H: u32 = 26;
const TITLE_H: u32 = 34;
const RULE_H: u32 = 12;
const MARGIN: u32 = 20;

/// How a panel is drawn: the scale of its pixels, and its spacing before
/// scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    /// Pixels of the picture for one before scaling; need not be whole.
    scale: f32,
    /// Around the rows, and between the panel's sides and its text.
    margin: u32,
    /// A plain row's height.
    row: u32,
    /// A line around the panel.
    border: bool,
    /// The backdrop's alpha where the panel is blended over the frame
    /// (the text and the bars are solid); `None`: opaque.
    backdrop: Option<u8>,
}

impl Look {
    /// The settings menu's, at a whole scale.
    fn menu(scale: u32) -> Look {
        Look { scale: scale as f32, margin: MARGIN, row: ROW_H, border: true, backdrop: None }
    }

    /// The corner panel's: closer set, with no line around it.
    fn corner(scale: f32) -> Look {
        Look { scale, margin: 12, row: 22, border: false, backdrop: None }
    }

    /// The corner panel's as `style` asks: the compact strip closer set
    /// still, both with a see-through backdrop.
    fn corner_styled(scale: f32, style: CornerStyle) -> Look {
        let look = Look { backdrop: Some(BACKDROP_ALPHA), ..Look::corner(scale) };
        if style.compact { Look { margin: 8, row: 20, ..look } } else { look }
    }

    /// A length before scaling, in the picture's pixels.
    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }
}

const BACKGROUND: [u8; 3] = [16, 18, 24];
/// The see-through backdrop's alpha (about 62%): dark enough for the text
/// over a bright sky, light enough to see the frame through.
const BACKDROP_ALPHA: u8 = 158;
/// The see-through panel's corners' radius before scaling.
const ROUNDING: u32 = 5;
const BORDER: [u8; 3] = [58, 74, 102];
const TITLE_BAND: [u8; 3] = [26, 32, 46];
const SELECTED_BAND: [u8; 3] = [36, 54, 86];
const RULE: [u8; 3] = [46, 54, 70];
const MARK: [u8; 3] = [238, 241, 246];

fn tone(tone: Tone) -> [u8; 3] {
    match tone {
        Tone::Heading => [238, 241, 246],
        Tone::Text => [214, 220, 230],
        Tone::Dim => [128, 138, 152],
        Tone::Value => [146, 210, 255],
        Tone::Fixed => [228, 182, 100],
        Tone::Now => [132, 204, 148],
        Tone::Later => [212, 170, 112],
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title => TITLE_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected => look.row,
    }
}

/// Where the first row starts before scaling: a title row against the
/// border, any other a margin below it.
fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| r.band == Band::Title) { 1 } else { look.margin }
}

/// The panel's size in pixels before scaling.
fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let height = top(panel, look) + look.margin + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// The largest whole scale at which the menu's panel fits the output, from
/// one for each 1080 rows of it; 0 if it does not fit at 1.
fn scale(panel: &Panel, width: u32, height: u32) -> u32 {
    let (w, h) = size(panel, &Look::menu(1));
    let mut s = (height / 1080).max(1);
    while s > 0 && (w * s > width || h * s > height) {
        s -= 1;
    }
    s
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
    /// A painted picture's own pixels with their alpha: blended over the
    /// frame where the pass for it can be made (`blend`).
    pub(crate) rgba: Option<Vec<[u8; 4]>>,
}

/// Draws `panel` as `look` has it. An edge is its place before scaling
/// times the look's scale, rounded to a pixel. A glyph's pixels are laid
/// over the picture by how much of each of the picture's they cover, so
/// text keeps its shape at a scale that is not whole; at a whole scale
/// every pixel is covered wholly or not at all.
fn raster(panel: &Panel, look: Look) -> Picture {
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let one = px(1).max(1);
    let mut pixels = vec![BACKGROUND; (width * height) as usize];
    // With a see-through backdrop, each pixel's alpha (straight, not
    // premultiplied): the backdrop's, and solid where a band is filled.
    let mut see: Option<Vec<f32>> = look.backdrop.map(|a| vec![f32::from(a) / 255.0; (width * height) as usize]);
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                pixels[row + x0 as usize..row + x1 as usize].fill(colour);
                if let Some(see) = see.as_mut() {
                    see[row + x0 as usize..row + x1 as usize].fill(1.0);
                }
            }
        }
    };
    if look.border {
        fill(0, 0, width, one, BORDER);
        fill(0, height - one, width, height, BORDER);
        fill(0, 0, one, height, BORDER);
        fill(width - one, 0, width, height, BORDER);
    }
    let mut y = top(panel, &look);
    // Text, drawn once the bands are down: column, top before scaling, the
    // glyphs' size (1, or 2 for a head row's first span), text, colour.
    let mut texts: Vec<(u32, u32, u32, &str, [u8; 3])> = Vec::new();
    for row in &panel.rows {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));
        match &row.band {
            Band::Title => fill(one, y0, width - one, y1, TITLE_BAND),
            Band::Selected => fill(px(look.margin / 2), y0, width - px(look.margin / 2), y1, SELECTED_BAND),
            Band::Rule => {
                let line = px(y + rh / 2);
                fill(px(look.margin), line, width - px(look.margin), line + one, RULE);
            }
            Band::Bars(bars) => {
                // A baseline, and the bars standing on it in slots of three
                // (two of bar, one of gap) before scaling.
                let (left, right) = (look.margin, w - look.margin);
                let base = y + rh - 1;
                fill(px(left), px(base), px(right), y1, RULE);
                let shown = bars.len().min(((right - left) / 3) as usize);
                let mut x = right - shown as u32 * 3;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bar = (u32::from(tall) * (rh - 2) / 255).max(u32::from(tall > 0));
                    fill(px(x), px(base - bar), px(x + 2), px(base), tone(tone_of));
                    x += 3;
                }
                y += rh;
                continue;
            }
            Band::Meter { parts, mark, thick } => {
                let (left, right) = (px(look.margin), px(w - look.margin));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, RULE);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                if let Some(mark) = mark {
                    let x = along(u64::from(*mark)).min(right - one);
                    fill(x, y0, x + one, y1, MARK);
                }
                y += rh;
                continue;
            }
            Band::Plain | Band::Head => {}
        }
        // Glyphs sit in the middle of their row. In a head row the first
        // span's are twice the size and the others stand on its baseline (a
        // glyph's is 14 of its 18 rows down).
        let head = row.band == Band::Head;
        let first = y + rh.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
        for (n, span) in row.spans.iter().enumerate() {
            let (big, at) = match (head, n) {
                (true, 0) => (2, first),
                (true, _) => (1, first + 14),
                (false, _) => (1, first),
            };
            texts.push((u32::from(span.column), at, big, span.text.as_str(), tone(span.tone)));
        }
        y += rh;
    }
    let is_zh_tw = larp_core::i18n::language() == "zh-TW";
    let mut masks: std::collections::HashMap<(char, u32), (usize, Vec<f32>)> = std::collections::HashMap::new();
    for (column, top, big, text, colour) in texts {
        let mut col = column;
        for c in text.chars() {
            let cw = larp_core::i18n::char_width(c) as u32 * big;
            if col + cw > u32::from(panel.columns) {
                break;
            }
            if c == ' ' {
                col += cw;
                continue;
            }
            if c.is_ascii() {
                let glyph = font::glyph(c);
                let left = look.margin + col * CELL_W + big;
                // The picture's pixels for one of the glyph's.
                let k = look.scale * big as f32;
                let (x0, y0) = (px(left), px(top));
                let x1 = px(left + glyph[0].len() as u32 * big).min(width);
                let y1 = px(top + GLYPH_H * big).min(height);
                // A glyph's cover of the pixels from its first on does not
                // hang on where it stands: worked out once a character.
                let (mask_w, mask) = masks.entry((c, big)).or_insert_with(|| glyph_cover(&glyph, k));
                for y in y0..y1 {
                    let row = (y - y0) as usize * *mask_w;
                    for x in x0..x1 {
                        let cover = mask.get(row + (x - x0) as usize).copied().unwrap_or(0.0);
                        if cover > 0.0 {
                            over(&mut pixels, see.as_deref_mut(), (y * width + x) as usize, colour, cover);
                        }
                    }
                }
            } else {
                let left = look.margin + col * CELL_W;
                let (x0, y0) = (px(left), px(top));
                let cell_w_px = px(cw * CELL_W).max(1);
                let cell_h_px = px(GLYPH_H * big).max(1);
                if let Some(mask) = font::rasterize_unicode(c, cell_w_px, cell_h_px, is_zh_tw) {
                    let x1 = (x0 + cell_w_px).min(width);
                    let y1 = (y0 + cell_h_px).min(height);
                    for y in y0..y1 {
                        let my = (y - y0) as usize;
                        for x in x0..x1 {
                            let mx = (x - x0) as usize;
                            let alpha = mask[my * cell_w_px as usize + mx];
                            if alpha > 0 {
                                let cover = f32::from(alpha) / 255.0;
                                over(&mut pixels, see.as_deref_mut(), (y * width + x) as usize, colour, cover);
                            }
                        }
                    }
                }
            }
            col += cw;
        }
    }
    let rgba = see.map(|see| round_corners(&pixels, &see, width, height, px(ROUNDING)));
    Picture {
        width,
        height,
        pixels,
        rgba,
    }
}

/// How much of each of the picture's pixels `glyph` covers drawn with `k`
/// of them for one of its own, from its top left pixel: the mask's width
/// and its rows. Each pixel takes the share of it the glyph's set pixels
/// cover, so text keeps its shape at a scale that is not whole.
fn glyph_cover<const N: usize>(glyph: &[[bool; N]], k: f32) -> (usize, Vec<f32>) {
    let rows = glyph.len();
    let cols = glyph.first().map_or(0, |g| g.len());
    let (w, h) = ((cols as f32 * k).ceil() as usize + 1, (rows as f32 * k).ceil() as usize + 1);
    let mut mask = vec![0.0f32; w * h];
    for y in 0..h {
        let (v0, v1) = (y as f32 / k, (y + 1) as f32 / k);
        for x in 0..w {
            let (u0, u1) = (x as f32 / k, (x + 1) as f32 / k);
            let mut cover = 0.0f32;
            for gy in (v0 as usize)..rows.min(v1.ceil() as usize) {
                let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                for gx in (u0 as usize)..glyph[gy].len().min(u1.ceil() as usize) {
                    if glyph[gy][gx] {
                        cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                    }
                }
            }
            mask[y * w + x] = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
        }
    }
    (w, mask)
}

/// `colour` laid over the pixel at `at` covering `cover` of it: over its
/// colour, and with a see-through backdrop over its alpha too (straight
/// alpha: the colour is what shows where the pixel is solid).
fn over(pixels: &mut [[u8; 3]], alpha: Option<&mut [f32]>, at: usize, colour: [u8; 3], cover: f32) {
    let under = pixels[at];
    let Some(alpha) = alpha else {
        pixels[at] = std::array::from_fn(|n| {
            (f32::from(under[n]) + (f32::from(colour[n]) - f32::from(under[n])) * cover).round() as u8
        });
        return;
    };
    let a = alpha[at];
    let solid = cover + a * (1.0 - cover);
    if solid <= 0.0 {
        return;
    }
    pixels[at] = std::array::from_fn(|n| {
        ((f32::from(colour[n]) * cover + f32::from(under[n]) * a * (1.0 - cover)) / solid + 0.5).clamp(0.0, 255.0) as u8
    });
    alpha[at] = solid;
}

/// A see-through panel's picture as it shows over the panels' own
/// background, for an output whose format cannot be blended over (copied
/// opaque).
fn flattened(mut picture: Picture) -> Picture {
    if let Some(rgba) = &picture.rgba {
        picture.pixels = rgba
            .iter()
            .map(|&[r, g, b, a]| {
                let a = u32::from(a);
                let c = [r, g, b];
                std::array::from_fn(|n| ((u32::from(c[n]) * a + u32::from(BACKGROUND[n]) * (255 - a) + 127) / 255) as u8)
            })
            .collect();
    }
    picture
}

/// A see-through picture's RGBA, its corners rounded by `radius` pixels.
fn round_corners(pixels: &[[u8; 3]], alpha: &[f32], width: u32, height: u32, radius: u32) -> Vec<[u8; 4]> {
    let ri = radius.min(width / 2).min(height / 2);
    let r = ri as f32;
    let mut rgba = Vec::with_capacity(pixels.len());
    for y in 0..height {
        let corner_row = y < ri || y >= height - ri;
        for x in 0..width {
            let i = (y * width + x) as usize;
            let mut a = alpha[i];
            if corner_row && (x < ri || x >= width - ri) {
                // How far into the corner's square the pixel's middle is,
                // past the rounding's centre.
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let dx = (r - fx).max(fx - (width as f32 - r)).max(0.0);
                let dy = (r - fy).max(fy - (height as f32 - r)).max(0.0);
                a *= (r + 0.5 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0);
            }
            let p = pixels[i];
            rgba.push([p[0], p[1], p[2], (a * 255.0 + 0.5) as u8]);
        }
    }
    rgba
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 in [0, 1] as an IEEE half (normal values and zero only).
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
/// The colours are display values: stored as they are in the eight- and
/// ten-bit formats of an SDR swap chain (which the title's frame fills with
/// display values), made linear for the float one.
///
/// `hdr`: the swap chain presents HDR (`crate::hdr::hdr_active`) at this
/// paper white in nits. The picture is then SDR content shown on it as the
/// title's interface plane is (`crate::planes`): gamma 2.2 decoded, BT.709
/// in BT.2020, the paper white's nits, PQ coded in the ten-bit format; in
/// the float one (scRGB) linear with 1.0 at 80 nits.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize, hdr: Option<f32>) {
    let pq = |rgb: [u8; 3], nits: f32| -> u32 {
        let l = rgb.map(|v| (f32::from(v) / 255.0).powf(2.2) * nits);
        let bt2020 = [
            0.6274039 * l[0] + 0.3292830 * l[1] + 0.0433131 * l[2],
            0.0690973 * l[0] + 0.9195404 * l[1] + 0.0113623 * l[2],
            0.0163914 * l[0] + 0.0880133 * l[1] + 0.8955953 * l[2],
        ];
        let code = |nits: f32| -> u32 { (crate::hdr::nits_to_pq(nits) * 1023.0).round().clamp(0.0, 1023.0) as u32 };
        code(bt2020[0]) | code(bt2020[1]) << 10 | code(bt2020[2]) << 20 | 3 << 30
    };
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: as above; `x` is below the width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([r, g, b, 255]),
                    Texel::Bgra8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([b, g, r, 255]),
                    Texel::Rgb10a2 => {
                        let ten = |v: u8| u32::from(v) * 1023 / 255;
                        let v = match hdr {
                            Some(nits) => pq([r, g, b], nits),
                            None => ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30,
                        };
                        out.add(4 * x).cast::<u32>().write_unaligned(v);
                    }
                    Texel::Rgba16f => {
                        let k = hdr.map_or(1.0, |nits| nits / 80.0);
                        let v = [half(linear(r) * k), half(linear(g) * k), half(linear(b) * k), half(1.0)];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

/// The panel to draw at `place`: its number, its picture and the look it
/// was drawn with (`look_of` gives it, or none if the panel does not fit),
/// unless it is the one numbered `drawn`. Drawn outside the place's lock,
/// which [`show`] takes.
fn picture(
    place: Place,
    drawn: u64,
    output: (u32, u32),
    squeeze_by: (f32, f32),
    draw: impl FnOnce(&Panel, CornerStyle) -> Option<(Picture, u32)>,
) -> Option<(u64, Picture, u32, CornerStyle)> {
    let (number, panel) = {
        let panel = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        let (number, panel) = panel.as_ref()?;
        if *number == drawn {
            return None;
        }
        (*number, panel.clone())
    };
    match panel {
        Content::Panel(panel) => {
            let (picture, inset) = draw(&panel, CornerStyle::default())?;
            Some((number, picture, inset, CornerStyle::default()))
        }
        Content::Corner(panel, style) => {
            let (picture, inset) = draw(&panel, style)?;
            Some((number, picture, inset, style))
        }
        Content::Painted(paint) => {
            let (width, height, pixels) = paint(output.0, output.1)?;
            if width == 0 || height == 0 || pixels.len() != (width * height) as usize {
                return None;
            }
            let rgb = pixels.iter().map(|&[r, g, b, _]| [r, g, b]).collect();
            let picture = Picture { width, height, pixels: rgb, rgba: Some(pixels) };
            Some((number, squeeze(picture, squeeze_by.0, squeeze_by.1), 0, CornerStyle::default()))
        }
    }
}

/// `picture` made `fx` as wide and `fy` as high, each pixel the mean of what it covers:
/// the window stretches the swap chain's buffer to another shape (a monitor wider than
/// 16:9), and the title's picture is drawn narrower to make up for it
/// (`planes::aspect_viewport`); so is a panel, or the window would stretch it.
fn squeeze(picture: Picture, fx: f32, fy: f32) -> Picture {
    let (w, h) = (picture.width as usize, picture.height as usize);
    let nw = ((w as f32 * fx).round() as usize).clamp(1, w.max(1));
    let nh = ((h as f32 * fy).round() as usize).clamp(1, h.max(1));
    if nw == w && nh == h {
        return picture;
    }
    // Each of `to` taking the mean of the `from` it covers, along one axis.
    fn weights(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
        let step = from as f32 / to as f32;
        (0..to)
            .map(|i| {
                let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
                (a.floor() as usize..(b.ceil() as usize).min(from))
                    .map(|j| (j, ((j + 1) as f32).min(b) - (j as f32).max(a)))
                    .filter(|&(_, wt)| wt > 0.0)
                    .map(|(j, wt)| (j, wt / step))
                    .collect()
            })
            .collect()
    }
    // The pixels of `N` channels, `w` x `h`, made `nw` x `nh`.
    fn resample<const N: usize>(from: &[[u8; N]], (w, h): (usize, usize), (nw, nh): (usize, usize)) -> Vec<[u8; N]> {
        let (wx, wy) = (weights(w, nw), weights(h, nh));
        let mut across = vec![[0f32; N]; nw * h];
        for y in 0..h {
            for (x, taps) in wx.iter().enumerate() {
                let mut sum = [0f32; N];
                for &(j, wt) in taps {
                    let p = from[y * w + j];
                    for n in 0..N {
                        sum[n] += f32::from(p[n]) * wt;
                    }
                }
                across[y * nw + x] = sum;
            }
        }
        let mut pixels = vec![[0u8; N]; nw * nh];
        for (y, taps) in wy.iter().enumerate() {
            for x in 0..nw {
                let mut sum = [0f32; N];
                for &(j, wt) in taps {
                    let p = across[j * nw + x];
                    for n in 0..N {
                        sum[n] += p[n] * wt;
                    }
                }
                pixels[y * nw + x] = sum.map(|v| v.round().clamp(0.0, 255.0) as u8);
            }
        }
        pixels
    }
    let rgba = picture.rgba.as_deref().map(|p| resample(p, (w, h), (nw, nh)));
    let pixels = match &rgba {
        Some(rgba) => rgba.iter().map(|&[r, g, b, _]| [r, g, b]).collect(),
        None => resample(&picture.pixels, (w, h), (nw, nh)),
    };
    Picture { width: nw as u32, height: nh as u32, pixels, rgba }
}

/// How much narrower (or lower) a panel is drawn on an output `width` x `height`, so that
/// the window's stretch gives it back its shape, in 4096ths: `(4096, 4096)` when the
/// window has the buffer's shape.
fn squeeze_of(width: u32, height: u32) -> (u32, u32) {
    match crate::planes::aspect_viewport([width, height]) {
        Some(vp) if width > 0 && height > 0 => (
            ((vp.Width / width as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
            ((vp.Height / height as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
        ),
        _ => (4096, 4096),
    }
}

pub(crate) use copy::record;

/// Of jobs asked one after another, each place's last: each reads its
/// place's panel as it is when it runs, so one before the last of its
/// place would make what the last makes again.
fn latest_of_each<T>(jobs: impl IntoIterator<Item = (Place, T)>) -> Vec<(Place, T)> {
    let mut last: [Option<T>; 3] = [None, None, None];
    for (place, job) in jobs {
        last[place as usize] = Some(job);
    }
    PLACES.into_iter().zip(last).filter_map(|(place, job)| Some((place, job?))).collect()
}

/// Whether the picture of the panel numbered `drawn` belongs to the
/// showing of its place that began with the panel numbered `since`: one of
/// an earlier showing (the menu as it was when last closed) is not drawn
/// while the new one is made.
fn current(drawn: u64, since: u64) -> bool {
    drawn != 0 && drawn >= since
}

/// A painted picture blended over the back buffer by each pixel's alpha:
/// one triangle whose pixel shader reads the picture from an upload
/// buffer (after Darner's see-through pass, host/overlay.rs).
mod blend {
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    use crate::host::{Host, transition};

    const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=9, b0), SRV(t0), SRV(t1)"
cbuffer Set : register(b0) { uint left; uint top; uint pitch; uint linear_light; uint wide; uint high; uint pq; float paper_white; uint under_pitch; };
ByteAddressBuffer picture : register(t0);
// pq: the back buffer under the picture as it was before this draw
// (R10G10B10A2 rows `under_pitch` bytes apart), blended with in linear light.
ByteAddressBuffer under : register(t1);
static const float PQ_M1 = 0.1593017578125, PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375, PQ_C2 = 18.8515625, PQ_C3 = 18.6875;
static const float3x3 BT709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953,
};
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 shade(float4 at : SV_Position) : SV_Target {
    // Kept inside the picture: helper lanes past its edge must not read
    // outside the buffer (a root view has no bounds check).
    uint2 p = uint2(clamp(int2(at.xy) - int2(left, top), int2(0, 0), int2(wide, high) - 1));
    uint word = picture.Load(p.y * pitch + p.x * 4);
    float4 c = float4(word & 255, (word >> 8) & 255, (word >> 16) & 255, word >> 24) / 255.0;
    if (linear_light != 0) {
        float3 lo = c.rgb / 12.92;
        float3 hi = pow((c.rgb + 0.055) / 1.055, 2.4);
        c.rgb = lerp(hi, lo, step(c.rgb, 0.04045));
    }
    if (pq == 2) {
        // As below without the frame under it: the picture PQ coded, its
        // alpha left to the blend state (blended in PQ's steps).
        float3 over = mul(BT709_TO_BT2020, pow(saturate(c.rgb), 2.2)) * paper_white;
        float3 q = pow(saturate(over / 10000.0), PQ_M1);
        return float4(pow((PQ_C1 + PQ_C2 * q) / (1 + PQ_C3 * q), PQ_M2), c.a);
    }
    if (pq != 0) {
        // SDR content over the HDR10 frame as the title's interface plane
        // is laid (`crate::planes`): both in linear light, in nits of
        // BT.2020, blended by the picture's alpha, then PQ coded; written
        // whole (alpha 1), the blend state then keeping it as it is.
        float3 over = mul(BT709_TO_BT2020, pow(saturate(c.rgb), 2.2)) * paper_white;
        uint word_under = under.Load(p.y * under_pitch + p.x * 4);
        float3 e = float3(word_under & 1023, (word_under >> 10) & 1023, (word_under >> 20) & 1023) / 1023.0;
        float3 ep = pow(e, 1.0 / PQ_M2);
        float3 below = pow(max(ep - PQ_C1, 0.0) / max(PQ_C2 - PQ_C3 * ep, 1e-6), 1.0 / PQ_M1) * 10000.0;
        float3 nits = lerp(below, over, saturate(c.a));
        float3 q = pow(saturate(nits / 10000.0), PQ_M1);
        return float4(pow((PQ_C1 + PQ_C2 * q) / (1 + PQ_C3 * q), PQ_M2), 1.0);
    }
    if (linear_light == 2) {
        // scRGB: 1.0 is 80 nits; SDR content at the paper white.
        c.rgb *= paper_white / 80.0;
    }
    return c;
}
"#;

    struct Pass {
        root: ID3D12RootSignature,
        vs: Vec<u8>,
        ps: Vec<u8>,
        made: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
    }
    // SAFETY: D3D12 objects are free-threaded.
    unsafe impl Send for Pass {}
    // SAFETY: as above.
    unsafe impl Sync for Pass {}

    fn pass(host: &Host) -> Option<&'static Pass> {
        static PASS: OnceLock<Option<Pass>> = OnceLock::new();
        PASS.get_or_init(|| {
            let made = || -> windows::core::Result<Pass> {
                let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
                let ps = crate::host::compile(SOURCE, s!("shade"), s!("ps_5_1"))?;
                // SAFETY: the root signature is inside the pixel shader.
                let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &ps[..])? };
                Ok(Pass { root, vs, ps, made: Mutex::default() })
            };
            made().inspect_err(|e| tracing::warn!(error = %e, "overlay: no blend pass, the menu is drawn solid")).ok()
        })
        .as_ref()
    }

    fn pipeline(host: &Host, pass: &Pass, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = pass.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, p)) = made.iter().find(|m| m.0 == format.0) {
            return p.clone();
        }
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_SRC_ALPHA,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0x7,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = format;
        // SAFETY: the description points at live data and never releases its pointer.
        let p = unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&pass.root),
                VS: code(&pass.vs[..]),
                PS: code(&pass.ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc)
        }
        .inspect_err(|e| tracing::warn!(error = %e, format = format.0, "overlay: no blend pipeline for this format"))
        .ok();
        made.push((format.0, p.clone()));
        p
    }

    fn takes(format: DXGI_FORMAT) -> bool {
        [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT]
            .contains(&format)
    }

    /// Whether a picture can be blended over a back buffer of `format`.
    pub(super) fn ready(host: &Host, format: DXGI_FORMAT) -> bool {
        takes(format) && pass(host).is_some_and(|p| pipeline(host, p, format).is_some())
    }

    /// Records `picture` (RGBA rows `pitch` bytes apart, `size` pixels)
    /// blended over `back` (a copy destination, left so) at `at`. On an
    /// HDR10 back buffer, `exact` blends in linear light over a copy of the
    /// frame under the picture (a buffer made for it); else in PQ's steps.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        (width, height): (u32, u32),
        picture: &ID3D12Resource,
        pitch: u32,
        at: (u32, u32),
        size: (u32, u32),
        exact: bool,
    ) -> Option<Option<ID3D12Resource>> {
        if !takes(format) || at.0 >= width || at.1 >= height {
            return None;
        }
        let pass = pass(host)?;
        let pipeline = pipeline(host, pass, format)?;
        let rtv = host.rtv(0, Some(back), None);
        let hdr = crate::hdr::hdr_active();
        let float = format == DXGI_FORMAT_R16G16B16A16_FLOAT;
        let linear = if float && hdr { 2 } else { u32::from(float) };
        let hdr10 = format == DXGI_FORMAT_R10G10B10A2_UNORM && hdr;
        let pq = hdr10 && exact;
        let rect = RECT {
            left: at.0 as i32,
            top: at.1 as i32,
            right: (at.0 + size.0).min(width) as i32,
            bottom: (at.1 + size.1).min(height) as i32,
        };
        let region = ((rect.right - rect.left) as u32, (rect.bottom - rect.top) as u32);
        let under_pitch = (region.0 * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        // The frame under the picture, read by the shader under PQ.
        let under = if pq {
            Some(host.uav_buffer(crate::hostmem::Pool::Upload, u64::from(under_pitch) * u64::from(region.1))?)
        } else {
            None
        };
        let words = [
            at.0,
            at.1,
            pitch,
            linear,
            size.0.max(1),
            size.1.max(1),
            if pq { 1 } else if hdr10 { 2 } else { 0 },
            crate::hdr::paper_white().to_bits(),
            under_pitch,
        ];
        // SAFETY: an open list; live resources; the pass lives as long as the process.
        unsafe {
            if let Some(under) = &under {
                list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: a borrowed pointer the location never releases.
                    pResource: std::mem::transmute_copy(under),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: region.0,
                                Height: region.1,
                                Depth: 1,
                                RowPitch: under_pitch,
                            },
                        },
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: as above.
                    pResource: std::mem::transmute_copy(back),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let area = D3D12_BOX {
                    left: rect.left as u32,
                    top: rect.top as u32,
                    front: 0,
                    right: rect.right as u32,
                    bottom: rect.bottom as u32,
                    back: 1,
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&area));
                list.ResourceBarrier(&[
                    transition(under, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                ]);
            } else {
                list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            }
            list.SetGraphicsRootSignature(&pass.root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetGraphicsRootShaderResourceView(1, picture.GetGPUVirtualAddress());
            list.SetGraphicsRootShaderResourceView(2, under.as_ref().unwrap_or(picture).GetGPUVirtualAddress());
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[rect]);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        Some(under)
    }
}

/// The copy of the drawn panel into the back buffer (D3D12).
mod copy {
    use std::sync::Mutex;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{
        CornerStyle, Look, PLACES, Panel, Place, SLOTS, Texel, current, encode, picture, raster, scale, size, squeeze,
        squeeze_of,
    };

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    /// back buffer's format, for one output, and the number of the panel in
    /// it. A changed panel is drawn into a new buffer; the one before lives
    /// on with the lists that copy from it.
    struct Drawn {
        output: (u32, u32, i32, (u32, u32), Option<u32>),
        buffer: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        number: u64,
        /// How far the picture stands in from the output's edges (the
        /// corner's panel).
        inset: u32,
        /// The buffer holds RGBA blended over the frame, not a texture copied.
        blend: bool,
        /// Against the output's right edge (the corner's panel).
        right: bool,
    }

    /// Between the corner's panel and the output's edges, before scaling.
    const CORNER_INSET: u32 = 16;

    /// The scale the corner's panel is drawn at: the monitor's scale for
    /// text (its DPI over 96) times how much the picture is stretched into
    /// the window, so that the panel is as large on the screen as the
    /// system's setting asks of text. At 96 DPI it is 3/4: the font's lines
    /// are 18 pixels, a little above the system's own text. In eighths, so
    /// that the panel's edges fall the same from one drawing to the next.
    fn corner_scale(back_height: u32) -> f32 {
        const AT_96_DPI: f32 = 0.75;
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        ((dpi as f32 / 96.0 * AT_96_DPI * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

    /// A panel made ready for the present by [`prepare`]: its number, the
    /// upload buffer holding it as [`Drawn::buffer`] does, its inset, its
    /// side, and whether it is blended (RGBA) or copied.
    struct Prepared {
        number: u64,
        buffer: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        inset: u32,
        right: bool,
        blend: bool,
    }

    /// Every place's panel made ready off the present's thread. The
    /// settings menu's painted picture is the output's size (8 million
    /// pixels at 4K, painted with GDI, then a buffer of 32 MiB filled with
    /// it), made anew at each press of a key that moves through it; the
    /// corner's panel is made anew four times a second while it shows.
    /// Made at the present, each held the present (and frame generation's,
    /// which waits on the same place's lock) for tens of milliseconds.
    /// A present that finds a newer panel asks a thread of the overlay's
    /// for it and goes on showing the one before; a later present takes it
    /// when it is ready, and only swaps a buffer.
    mod behind {
        use std::sync::mpsc::{Sender, channel};
        use std::sync::{Mutex, OnceLock};

        use super::super::{Place, SLOTS, latest_of_each};
        use super::Prepared;

        /// The output a picture is for (`Drawn::output`).
        pub(super) type Output = (u32, u32, i32, (u32, u32), Option<u32>);
        type Job = (Place, (Output, Box<dyn FnOnce() -> Option<Prepared> + Send>));

        /// The last panel asked for and the output it is for; the last
        /// panel made ready, with its output.
        struct Shared {
            asked: Option<(u64, Output)>,
            ready: Option<(Output, Prepared)>,
        }

        static SHARED: [Mutex<Shared>; 3] = [const { Mutex::new(Shared { asked: None, ready: None }) }; 3];

        fn shared(place: Place) -> std::sync::MutexGuard<'static, Shared> {
            SHARED[place as usize].lock().unwrap_or_else(|e| e.into_inner())
        }

        /// The overlay's thread, started the first time; none if it could not be.
        fn worker() -> Option<&'static Mutex<Sender<Job>>> {
            static WORKER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
            WORKER
                .get_or_init(|| {
                    let (send, take) = channel::<Job>();
                    std::thread::Builder::new()
                        .name("larp-overlay".into())
                        .spawn(move || {
                            while let Ok(first) = take.recv() {
                                for (place, (output, job)) in latest_of_each(std::iter::once(first).chain(take.try_iter())) {
                                    if let Some(made) = job() {
                                        shared(place).ready = Some((output, made));
                                    }
                                }
                            }
                        })
                        .inspect_err(|e| tracing::warn!(error = %e, "overlay: no thread of its own, panels are drawn at the present"))
                        .ok()
                        .map(|_| Mutex::new(send))
                })
                .as_ref()
        }

        /// The panel of `place` newer than the one numbered `drawn`, for
        /// `output`, if one is ready; else, if a newer panel was shown and
        /// not asked for yet, asks for it (`make` makes it ready). Made
        /// here where the thread could not be started.
        pub(super) fn made(
            place: Place,
            drawn: u64,
            output: Output,
            make: impl FnOnce() -> Option<Prepared> + Send + 'static,
        ) -> Option<Prepared> {
            let mut s = shared(place);
            if let Some((for_output, made)) = s.ready.take()
                && for_output == output
                && made.number > drawn
            {
                return Some(made);
            }
            let latest = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.0;
            if latest == drawn || s.asked == Some((latest, output)) {
                return None;
            }
            s.asked = Some((latest, output));
            drop(s);
            match worker() {
                Some(w) => {
                    let sent = w.lock().unwrap_or_else(|e| e.into_inner()).send((place, (output, Box::new(make))));
                    if let Err(back) = sent {
                        return (back.0.1.1)();
                    }
                    None
                }
                None => make(),
            }
        }
    }

    /// The panel shown at `place` made ready for an output (`behind::Output`)
    /// of `texel`s: drawn, or painted by its owner, then put into a new
    /// upload buffer, blended (`blend`: a picture with its alpha where the
    /// pass for it is made) or copied. Runs on the overlay's thread.
    fn prepare(
        place: Place,
        device: &ID3D12Device,
        output: behind::Output,
        texel: Texel,
        blend: bool,
        hdr: Option<f32>,
    ) -> Option<Prepared> {
        let (width, height, format, sq, _) = output;
        let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
        let draw = move |panel: &Panel, style: CornerStyle| {
            let (picture, inset) = match place {
                Place::Middle => {
                    let s = scale(panel, width, height);
                    (s > 0).then_some(())?;
                    (raster(panel, Look::menu(s)), 0)
                }
                Place::Corner | Place::Top => {
                    let look = match place {
                        Place::Corner => Look::corner_styled(corner_scale(height), style),
                        _ => Look::corner(corner_scale(height)),
                    };
                    let (w, h) = size(panel, &look);
                    (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(())?;
                    (raster(panel, look), look.px(CORNER_INSET))
                }
            };
            Some((squeeze(picture, fx, fy), inset))
        };
        let (number, picture, inset, style) = picture(place, 0, (width, height), (fx, fy), draw)?;
        if blend && let Some(rgba) = picture.rgba.as_ref() {
            let pitch = u64::from(picture.width) * 4;
            let (resource, data) = crate::host::upload_buffer_on(device, crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
            // SAFETY: the new buffer, mapped, holds the picture's rows; nothing reads it yet.
            unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr().cast::<u8>(), data, rgba.len() * 4) };
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: picture.width,
                    Height: picture.height,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            return Some(Prepared { number, buffer: Some((resource, footprint)), inset, right: style.right, blend: true });
        }
        let picture = if place == Place::Corner { super::flattened(picture) } else { picture };
        let pitch = (picture.width as u64 * texel.bytes() as u64).next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
        let (resource, data) = crate::host::upload_buffer_on(device, crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: picture.width,
                Height: picture.height,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        // SAFETY: the new buffer, mapped, is `pitch` bytes a row for the
        // picture's rows, and nothing reads it yet.
        unsafe { encode(&picture, texel, data, pitch as usize, hdr) };
        Some(Prepared { number, buffer: Some((resource, footprint)), inset, right: style.right, blend: false })
    }

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    /// Records into `list` the copies of the panels shown into `back` (in
    /// the copy-destination state, `width` x `height` of `format`), asking
    /// for a panel that changed to be made ready ([`behind`]). Returns the
    /// buffers copied from, which the caller keeps until the list has run;
    /// `None` if nothing was recorded.
    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<ID3D12Resource>> {
        let texel = texel(format)?;
        let buffers: Vec<ID3D12Resource> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            .filter_map(|&place| record_one(host, list, back, format, texel, width, height, place))
            .flatten()
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    /// [`record`] for the panel at `place`.
    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<Vec<ID3D12Resource>> {
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let sq = squeeze_of(width, height);
        // Under HDR the panel is SDR content at the paper white
        // ([`encode`]); a change of either draws it anew.
        let hdr = crate::hdr::hdr_active().then(crate::hdr::paper_white);
        let output = (width, height, format.0, sq, hdr.map(f32::to_bits));
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
<<<<<<< HEAD
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0, blend: false });
        let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
        let draw = |panel: &Panel| {
            let (picture, inset) = match place {
                Place::Middle => {
                    let s = scale(panel, width, height);
                    (s > 0).then_some(())?;
                    (raster(panel, Look::menu(s)), 0)
                }
                Place::Corner | Place::Top => {
                    let look = Look::corner(corner_scale(height));
                    let (w, h) = size(panel, &look);
                    (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(())?;
                    (raster(panel, look), look.px(CORNER_INSET))
                }
            };
            Some((squeeze(picture, fx, fy), inset))
        };
        if let Some((number, picture, inset)) = picture(place, d.number, (width, height), (fx, fy), draw) {
            if let Some(rgba) = picture.rgba.as_ref().filter(|_| super::blend::ready(host, format)) {
                let pitch = u64::from(picture.width) * 4;
                let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
                // SAFETY: the new buffer, mapped, holds the picture's rows; nothing reads it yet.
                unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr().cast::<u8>(), data, rgba.len() * 4) };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: picture.width,
                        Height: picture.height,
                        Depth: 1,
                        RowPitch: pitch as u32,
                    },
                };
                d.buffer = Some((resource, footprint));
                d.number = number;
                d.inset = 0;
                d.blend = true;
                return blended(host, list, back, format, width, height, d, place);
            }
            d.blend = false;
            let pitch = (picture.width as u64 * texel.bytes() as u64)
                .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: picture.width,
                    Height: picture.height,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            // SAFETY: the new buffer, mapped, is `pitch` bytes a row for the
            // picture's rows, and nothing reads it yet.
            unsafe { encode(&picture, texel, data, pitch as usize) };
            d.buffer = Some((resource, footprint));
            d.number = number;
            d.inset = inset;
||||||| eae4837
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0, blend: false });
        let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
        let draw = |panel: &Panel| {
            let (picture, inset) = match place {
                Place::Middle => {
                    let s = scale(panel, width, height);
                    (s > 0).then_some(())?;
                    (raster(panel, Look::menu(s)), 0)
                }
                Place::Corner | Place::Top => {
                    let look = Look::corner(corner_scale(height));
                    let (w, h) = size(panel, &look);
                    (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(())?;
                    (raster(panel, look), look.px(CORNER_INSET))
                }
            };
            Some((squeeze(picture, fx, fy), inset))
        };
        if let Some((number, picture, inset)) = picture(place, d.number, (width, height), (fx, fy), draw) {
            if let Some(rgba) = picture.rgba.as_ref().filter(|_| super::blend::ready(host, format)) {
                let pitch = u64::from(picture.width) * 4;
                let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
                // SAFETY: the new buffer, mapped, holds the picture's rows; nothing reads it yet.
                unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr().cast::<u8>(), data, rgba.len() * 4) };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: picture.width,
                        Height: picture.height,
                        Depth: 1,
                        RowPitch: pitch as u32,
                    },
                };
                d.buffer = Some((resource, footprint));
                d.number = number;
                d.inset = 0;
                d.blend = true;
                return blended(host, list, back, format, width, height, d);
            }
            d.blend = false;
            let pitch = (picture.width as u64 * texel.bytes() as u64)
                .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: picture.width,
                    Height: picture.height,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            // SAFETY: the new buffer, mapped, is `pitch` bytes a row for the
            // picture's rows, and nothing reads it yet.
            unsafe { encode(&picture, texel, data, pitch as usize) };
            d.buffer = Some((resource, footprint));
            d.number = number;
            d.inset = inset;
=======
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0, blend: false, right: false });
        let blend = super::blend::ready(host, format);
        let device = host.device.clone();
        let make = move || prepare(place, &device, output, texel, blend, hdr);
        if let Some(made) = behind::made(place, d.number, output, make) {
            d.buffer = made.buffer;
            d.number = made.number;
            d.inset = made.inset;
            d.right = made.right;
            d.blend = made.blend;
        }
        if !current(d.number, SLOTS[place as usize].since.load(std::sync::atomic::Ordering::Acquire)) {
            return None;
>>>>>>> origin/stage2-v20
        }
        if d.blend {
<<<<<<< HEAD
            return blended(host, list, back, format, width, height, d, place);
||||||| eae4837
            return blended(host, list, back, format, width, height, d);
=======
            return blended(host, list, back, format, width, height, place, d);
>>>>>>> origin/stage2-v20
        }
        let (buffer, footprint) = d.buffer.as_ref()?;
        let f = footprint.Footprint;
        let inset = d.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
<<<<<<< HEAD
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => super::panels::place((f.Width, f.Height), (width, height), inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
||||||| eae4837
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => (inset, inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
=======
        let (x, y) = at(place, d, (width, height), (f.Width, f.Height));
>>>>>>> origin/stage2-v20
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the back buffer is a copy destination and
        // holds the footprint at (x, y); the caller keeps the buffer until
        // the list has run.
        unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
        Some(vec![buffer.clone()])
    }

    /// Where a picture `size` of `d` stands on an output `width` x
    /// `height` (it fits): in the middle, in a top corner `d.inset` in from
    /// the edges, or in the middle of the top.
    fn at(place: Place, d: &Drawn, (width, height): (u32, u32), (w, h): (u32, u32)) -> (u32, u32) {
        match place {
            Place::Middle => ((width - w) / 2, (height - h) / 2),
            Place::Corner if d.right => (width.saturating_sub(w + d.inset), d.inset),
            Place::Corner => (d.inset, d.inset),
            Place::Top => ((width - w) / 2, d.inset),
        }
    }

    /// The picture in `d` with its alpha, blended over the output at its
    /// place.
    #[allow(clippy::too_many_arguments)]
    fn blended(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        place: Place,
        d: &Drawn,
        place: Place,
    ) -> Option<Vec<ID3D12Resource>> {
        let (buffer, footprint) = d.buffer.as_ref()?;
        let f = footprint.Footprint;
        if f.Width + d.inset > width || f.Height + d.inset > height {
            return None;
        }
<<<<<<< HEAD
        let at = match place {
            Place::Corner => super::panels::place((f.Width, f.Height), (width, height), (14 * height).div_ceil(941)),
            _ => ((width - f.Width) / 2, (height - f.Height) / 2),
        };
        super::blend::draw(host, list, back, format, (width, height), buffer, f.RowPitch, at, (f.Width, f.Height))
            .then(|| buffer.clone())
||||||| eae4837
        let at = ((width - f.Width) / 2, (height - f.Height) / 2);
        super::blend::draw(host, list, back, format, (width, height), buffer, f.RowPitch, at, (f.Width, f.Height))
            .then(|| buffer.clone())
=======
        let at = at(place, d, (width, height), (f.Width, f.Height));
        // The menu's painted picture is blended in linear light under HDR10
        // (the frame under it read back); the corner's panel, on every
        // present, by the blend state in PQ's own steps, which reads
        // nothing back and makes nothing.
        let exact = place == Place::Middle;
        let under =
            super::blend::draw(host, list, back, format, (width, height), buffer, f.RowPitch, at, (f.Width, f.Height), exact)?;
        Some(std::iter::once(buffer.clone()).chain(under).collect())
>>>>>>> origin/stage2-v20
    }

    #[cfg(test)]
    mod tests {
        use std::time::{Duration, Instant};

        use super::super::{Band, Panel, Row, Span, Tone, hide, show};
        use super::{Place, Prepared, SLOTS, behind};

        /// A present that finds the menu changed asks for its picture and
        /// goes on at once: the painting (tens of milliseconds at 4K) is
        /// the overlay thread's, and a later present takes what it made.
        #[test]
        fn a_present_does_not_wait_for_a_changed_menu_to_be_painted() {
            show(Panel { columns: 4, rows: vec![Row { band: Band::Plain, spans: vec![Span { column: 0, text: "menu".into(), tone: Tone::Text }] }] });
            let number = SLOTS[Place::Middle as usize].panel.lock().unwrap().as_ref().unwrap().0;
            let output = (1920, 1080, 28, (4096, 4096), None);
            let slow = move || {
                std::thread::sleep(Duration::from_millis(300));
                Some(Prepared { number, buffer: None, inset: 0, right: false, blend: true })
            };
            let asked = Instant::now();
            let first = behind::made(Place::Middle, 0, output, slow);
            let waited = asked.elapsed();
            // Asked again before it is made: not asked twice, not waited for.
            let again = behind::made(Place::Middle, 0, output, || panic!("the same panel asked for twice"));
            let ready = Instant::now();
            let made = loop {
                if let Some(made) = behind::made(Place::Middle, 0, output, || panic!("the same panel asked for twice")) {
                    break Some(made);
                }
                if ready.elapsed() > Duration::from_secs(10) {
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            hide();
            assert!(first.is_none() && again.is_none());
            assert!(waited < Duration::from_millis(100), "the present waited {waited:?}");
            assert_eq!(made.map(|m| m.number), Some(number));
        }
    }

}

#[cfg(test)]
mod tests {
    use super::{
        BACKDROP_ALPHA, BACKGROUND, Band, CornerStyle, Look, Panel, Picture, Place, Row, SLOTS, Span, Texel, Tone, current,
        encode, flattened, hide_top, latest_of_each, raster, show_at_top,
    };

    /// Of the jobs waiting, the overlay's thread makes each place's last
    /// only: a key held through the menu makes one picture, not a queue.
    #[test]
    fn only_the_last_job_of_each_place_is_made() {
        let jobs = [(Place::Middle, 1), (Place::Corner, 2), (Place::Middle, 3), (Place::Middle, 4), (Place::Top, 5)];
        assert_eq!(latest_of_each(jobs), vec![(Place::Middle, 4), (Place::Corner, 2), (Place::Top, 5)]);
        assert!(latest_of_each(Vec::<(Place, ())>::new()).is_empty());
    }

    /// A place shown again draws nothing of its earlier showing (the menu
    /// as it was closed) while its new picture is made; a change while it
    /// shows keeps the picture before until the new one is ready.
    #[test]
    fn a_picture_of_an_earlier_showing_is_not_drawn() {
        let since = || SLOTS[Place::Top as usize].since.load(std::sync::atomic::Ordering::Acquire);
        let number = || SLOTS[Place::Top as usize].panel.lock().unwrap().as_ref().unwrap().0;
        let panel = || Panel { columns: 1, rows: Vec::new() };
        show_at_top(panel());
        let first = number();
        show_at_top(panel());
        let changed = number();
        let while_shown = since();
        hide_top();
        show_at_top(panel());
        let again = number();
        let after = since();
        hide_top();
        assert_eq!(while_shown, first);
        assert!(current(first, while_shown) && current(changed, while_shown));
        assert_eq!(after, again);
        assert!(!current(changed, after) && current(again, after));
        assert!(!current(0, 0));
    }

    fn encoded(texel: Texel, rgb: [u8; 3], hdr: Option<f32>) -> [u8; 8] {
        let picture = Picture { width: 1, height: 1, pixels: vec![rgb], rgba: None };
        let mut out = [0u8; 8];
        // SAFETY: one pixel of at most 8 bytes into 8 bytes.
        unsafe { encode(&picture, texel, out.as_mut_ptr(), 8, hdr) };
        out
    }

    #[test]
    fn panels_on_an_hdr10_swap_chain_are_pq_coded_at_the_paper_white() {
        let word = |b: [u8; 8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        // SDR: display values as they are.
        assert_eq!(word(encoded(Texel::Rgb10a2, [255, 255, 255], None)) & 0x3ff, 1023);
        // HDR at 280 nits: white is 280 nits in PQ (code 629 of 1023), not 10000.
        let white = word(encoded(Texel::Rgb10a2, [255, 255, 255], Some(280.0)));
        let expect = (crate::hdr::nits_to_pq(280.0) * 1023.0).round() as u32;
        for channel in [white & 0x3ff, (white >> 10) & 0x3ff, (white >> 20) & 0x3ff] {
            assert!(channel.abs_diff(expect) <= 1, "{channel} vs {expect}");
        }
        assert!((627..=631).contains(&expect), "{expect}");
        // Black stays black.
        assert_eq!(word(encoded(Texel::Rgb10a2, [0, 0, 0], Some(280.0))) & 0x3fff_ffff, 0);
    }


    fn row(spans: &[(u16, &str)]) -> Row {
        Row {
            band: Band::Plain,
            spans: spans.iter().map(|&(column, text)| Span { column, text: text.into(), tone: Tone::Text }).collect(),
        }
    }

    fn columns(row: &Row) -> Vec<u16> {
        row.spans.iter().map(|s| s.column).collect()
    }

    #[test]
    fn a_panel_whose_labels_fit_keeps_its_width() {
        let panel = Panel { columns: 30, rows: vec![row(&[(0, "named by no pool"), (24, "504 MB")])] }.fit(0);
        assert_eq!(panel.columns, 30);
        assert_eq!(columns(&panel.rows[0]), [0, 24]);
    }

    #[test]
    fn a_long_label_widens_the_panel_and_moves_its_value_out() {
        let panel = Panel {
            columns: 30,
            rows: vec![row(&[(0, "não nomeada por nenhum pool"), (24, "504 MB")]), row(&[(0, "RAM"), (24, "6.3 GB")])],
        }
        .fit(0);
        // 27 columns of label, two clear, six of value.
        assert_eq!(panel.columns, 35);
        assert_eq!(columns(&panel.rows[0]), [0, 29]);
        assert_eq!(columns(&panel.rows[1]), [0, 29]);
    }

    #[test]
    fn a_title_past_the_edge_widens_the_panel() {
        let panel = Panel { columns: 40, rows: vec![row(&[(0, "Carregando cache de pipelines"), (27, "46016 / 84251")])] }
            .fit(0);
        assert_eq!(panel.columns, 44);
        assert_eq!(columns(&panel.rows[0]), [0, 31]);
    }

    #[test]
    fn the_width_does_not_fall_under_the_least_asked() {
        let panel = Panel { columns: 30, rows: vec![row(&[(0, "RAM"), (24, "6.3 GB")])] }.fit(33);
        assert_eq!(panel.columns, 33);
        assert_eq!(columns(&panel.rows[0]), [0, 27]);
    }

    #[test]
    fn a_head_rows_large_figure_counts_twice() {
        let head = Row {
            band: Band::Head,
            spans: vec![
                Span { column: 0, text: "144".into(), tone: Tone::Heading },
                Span { column: 7, text: "(288)".into(), tone: Tone::Text },
                Span { column: 13, text: "fps".into(), tone: Tone::Dim },
                Span { column: 23, text: "6.9 ms".into(), tone: Tone::Value },
            ],
        };
        let panel = Panel { columns: 29, rows: vec![head] }.fit(0);
        assert_eq!(panel.columns, 29);
    }

    #[test]
    fn a_see_through_panel_has_a_translucent_backdrop_solid_text_and_round_corners() {
        let panel = Panel {
            columns: 6,
            rows: vec![Row { band: Band::Plain, spans: vec![Span { column: 0, text: "WWWWWW".into(), tone: Tone::Heading }] }],
        };
        let look = Look::corner_styled(1.0, CornerStyle { right: true, compact: true });
        let picture = raster(&panel, look);
        let rgba = picture.rgba.as_ref().expect("see-through");
        let (w, h) = (picture.width as usize, picture.height as usize);
        assert_eq!(rgba.len(), w * h);
        // The corners are cut away; the backdrop's middle at its alpha.
        assert_eq!(rgba[0][3], 0);
        assert_eq!(rgba[w - 1][3], 0);
        assert_eq!(rgba[(h - 1) * w][3], 0);
        assert_eq!(rgba[h / 2 * w + 2], [BACKGROUND[0], BACKGROUND[1], BACKGROUND[2], BACKDROP_ALPHA]);
        // Text covers pixels solid, in its colour.
        assert!(rgba.iter().any(|p| p[3] == 255 && p[0] > 200), "solid text pixels");
        // Copied opaque, the backdrop is the panels' own background.
        let flat = flattened(picture);
        assert_eq!(flat.pixels[h / 2 * w + 2], BACKGROUND);
        // An opaque look has no alpha of its own.
        assert!(raster(&panel, Look::corner(1.0)).rgba.is_none());
    }
}
