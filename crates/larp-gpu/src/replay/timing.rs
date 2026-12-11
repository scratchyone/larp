//! The card's time of each replayed frame, by list and by pass, as CSV
//! (`timing.csv` of a replay's output, HOME-3059).
//!
//! The timestamps are `crate::gpuprof`'s: a frame's lists are captured as
//! the profile key captures one ([`crate::gpuprof::replay_frame_begin`],
//! `_end`), with a timestamp wherever the work becomes another kind
//! (pipeline, targets, the layer's own work) and, while a capture plays,
//! wherever the title opens or closes a PIX event (the pass). Each such
//! stretch is a row:
//!
//! `frame,repeat,queue,list,pass,name,calls,begin_us,end_us,ms`
//!
//! - `queue`: the host queue (`direct`, `compute`).
//! - `list`: what the host list was recorded for (the title's lists, or
//!   the layer's own work by name).
//! - `pass`: the title's open PIX events, outermost first, joined by `/`
//!   (empty where none is open); else the bound targets of draws.
//! - `name`: the stretch's mark (a pipeline's programs, the work's name).
//! - `begin_us`, `end_us`: microseconds from the frame's first timestamp,
//!   on the CPU's clock where each queue was calibrated against it (so
//!   the two queues line up), else on the queue's own clock from its first.
//! - `ms`: the stretch's length.

use std::fmt::Write as _;

/// The header line.
pub const HEADER: &str = "frame,repeat,queue,list,pass,name,calls,begin_us,end_us,ms";

/// One stretch of a replayed frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub frame: u64,
    pub repeat: u32,
    pub queue: String,
    pub list: String,
    pub pass: String,
    pub name: String,
    pub calls: u32,
    pub begin_us: f64,
    pub end_us: f64,
}

impl Row {
    pub fn ms(&self) -> f64 {
        (self.end_us - self.begin_us) / 1000.0
    }
}

fn field(out: &mut String, text: &str) {
    if text.contains([',', '"', '\n', '\r']) {
        out.push('"');
        out.push_str(&text.replace('"', "\"\""));
        out.push('"');
    } else {
        out.push_str(text);
    }
}

/// `rows` as CSV lines (no header), each ending in a newline.
pub fn csv(rows: &[Row]) -> String {
    let mut out = String::new();
    for r in rows {
        let _ = write!(out, "{},{},", r.frame, r.repeat);
        field(&mut out, &r.queue);
        out.push(',');
        field(&mut out, &r.list);
        out.push(',');
        field(&mut out, &r.pass);
        out.push(',');
        field(&mut out, &r.name);
        let _ = writeln!(
            out,
            ",{},{:.3},{:.3},{:.4}",
            r.calls,
            r.begin_us,
            r.end_us,
            r.ms()
        );
    }
    out
}

/// The fields of one CSV record from `text` at `*at`, quotes undone; past
/// the record's newline after.
fn record(text: &str, at: &mut usize) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut i = *at;
    let mut start = i;
    while i < bytes.len() {
        let c = bytes[i];
        if quoted {
            if c == b'"' {
                cur.push_str(&text[start..i]);
                if bytes.get(i + 1) == Some(&b'"') {
                    cur.push('"');
                    i += 2;
                    start = i;
                    continue;
                }
                quoted = false;
                i += 1;
                start = i;
                continue;
            }
            i += 1;
            continue;
        }
        match c {
            b'"' => {
                cur.push_str(&text[start..i]);
                quoted = true;
                i += 1;
                start = i;
            }
            b',' => {
                cur.push_str(&text[start..i]);
                fields.push(std::mem::take(&mut cur));
                i += 1;
                start = i;
            }
            b'\n' | b'\r' => break,
            _ => i += 1,
        }
    }
    cur.push_str(&text[start..i]);
    fields.push(cur);
    if bytes.get(i) == Some(&b'\r') {
        i += 1;
    }
    if bytes.get(i) == Some(&b'\n') {
        i += 1;
    }
    *at = i;
    fields
}

/// Reads a `timing.csv` (its header first). `ms` is not read back: it is
/// `end_us - begin_us`.
pub fn parse(text: &str) -> anyhow::Result<Vec<Row>> {
    let mut at = 0;
    let mut rows = Vec::new();
    let mut line = 0;
    while at < text.len() {
        line += 1;
        let f = record(text, &mut at);
        if f.len() == 1 && f[0].trim().is_empty() {
            continue;
        }
        if line == 1 {
            anyhow::ensure!(
                f.join(",") == HEADER,
                "timing.csv: the first line is not the header {HEADER:?}"
            );
            continue;
        }
        anyhow::ensure!(
            f.len() == 10,
            "timing.csv line {line}: {} fields, not 10",
            f.len()
        );
        let n = |i: usize| -> anyhow::Result<f64> {
            f[i].parse::<f64>().map_err(|_| {
                anyhow::anyhow!("timing.csv line {line}: field {} is not a number", i + 1)
            })
        };
        rows.push(Row {
            frame: f[0]
                .parse()
                .map_err(|_| anyhow::anyhow!("timing.csv line {line}: bad frame"))?,
            repeat: f[1]
                .parse()
                .map_err(|_| anyhow::anyhow!("timing.csv line {line}: bad repeat"))?,
            queue: f[2].clone(),
            list: f[3].clone(),
            pass: f[4].clone(),
            name: f[5].clone(),
            calls: f[6]
                .parse()
                .map_err(|_| anyhow::anyhow!("timing.csv line {line}: bad calls"))?,
            begin_us: n(7)?,
            end_us: n(8)?,
        });
    }
    Ok(rows)
}

/// A captured frame's stretches as rows, by when they began.
pub(crate) fn rows(c: &crate::gpuprof::report::Capture, frame: u64, repeat: u32) -> Vec<Row> {
    use crate::gpuprof::report::QUEUES;
    // Each queue's ticks as nanoseconds on one clock.
    let to_ns = |queue: usize, t: u64| -> i128 {
        let hz = c.hz.get(queue).copied().unwrap_or(0).max(1);
        match c.calibration.get(queue).copied().flatten() {
            Some((card, cpu)) if c.cpu_hz != 0 => {
                i128::from(cpu) * 1_000_000_000 / i128::from(c.cpu_hz)
                    + (i128::from(t) - i128::from(card)) * 1_000_000_000 / i128::from(hz)
            }
            _ => i128::from(t) * 1_000_000_000 / i128::from(hz),
        }
    };
    let calibrated =
        (0..2).all(|q| c.calibration.get(q).copied().flatten().is_some()) && c.cpu_hz != 0;
    // Where each queue's time starts: one origin for both when they share
    // the CPU's clock, else each its own first.
    let mut origin = [i128::MAX; 2];
    for run in &c.runs {
        for s in &run.stretches {
            let q = run.queue.min(1);
            origin[q] = origin[q].min(to_ns(run.queue, s.start));
        }
    }
    if calibrated {
        let first = origin[0].min(origin[1]);
        origin = [first; 2];
    }
    let mut rows: Vec<Row> = c
        .runs
        .iter()
        .flat_map(|run| {
            let q = run.queue.min(1);
            run.stretches.iter().map(move |s| Row {
                frame,
                repeat,
                queue: QUEUES.get(run.queue).copied().unwrap_or("?").to_string(),
                list: run.list.to_string(),
                pass: s
                    .scope
                    .map(str::to_string)
                    .or_else(|| s.pass.clone())
                    .unwrap_or_default(),
                name: s.name.clone(),
                calls: s.calls,
                begin_us: (to_ns(run.queue, s.start) - origin[q]) as f64 / 1000.0,
                end_us: (to_ns(run.queue, s.end.max(s.start)) - origin[q]) as f64 / 1000.0,
            })
        })
        .collect();
    rows.sort_by(|a, b| {
        a.begin_us
            .total_cmp(&b.begin_us)
            .then_with(|| a.queue.cmp(&b.queue))
    });
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpuprof::report::{Capture, Run, Stretch};

    fn stretch(
        name: &str,
        scope: Option<&'static str>,
        pass: Option<&str>,
        start: u64,
        end: u64,
    ) -> Stretch {
        Stretch {
            name: name.into(),
            kind: None,
            pass: pass.map(str::to_string),
            programs: Vec::new(),
            calls: 3,
            start,
            end,
            scope,
        }
    }

    #[test]
    fn timing_rows_round_trip_through_csv_with_quotes() {
        let rows = vec![
            Row {
                frame: 7,
                repeat: 1,
                queue: "direct".into(),
                list: "title".into(),
                pass: "Frame/Shadows, cascades".into(),
                name: "ps 0123 \"tex\"".into(),
                calls: 12,
                begin_us: 0.0,
                end_us: 1500.25,
            },
            Row {
                frame: 7,
                repeat: 1,
                queue: "compute".into(),
                list: "layer: uploads".into(),
                pass: String::new(),
                name: "line\nbreak".into(),
                calls: 1,
                begin_us: 10.5,
                end_us: 11.0,
            },
        ];
        let text = format!("{HEADER}\n{}", csv(&rows));
        assert!(
            text.contains(
                ",\"Frame/Shadows, cascades\",\"ps 0123 \"\"tex\"\"\",12,0.000,1500.250,1.5003\n"
            ),
            "{text}"
        );
        assert_eq!(parse(&text).unwrap(), rows);
        assert_eq!(
            parse(&text.replace('\n', "\r\n")).unwrap().len(),
            2,
            "CRLF too"
        );
    }

    #[test]
    fn timing_parse_refuses_a_missing_header_and_short_lines() {
        assert!(parse("7,1,direct,a,b,c,1,0,1,0.001\n").is_err());
        assert!(parse(&format!("{HEADER}\n7,1,direct\n")).is_err());
        assert!(parse(&format!("{HEADER}\n7,1,direct,a,b,c,x,0,1,0\n")).is_err());
        assert_eq!(parse(&format!("{HEADER}\n\n")).unwrap(), vec![]);
    }

    #[test]
    fn a_calibrated_capture_lines_both_queues_up_on_the_cpu_clock() {
        // Direct queue at 1 MHz, compute at 2 MHz; the CPU at 10 MHz.
        // Calibration: direct tick 1000 = cpu 50_000 (5 ms); compute tick
        // 0 = cpu 60_000 (6 ms).
        let c = Capture {
            runs: vec![
                Run {
                    queue: 1,
                    list: "title",
                    stretches: vec![stretch("cs a", Some("Frame/Lighting"), None, 2000, 4000)],
                },
                Run {
                    queue: 0,
                    list: "title",
                    stretches: vec![
                        stretch("ps b", Some("Frame"), Some("1920x1080 x2"), 1000, 1500),
                        stretch("ps c", None, Some("960x540 x1"), 1500, 1400),
                    ],
                },
            ],
            hz: [1_000_000, 2_000_000],
            calibration: [Some((1000, 50_000)), Some((0, 60_000))],
            cpu_hz: 10_000_000,
            ..Default::default()
        };
        let rows = rows(&c, 3, 0);
        let got: Vec<(&str, &str, &str, f64, f64)> = rows
            .iter()
            .map(|r| {
                (
                    r.queue.as_str(),
                    r.pass.as_str(),
                    r.name.as_str(),
                    r.begin_us,
                    r.end_us,
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("direct", "Frame", "ps b", 0.0, 500.0),
                ("direct", "960x540 x1", "ps c", 500.0, 500.0),
                ("compute", "Frame/Lighting", "cs a", 2000.0, 3000.0),
            ]
        );
        assert!(
            rows.iter()
                .all(|r| r.frame == 3 && r.repeat == 0 && r.calls == 3)
        );
    }

    #[test]
    fn an_uncalibrated_capture_counts_each_queue_from_its_first() {
        let c = Capture {
            runs: vec![
                Run {
                    queue: 0,
                    list: "a",
                    stretches: vec![stretch("x", None, None, 5000, 6000)],
                },
                Run {
                    queue: 1,
                    list: "b",
                    stretches: vec![stretch("y", None, None, 90_000, 91_000)],
                },
            ],
            hz: [1_000_000, 1_000_000],
            ..Default::default()
        };
        let r = rows(&c, 0, 0);
        assert_eq!((r[0].begin_us, r[0].end_us), (0.0, 1000.0));
        assert_eq!((r[1].begin_us, r[1].end_us), (0.0, 1000.0));
    }
}
