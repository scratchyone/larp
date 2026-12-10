use super::*;
use crate::host::pix_test_support::mock_host_list;

/// The tape's switches and writer are the process's: one test at a time
/// turns them.
static ONE: Mutex<()> = Mutex::new(());

fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |name| vars.iter().find(|v| v.0 == name).map(|v| v.1.to_owned())
}

#[test]
fn the_switches_are_read_from_the_environment() {
    assert_eq!(read_config(env(&[])), None);
    assert_eq!(read_config(env(&[("LARP_FRAME_TAPE", "0")])), None);
    let c = read_config(env(&[("LARP_FRAME_TAPE", "C:\\tapes"), ("LARP_FRAME_TAPE_FRAMES", "6124:30")])).unwrap();
    assert_eq!(c.dir, PathBuf::from("C:\\tapes"));
    assert_eq!(c.frames, Some((6124, 30)));
    assert_eq!(c.count, DEFAULT_COUNT);
    assert!(!c.timed && c.hashes);
    let c = read_config(env(&[
        ("LARP_FRAME_TAPE", "t"),
        ("LARP_FRAME_TAPE_FRAMES", "nonsense"),
        ("LARP_FRAME_TAPE_TS", "1"),
        ("LARP_FRAME_TAPE_RH", "0"),
        ("LARP_FRAME_TAPE_COUNT", "5"),
    ]))
    .unwrap();
    assert_eq!((c.frames, c.count, c.timed, c.hashes), (None, 5, true, false));
    assert_eq!(parse_frames(" 10 : 3 "), Some((10, 3)));
    assert_eq!(parse_frames("10:0"), None);
    assert_eq!(parse_frames("10"), None);
}

#[test]
fn a_planned_capture_records_its_frames_after_a_warm_up_and_writes_each_later() {
    let mut plan = Plan::default();
    let mut seen = Vec::new();
    for n in 1..=60 {
        for step in plan.present(n, Some((10, 3)), None) {
            seen.push((n, step));
        }
    }
    let w = Window { first: 10, last: 12 };
    assert_eq!(
        seen,
        vec![
            (8, Step::Start(w)),
            (11, Step::Ended(10)),
            (12, Step::Ended(11)),
            (13, Step::Ended(12)),
            (13, Step::Stop),
            (40, Step::Close(10)),
            (41, Step::Close(11)),
            (42, Step::Close(12)),
            (42, Step::Finish),
        ]
    );
    // Captured once: later presents start nothing.
    assert!(plan.present(100, Some((10, 3)), None).is_empty());
}

#[test]
fn an_arm_file_starts_a_capture_when_none_runs() {
    let mut plan = Plan::default();
    assert_eq!(plan.present(30, None, Some(2)), vec![Step::Start(Window { first: 32, last: 33 })]);
    // While one runs, another arm is not taken.
    assert!(plan.present(31, None, Some(5)).is_empty());
    assert_eq!(plan.present(33, None, None), vec![Step::Ended(32)]);
    assert_eq!(plan.present(34, None, None), vec![Step::Ended(33), Step::Stop]);
    let dir = std::env::temp_dir().join(format!("larp-tape-arm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(take_arm(&dir, 30), None);
    std::fs::write(dir.join("arm"), "12\n").unwrap();
    assert_eq!(take_arm(&dir, 30), Some(12));
    assert!(!dir.join("arm").exists(), "the arm file is taken");
    std::fs::write(dir.join("arm"), "").unwrap();
    assert_eq!(take_arm(&dir, 30), Some(30));
    let _ = std::fs::remove_dir_all(&dir);
}

fn place(list: u64, index: u32) -> Place {
    Place { frame: 7, list, index, queue: "direct", seq: 3 }
}

#[test]
fn a_dispatch_line_holds_its_spans_programs_and_roots() {
    let mut cmd = Cmd::new("dispatch").shape(Shape::Grid([4, 2, 1])).reads(4096, 256).writes(8192, 64);
    cmd.programs = vec!["cs:00ff".to_owned()];
    cmd.roots = Some(0xabc);
    cmd.hashes = vec![(0, 0x1234)];
    assert_eq!(
        cmd_line(&cmd, &place(5, 0), Some((100, 250)), None),
        "{\"t\":\"cmd\",\"f\":7,\"l\":5,\"i\":0,\"q\":\"direct\",\"seq\":3,\"k\":\"dispatch\",\"src\":\"title\",\
         \"p\":[\"cs:00ff\"],\"shape\":[4,2,1],\"r\":[[4096,4352]],\"w\":[[8192,8256]],\"u\":false,\
         \"rc\":\"0000000000000abc\",\"rh\":[[0,\"0000000000001234\"]],\"ts\":[100,250]}"
    );
}

#[test]
fn an_unknown_command_says_so_and_no_spans() {
    let mut cmd = Cmd::new("dispatch").reads(0, 16);
    cmd.access = Access::unknown();
    cmd.hashes = vec![(0, 1)];
    let line = cmd_line(&cmd, &place(1, 2), None, None);
    assert!(line.contains("\"r\":[],\"w\":[],\"u\":true"), "{line}");
    assert!(!line.contains("\"rh\""), "no hashes of spans it does not have: {line}");
    assert!(!line.contains("\"ts\""), "{line}");
}

#[test]
fn a_draw_line_names_its_targets_with_their_dims() {
    let mut cmd = Cmd::new("draw_indexed").shape(Shape::Indexed { indices: 36, instances: 2 });
    cmd.access.read(0x1000, 0x100);
    for (r, at, d) in [(11usize, 0x10_0000u64, (1920u64, 1088u32, 1u32, 10u32)), (12, 0x20_0000, (1920, 1088, 1, 28))] {
        cmd.access.read(at, 0x1000);
        cmd.access.write(at, 0x1000);
        cmd.targets.push(((at, at + 0x1000), Some(d)));
        cmd.textures.push((r, (at, at + 0x1000), Some(d)));
    }
    cmd.access.read(0x30_0000, 0x800);
    cmd.depth = Some(((0x30_0000, 0x30_0800), Some((1920, 1088, 1, 40))));
    let line = cmd_line(&cmd, &place(9, 4), None, Some(",\"dq\":\"min\""));
    assert!(line.contains("\"shape\":{\"idx\":36,\"inst\":2}"), "{line}");
    assert!(line.contains("\"w\":[[1048576,1052672],[2097152,2101248]]"), "{line}");
    assert!(line.contains("\"rt\":[[1048576,1052672],[2097152,2101248]]"), "{line}");
    assert!(line.contains("\"rtd\":[[1920,1088,1,\"10\"],[1920,1088,1,\"28\"]]"), "{line}");
    assert!(line.contains("\"ds\":[3145728,3147776],\"dsd\":[1920,1088,\"40\"]"), "{line}");
    assert!(line.contains("\"wd\":[[0,1920,1088,1,\"10\"],[1,1920,1088,1,\"28\"]]"), "{line}");
    assert!(line.ends_with(",\"dq\":\"min\"}"), "more members go at the end: {line}");
}

#[test]
fn whole_writes_are_listed_and_joined_spans_lose_their_texture_places() {
    let cmd = Cmd::new("copy_buffer").reads(100, 50).overwrites(1000, 50);
    assert!(cmd_line(&cmd, &place(1, 0), None, None).contains("\"w\":[[1000,1050]],\"u\":false,\"wf\":[[1000,1050]]"));
    let mut many = Cmd::new("dispatch");
    many.textures.push((1, (0, 10), None));
    for k in 0..80u64 {
        many.access.write(k * 100, 10);
    }
    assert!(many.access.writes.len() <= 64, "joined past the most spans");
    assert!(many.texture_places().is_empty(), "a joined span is no texture's own");
}

#[test]
fn small_reads_are_hashed_once_a_submission_and_big_ones_not() {
    let small = vec![7u8; 4096];
    let big = vec![1u8; (HASH_MAX + 1) as usize];
    let at = |v: &Vec<u8>| v.as_ptr() as u64;
    let mut cmds = vec![
        Cmd::new("dispatch").reads(at(&small), 4096).reads(at(&big), HASH_MAX + 1),
        Cmd::new("draw").reads(at(&small), 4096),
        Cmd::unknown("dispatch"),
    ];
    let mut known = HashMap::new();
    hash_reads(&mut cmds, &mut known);
    let h = hash(&small);
    assert_eq!(cmds[0].hashes, vec![(0, h)]);
    assert_eq!(cmds[1].hashes, vec![(0, h)]);
    assert!(cmds[2].hashes.is_empty());
    assert_eq!(known.len(), 1, "the same span is read once");
}

#[test]
fn queue_ticks_go_onto_our_clock() {
    // A queue at 1 GHz that read 5000 when ours read 1 s.
    assert_eq!(on_our_clock(7000, 5000, 1_000_000_000, 1_000_000_000), 1_000_002_000);
    assert_eq!(on_our_clock(4000, 5000, 1_000_000_000, 1_000_000_000), 999_999_000);
    // 10 MHz: a tick is 100 ns.
    assert_eq!(on_our_clock(5010, 5000, 10_000_000, 0), 1000);
    assert_eq!(ticks_to_ns(3, 3), 1_000_000_000);
}

#[test]
fn frame_and_dirty_lines() {
    assert_eq!(frame_line(12, Some(33.5), 99), "{\"t\":\"frame\",\"f\":12,\"cpu_ms\":33.5,\"present_ns\":99}");
    assert_eq!(frame_line(12, None, 0), "{\"t\":\"frame\",\"f\":12,\"cpu_ms\":null,\"present_ns\":0}");
    assert_eq!(
        dirty_line(3, &[(0, 65536), (131072, 262144)]),
        format!("{{\"t\":\"dirty\",\"f\":3,\"page\":{},\"spans\":[[0,65536],[131072,262144]]}}", crate::watch::PAGE)
    );
}

fn gunzip(bytes: &[u8]) -> String {
    assert_eq!(&bytes[..2], &[0x1f, 0x8b], "gzip");
    let mut out = vec![0u8; 1 << 20];
    let (text, rc) = zlib_rs::decompress_slice(&mut out, bytes, zlib_rs::InflateConfig { window_bits: 31 });
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    String::from_utf8(text.to_vec()).unwrap()
}

#[test]
fn the_writer_writes_each_frame_sorted_and_what_comes_late_apart() {
    let dir = std::env::temp_dir().join(format!("larp-tape-writer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (tx, rx) = mpsc::channel();
    tx.send(Msg::Lines(5, vec![((2, 1, 1), "c".into()), ((0, 0, 0), "frame".into())])).unwrap();
    tx.send(Msg::Lines(5, vec![((2, 0, 0), "submit".into()), ((1, 0, 0), "wait".into()), ((u64::MAX, 0, 0), "extra".into())])).unwrap();
    tx.send(Msg::Close(5)).unwrap();
    tx.send(Msg::Lines(5, vec![((9, 0, 0), "late".into())])).unwrap();
    tx.send(Msg::Lines(6, vec![((0, 0, 0), "six".into())])).unwrap();
    tx.send(Msg::End("{\"format\":\"x\"}".into())).unwrap();
    writer(&dir, &rx);
    let read = |name: &str| gunzip(&std::fs::read(dir.join(name)).unwrap());
    assert_eq!(read("tape-5.jsonl.gz"), "frame\nwait\nsubmit\nc\nextra\n");
    assert_eq!(read("tape-6.jsonl.gz"), "six\n");
    assert_eq!(read("late.jsonl.gz"), "late\n");
    assert_eq!(std::fs::read_to_string(dir.join("meta.json")).unwrap(), "{\"format\":\"x\"}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The tape turned on for frames 100 and 101, its lines into a channel.
struct Taping {
    rx: mpsc::Receiver<Msg>,
    _one: std::sync::MutexGuard<'static, ()>,
}

impl Taping {
    fn new() -> Taping {
        let one = lock(&ONE);
        let (tx, rx) = mpsc::channel();
        *lock(&WRITER) = Some(tx);
        FRAME.store(100, Relaxed);
        FIRST.store(100, Relaxed);
        LAST.store(101, Relaxed);
        TIMED.store(false, Relaxed);
        ON.store(true, Relaxed);
        Taping { rx, _one: one }
    }

    fn lines(&self) -> Vec<(u64, Key, String)> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let Msg::Lines(f, lines) = msg {
                out.extend(lines.into_iter().map(|(k, l)| (f, k, l)));
            }
        }
        out
    }
}

impl Drop for Taping {
    fn drop(&mut self) {
        ON.store(false, Relaxed);
        FIRST.store(0, Relaxed);
        LAST.store(0, Relaxed);
        *lock(&WRITER) = None;
    }
}

#[test]
fn a_recorded_list_goes_onto_the_tape_when_it_lands() {
    let tape = Taping::new();
    let (list, _log) = mock_host_list();
    let id = list.id();
    let b = begin(&list, "dispatch", None);
    end(&list, b, Cmd::new("dispatch").shape(Shape::Grid([8, 1, 1])).reads(4096, 64).writes(8192, 64));
    let b = begin(&list, "copy_buffer", None);
    end(&list, b, Cmd::new("copy_buffer").shape(Shape::Bytes(64)).reads(8192, 64).overwrites(12288, 64));
    layer(&list, "layer: work of the layer's own");
    annotate(&list, "note", "\"layer\"");
    let b = begin(&list, "barrier", None);
    let mut bar = Cmd::new("barrier");
    bar.barrier = Some("{\"api\":\"groups\",\"n\":1}".to_owned());
    end(&list, b, bar);
    close(&list);
    submitted(2, &[&list]);
    assert!(list.tape.has.load(Relaxed), "kept until it lands");
    landed(&list, crate::queues::COMPUTE);
    assert!(list.tape.has.load(Relaxed), "kept until its reset: the title may submit it again");
    crate::tape::reset(&list);
    assert!(!list.tape.has.load(Relaxed), "given up at its reset");
    let lines = tape.lines();
    let seq = lines[0].1.0;
    let at = |i: u32| format!("\"f\":100,\"l\":{id},\"i\":{i},\"q\":\"compute\",\"seq\":{seq}");
    assert_eq!(
        lines.iter().map(|l| (l.0, l.1, l.2.clone())).collect::<Vec<_>>(),
        vec![
            (100, (seq, 0, 0), format!("{{\"t\":\"submit\",\"f\":100,\"seq\":{seq},\"q\":\"compute\",\"lists\":[{id}],\"untaped\":[]}}")),
            (100, (seq, 1, 0), format!("{{\"t\":\"list\",\"f\":100,\"l\":{id},\"seq\":{seq},\"at\":0,\"q\":\"compute\",\"n\":4}}")),
            (
                100,
                (seq, 1, 1),
                format!("{{\"t\":\"cmd\",{},\"k\":\"dispatch\",\"src\":\"title\",\"p\":[],\"shape\":[8,1,1],\"r\":[[4096,4160]],\"w\":[[8192,8256]],\"u\":false}}", at(0))
            ),
            (
                100,
                (seq, 1, 2),
                format!(
                    "{{\"t\":\"cmd\",{},\"k\":\"copy_buffer\",\"src\":\"title\",\"p\":[],\"shape\":{{\"bytes\":64}},\"r\":[[8192,8256]],\"w\":[[12288,12352]],\"u\":false,\"wf\":[[12288,12352]]}}",
                    at(1)
                )
            ),
            (
                100,
                (seq, 1, 3),
                format!("{{\"t\":\"cmd\",{},\"k\":\"layer: work of the layer's own\",\"src\":\"layer\",\"p\":[],\"r\":[],\"w\":[],\"u\":true,\"note\":\"layer\"}}", at(2))
            ),
            (
                100,
                (seq, 1, 4),
                format!("{{\"t\":\"cmd\",{},\"k\":\"barrier\",\"src\":\"title\",\"p\":[],\"r\":[],\"w\":[],\"u\":false,\"bar\":{{\"api\":\"groups\",\"n\":1}}}}", at(3))
            ),
        ]
    );
}

#[test]
fn a_command_cut_across_two_lists_is_kept_on_the_second() {
    let tape = Taping::new();
    let (first, _a) = mock_host_list();
    let (second, _b) = mock_host_list();
    let b = begin(&first, "write_value", None);
    end(&second, b, Cmd::new("write_value").overwrites(64, 4));
    submitted(0, &[&first, &second]);
    crate::tape::reset(&first);
    crate::tape::reset(&second);
    let lines = tape.lines();
    let cmd = lines.iter().find(|l| l.2.contains("\"t\":\"cmd\"")).expect("the command's line");
    assert!(cmd.2.contains(&format!("\"l\":{}", second.id())) && cmd.2.contains("\"cut\":true"), "{}", cmd.2);
    assert_eq!(lines.iter().filter(|l| l.2.contains("\"t\":\"cmd\"")).count(), 1);
}

#[test]
fn lists_submitted_outside_the_frames_are_dropped_and_untaped_ones_named() {
    let tape = Taping::new();
    let (warm, _a) = mock_host_list();
    let (plain, _b) = mock_host_list();
    let b = begin(&warm, "dispatch", None);
    end(&warm, b, Cmd::new("dispatch"));
    FRAME.store(99, Relaxed);
    submitted(0, &[&warm]);
    landed(&warm, 0);
    assert!(warm.tape.has.load(Relaxed), "kept: the title may submit it again in the frames");
    FRAME.store(101, Relaxed);
    submitted(0, &[&plain]);
    crate::tape::reset(&warm);
    assert!(!warm.tape.has.load(Relaxed), "gone at its reset");
    let lines = tape.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].2.contains(&format!("\"lists\":[],\"untaped\":[{}]", plain.id())), "{}", lines[0].2);
}

#[test]
fn a_list_submitted_twice_is_on_the_tape_twice() {
    let tape = Taping::new();
    let (list, _log) = mock_host_list();
    let b = begin(&list, "dispatch", None);
    end(&list, b, Cmd::new("dispatch").shape(Shape::Grid([1, 1, 1])));
    close(&list);
    submitted(2, &[&list]);
    landed(&list, 1);
    FRAME.store(101, Relaxed);
    submitted(2, &[&list]);
    // Waited for at once: no landing, its reset makes its lines.
    crate::tape::reset(&list);
    let cmds: Vec<_> = tape.lines().into_iter().filter(|l| l.2.starts_with("{\"t\":\"cmd\"")).collect();
    assert_eq!(cmds.len(), 2, "{cmds:?}");
    assert_eq!((cmds[0].0, cmds[1].0), (100, 101));
    assert!(cmds[0].1.0 < cmds[1].1.0, "each under its own submission");
}

#[test]
fn fences_and_extra_lines_of_the_frames_only() {
    let tape = Taping::new();
    fence("wait", 2, 0x40, 7);
    extra(100, "{\"t\":\"oh\"}".to_owned());
    extra(55, "{\"t\":\"oh\"}".to_owned());
    FRAME.store(102, Relaxed);
    fence("signal", 0, 0x40, 8);
    let lines = tape.lines();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].2.starts_with("{\"t\":\"wait\",\"f\":100,") && lines[0].2.ends_with("\"q\":\"compute\",\"fence\":64,\"v\":7}"), "{}", lines[0].2);
    assert_eq!(lines[1].2, "{\"t\":\"oh\"}");
}

#[test]
fn off_a_list_takes_nothing() {
    let _one = lock(&ONE);
    let (list, log) = mock_host_list();
    assert!(!on());
    close(&list);
    landed(&list, 0);
    crate::tape::reset(&list);
    annotate(&list, "x", "1");
    assert!(list.tape.tape().is_none());
    assert!(log.ops.lock().unwrap().is_empty(), "nothing recorded into the list");
}

#[test]
fn live_out_memory_of_the_frames_is_named_with_why() {
    let tape = Taping::new();
    liveout("present", &[(300, 400), (100, 200), (300, 400)]);
    liveout("copyback", &[]);
    FRAME.store(102, Relaxed);
    liveout("copyback", &[(0, 8)]);
    let lines = tape.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0].2, "{\"t\":\"liveout\",\"f\":100,\"why\":\"present\",\"spans\":[[100,200],[300,400]]}");
}
