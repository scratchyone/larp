//! The plug-in point for a third executor with console semantics (a GFX10
//! interpreter such as HOME-2982's `rdna2sem`): the harness writes each
//! world it runs to files, the oracle runs the console program on it and
//! writes the writable buffers it left, and `fuzz-diff exec --oracle DIR`
//! compares both translations against them.
//!
//! Layout of `DIR/<program>/s<seed>/`:
//! - `world.txt`: `groups X Y Z`, `threads X Y Z`, then one
//!   `const <root parameter> <dword> <hex value>` line per root constant and
//!   one `buffer <key> <kind> <rw|ro> <file> <view>` line per buffer (view
//!   `raw:<stride>`, `typed:<DXGI format>` or `image:<dim>:<w>x<h>x<depth or layers>:<DXGI format>`,
//!   images stored row by row);
//! - `<key>.in`: each buffer's bytes before the run (keys as
//!   [`BufKey`]'s `Display`, e.g. `table0[0]`);
//! - `<key>.out`: written by the oracle, each writable buffer afterwards.
//!   A missing `.out` means the oracle did not run that world.

use std::path::Path;

use larp_shader::native::ResourceType;

use super::world::{BufKey, View, World};

fn kind_text(k: ResourceType) -> String {
    match k {
        ResourceType::Srv => "srv".into(),
        ResourceType::Uav => "uav".into(),
        ResourceType::Cbv => "cbv".into(),
        ResourceType::Sampler => "sampler".into(),
        ResourceType::Other(n) => format!("other{n}"),
    }
}

fn view_text(v: View) -> String {
    match v {
        View::Raw { stride } => format!("raw:{stride}"),
        View::Typed { format } => format!("typed:{format}"),
        View::Image { dim, size: [w, h, d], format } => format!("image:{dim}:{w}x{h}x{d}:{format}"),
    }
}

pub fn write_world(dir: &Path, w: &World) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut t = format!(
        "groups {} {} {}\nthreads {} {} {}\n",
        w.groups[0], w.groups[1], w.groups[2], w.threads[0], w.threads[1], w.threads[2]
    );
    for (&(slot, dword), v) in &w.constants {
        t.push_str(&format!("const {slot} {dword} {v:08x}\n"));
    }
    for b in &w.buffers {
        let file = format!("{}.in", b.key);
        t.push_str(&format!(
            "buffer {} {} {} {file} {}\n",
            b.key,
            kind_text(b.kind),
            if b.writable { "rw" } else { "ro" },
            view_text(b.view)
        ));
        std::fs::write(dir.join(&file), &b.bytes)?;
    }
    std::fs::write(dir.join("world.txt"), t)
}

/// What the oracle left for `w` in `dir`, if it ran it.
pub fn read_outputs(dir: &Path, w: &World) -> Option<Vec<(BufKey, Vec<u8>)>> {
    let mut out = Vec::new();
    for b in w.buffers.iter().filter(|b| b.writable) {
        out.push((b.key, std::fs::read(dir.join(format!("{}.out", b.key))).ok()?));
    }
    Some(out)
}
