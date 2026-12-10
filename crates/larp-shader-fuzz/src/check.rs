//! Running a generated program through larp's translator, stage by stage,
//! to tell where it is refused.

use larp_shader::emit::HostShader;
use larp_shader::{Container, NativeProgram, ShaderError, io, ir, resource, structure};

/// The translator's verdict on one program.
#[derive(Debug)]
pub enum Verdict {
    Translated(Box<HostShader>),
    /// Stage name (`decode`, `ir`, `structure`, `resource`, `io`, `emit`) and error.
    Refused(&'static str, String),
    Panicked(&'static str),
}

impl Verdict {
    /// A short key: `ok`, or `stage: reason` without offsets.
    pub fn key(&self) -> String {
        match self {
            Verdict::Translated(_) => "ok".into(),
            Verdict::Refused(st, e) => {
                let reason = e.split_once(": ").map_or(e.as_str(), |x| x.1);
                format!("{st}: {reason}")
            }
            Verdict::Panicked(st) => format!("{st}: panic"),
        }
    }
}

/// `program` through ir, structure, resource tracking, I/O and emission,
/// as [`larp_shader::emit::translate`] does for a container. `tag` makes the
/// stand-in container's bytes (what title rules are keyed by) unique to the
/// program, so that no rule for a title program can apply.
pub fn translate_native(program: &NativeProgram) -> Verdict {
    let mut raw = b"larp-shader-fuzz synthetic program\0".to_vec();
    raw.extend_from_slice(&program.code);
    let c = Container { digest: [0; 16], version: (1, 0), size: raw.len(), parts: Vec::new(), raw: &raw };
    let step = |st: &'static str, r: Result<(), ShaderError>| r.map_err(|e| Verdict::Refused(st, e.to_string()));
    let run = || -> Result<HostShader, Verdict> {
        let p = ir::build(&program.code, program.wave64, program.vgprs).map_err(|e| Verdict::Refused("ir", e.to_string()))?;
        let st = structure::structure(&p).map_err(|e| Verdict::Refused("structure", e.to_string()))?;
        let res = resource::track(&p, &program.layout, program.stage, Some(&st)).map_err(|e| Verdict::Refused("resource", e.to_string()))?;
        let io = io::raise(&p, program).map_err(|e| Verdict::Refused("io", e.to_string()))?;
        step("emit", Ok(()))?;
        larp_shader::emit::emit(&c, program, &p, &st, &io, &res).map_err(|e| Verdict::Refused("emit", e.to_string()))
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(h)) => Verdict::Translated(Box::new(h)),
        Ok(Err(v)) => v,
        Err(_) => Verdict::Panicked("translate"),
    }
}

/// `program` written as a console container and translated as larp
/// translates a title's (`emit::translate`): the whole real path.
pub fn translate_container(program: &NativeProgram) -> (Vec<u8>, Verdict) {
    let bytes = crate::container::write(program, &crate::container::signatures_for(program));
    let r = std::panic::catch_unwind(|| larp_shader::emit::translate(&bytes));
    let v = match r {
        Ok(Ok(h)) => Verdict::Translated(Box::new(h)),
        Ok(Err(e)) => Verdict::Refused("translate", e.to_string()),
        Err(_) => Verdict::Panicked("translate"),
    };
    (bytes, v)
}
