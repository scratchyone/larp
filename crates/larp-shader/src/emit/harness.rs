//! The differential harness's view of a translation (feature `harness`): a
//! synthetic console program translated the way [`super::emit`] translates
//! any program, with the module the translation serialized kept beside its
//! container, and an exact CPU executor of that module
//! ([`super::bitcode::exec`]).

use super::bitcode::Module;
use super::shader::LAST_MODULE;
use super::{HostShader, emit};
use crate::ShaderError;
use crate::native::NativeProgram;
use crate::{io, ir, resource, structure};

pub use super::bitcode::exec::{Buffer, Denorm, HostModel, Lanes, NanRule, Outcome, ResKey, Rounding, ZeroOrder, f16_to_f64, f64_to_f16};

/// One translated program: the container the host would get, and the module
/// that was written into it.
pub struct Translated {
    pub shader: HostShader,
    module: Module,
}

impl Translated {
    /// The module as text (blocks, instructions, `dx.op` names), for reports.
    pub fn dump(&self) -> String {
        super::bitcode::exec::dump(&self.module)
    }

    /// Runs the module's `main` as the threads `lanes` names, over `buffers`
    /// (by binding, see [`Buffer`]), under `host`'s choices for what DXIL
    /// leaves to the implementation.
    pub fn run(&self, lanes: &Lanes, buffers: &mut [Buffer], host: &HostModel) -> Result<Outcome, String> {
        super::bitcode::exec::run(&self.module, lanes, buffers, host)
    }
}

/// A container with no parts, for translating a program built here.
fn no_container() -> crate::dxbc::Container<'static> {
    crate::dxbc::Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts: Vec::new(),
        raw: &[],
    }
}

/// Translates `native` as [`super::translate`] translates a title program
/// once its container is read (structure, resources, I/O, then [`emit`]
/// with its retries), and keeps the module.
pub fn translate(native: &NativeProgram) -> Result<Translated, ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    LAST_MODULE.with(|m| m.borrow_mut().take());
    let shader = emit(&no_container(), native, &p, &st, &io, &res)?;
    let module = LAST_MODULE
        .with(|m| m.borrow_mut().take())
        .ok_or(ShaderError::Malformed("no module was written"))?;
    Ok(Translated { shader, module })
}
