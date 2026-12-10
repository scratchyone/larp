//! The translation one side of a differential run makes. By default
//! today's path (`emit::translate`); a side may swap this file for another
//! translator through a patch (see `tools/sides/`), so `fuzz-diff
//! translate` itself stays the same on every revision.

use larp_shader::ShaderError;
use larp_shader::emit::HostShader;

/// `container`'s translation and a note for the status file.
pub fn translate(container: &[u8]) -> (Result<HostShader, ShaderError>, String) {
    (larp_shader::emit::translate(container), String::new())
}
