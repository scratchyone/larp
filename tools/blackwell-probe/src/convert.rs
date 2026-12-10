//! DXIL -> SPIR-V through the dxil-spirv shim (`shim/dxil2spv.cpp`).

use std::ffi::{CStr, c_char};

#[repr(C)]
struct Options {
    push_constant_bytes: u32,
    max_root_words: u32,
    ssbo_alignment: u32,
}

#[repr(C)]
struct Raw {
    spirv: *mut u32,
    spirv_words: usize,
    stage: u32,
    workgroup: [u32; 3],
    wave_size: u32,
    root_descriptors: u32,
    root_constant_words: u32,
    error: *mut c_char,
    warnings: *mut c_char,
}

unsafe extern "C" {
    fn bwp_convert(dxil: *const u8, size: usize, opts: *const Options, out: *mut Raw) -> i32;
    fn bwp_free(r: *mut Raw);
}

#[derive(Clone, Debug)]
pub struct Converted {
    pub spirv: Vec<u32>,
    pub workgroup: Option<[u32; 3]>,
    /// The wave size the shader requires (`WaveSize`), 0 if none.
    pub wave_size: u32,
    pub root_descriptors: u32,
    pub root_constant_words: u32,
    pub warnings: Option<String>,
}

fn take(p: *mut c_char) -> Option<String> {
    // SAFETY: the shim hands back NUL-terminated strings it allocated, or null.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

pub fn dxil_to_spirv(dxil: &[u8], push_constant_bytes: u32) -> Result<Converted, String> {
    let opts = Options {
        push_constant_bytes,
        max_root_words: 64,
        ssbo_alignment: 16,
    };
    let mut raw = Raw {
        spirv: std::ptr::null_mut(),
        spirv_words: 0,
        stage: 0,
        workgroup: [0; 3],
        wave_size: 0,
        root_descriptors: 0,
        root_constant_words: 0,
        error: std::ptr::null_mut(),
        warnings: std::ptr::null_mut(),
    };
    // SAFETY: the pointers are valid for the call; the shim owns what it
    // allocates until bwp_free.
    let rc = unsafe { bwp_convert(dxil.as_ptr(), dxil.len(), &opts, &mut raw) };
    let result = if rc != 0 {
        Err(take(raw.error).unwrap_or_else(|| "dxil-spirv failed".into()))
    } else {
        // SAFETY: on success spirv points at spirv_words words.
        let spirv = unsafe { std::slice::from_raw_parts(raw.spirv, raw.spirv_words) }.to_vec();
        Ok(Converted {
            spirv,
            workgroup: raw
                .workgroup
                .iter()
                .all(|&v| v > 0)
                .then_some(raw.workgroup),
            wave_size: raw.wave_size,
            root_descriptors: raw.root_descriptors,
            root_constant_words: raw.root_constant_words,
            warnings: take(raw.warnings),
        })
    };
    // SAFETY: raw came from bwp_convert.
    unsafe { bwp_free(&mut raw) };
    result
}
