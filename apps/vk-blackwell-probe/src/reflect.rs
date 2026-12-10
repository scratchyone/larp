//! The descriptor bindings a SPIR-V module declares, read from the module itself, so that a
//! pipeline layout can be made for any compute module (the probe's own translation, or a
//! DXIL program converted by dxil-spirv).

use ash::vk;
use std::collections::{BTreeMap, HashMap};

/// (set, binding) to (descriptor type, count; 0 for a runtime array), and whether the module
/// has push constants.
pub struct Layout {
    pub bindings: BTreeMap<(u32, u32), (vk::DescriptorType, u32)>,
    pub push_constants: bool,
}

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_ACCELERATION_STRUCTURE: u32 = 5341;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_BINDING: u32 = 33;
const DECORATION_SET: u32 = 34;
const UNIFORM_CONSTANT: u32 = 0;
const UNIFORM: u32 = 2;
const PUSH_CONSTANT: u32 = 9;
const STORAGE_BUFFER: u32 = 12;

pub fn layout(words: &[u32]) -> Layout {
    // id -> the instruction's words (opcode first).
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut set: HashMap<u32, u32> = HashMap::new();
    let mut block: HashMap<u32, u32> = HashMap::new();
    let mut variables = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            break;
        }
        let op = words[at] & 0xFFFF;
        let w = &words[at..at + n];
        match op {
            OP_DECORATE if n >= 3 => match w[2] {
                DECORATION_BINDING if n >= 4 => {
                    binding.insert(w[1], w[3]);
                }
                DECORATION_SET if n >= 4 => {
                    set.insert(w[1], w[3]);
                }
                DECORATION_BLOCK | DECORATION_BUFFER_BLOCK => {
                    block.insert(w[1], w[2]);
                }
                _ => {}
            },
            OP_TYPE_INT
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_POINTER
            | OP_TYPE_ACCELERATION_STRUCTURE
                if n >= 2 =>
            {
                defs.insert(w[1], w.to_vec());
            }
            30 if n >= 2 => {
                // OpTypeStruct
                defs.insert(w[1], w.to_vec());
            }
            OP_CONSTANT if n >= 4 => {
                defs.insert(w[2], w.to_vec());
            }
            OP_VARIABLE if n >= 4 => variables.push((w[1], w[2], w[3])),
            _ => {}
        }
        at += n;
    }
    let mut out = Layout {
        bindings: BTreeMap::new(),
        push_constants: false,
    };
    for (ptr, var, storage) in variables {
        if storage == PUSH_CONSTANT {
            out.push_constants = true;
            continue;
        }
        if !matches!(storage, UNIFORM_CONSTANT | UNIFORM | STORAGE_BUFFER) {
            continue;
        }
        let (Some(&b), s) = (binding.get(&var), set.get(&var).copied().unwrap_or(0)) else {
            continue;
        };
        let Some(p) = defs.get(&ptr) else { continue };
        let mut ty = p[3];
        let mut count = 1;
        // Arrays of descriptors.
        loop {
            match defs.get(&ty).map(|d| (d[0] & 0xFFFF, d.clone())) {
                Some((OP_TYPE_ARRAY, d)) => {
                    count = defs.get(&d[3]).map_or(1, |c| c[3]);
                    ty = d[2];
                }
                Some((OP_TYPE_RUNTIME_ARRAY, d)) => {
                    count = 0;
                    ty = d[2];
                }
                _ => break,
            }
        }
        let kind = match defs.get(&ty).map(|d| (d[0] & 0xFFFF, d.clone())) {
            Some((OP_TYPE_IMAGE, d)) => {
                // dim (Buffer = 5), sampled (1 sampled, 2 storage).
                match (d[3], d[7]) {
                    (5, 2) => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    (5, _) => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    (_, 2) => vk::DescriptorType::STORAGE_IMAGE,
                    _ => vk::DescriptorType::SAMPLED_IMAGE,
                }
            }
            Some((OP_TYPE_SAMPLER, _)) => vk::DescriptorType::SAMPLER,
            Some((OP_TYPE_SAMPLED_IMAGE, _)) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Some((OP_TYPE_ACCELERATION_STRUCTURE, _)) => {
                vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
            }
            _ if storage == STORAGE_BUFFER => vk::DescriptorType::STORAGE_BUFFER,
            _ if storage == UNIFORM && block.get(&ty) == Some(&DECORATION_BUFFER_BLOCK) => {
                vk::DescriptorType::STORAGE_BUFFER
            }
            _ if storage == UNIFORM => vk::DescriptorType::UNIFORM_BUFFER,
            _ => continue,
        };
        out.bindings.insert((s, b), (kind, count));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_array_of_storage_images() {
        let w = [
            0x0723_0203,
            0x0001_0600,
            0,
            20,
            0,
            // %1 = OpTypeFloat 32 (ignored), %2 = OpTypeImage %1 2D 0 0 0 2 Unknown
            3 << 16 | 22,
            1,
            32,
            9 << 16 | OP_TYPE_IMAGE,
            2,
            1,
            1,
            0,
            0,
            0,
            2,
            0,
            // %3 = OpTypeRuntimeArray %2, %4 = OpTypePointer UniformConstant %3
            3 << 16 | OP_TYPE_RUNTIME_ARRAY,
            3,
            2,
            4 << 16 | OP_TYPE_POINTER,
            4,
            UNIFORM_CONSTANT,
            3,
            // %5 = OpVariable %4 UniformConstant; Binding 3, DescriptorSet 0
            4 << 16 | OP_VARIABLE,
            4,
            5,
            UNIFORM_CONSTANT,
            4 << 16 | OP_DECORATE,
            5,
            DECORATION_BINDING,
            3,
        ];
        let l = layout(&w);
        assert_eq!(
            l.bindings.get(&(0, 3)),
            Some(&(vk::DescriptorType::STORAGE_IMAGE, 0))
        );
    }
}
