//! A SPIR-V module assembler: ids, the module's sections in the order the
//! specification fixes, and types and constants made once each.

use std::collections::HashMap;

pub type Id = u32;

pub const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.6.
pub const VERSION: u32 = 0x0001_0600;

/// Opcodes used by the emitter.
pub mod op {
    pub const NAME: u16 = 5;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const F_DIV: u16 = 136;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
}

/// `GLSL.std.450` instructions used by the emitter.
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const FMA: u32 = 50;
    pub const LDEXP: u32 = 53;
    pub const PACK_HALF_2X16: u32 = 58;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_U_MSB: u32 = 75;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

pub mod cap {
    pub const SHADER: u32 = 1;
    pub const FLOAT16: u32 = 9;
    pub const INT64: u32 = 11;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_VOTE: u32 = 62;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const SAMPLED_1D: u32 = 43;
    pub const IMAGE_1D: u32 = 44;
    pub const IMAGE_QUERY: u32 = 50;
    pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const COMPUTE_DERIVATIVE_GROUP_LINEAR: u32 = 5350;
}

pub mod storage {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const PRIVATE: u32 = 6;
    pub const WORKGROUP: u32 = 4;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

pub mod builtin {
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
}

pub mod decoration {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILTIN: u32 = 11;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
}

pub const SCOPE_DEVICE: u32 = 1;
pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;
/// Acquire-release on workgroup memory.
pub const SEMANTICS_WORKGROUP: u32 = 0x8 | 0x100;
/// Relaxed.
pub const SEMANTICS_NONE: u32 = 0;
pub const MEMORY_ALIGNED: u32 = 0x2;
pub const IMAGE_OPERANDS_BIAS: u32 = 0x1;
pub const IMAGE_OPERANDS_LOD: u32 = 0x2;

fn put(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

/// The words of a literal string, nul-terminated and padded.
pub fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Default)]
pub struct Builder {
    bound: Id,
    capabilities: Vec<u32>,
    extensions: Vec<String>,
    pub(crate) imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    names: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    /// Types and constants by their opcode and operands.
    made: HashMap<(u16, Vec<u32>), Id>,
    glsl: Option<Id>,
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            bound: 1,
            ..Default::default()
        }
    }

    pub fn id(&mut self) -> Id {
        self.bound += 1;
        self.bound - 1
    }

    pub fn capability(&mut self, c: u32) {
        if !self.capabilities.contains(&c) {
            self.capabilities.push(c);
        }
    }

    pub fn extension(&mut self, name: &str) {
        if !self.extensions.iter().any(|e| e == name) {
            self.extensions.push(name.to_string());
        }
    }

    pub fn glsl(&mut self) -> Id {
        if let Some(id) = self.glsl {
            return id;
        }
        let id = self.id();
        let mut ops = vec![id];
        ops.extend(string("GLSL.std.450"));
        put(&mut self.imports, op::EXT_INST_IMPORT, &ops);
        self.glsl = Some(id);
        id
    }

    pub fn memory_model(&mut self, addressing: u32, memory: u32) {
        self.memory_model.clear();
        put(
            &mut self.memory_model,
            op::MEMORY_MODEL,
            &[addressing, memory],
        );
    }

    pub fn entry_point(&mut self, model: u32, function: Id, name: &str, interface: &[Id]) {
        let mut ops = vec![model, function];
        ops.extend(string(name));
        ops.extend_from_slice(interface);
        put(&mut self.entry_points, op::ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, function: Id, mode: u32, literals: &[u32]) {
        let mut ops = vec![function, mode];
        ops.extend_from_slice(literals);
        put(&mut self.execution_modes, op::EXECUTION_MODE, &ops);
    }

    pub fn name(&mut self, target: Id, name: &str) {
        let mut ops = vec![target];
        ops.extend(string(name));
        put(&mut self.names, op::NAME, &ops);
    }

    pub fn decorate(&mut self, target: Id, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, decoration];
        ops.extend_from_slice(literals);
        put(&mut self.annotations, op::DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, target: Id, member: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, member, decoration];
        ops.extend_from_slice(literals);
        put(&mut self.annotations, op::MEMBER_DECORATE, &ops);
    }

    /// A type or constant, made once: `operands` without the result id.
    fn made(&mut self, opcode: u16, operands: &[u32]) -> Id {
        if let Some(&id) = self.made.get(&(opcode, operands.to_vec())) {
            return id;
        }
        let id = self.id();
        let mut ops = Vec::with_capacity(operands.len() + 1);
        // Constants carry their type before the result id.
        let typed = matches!(
            opcode,
            op::CONSTANT | op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::CONSTANT_COMPOSITE
        );
        if typed {
            ops.push(operands[0]);
            ops.push(id);
            ops.extend_from_slice(&operands[1..]);
        } else {
            ops.push(id);
            ops.extend_from_slice(operands);
        }
        put(&mut self.globals, opcode, &ops);
        self.made.insert((opcode, operands.to_vec()), id);
        id
    }

    pub fn type_void(&mut self) -> Id {
        self.made(op::TYPE_VOID, &[])
    }
    pub fn type_bool(&mut self) -> Id {
        self.made(op::TYPE_BOOL, &[])
    }
    pub fn type_int(&mut self, width: u32, signed: bool) -> Id {
        self.made(op::TYPE_INT, &[width, u32::from(signed)])
    }
    pub fn type_float(&mut self, width: u32) -> Id {
        self.made(op::TYPE_FLOAT, &[width])
    }
    pub fn type_vector(&mut self, component: Id, n: u32) -> Id {
        self.made(op::TYPE_VECTOR, &[component, n])
    }
    pub fn type_function(&mut self, ret: Id, params: &[Id]) -> Id {
        let mut ops = vec![ret];
        ops.extend_from_slice(params);
        self.made(op::TYPE_FUNCTION, &ops)
    }
    pub fn type_pointer(&mut self, storage: u32, pointee: Id) -> Id {
        self.made(op::TYPE_POINTER, &[storage, pointee])
    }
    /// `OpTypeImage`: (sampled type, dim, depth, arrayed, multisampled, sampled, format).
    pub fn type_image(&mut self, sampled_type: Id, dim: u32, arrayed: bool, sampled: u32) -> Id {
        self.made(
            op::TYPE_IMAGE,
            &[sampled_type, dim, 0, u32::from(arrayed), 0, sampled, 0],
        )
    }
    /// `OpTypeImage` with every operand given.
    #[allow(clippy::too_many_arguments)]
    pub fn type_image_full(&mut self, sampled_type: Id, dim: u32, depth: u32, arrayed: bool, ms: bool, sampled: u32, format: u32) -> Id {
        self.made(
            op::TYPE_IMAGE,
            &[sampled_type, dim, depth, u32::from(arrayed), u32::from(ms), sampled, format],
        )
    }
    /// `OpUndef` of a type, made once (module scope).
    pub fn undef(&mut self, ty: Id) -> Id {
        if let Some(&id) = self.made.get(&(1, vec![ty])) {
            return id;
        }
        let id = self.id();
        put(&mut self.globals, 1, &[ty, id]);
        self.made.insert((1, vec![ty]), id);
        id
    }
    pub fn type_sampler(&mut self) -> Id {
        self.made(op::TYPE_SAMPLER, &[])
    }
    pub fn type_sampled_image(&mut self, image: Id) -> Id {
        self.made(op::TYPE_SAMPLED_IMAGE, &[image])
    }
    pub fn type_runtime_array(&mut self, element: Id) -> Id {
        self.made(op::TYPE_RUNTIME_ARRAY, &[element])
    }

    /// An array type of its own (not shared, so it can be decorated).
    pub fn type_array(&mut self, element: Id, length: Id) -> Id {
        let id = self.id();
        put(&mut self.globals, op::TYPE_ARRAY, &[id, element, length]);
        id
    }
    /// A struct type of its own (not shared, so it can be decorated).
    pub fn type_struct(&mut self, members: &[Id]) -> Id {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(members);
        put(&mut self.globals, op::TYPE_STRUCT, &ops);
        id
    }

    /// A struct type shared by every use (for results such as `OpUMulExtended`'s).
    pub fn type_struct_shared(&mut self, members: &[Id]) -> Id {
        self.made(op::TYPE_STRUCT, members)
    }

    pub fn constant(&mut self, ty: Id, bits: u32) -> Id {
        self.made(op::CONSTANT, &[ty, bits])
    }
    pub fn constant64(&mut self, ty: Id, bits: u64) -> Id {
        self.made(op::CONSTANT, &[ty, bits as u32, (bits >> 32) as u32])
    }
    pub fn constant_bool(&mut self, ty: Id, value: bool) -> Id {
        self.made(
            if value {
                op::CONSTANT_TRUE
            } else {
                op::CONSTANT_FALSE
            },
            &[ty],
        )
    }
    pub fn constant_composite(&mut self, ty: Id, parts: &[Id]) -> Id {
        let mut ops = vec![ty];
        ops.extend_from_slice(parts);
        self.made(op::CONSTANT_COMPOSITE, &ops)
    }

    /// A module-scope variable.
    pub fn global_variable(&mut self, pointer: Id, storage: u32) -> Id {
        let id = self.id();
        put(&mut self.globals, op::VARIABLE, &[pointer, id, storage]);
        id
    }

    /// A module-scope variable with an initializer.
    pub fn global_variable_init(&mut self, pointer: Id, storage: u32, init: Id) -> Id {
        let id = self.id();
        put(
            &mut self.globals,
            op::VARIABLE,
            &[pointer, id, storage, init],
        );
        id
    }

    /// The module's words, with `functions` (whole function definitions)
    /// at the end.
    pub fn finish(&self, functions: &[u32]) -> Vec<u32> {
        let mut out = vec![MAGIC, VERSION, 0, self.bound, 0];
        for &c in &self.capabilities {
            put(&mut out, op::CAPABILITY, &[c]);
        }
        for e in &self.extensions {
            put(&mut out, op::EXTENSION, &string(e));
        }
        out.extend_from_slice(&self.imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.execution_modes);
        out.extend_from_slice(&self.names);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(functions);
        out
    }
}

/// A function body under construction.
#[derive(Default)]
pub struct Body {
    /// `OpVariable`s of the function, which must open its first block.
    pub variables: Vec<u32>,
    pub code: Vec<u32>,
}

impl Body {
    pub fn put(&mut self, opcode: u16, operands: &[u32]) {
        put(&mut self.code, opcode, operands);
    }

    pub fn variable(&mut self, pointer: Id, id: Id) {
        put(
            &mut self.variables,
            op::VARIABLE,
            &[pointer, id, storage::FUNCTION],
        );
    }
}

/// The instructions of a module, as (opcode, word count) by position, for
/// counting: `None` when the words do not parse.
pub fn instructions(words: &[u32]) -> Option<Vec<(u16, usize)>> {
    let mut at = 5;
    let mut out = Vec::new();
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return None;
        }
        out.push(((words[at] & 0xFFFF) as u16, at));
        at += n;
    }
    Some(out)
}
