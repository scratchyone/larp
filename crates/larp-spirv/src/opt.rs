//! Clean-up of the entry point's body after emission: instructions nothing reads.
//!
//! The emitter joins every value that crosses blocks at each merge and loop header it may
//! change at; where a join's value turns out to be read by nothing (a var whose merges carry
//! undefined values for the lanes that skip its block, [`super::compute`]), the join and the
//! loop-header phis feeding it are left unread. They are removed here, with every other
//! pure instruction no instruction reads.

use std::collections::{HashMap, HashSet};

use super::builder::op;

/// Opcodes whose instruction has no effect but its result.
fn removable(opcode: u16, words: &[u32]) -> bool {
    match opcode {
        op::PHI | op::UNDEF => true,
        // OpLoad (no memory operand that makes it volatile: bit 0 of the operands).
        61 => words.get(4).is_none_or(|m| m & 1 == 0),
        // GLSL.std.450 but Modf and Frexp (pointer results).
        12 => !matches!(words.get(4), Some(35 | 52)),
        65 // OpAccessChain
        | 77..=82 // vector and composite access
        | 109..=124 // conversions, bitcasts
        | 126..=153 // arithmetic
        | 156..=157 // IsNan, IsInf
        | 164..=191 // logic and comparisons
        | 194..=205 // bits
        | 333..=366 // subgroup operations
        | 4431 // GroupNonUniformRotateKHR
        => true,
        _ => false,
    }
}

/// Removes the instructions of `code` (whole instructions, a function's blocks) whose
/// result nothing reads, until none is left. Returns how many were removed.
pub fn dead(code: &mut Vec<u32>) -> usize {
    let mut removed = 0;
    loop {
        // (start, length, opcode) per instruction.
        let mut insts = Vec::new();
        let mut i = 0;
        while i < code.len() {
            let n = (code[i] >> 16) as usize;
            if n == 0 || i + n > code.len() {
                return removed;
            }
            insts.push((i, n, (code[i] & 0xFFFF) as u16));
            i += n;
        }
        // Every word of an instruction but its result id is a possible read: literals
        // read as ids only keep more.
        let mut read = HashSet::new();
        for &(s, n, opcode) in &insts {
            let w = &code[s + 1..s + n];
            let skip = if removable(opcode, &code[s..s + n]) { Some(1) } else { None };
            for (k, &x) in w.iter().enumerate() {
                if Some(k) != skip {
                    read.insert(x);
                }
            }
        }
        let mut out = Vec::with_capacity(code.len());
        let mut now = 0;
        for &(s, n, opcode) in &insts {
            if removable(opcode, &code[s..s + n]) && n >= 3 && !read.contains(&code[s + 2]) {
                now += 1;
                continue;
            }
            out.extend_from_slice(&code[s..s + n]);
        }
        *code = out;
        removed += now;
        if now == 0 {
            return removed;
        }
    }
}

/// For an instruction (`words[0]` its opcode word) whose operands this pass knows: whether
/// word `k` is an id. `None` for an opcode it does not know.
fn is_id(opcode: u16, k: usize) -> Option<bool> {
    Some(match opcode {
        // Result type and id first, then ids, a literal in the given place.
        81 => k < 4,                     // CompositeExtract: indexes
        82 => k < 5,                     // CompositeInsert: indexes
        79 => k < 5,                     // VectorShuffle: components
        12 => k != 4,                    // ExtInst: the instruction number
        61 => k < 4,                     // Load: memory operands
        62 => k < 3,                     // Store: memory operands
        247 => k != 2,                   // SelectionMerge: control
        246 => k < 3,                    // LoopMerge: control
        87 | 88 | 95 | 98 => k != 5,     // Image sample, fetch, read: operand mask
        89 | 90 | 96 | 97 => k != 6,     // Dref sample, gather: operand mask
        99 => k != 4,                    // ImageWrite: operand mask
        // Every operand an id.
        op::PHI | 57 | 65 | 77 | 78 | 80 | 83 | 86 | 109..=124 | 126..=153 | 156..=157
        | 164..=191 | 194..=205 | 224 | 225 | 227..=242 | 249 | 254 | 333..=341 | 343..=348
        | 365 | 366 => true,
        250 => k < 4, // BranchConditional (no weights)
        _ => return None,
    })
}

/// Phis whose arguments are one value (or the phi itself) are that value: their reads
/// read it, and they go. Returns how many went; nothing changes when a read of one is in
/// an instruction whose operands the pass does not know.
pub fn phis(code: &mut Vec<u32>) -> usize {
    let mut insts = Vec::new();
    let mut i = 0;
    while i < code.len() {
        let n = (code[i] >> 16) as usize;
        if n == 0 || i + n > code.len() {
            return 0;
        }
        insts.push((i, n, (code[i] & 0xFFFF) as u16));
        i += n;
    }
    let mut same: HashMap<u32, u32> = HashMap::new();
    let find = |same: &HashMap<u32, u32>, mut x: u32| {
        while let Some(&y) = same.get(&x) {
            x = y;
        }
        x
    };
    loop {
        let mut more = false;
        for &(s, n, opcode) in &insts {
            if opcode != op::PHI || same.contains_key(&code[s + 2]) {
                continue;
            }
            let me = code[s + 2];
            let mut only = None;
            let mut one = true;
            for k in (3..n).step_by(2) {
                let v = find(&same, code[s + k]);
                if v == me {
                    continue;
                }
                match only {
                    None => only = Some(v),
                    Some(o) if o == v => {}
                    Some(_) => {
                        one = false;
                        break;
                    }
                }
            }
            if let (true, Some(v)) = (one, only) {
                same.insert(me, v);
                more = true;
            }
        }
        if !more {
            break;
        }
    }
    if same.is_empty() {
        return 0;
    }
    let mut out = Vec::with_capacity(code.len());
    for &(s, n, opcode) in &insts {
        if opcode == op::PHI && same.contains_key(&code[s + 2]) {
            continue;
        }
        let at = out.len();
        out.extend_from_slice(&code[s..s + n]);
        for k in 1..n {
            if !same.contains_key(&out[at + k]) {
                continue;
            }
            match is_id(opcode, k) {
                Some(true) => out[at + k] = find(&same, out[at + k]),
                Some(false) => {}
                None => return 0,
            }
        }
    }
    *code = out;
    same.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::Body;

    /// A phi and the arithmetic only it reads go; what a store reads stays.
    #[test]
    fn removes_what_nothing_reads() {
        let mut b = Body::default();
        // %10 = IAdd %1 %2 %3 (read by the store); %11 = IMul %1 %10 %10 (read by the phi only);
        // %12 = Phi %1 %11 %20 %10 %21 (read by nothing); Store %4 %10.
        b.put(128, &[1, 10, 2, 3]);
        b.put(132, &[1, 11, 10, 10]);
        b.put(op::PHI, &[1, 12, 11, 20, 10, 21]);
        b.put(62, &[4, 10]);
        let mut code = b.code;
        assert_eq!(dead(&mut code), 2);
        let mut kept = Body::default();
        kept.put(128, &[1, 10, 2, 3]);
        kept.put(62, &[4, 10]);
        assert_eq!(code, kept.code);
    }

    /// A loop header's phi of a value and itself is the value; a phi of two values stays.
    #[test]
    fn phis_of_one_value_go() {
        let mut b = Body::default();
        b.put(op::PHI, &[1, 10, 5, 20, 10, 21]);
        b.put(op::PHI, &[1, 11, 10, 20, 6, 21]);
        b.put(op::PHI, &[1, 12, 10, 20, 11, 21]);
        b.put(81, &[1, 13, 12, 10]);
        let mut code = b.code;
        assert_eq!(phis(&mut code), 1);
        let mut kept = Body::default();
        kept.put(op::PHI, &[1, 11, 5, 20, 6, 21]);
        kept.put(op::PHI, &[1, 12, 5, 20, 11, 21]);
        // The literal index 10 of CompositeExtract is no id.
        kept.put(81, &[1, 13, 12, 10]);
        assert_eq!(code, kept.code);
    }

    /// A volatile load stays though nothing reads it.
    #[test]
    fn keeps_volatile_loads() {
        let mut b = Body::default();
        b.put(61, &[1, 10, 5, 1]);
        let mut code = b.code.clone();
        assert_eq!(dead(&mut code), 0);
        assert_eq!(code, b.code);
    }
}
