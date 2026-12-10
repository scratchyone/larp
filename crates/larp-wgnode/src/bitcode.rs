//! LLVM bitstream as a tree of blocks and unabbreviated records, read and
//! written back. Enough for the bitcode larp's translator writes (every
//! record unabbreviated, no `BLOCKINFO`); anything else is refused, so a
//! module this does not know is never rewritten.

/// A block: its id, abbreviation width, and contents in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub id: u64,
    pub width: u32,
    pub items: Vec<Item>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    Record(Record),
    Block(Block),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub code: u64,
    pub ops: Vec<u64>,
}

pub(crate) const MAGIC: &[u8; 4] = b"BC\xC0\xDE";

struct Reader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl Reader<'_> {
    fn read(&mut self, width: u32) -> Result<u64, &'static str> {
        let mut v = 0u64;
        for i in 0..width {
            let byte = *self.data.get(self.bit / 8).ok_or("bitcode: past the end")?;
            v |= u64::from((byte >> (self.bit % 8)) & 1) << i;
            self.bit += 1;
        }
        Ok(v)
    }

    fn vbr(&mut self, width: u32) -> Result<u64, &'static str> {
        let hi = 1u64 << (width - 1);
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let piece = self.read(width)?;
            v |= (piece & (hi - 1)) << shift;
            if piece & hi == 0 {
                return Ok(v);
            }
            shift += width - 1;
            if shift > 63 {
                return Err("bitcode: VBR too long");
            }
        }
    }

    fn align(&mut self) {
        self.bit = self.bit.next_multiple_of(32);
    }

    /// The items of a block with abbreviations `width`, up to its end.
    fn items(&mut self, width: u32, top: bool) -> Result<Vec<Item>, &'static str> {
        let mut items = Vec::new();
        loop {
            if top && self.bit / 8 >= self.data.len() {
                return Ok(items);
            }
            match self.read(width)? {
                0 => {
                    if top {
                        return Err("bitcode: END_BLOCK at the top");
                    }
                    self.align();
                    return Ok(items);
                }
                1 => {
                    let id = self.vbr(8)?;
                    let inner = self.vbr(4)? as u32;
                    self.align();
                    let _words = self.read(32)?;
                    if !(2..=32).contains(&inner) {
                        return Err("bitcode: abbreviation width");
                    }
                    let items_in = self.items(inner, false)?;
                    items.push(Item::Block(Block { id, width: inner, items: items_in }));
                }
                3 => {
                    let code = self.vbr(6)?;
                    let n = self.vbr(6)?;
                    let mut ops = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        ops.push(self.vbr(6)?);
                    }
                    items.push(Item::Record(Record { code, ops }));
                }
                _ => return Err("bitcode: abbreviated records are not read"),
            }
        }
    }
}

/// The top-level items of a module's bitcode (after the magic).
pub(crate) fn read(bitcode: &[u8]) -> Result<Vec<Item>, &'static str> {
    if bitcode.get(..4) != Some(MAGIC) {
        return Err("bitcode: no magic");
    }
    let mut r = Reader { data: &bitcode[4..], bit: 0 };
    let items = r.items(2, true)?;
    // The rest is padding to a word.
    Ok(items)
}

struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
}

impl Writer {
    fn emit(&mut self, v: u64, width: u32) {
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn items(&mut self, items: &[Item], width: u32) {
        for item in items {
            match item {
                Item::Record(r) => {
                    self.emit(3, width);
                    self.vbr(r.code, 6);
                    self.vbr(r.ops.len() as u64, 6);
                    for &o in &r.ops {
                        self.vbr(o, 6);
                    }
                }
                Item::Block(b) => {
                    self.emit(1, width);
                    self.vbr(b.id, 8);
                    self.vbr(u64::from(b.width), 4);
                    self.align();
                    self.words.push(0);
                    let start = self.words.len();
                    self.items(&b.items, b.width);
                    self.emit(0, b.width);
                    self.align();
                    self.words[start - 1] = (self.words.len() - start) as u32;
                }
            }
        }
    }
}

/// The bitcode of `items` (magic first), as larp's writer lays it out.
pub(crate) fn write(items: &[Item]) -> Vec<u8> {
    let mut w = Writer { words: Vec::new(), cur: 0, bits: 0 };
    w.items(items, 2);
    w.align();
    let mut out = MAGIC.to_vec();
    for word in w.words {
        out.extend(word.to_le_bytes());
    }
    out
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
pub(crate) fn signed(v: i64) -> u64 {
    if v >= 0 { (v as u64) << 1 } else { (v.unsigned_abs() << 1) | 1 }
}

pub(crate) fn unsigned_to_signed(e: u64) -> i64 {
    if e & 1 == 0 { (e >> 1) as i64 } else { -((e >> 1) as i64) }
}
