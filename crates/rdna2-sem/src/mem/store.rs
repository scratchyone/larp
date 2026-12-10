// SPDX-License-Identifier: GPL-3.0-or-later
//! Byte-addressed memory as a write log over uninterpreted initial contents.
//!
//! A read of byte `a` is the newest logged write to `a` (its enable set), else the
//! uninterpreted initial byte `uf(a)`. On the concrete reading every address and
//! enable is known, so writes land in a map; on the symbolic reading a read is an
//! `ite` chain over the writes, so the term is exact in QF_UFBV without arrays.

use crate::bv::Bv;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct ByteMem<B: Bv> {
    /// Name of the initial-contents function: `(addr) -> byte`.
    pub uf: &'static str,
    /// Address width (64 for device memory, 32 for LDS).
    pub aw: u32,
    /// Writes with a concrete address and a true enable, made before any write
    /// that is not: address -> byte.
    conc: BTreeMap<u128, B>,
    /// Every later write, oldest first: (enable, address, byte).
    sym: Vec<(B, B, B)>,
}

impl<B: Bv> ByteMem<B> {
    pub fn new(uf: &'static str, aw: u32) -> Self {
        ByteMem {
            uf,
            aw,
            conc: BTreeMap::new(),
            sym: Vec::new(),
        }
    }

    pub fn read_byte(&self, addr: &B) -> B {
        assert_eq!(addr.width(), self.aw);
        let init = B::uf(self.uf, std::slice::from_ref(addr), 8);
        let mut v = match addr.konst() {
            Some(a) => self.conc.get(&a).cloned().unwrap_or(init),
            None => {
                let mut v = init;
                for (k, b) in &self.conc {
                    v = B::ite(&addr.eq(&B::lit(self.aw, *k)), b, &v);
                }
                v
            }
        };
        for (en, a, b) in &self.sym {
            v = B::ite(&en.band(&addr.eq(a)), b, &v);
        }
        v
    }

    pub fn write_byte(&mut self, en: &B, addr: &B, byte: &B) {
        assert_eq!(addr.width(), self.aw);
        assert_eq!(byte.width(), 8);
        assert_eq!(en.width(), 1);
        if self.sym.is_empty()
            && let (Some(a), Some(e)) = (addr.konst(), en.konst())
        {
            if e != 0 {
                self.conc.insert(a, byte.clone());
            }
            return;
        }
        if en.konst() == Some(0) {
            return;
        }
        self.sym.push((en.clone(), addr.clone(), byte.clone()));
    }

    /// `n` bytes at `addr`, little-endian, as an `8n`-bit value.
    pub fn read(&self, addr: &B, n: u32) -> B {
        let mut v = self.read_byte(addr);
        for i in 1..n {
            v = self.read_byte(&addr.addi(i as u128)).concat(&v);
        }
        v
    }

    /// Writes `data` (a multiple of 8 bits) little-endian at `addr` when `en`.
    pub fn write(&mut self, en: &B, addr: &B, data: &B) {
        assert_eq!(data.width() % 8, 0);
        for i in 0..data.width() / 8 {
            self.write_byte(en, &addr.addi(i as u128), &data.extract(8 * i + 7, 8 * i));
        }
    }

    /// Number of logged writes (for tests and term-size checks).
    pub fn log_len(&self) -> usize {
        self.conc.len() + self.sym.len()
    }
}
