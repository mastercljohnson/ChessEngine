use crate::types::Move;

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
#[repr(u8)]
pub enum Bound {
    #[default]
    None,
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy, Default)]
pub struct Entry {
    pub key: u64,
    pub mv: Move,
    pub score: i16,
    pub depth: u8,
    pub bound: Bound,
}

/// Single-entry buckets, always-replace.
pub struct TranspositionTable {
    entries: Vec<Entry>,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> TranspositionTable {
        let n = (mb.max(1) * 1024 * 1024 / std::mem::size_of::<Entry>()).max(1);
        TranspositionTable { entries: vec![Entry::default(); n] }
    }

    pub fn resize(&mut self, mb: usize) {
        *self = TranspositionTable::new(mb);
    }

    pub fn clear(&mut self) {
        self.entries.fill(Entry::default());
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.entries.len() as u128) >> 64) as usize
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let e = self.entries[self.index(key)];
        (e.bound != Bound::None && e.key == key).then_some(e)
    }

    #[inline]
    pub fn store(&mut self, key: u64, mv: Move, score: i32, depth: i32, bound: Bound) {
        let idx = self.index(key);
        let e = &mut self.entries[idx];
        let mv = if mv.is_null() && e.key == key { e.mv } else { mv };
        *e = Entry { key, mv, score: score as i16, depth: depth.clamp(0, 255) as u8, bound };
    }

    /// Permille of the first 1000 slots in use, for UCI `hashfull`.
    pub fn hashfull(&self) -> usize {
        let n = self.entries.len().min(1000);
        self.entries[..n].iter().filter(|e| e.bound != Bound::None).count() * 1000 / n
    }
}
