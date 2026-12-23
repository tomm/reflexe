//! The physical address registers, laid out for the JIT.
//!
//! The 64 registers are a ring of 16 windows of four, and code sees four
//! windows from WINDOWBASE on. Here the ring is unrolled along an array of
//! many more rows than it has windows: window `w` is in a row that is `w`
//! modulo 16, and the ring is the 16 rows from [`RegFile::first`] on. So the
//! registers code sees are in a row with no wrapping round, those of its
//! callers just before them, and calls and returns only move a pointer. When
//! code comes to the ring's end the ring moves on ([`RegFile::turn_to`]).

use std::ops::{Index, IndexMut};

/// Bytes from one row's registers to the next's.
pub const ROW: usize = 16;
/// Rows in all. The rows are aligned so that a row's address has its window
/// in bits 4 to 7.
const ROWS: usize = 256;
/// Where a window's call size is, from its registers.
pub const CALLSIZE: usize = ROWS * ROW;
/// How far the ring must be from the ends for a chain to start.
const ROOM: usize = 64;

#[repr(C, align(256))]
struct Rows {
    regs: [[u32; 4]; ROWS],
    /// Each window's call size, in the first byte.
    sizes: [[u8; ROW]; ROWS],
}

/// AR0..AR63, indexed as such, and each window's call size.
#[repr(C)]
pub struct RegFile {
    rows: *mut Rows,
    first: usize,
}

// SAFETY: it owns its memory, like a Box.
unsafe impl Send for RegFile {}
unsafe impl Sync for RegFile {}

impl RegFile {
    pub fn new() -> RegFile {
        let rows = Rows {
            regs: [[0; 4]; ROWS],
            sizes: [[0; ROW]; ROWS],
        };
        RegFile {
            rows: Box::into_raw(Box::new(rows)),
            first: ROWS / 2,
        }
    }

    /// The row the ring begins at.
    #[inline(always)]
    pub fn first(&self) -> usize {
        self.first
    }

    /// The row window `w`, modulo 16, is in.
    #[inline(always)]
    pub fn row_of(&self, w: u32) -> usize {
        self.first + ((w as usize).wrapping_sub(self.first) & 15)
    }

    /// The registers in row `at`.
    #[inline(always)]
    pub fn row(&self, at: usize) -> &[u32; 4] {
        // SAFETY: owned, aligned and initialised; the index is checked.
        unsafe { &(&(*self.rows).regs)[at] }
    }

    #[inline(always)]
    pub fn row_mut(&mut self, at: usize) -> &mut [u32; 4] {
        // SAFETY: as in `row`, and borrowed for writing.
        unsafe { &mut (&mut (*self.rows).regs)[at] }
    }

    /// The address of row `at`, which generated code goes by.
    #[inline(always)]
    pub fn address(&self, at: usize) -> *mut u32 {
        debug_assert!(at < ROWS);
        // SAFETY: inside the array.
        unsafe { (&raw mut (*self.rows).regs).cast::<u32>().add(at * 4) }
    }

    /// The row at an address of generated code's.
    #[inline(always)]
    pub fn row_at(&self, address: *const u32) -> usize {
        (address as usize - self.rows as usize) / ROW
    }

    /// Whether the ring can begin at row `first`.
    #[inline(always)]
    pub fn reaches(first: i32) -> bool {
        (0..=(ROWS - 16) as i32).contains(&first)
    }

    /// Have the ring begin at row `first`: the windows it leaves at one end
    /// move to the other. False, with nothing done, if there are no such rows
    /// ([`recentre`](Self::recentre) makes some).
    #[inline(always)]
    pub fn turn_to(&mut self, first: i32) -> bool {
        if !Self::reaches(first) {
            return false;
        }
        let to = first as usize;
        while self.first < to {
            self.copy_row(self.first, self.first + 16);
            self.first += 1;
        }
        while self.first > to {
            self.first -= 1;
            self.copy_row(self.first + 16, self.first);
        }
        true
    }

    #[inline(always)]
    fn copy_row(&mut self, from: usize, to: usize) {
        assert!(from < ROWS && to < ROWS);
        // SAFETY: owned, and the indices are checked.
        unsafe {
            let rows = self.rows;
            (*rows).regs[to] = (*rows).regs[from];
            (*rows).sizes[to][0] = (*rows).sizes[from][0];
        }
    }

    /// Move the ring to the middle if it is near an end. Every window's row
    /// changes.
    #[inline(always)]
    pub fn recentre(&mut self) {
        if !(ROOM..=ROWS - 16 - ROOM).contains(&self.first) {
            self.move_to_middle();
        }
    }

    #[cold]
    fn move_to_middle(&mut self) {
        let from = self.first;
        self.first = ROWS / 2 - 16 + from % 16;
        let (regs, sizes): ([[u32; 4]; 16], [u8; 16]) = unsafe {
            // SAFETY: owned, and the ring is inside the array.
            let rows = &*self.rows;
            (
                std::array::from_fn(|i| rows.regs[from + i]),
                std::array::from_fn(|i| rows.sizes[from + i][0]),
            )
        };
        for i in 0..16 {
            *self.row_mut(self.first + i) = regs[i];
            self.set_callsize((self.first + i) as u32, sizes[i]);
        }
    }

    /// Call size (1 = CALL4, 2 = CALL8, 3 = CALL12) of the frame in window
    /// `w`, modulo 16, recorded at ENTRY.
    #[inline(always)]
    pub fn callsize(&self, w: u32) -> u8 {
        // SAFETY: owned and initialised; the index is checked.
        unsafe { (&(*self.rows).sizes)[self.row_of(w)][0] }
    }

    #[inline(always)]
    pub fn set_callsize(&mut self, w: u32, size: u8) {
        let at = self.row_of(w);
        // SAFETY: as in `callsize`, and borrowed for writing.
        unsafe { (&mut (*self.rows).sizes)[at][0] = size };
    }

    pub fn callsizes(&self) -> [u8; 16] {
        std::array::from_fn(|w| self.callsize(w as u32))
    }

    pub fn set_callsizes(&mut self, sizes: &[u8; 16]) {
        for (w, &size) in sizes.iter().enumerate() {
            self.set_callsize(w as u32, size);
        }
    }

    pub fn all(&self) -> [u32; 64] {
        std::array::from_fn(|i| self[i])
    }

    pub fn set_all(&mut self, values: &[u32; 64]) {
        for (i, &v) in values.iter().enumerate() {
            self[i] = v;
        }
    }

    /// Where AR`i` is, modulo 64.
    #[inline(always)]
    fn at(&self, i: usize) -> *mut u32 {
        let first = self.first * 4;
        let word = first + (i.wrapping_sub(first) & 63);
        // SAFETY: the ring is inside the array.
        unsafe { (&raw mut (*self.rows).regs).cast::<u32>().add(word) }
    }
}

impl Default for RegFile {
    fn default() -> RegFile {
        RegFile::new()
    }
}

impl Clone for RegFile {
    fn clone(&self) -> RegFile {
        let mut copy = RegFile::new();
        copy.set_all(&self.all());
        copy.set_callsizes(&self.callsizes());
        copy
    }
}

impl Drop for RegFile {
    fn drop(&mut self) {
        // SAFETY: from a box in `new`, and its owner is gone.
        drop(unsafe { Box::from_raw(self.rows) });
    }
}

impl Index<usize> for RegFile {
    type Output = u32;

    #[inline(always)]
    fn index(&self, i: usize) -> &u32 {
        // SAFETY: owned, aligned and initialised.
        unsafe { &*self.at(i) }
    }
}

impl IndexMut<usize> for RegFile {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut u32 {
        // SAFETY: as in `index`, and borrowed for writing.
        unsafe { &mut *self.at(i) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered() -> RegFile {
        let mut regs = RegFile::new();
        regs.set_all(&std::array::from_fn(|i| i as u32 + 1));
        regs.set_callsizes(&std::array::from_fn(|w| w as u8 + 100));
        regs
    }

    #[test]
    fn registers_are_apart_and_wrap() {
        assert_eq!(RegFile::new().all(), [0; 64]);
        let regs = numbered();
        for i in 0..64 {
            assert_eq!(regs[i], i as u32 + 1);
            assert_eq!(regs[i + 64], regs[i]);
        }
        assert_eq!((regs.callsize(3), regs.callsize(18)), (103, 102));

        let mut copy = regs.clone();
        assert_eq!(copy.callsizes(), regs.callsizes());
        copy[5] = 99;
        assert_eq!((regs[5], copy[5]), (6, 99));
    }

    /// Wherever the ring is, the file reads the same, and rows are where
    /// their addresses say.
    #[test]
    fn the_ring_turns() {
        let same = numbered();
        let mut regs = numbered();
        let mut seed = 1u32;
        for _ in 0..2000 {
            seed = seed.wrapping_mul(0x9E37_79B1).rotate_left(7) ^ 0x55;
            let first = regs.first() as i32 + (seed % 41) as i32 - 20;
            assert_eq!(regs.turn_to(first), RegFile::reaches(first));
            if RegFile::reaches(first) {
                assert_eq!(regs.first() as i32, first);
            }
            if seed & 0x300 == 0 {
                regs.recentre();
                assert!((ROOM..=ROWS - 16 - ROOM).contains(&regs.first()));
            }

            assert_eq!(regs.all(), same.all());
            assert_eq!(regs.callsizes(), same.callsizes());
            for w in 0..16 {
                let at = regs.row_of(w);
                let address = regs.address(at);
                assert_eq!(at as u32 % 16, w);
                assert_eq!(address as u32 >> 4 & 15, w);
                assert_eq!(regs.row_at(address), at);
                assert_eq!(regs.row(at)[2], w * 4 + 3);
                // SAFETY: inside the file.
                let size = unsafe { *address.byte_add(CALLSIZE).cast::<u8>() };
                assert_eq!(size, regs.callsize(w));
            }
        }
    }
}
