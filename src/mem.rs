//! Guest memory: RAM/ROM/flash backings behind a 4 KiB page table.
//!
//! Port of flexe `memory.c`. All backings live in one arena; the page table
//! holds each guest page's arena offset. Accesses that miss the page table go
//! to MMIO (see [`crate::machine`]), or are counted as unmapped.

use crate::Error;
use crate::target::{self, BACKING_COUNT, BACKINGS, Backing};

pub const PAGE_SIZE: u32 = 4096;
const PAGE_COUNT: usize = 1 << 20;
const UNMAPPED: u32 = u32::MAX;

/// Bytes after the last backing, so a multi-byte access starting at the end
/// of a page can always read its trailing bytes.
const ARENA_PAD: usize = 8;

/// newlib's `__ctype_ptr__` and `_ctype_` in the ROM data window. ROM code is
/// not loaded, but firmware-side newlib routines consult this table.
const ROM_CTYPE_PTR: u32 = 0x3FF9_6350;
const ROM_CTYPE_TABLE: u32 = 0x3FF9_6354;

/// The bytes of every backing, aligned to a code line so that a line of
/// host addresses is a line of arena offsets.
struct Arena {
    lines: Vec<Line>,
    len: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 1 << CODE_LINE_SHIFT]);

impl Arena {
    fn new(len: usize) -> Arena {
        Arena {
            lines: vec![Line([0; 1 << CODE_LINE_SHIFT]); len.div_ceil(1 << CODE_LINE_SHIFT)],
            len,
        }
    }
}

impl std::ops::Deref for Arena {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the lines are plain bytes, at least len of them.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl std::ops::DerefMut for Arena {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as for deref, and borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

pub struct Memory {
    arena: Arena,
    backing_base: [u32; BACKING_COUNT],
    backing_size: [u32; BACKING_COUNT],
    page_table: Vec<u32>,
    /// The page table for generated code: each guest page's host address
    /// less the page's guest address, so that `host = entry + guest`, or
    /// -1 if unmapped.
    host_table: Vec<i64>,
    flash_usable_size: u32,
    unmapped_count: u64,
    unmapped_first: u32,
    code: CodeTracker,
}

/// Code is tracked in lines of 64 bytes, not pages: data sharing a page
/// with code (IRAM heap after the last function, say) is written often.
pub const CODE_LINE_SHIFT: u32 = 6;

/// Which arena lines hold translated code, and which of those have been
/// written since the translator last looked. Writes through any path
/// (guest stores, ROM helpers, DMA, flash programming) are noted, so a JIT
/// stays as coherent as the interpreter, which fetches every instruction
/// afresh.
#[derive(Default)]
pub struct CodeTracker {
    /// Nonzero for an arena line ([`CODE_LINE_SHIFT`]) holding translated
    /// code.
    lines: Vec<u8>,
    /// Arena lines written since [`Memory::take_code_writes`].
    written: Vec<u32>,
    /// Bumped by every page-table change, which moves code under guest PCs.
    map_generation: u64,
}

/// A run of guest pages mapped contiguously into one backing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedRun {
    pub start: u32,
    pub end_inclusive: u32,
    pub backing: Backing,
    pub backing_offset: u32,
}

impl Memory {
    /// Build the classic ESP32 memory map. `required_flash_size` (zero for
    /// the default) is the image's declared flash capacity.
    pub fn new(required_flash_size: u32) -> Result<Memory, Error> {
        let mut flash_size = Backing::FlashData.default_size();
        if required_flash_size > flash_size {
            flash_size = required_flash_size;
        }
        if !flash_size.is_power_of_two()
            || (required_flash_size != 0 && !required_flash_size.is_power_of_two())
            || flash_size > target::MAXIMUM_FLASH_SIZE
        {
            return Err(Error::new(format!(
                "unsupported flash size {flash_size:#x}"
            )));
        }

        let mut backing_base = [0u32; BACKING_COUNT];
        let mut backing_size = [0u32; BACKING_COUNT];
        let mut total = 0usize;
        for b in BACKINGS {
            let size = match b {
                Backing::FlashData | Backing::FlashInsn => flash_size,
                _ => b.default_size(),
            };
            backing_base[b as usize] = total as u32;
            backing_size[b as usize] = size;
            total += size as usize;
        }

        let mut mem = Memory {
            arena: Arena::new(total + ARENA_PAD),
            backing_base,
            backing_size,
            page_table: vec![UNMAPPED; PAGE_COUNT],
            host_table: vec![-1; PAGE_COUNT],
            flash_usable_size: 0,
            unmapped_count: 0,
            unmapped_first: 0,
            code: CodeTracker {
                lines: vec![0; ((total + ARENA_PAD) >> CODE_LINE_SHIFT) + 2],
                ..CodeTracker::default()
            },
        };

        // NOR flash powers up erased outside the bytes an image supplies.
        mem.backing_mut(Backing::FlashData).fill(0xFF);
        mem.backing_mut(Backing::FlashInsn).fill(0xFF);

        for region in &target::MEMORY_REGIONS {
            mem.map_backing_range(
                region.start,
                region.backing,
                region.backing_offset,
                region.end - region.start,
            )?;
        }

        mem.init_builtin_rom_data();
        mem.flash_usable_size = mem.flash_physical_size();
        mem.prepare_rom_flash(mem.flash_usable_size)?;
        Ok(mem)
    }

    // ===== Backings =====

    pub fn backing_size(&self, b: Backing) -> u32 {
        self.backing_size[b as usize]
    }

    pub fn backing(&self, b: Backing) -> &[u8] {
        let base = self.backing_base[b as usize] as usize;
        &self.arena[base..base + self.backing_size[b as usize] as usize]
    }

    pub fn backing_mut(&mut self, b: Backing) -> &mut [u8] {
        let base = self.backing_base[b as usize] as usize;
        let size = self.backing_size[b as usize] as usize;
        &mut self.arena[base..base + size]
    }

    /// Which backing, and where in it, an arena offset falls.
    fn locate(&self, arena_offset: u32) -> Option<(Backing, u32)> {
        BACKINGS.into_iter().find_map(|b| {
            let base = self.backing_base[b as usize];
            let size = self.backing_size[b as usize];
            (arena_offset >= base && arena_offset - base < size).then(|| (b, arena_offset - base))
        })
    }

    // ===== Page table =====

    /// Map `size` bytes at `virtual_addr` onto a backing. All arguments are
    /// page aligned; the mapping aliases the backing, never copying it.
    pub fn map_backing_range(
        &mut self,
        virtual_addr: u32,
        backing: Backing,
        backing_offset: u32,
        size: u32,
    ) -> Result<(), Error> {
        let backing_size = self.backing_size(backing);
        if size == 0
            || (virtual_addr | backing_offset | size) & (PAGE_SIZE - 1) != 0
            || virtual_addr > u32::MAX - (size - 1)
            || backing_offset > backing_size
            || size > backing_size - backing_offset
        {
            return Err(Error::new(format!(
                "bad mapping {virtual_addr:#x}+{size:#x} -> {} {backing_offset:#x}",
                backing.name()
            )));
        }

        self.code.map_generation += 1;
        let host = self.backing_base[backing as usize] + backing_offset;
        for offset in (0..size).step_by(PAGE_SIZE as usize) {
            self.set_entry((virtual_addr + offset) >> 12, host + offset);
        }
        Ok(())
    }

    pub fn unmap_range(&mut self, virtual_addr: u32, size: u32) -> Result<(), Error> {
        if size == 0
            || (virtual_addr | size) & (PAGE_SIZE - 1) != 0
            || virtual_addr > u32::MAX - (size - 1)
        {
            return Err(Error::new(format!("bad unmap {virtual_addr:#x}+{size:#x}")));
        }

        self.code.map_generation += 1;
        for offset in (0..size).step_by(PAGE_SIZE as usize) {
            self.set_entry((virtual_addr + offset) >> 12, UNMAPPED);
        }
        Ok(())
    }

    /// Map or unmap one 4 KiB page that never holds code, leaving the map
    /// generation alone so translations survive.
    pub fn set_data_page(&mut self, virtual_addr: u32, to: Option<(Backing, u32)>) {
        debug_assert!(!target::is_executable(virtual_addr));
        debug_assert!(virtual_addr & (PAGE_SIZE - 1) == 0);
        let entry = match to {
            Some((backing, offset)) => {
                assert!(offset & (PAGE_SIZE - 1) == 0 && offset < self.backing_size(backing));
                self.backing_base[backing as usize] + offset
            }
            None => UNMAPPED,
        };
        self.set_entry(virtual_addr >> 12, entry);
    }

    /// Point guest page `page` at arena offset `entry` (or [`UNMAPPED`]),
    /// in both page tables.
    fn set_entry(&mut self, page: u32, entry: u32) {
        self.page_table[page as usize] = entry;
        self.host_table[page as usize] = if entry == UNMAPPED {
            -1
        } else {
            let host = self.arena.as_ptr() as i64 + entry as i64;
            host - ((page as i64) << 12)
        };
    }

    /// Arena offset of a mapped guest address.
    #[inline(always)]
    fn host(&self, addr: u32) -> Option<usize> {
        let page = self.page_table[(addr >> 12) as usize];
        (page != UNMAPPED).then(|| page as usize + (addr & 0xFFF) as usize)
    }

    pub fn is_mapped(&self, addr: u32) -> bool {
        self.host(addr).is_some()
    }

    /// The page table as runs of guest pages contiguous in one backing.
    pub fn mapped_runs(&self) -> Vec<MappedRun> {
        let mut runs: Vec<MappedRun> = Vec::new();
        for page in 0..PAGE_COUNT as u32 {
            let entry = self.page_table[page as usize];
            if entry == UNMAPPED {
                continue;
            }

            let (backing, offset) = self
                .locate(entry)
                .expect("page table entry outside every backing");
            if let Some(run) = runs.last_mut() {
                let pages = (run.end_inclusive + 1).wrapping_sub(run.start) >> 12;
                if run.end_inclusive.wrapping_add(1) == page << 12
                    && run.backing == backing
                    && run.backing_offset + pages * PAGE_SIZE == offset
                {
                    run.end_inclusive = (page << 12) | 0xFFF;
                    continue;
                }
            }
            runs.push(MappedRun {
                start: page << 12,
                end_inclusive: (page << 12) | 0xFFF,
                backing,
                backing_offset: offset,
            });
        }
        runs
    }

    // ===== RAM fast path =====
    // These return None (reads) or false (writes) when the page is not
    // mapped; the caller then tries MMIO.

    #[inline(always)]
    pub fn ram_read8(&self, addr: u32) -> Option<u8> {
        self.host(addr).map(|h| self.arena[h])
    }

    #[inline(always)]
    pub fn ram_read16(&self, addr: u32) -> Option<u16> {
        self.host(addr)
            .map(|h| u16::from_le_bytes([self.arena[h], self.arena[h + 1]]))
    }

    #[inline(always)]
    pub fn ram_read32(&self, addr: u32) -> Option<u32> {
        self.host(addr)
            .map(|h| u32::from_le_bytes(self.arena[h..h + 4].try_into().unwrap()))
    }

    #[inline(always)]
    pub fn ram_write8(&mut self, addr: u32, val: u8) -> bool {
        match self.host(addr) {
            Some(h) => {
                self.note_write(h, 1);
                self.arena[h] = val;
                true
            }
            None => false,
        }
    }

    #[inline(always)]
    pub fn ram_write16(&mut self, addr: u32, val: u16) -> bool {
        match self.host(addr) {
            Some(h) => {
                self.note_write(h, 2);
                self.arena[h..h + 2].copy_from_slice(&val.to_le_bytes());
                true
            }
            None => false,
        }
    }

    #[inline(always)]
    pub fn ram_write32(&mut self, addr: u32, val: u32) -> bool {
        match self.host(addr) {
            Some(h) => {
                self.note_write(h, 4);
                self.arena[h..h + 4].copy_from_slice(&val.to_le_bytes());
                true
            }
            None => false,
        }
    }

    // ===== Code coherence =====

    /// Note a write of `len` bytes at arena offset `h`, if it reaches code.
    #[inline(always)]
    fn note_write(&mut self, h: usize, len: usize) {
        let first = h >> CODE_LINE_SHIFT;
        let last = (h + len - 1) >> CODE_LINE_SHIFT;
        if self.code.lines[first] | self.code.lines[last] != 0 {
            self.note_code_write(first, last);
        }
    }

    #[cold]
    fn note_code_write(&mut self, first: usize, last: usize) {
        for line in first..=last {
            if self.code.lines[line] != 0 {
                self.code.lines[line] = 0;
                self.code.written.push(line as u32);
            }
        }
    }

    /// Note a write made straight into a backing (flash programming).
    pub fn note_backing_write(&mut self, b: Backing, offset: u32, len: u32) {
        if len == 0 {
            return;
        }
        let h = (self.backing_base[b as usize] + offset) as usize;
        self.note_code_write(
            h >> CODE_LINE_SHIFT,
            (h + len as usize - 1) >> CODE_LINE_SHIFT,
        );
    }

    /// Replace `out` with `len` bytes from `addr`, a page at a time; an
    /// unmapped byte reads as 0.
    pub fn read_into(&self, addr: u32, len: u32, out: &mut Vec<u8>) {
        out.clear();
        let mut at = addr;
        let mut left = len;
        while left > 0 {
            let in_page = (0x1000 - (at & 0xFFF)).min(left);
            match self.host(at) {
                Some(h) => out.extend_from_slice(&self.arena[h..h + in_page as usize]),
                None => out.resize(out.len() + in_page as usize, 0),
            }
            at = at.wrapping_add(in_page);
            left -= in_page;
        }
    }

    /// The arena offset of a mapped guest address.
    pub fn host_offset(&self, addr: u32) -> Option<u32> {
        self.host(addr).map(|h| h as u32)
    }

    /// Mark the arena line holding offset `h` as holding translated code.
    pub fn mark_code(&mut self, h: u32) {
        self.code.lines[(h >> CODE_LINE_SHIFT) as usize] = 1;
    }

    /// Forget every code mark (the translator dropped all its code).
    pub fn clear_code_marks(&mut self) {
        self.code.lines.fill(0);
        self.code.written.clear();
    }

    /// Arena lines holding code that were written since the last call.
    pub fn take_code_writes(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.code.written)
    }

    /// Whether code lines were written since [`Memory::take_code_writes`].
    #[inline(always)]
    pub fn code_written(&self) -> bool {
        !self.code.written.is_empty()
    }

    /// Changes with every page-table change.
    #[inline(always)]
    pub fn map_generation(&self) -> u64 {
        self.code.map_generation
    }

    /// Raw views for generated code, which stay put for the life of the
    /// Memory: the host table (for each 4 KiB guest page, the host address
    /// of guest address 0 as that page maps it, or -1 if unmapped), and the
    /// code line flags indexed by host address >> [`CODE_LINE_SHIFT`].
    pub fn raw_views(&mut self) -> (*const i64, *const u8) {
        let lines = self.code.lines.as_ptr();
        let arena_line = self.arena.as_ptr() as usize >> CODE_LINE_SHIFT;
        (self.host_table.as_ptr(), lines.wrapping_sub(arena_line))
    }

    /// Copy bytes into mapped guest memory, page by page (flexe `mem_load`).
    pub fn load(&mut self, addr: u32, data: &[u8]) -> Result<(), Error> {
        for (i, &byte) in data.iter().enumerate() {
            let a = addr.wrapping_add(i as u32);
            if !self.ram_write8(a, byte) {
                return Err(Error::new(format!("load to unmapped address {a:#010x}")));
            }
        }
        Ok(())
    }

    /// Program both flash backings from offset 0 (flexe `mem_load_flash`).
    pub fn load_flash(&mut self, data: &[u8]) {
        let len = data.len().min(self.flash_physical_size() as usize);
        self.backing_mut(Backing::FlashData)[..len].copy_from_slice(&data[..len]);
        self.backing_mut(Backing::FlashInsn)[..len].copy_from_slice(&data[..len]);
    }

    // ===== Unmapped accesses =====
    // Reads of unmapped addresses return 0 and writes are dropped, as in
    // flexe; counting them makes a wild pointer visible.

    pub fn note_unmapped(&mut self, addr: u32) {
        self.unmapped_count = self.unmapped_count.saturating_add(1);
        if self.unmapped_first == 0 {
            self.unmapped_first = addr;
        }
    }

    pub fn unmapped_count(&self) -> u64 {
        self.unmapped_count
    }

    pub fn unmapped_first(&self) -> u32 {
        self.unmapped_first
    }

    // ===== Flash geometry and the ROM flash descriptor =====

    pub fn flash_physical_size(&self) -> u32 {
        self.backing_size(Backing::FlashData)
            .min(self.backing_size(Backing::FlashInsn))
    }

    pub fn flash_usable_size(&self) -> u32 {
        self.flash_usable_size
    }

    /// JEDEC ID as the SPI W0 register presents it (capacity byte in 23:16).
    pub fn flash_jedec_id(&self) -> u32 {
        let size = self.flash_physical_size();
        if !size.is_power_of_two() {
            return target::DEFAULT_JEDEC_ID;
        }
        (target::DEFAULT_JEDEC_ID & 0x0000_FFFF) | ((size.trailing_zeros() & 0xFF) << 16)
    }

    /// The same bytes as the conventional 24-bit JEDEC number the ROM stores
    /// (manufacturer, type, capacity).
    fn flash_rom_device_id(&self) -> u32 {
        let wire = self.flash_jedec_id();
        ((wire & 0xFF) << 16) | (wire & 0xFF00) | ((wire & 0x00FF_0000) >> 16)
    }

    /// RAM as at power-on, for a hard reset: SRAM, RTC memory and PSRAM
    /// zeroed (real RAM powers up undefined), with the ROM's data the
    /// bootloader leaves there written again. Flash keeps what it holds.
    pub fn power_on_ram(&mut self) -> Result<(), Error> {
        for b in [
            Backing::Sram,
            Backing::RtcFast,
            Backing::RtcSlow,
            Backing::Psram,
        ] {
            self.backing_mut(b).fill(0);
            self.note_backing_write(b, 0, self.backing_size(b));
        }

        self.init_builtin_rom_data();
        self.prepare_rom_flash(self.flash_usable_size)
    }

    /// Write the ROM's live flash descriptor as the bootloader leaves it.
    /// `usable_flash_size` zero means the whole physical flash.
    pub fn prepare_rom_flash(&mut self, usable_flash_size: u32) -> Result<(), Error> {
        use target::rom_flash::*;

        let physical = self.flash_physical_size();
        let usable = if usable_flash_size == 0 {
            physical
        } else {
            usable_flash_size
        };
        if !usable.is_power_of_two() || usable > physical {
            return Err(Error::new(format!("bad usable flash size {usable:#x}")));
        }

        let words = [
            (DEVICE_ID_OFFSET, self.flash_rom_device_id()),
            (CHIP_SIZE_OFFSET, usable),
            (BLOCK_SIZE_OFFSET, BLOCK_SIZE),
            (SECTOR_SIZE_OFFSET, SECTOR_SIZE),
            (PAGE_SIZE_OFFSET, PAGE_SIZE),
            (STATUS_MASK_OFFSET, STATUS_MASK),
        ];
        for (offset, value) in words {
            if !self.ram_write32(LIVE_DATA_ADDRESS + offset, value) {
                return Err(Error::new("ROM flash descriptor is not in RAM"));
            }
        }

        self.flash_usable_size = usable;
        Ok(())
    }

    fn init_builtin_rom_data(&mut self) {
        self.ram_write32(ROM_CTYPE_PTR, ROM_CTYPE_TABLE);
        self.ram_write8(ROM_CTYPE_TABLE, 0); // EOF / signed-char entry
        for ch in 0..=255u32 {
            self.ram_write8(ROM_CTYPE_TABLE + 1 + ch, rom_ctype(ch as u8));
        }
    }
}

/// newlib ctype class bits for one character.
fn rom_ctype(ch: u8) -> u8 {
    const UPPER: u8 = 0x01;
    const LOWER: u8 = 0x02;
    const DIGIT: u8 = 0x04;
    const SPACE: u8 = 0x08;
    const PUNCT: u8 = 0x10;
    const CNTRL: u8 = 0x20;
    const HEX: u8 = 0x40;
    const BLANK: u8 = 0x80;

    match ch {
        b'\t'..=b'\r' => CNTRL | SPACE,
        0..=0x1F => CNTRL,
        b' ' => SPACE | BLANK,
        b'0'..=b'9' => DIGIT,
        b'A'..=b'F' => UPPER | HEX,
        b'G'..=b'Z' => UPPER,
        b'a'..=b'f' => LOWER | HEX,
        b'g'..=b'z' => LOWER,
        0x21..=0x7E => PUNCT,
        0x7F => CNTRL,
        _ => 0,
    }
}

/// Map the AHB peripheral alias window onto the APB window.
#[inline(always)]
pub fn translate_peripheral_alias(addr: u32) -> u32 {
    if (target::PERIPHERAL_ALIAS_START..target::PERIPHERAL_ALIAS_END).contains(&addr) {
        (addr as i64 + target::PERIPHERAL_ALIAS_DELTA) as u32
    } else {
        addr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_are_mapped() {
        let mem = Memory::new(0).unwrap();

        assert!(mem.is_mapped(0x3FFE_0000));
        assert!(mem.is_mapped(0x4008_0000));
        assert!(mem.is_mapped(0x5000_1FFF));
        assert!(!mem.is_mapped(0x3FF4_0000)); // MMIO
        assert!(!mem.is_mapped(0x5000_2000));
    }

    #[test]
    fn dram_and_iram_are_distinct_sram() {
        let mut mem = Memory::new(0).unwrap();

        // The data window (0x3FFA0000..) covers SRAM 0..0x60000 and the
        // instruction window (0x40070000..) covers SRAM 0x60000..0xB0000.
        mem.ram_write32(0x4007_0000, 0x1234_5678);
        assert_eq!(
            mem.backing(Backing::Sram)[0x60000..0x60004],
            [0x78, 0x56, 0x34, 0x12]
        );
        assert_eq!(mem.ram_read32(0x3FFA_0000), Some(0));
    }

    #[test]
    fn little_endian_accessors() {
        let mut mem = Memory::new(0).unwrap();

        assert!(mem.ram_write32(0x3FFE_0000, 0xAABB_CCDD));
        assert_eq!(mem.ram_read8(0x3FFE_0000), Some(0xDD));
        assert_eq!(mem.ram_read16(0x3FFE_0002), Some(0xAABB));
        assert_eq!(mem.ram_read32(0x3FF4_0000), None);
    }

    #[test]
    fn peripheral_alias() {
        assert_eq!(translate_peripheral_alias(0x6000_0000), 0x3FF4_0000);
        assert_eq!(translate_peripheral_alias(0x6002_E000), 0x3FF6_E000);
        assert_eq!(translate_peripheral_alias(0x6004_0000), 0x6004_0000);
    }

    #[test]
    fn rom_flash_descriptor() {
        let mem = Memory::new(0).unwrap();

        // GigaDevice (0xC8), type 0x40, capacity 2^22.
        assert_eq!(mem.ram_read32(0x3FFA_E270), Some(0x00C8_4016));
        assert_eq!(mem.ram_read32(0x3FFA_E274), Some(0x0040_0000));
    }

    #[test]
    fn ctype_table() {
        let mem = Memory::new(0).unwrap();

        assert_eq!(mem.ram_read32(ROM_CTYPE_PTR), Some(ROM_CTYPE_TABLE));
        assert_eq!(mem.ram_read8(ROM_CTYPE_TABLE + 1 + b' ' as u32), Some(0x88));
        assert_eq!(mem.ram_read8(ROM_CTYPE_TABLE + 1 + b'a' as u32), Some(0x42));
    }
}
