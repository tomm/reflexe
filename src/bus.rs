//! Guest memory accesses: RAM fast path, then MMIO, then "unmapped".
//!
//! Mirrors flexe's `mem_read*` / `mem_write*` and their `_slow` paths,
//! including which misses are counted as unmapped (only 32-bit reads).

use crate::mem::{Memory, translate_peripheral_alias};
use crate::periph::Peripherals;
use crate::target;

/// Answers MMIO in place of the peripheral models, as a trace replay does
/// with the values flexe recorded. Addresses are APB addresses (alias
/// translated) inside the peripheral window.
pub trait MmioOverride {
    /// A read flexe's device handler answered, or None if no handler did.
    /// Narrow reads ask for the containing word.
    fn read(&mut self, addr: u32) -> Option<u32>;

    /// A write of `size` bytes. The peripheral models still see it, for
    /// side effects such as flash MMU remapping.
    fn write(&mut self, addr: u32, value: u32, size: u32);

    /// A ported model answered a read `ours`; the override answered
    /// `recorded`.
    fn check_read(&mut self, addr: u32, ours: u32, recorded: Option<u32>) {
        let _ = (addr, ours, recorded);
    }
}

/// What a [`Bus::dispatch_observer`] sees.
pub enum Observed<'a> {
    /// A dispatch is about to run on this state.
    Dispatch(&'a crate::cpu::Cpu),
    /// This many dispatches ran unseen, inside translated code.
    Unseen(u32),
}

/// See [`Bus::dispatch_observer`].
pub type DispatchObserver = Box<dyn FnMut(Observed)>;

pub struct Bus {
    pub mem: Memory,
    pub periph: Peripherals,
    pub mmio_override: Option<Box<dyn MmioOverride>>,
    /// Called with each core's state before each of its dispatches (a
    /// debugging aid: checking a free run against a trace). Translated
    /// code reports the first dispatch of a block, then the rest as unseen.
    pub dispatch_observer: Option<DispatchObserver>,
    /// The data side of the Region Protection option: the attribute WDTLB
    /// set for each 512 MiB region, by the top three address bits. All are
    /// 2 (read, write and execute) at reset; ESP-IDF sets 15 (illegal) on
    /// the regions holding nothing, so a null pointer faults.
    pub dtlb: [u8; 8],
    /// A departure from flexe, on by default: a load or store to an illegal
    /// region is refused and recorded in [`Bus::access_fault`], for the
    /// interpreter to raise LoadProhibited or StoreProhibited, as on
    /// hardware. Off, as in flexe, it reads 0 or is dropped. Only accesses
    /// that miss RAM are checked: no illegal region holds any.
    pub region_protection: bool,
    /// The first access refused since the interpreter last cleared it.
    pub access_fault: Option<AccessFault>,
}

/// A load or store [`Bus::region_protection`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessFault {
    pub addr: u32,
    pub store: bool,
}

/// The Region Protection attribute of an illegal region.
pub const REGION_ILLEGAL: u8 = 15;
/// Every region's attribute at reset.
const REGION_RESET: u8 = 2;

impl Bus {
    pub fn new(mem: Memory, periph: Peripherals) -> Bus {
        Bus {
            mem,
            periph,
            mmio_override: None,
            dispatch_observer: None,
            dtlb: [REGION_RESET; 8],
            region_protection: true,
            access_fault: None,
        }
    }

    /// Back to the region attributes at reset.
    pub fn reset_regions(&mut self) {
        self.dtlb = [REGION_RESET; 8];
        self.access_fault = None;
    }

    /// Whether an access to `addr` was refused (and recorded) by
    /// [`Bus::region_protection`].
    fn refused(&mut self, addr: u32, store: bool) -> bool {
        if !self.refuses(addr) {
            return false;
        }
        if self.access_fault.is_none() {
            self.access_fault = Some(AccessFault { addr, store });
        }
        true
    }

    /// Whether an access to `addr` that is not to plain memory would be
    /// refused.
    #[inline(always)]
    pub fn refuses(&self, addr: u32) -> bool {
        self.region_protection && self.dtlb[(addr >> 29) as usize] == REGION_ILLEGAL
    }

    /// Whether an access was refused since the interpreter last cleared
    /// [`Bus::access_fault`].
    #[inline(always)]
    pub fn faulted(&self) -> bool {
        self.access_fault.is_some()
    }

    /// A word-aligned (or, for 32-bit accesses, exact) MMIO read.
    fn mmio_read(&mut self, addr: u32) -> Option<u32> {
        if let Some(o) = &mut self.mmio_override
            && (target::PERIPHERAL_START..target::PERIPHERAL_END).contains(&addr)
        {
            let recorded = o.read(addr);
            if self.periph.is_ported(addr) {
                let ours = self.periph.read(&mut self.mem, addr).unwrap_or(0);
                o.check_read(addr, ours, recorded);
            }
            return recorded;
        }
        self.periph.read(&mut self.mem, addr)
    }

    #[inline(always)]
    pub fn read8(&mut self, addr: u32) -> u8 {
        match self.mem.ram_read8(addr) {
            Some(v) => v,
            None => self.read8_slow(addr),
        }
    }

    #[inline(always)]
    pub fn read16(&mut self, addr: u32) -> u16 {
        match self.mem.ram_read16(addr) {
            Some(v) => v,
            None => self.read16_slow(addr),
        }
    }

    #[inline(always)]
    pub fn read32(&mut self, addr: u32) -> u32 {
        match self.mem.ram_read32(addr) {
            Some(v) => v,
            None => self.read32_slow(addr),
        }
    }

    #[inline(always)]
    pub fn write8(&mut self, addr: u32, val: u8) {
        if !self.mem.ram_write8(addr, val) {
            self.write_slow(addr, val as u32, 1);
        }
    }

    #[inline(always)]
    pub fn write16(&mut self, addr: u32, val: u16) {
        if !self.mem.ram_write16(addr, val) {
            self.write16_slow(addr, val);
        }
    }

    #[inline(always)]
    pub fn write32(&mut self, addr: u32, val: u32) {
        if !self.mem.ram_write32(addr, val) {
            self.write_slow(addr, val, 4);
        }
    }

    // ===== Slow paths =====

    #[cold]
    fn read8_slow(&mut self, addr: u32) -> u8 {
        if self.refused(addr, false) {
            return 0;
        }
        let x = translate_peripheral_alias(addr);
        match self.mmio_read(x & !3) {
            Some(word) => (word >> ((x & 3) * 8)) as u8,
            None => 0,
        }
    }

    #[cold]
    fn read16_slow(&mut self, addr: u32) -> u16 {
        if self.refused(addr, false) {
            return 0;
        }
        let x = translate_peripheral_alias(addr);
        if x & 3 == 3 {
            let low = self.read8_slow(addr) as u16;
            let high = self.read8_slow(addr.wrapping_add(1)) as u16;
            return low | (high << 8);
        }

        match self.mmio_read(x & !3) {
            Some(word) => (word >> ((x & 3) * 8)) as u16,
            None => 0,
        }
    }

    #[cold]
    fn read32_slow(&mut self, addr: u32) -> u32 {
        if self.refused(addr, false) {
            return 0;
        }
        let x = translate_peripheral_alias(addr);
        match self.mmio_read(x) {
            Some(word) => word,
            None => {
                self.mem.note_unmapped(addr);
                0
            }
        }
    }

    #[cold]
    fn write16_slow(&mut self, addr: u32, val: u16) {
        let x = translate_peripheral_alias(addr);
        if x & 3 == 3 {
            self.write_slow(addr, val as u32 & 0xFF, 1);
            self.write_slow(addr.wrapping_add(1), (val >> 8) as u32, 1);
            return;
        }
        self.write_slow(addr, val as u32, 2);
    }

    #[cold]
    fn write_slow(&mut self, addr: u32, val: u32, size: u32) {
        if self.refused(addr, true) {
            return;
        }
        let x = translate_peripheral_alias(addr);
        if let Some(o) = &mut self.mmio_override
            && (target::PERIPHERAL_START..target::PERIPHERAL_END).contains(&x)
        {
            o.write(x, val, size);
        }
        self.periph.write(&mut self.mem, x, val, size);
    }
}
