//! DPORT: system registers, interrupt matrix map, APP CPU control and the
//! flash cache MMU tables (flexe `dport_read` / `dport_write`).

use super::Peripherals;
use super::intr::MAP_SOURCE_COUNT;
use crate::mem::{Memory, PAGE_SIZE};
use crate::target::{self, Backing};

pub const BASE: u32 = 0x3FF0_0000;
pub const MMU_BASE: u32 = 0x3FF1_0000;
pub const MMU_SIZE: u32 = 0x4000;

const PRO_MMU_OFFSET: u32 = 0x10000;
const APP_MMU_OFFSET: u32 = 0x12000;

/// Each table is an 8 KiB register file; only the first 256 entries map flash.
const MMU_REGISTER_COUNT: usize = 2048;
const MMU_ENTRY_COUNT: usize = target::FLASH_MMU_ENTRY_COUNT as usize;
const MMU_INVALID: u32 = target::FLASH_MMU_INVALID_ENTRY;
const MMU_VALUE_MASK: u32 = 0x1FF;
const MMU_PAGE: u32 = target::FLASH_MMU_PAGE_SIZE;

const PERIP_CLK_EN: u32 = 0x0C0;
const PERIP_RST_EN: u32 = 0x0C4;
const WIFI_CLK_EN: u32 = 0x0CC;
const CORE_RST_EN: u32 = 0x0D0;
const FROM_CPU_INTR: u32 = 0x0DC;
const FROM_CPU_INTR_SOURCE: usize = 24;
const PRO_INTR_MAP: u32 = 0x104;
const APP_INTR_MAP: u32 = 0x218;

pub const TIMG0_MODULE_BIT: u32 = 1 << 13;
pub const TIMG1_MODULE_BIT: u32 = 1 << 15;

pub struct Dport {
    pub app_cpu_in_reset: bool,
    pub perip_clk_en: u32,
    pub perip_rst_en: u32,
    pub wifi_clk_en: u32,
    pub core_rst_en: u32,
    pub cpu_per_conf: u32,
    bt_lpck: [u32; 2],
    from_cpu_intr: [u32; 4],
    flash_mmu: [Box<[u32; MMU_REGISTER_COUNT]>; 2],
    /// Entry value currently applied to the page table; `u16::MAX` forces the
    /// first write to apply, so the loader's invalid sweep removes the
    /// constructor's linear flash mappings.
    flash_mmu_effective: [u16; MMU_ENTRY_COUNT],
}

impl Dport {
    pub fn new() -> Dport {
        Dport {
            app_cpu_in_reset: true,
            perip_clk_en: 0,
            perip_rst_en: 0,
            wifi_clk_en: 0xFFFC_E030,
            core_rst_en: 0,
            // The second-stage bootloader would have selected 160 MHz.
            cpu_per_conf: 1,
            bt_lpck: [0; 2],
            from_cpu_intr: [0; 4],
            flash_mmu: [
                Box::new([MMU_INVALID; MMU_REGISTER_COUNT]),
                Box::new([MMU_INVALID; MMU_REGISTER_COUNT]),
            ],
            flash_mmu_effective: [u16::MAX; MMU_ENTRY_COUNT],
        }
    }

    pub fn flash_mmu_entry(&self, core: usize, entry: usize) -> u32 {
        self.flash_mmu[core][entry]
    }

    fn flash_mmu_write(&mut self, mem: &mut Memory, core: usize, entry: usize, val: u32) {
        let val = val & MMU_VALUE_MASK;
        self.flash_mmu[core][entry] = val;

        // Banks past the first 256 entries are not flash XIP buses.
        if entry >= MMU_ENTRY_COUNT {
            return;
        }

        // An invalidation on one core must not remove a mapping still live on
        // the other; both cores share one guest page table.
        let other = self.flash_mmu[1 - core][entry];
        let effective = if val & MMU_INVALID != 0 && other & MMU_INVALID == 0 {
            other
        } else {
            val
        };
        if u32::from(self.flash_mmu_effective[entry]) == effective {
            return;
        }

        self.flash_mmu_effective[entry] = effective as u16;
        apply_entry(mem, entry as u32, effective);
    }
}

/// Virtual base of an MMU entry, and whether it is on an instruction bus.
fn entry_vaddr(entry: u32) -> Option<(u32, bool)> {
    match entry {
        0..64 => Some((target::DROM_START + entry * MMU_PAGE, false)),
        // Entries below IRAM0 cache's 0x400D0000 are unused.
        77..256 => Some((0x4000_0000 + (entry - 64) * MMU_PAGE, true)),
        _ => None,
    }
}

fn apply_entry(mem: &mut Memory, entry: u32, val: u32) {
    let Some((vbase, instruction)) = entry_vaddr(entry) else {
        return;
    };

    let backing = if instruction {
        Backing::FlashInsn
    } else {
        Backing::FlashData
    };
    let physical = (val & 0xFF) * MMU_PAGE;
    let size = mem.backing_size(backing);
    let mapped = val & MMU_INVALID == 0 && physical <= size && MMU_PAGE <= size - physical;

    // Both calls only fail on misaligned or out-of-range arguments.
    if mapped {
        mem.map_backing_range(vbase, backing, physical, MMU_PAGE)
            .expect("flash MMU mapping");
    } else {
        mem.unmap_range(vbase, MMU_PAGE)
            .expect("flash MMU unmapping");
    }
    debug_assert_eq!(MMU_PAGE % PAGE_SIZE, 0);
}

/// The interrupt-matrix map register at `off`: (core, source).
fn intr_map_register(off: u32) -> Option<(usize, usize)> {
    for (core, base) in [PRO_INTR_MAP, APP_INTR_MAP].into_iter().enumerate() {
        if off >= base && off < base + MAP_SOURCE_COUNT * 4 && (off - base) & 3 == 0 {
            return Some((core, ((off - base) / 4) as usize));
        }
    }
    None
}

impl Peripherals {
    pub(super) fn dport_read(&mut self, addr: u32) -> u32 {
        let d = &self.dport;
        let off = addr - BASE;
        match off {
            0x10000..0x12000 => return d.flash_mmu[0][((off - PRO_MMU_OFFSET) >> 2) as usize],
            0x12000..0x14000 => return d.flash_mmu[1][((off - APP_MMU_OFFSET) >> 2) as usize],
            _ => {}
        }

        match off {
            // APPCPU_CTRL_D (reset), _A (clock gate), _B (clock enable).
            0x018 => d.app_cpu_in_reset as u32,
            0x02C | 0x030 => !d.app_cpu_in_reset as u32,
            PERIP_CLK_EN => d.perip_clk_en,
            PERIP_RST_EN => d.perip_rst_en,
            WIFI_CLK_EN => d.wifi_clk_en,
            CORE_RST_EN => d.core_rst_en,
            0x03C => d.cpu_per_conf,
            0x0D4 => d.bt_lpck[0],
            0x0D8 => d.bt_lpck[1],
            // Caches enabled and idle.
            0x040 | 0x044 | 0x058 => 0x0A,
            0x3F0 | 0x3F4 | 0x3F8 | 0x3FC | 0x418 => 0x80,
            0x3A0 => 0x1604_2000,
            0x0DC..=0x0E8 if off & 3 == 0 => d.from_cpu_intr[((off - FROM_CPU_INTR) / 4) as usize],
            _ => match intr_map_register(off) {
                Some((core, source)) => self.intr.map[core][source] as u32,
                None => 0,
            },
        }
    }

    pub(super) fn dport_write(&mut self, mem: &mut Memory, addr: u32, val: u32) {
        let off = addr - BASE;
        match off {
            0x10000..0x12000 => {
                return self.dport.flash_mmu_write(
                    mem,
                    0,
                    ((off - PRO_MMU_OFFSET) >> 2) as usize,
                    val,
                );
            }
            0x12000..0x14000 => {
                return self.dport.flash_mmu_write(
                    mem,
                    1,
                    ((off - APP_MMU_OFFSET) >> 2) as usize,
                    val,
                );
            }
            _ => {}
        }

        match off {
            0x03C => self.dport.cpu_per_conf = val & 0xF,
            PERIP_CLK_EN => {
                self.timg_sync_all(mem);
                self.dport.perip_clk_en = val;
                self.timg_kick(mem);
            }
            WIFI_CLK_EN => self.dport.wifi_clk_en = val,
            CORE_RST_EN => self.dport.core_rst_en = val,
            PERIP_RST_EN => {
                self.timg_sync_all(mem);
                self.dport.perip_rst_en = val;
                if val & TIMG0_MODULE_BIT != 0 {
                    self.timg_reset_group(0);
                }
                if val & TIMG1_MODULE_BIT != 0 {
                    self.timg_reset_group(1);
                }
                self.timg_kick(mem);
            }
            0x0D4 => self.dport.bt_lpck[0] = val,
            0x0D8 => self.dport.bt_lpck[1] = val,
            // APPCPU_CTRL_A: writing 1 releases the APP CPU from reset.
            0x02C => {
                if val & 1 != 0 {
                    self.dport.app_cpu_in_reset = false;
                }
            }
            0x0DC..=0x0E8 if off & 3 == 0 => {
                let i = ((off - FROM_CPU_INTR) / 4) as usize;
                self.dport.from_cpu_intr[i] = val;
                self.intr_update_source(FROM_CPU_INTR_SOURCE + i, val & 1 != 0);
            }
            _ => {
                if let Some((core, source)) = intr_map_register(off) {
                    self.intr_map_source(core, source, val & 0x1F);
                }
            }
        }
    }
}

impl Default for Dport {
    fn default() -> Dport {
        Dport::new()
    }
}
