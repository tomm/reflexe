//! Classic ESP32 (LX6) constants: the only target reflexe emulates.
//!
//! Values follow flexe's `target.c` descriptor for `FLEXE_TARGET_ESP32`.

/// Host allocations behind the guest memory map (flexe `flexe_mem_backing_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    Sram = 0,
    Rom,
    FlashData,
    FlashInsn,
    RtcFast,
    RtcSlow,
    Psram,
    /// The private stacks of ROM stubs' synchronous guest calls, one page
    /// per nesting level, each mapped only while its call runs (flexe's
    /// `guest_call8` host page).
    GuestCall,
}

pub const BACKING_COUNT: usize = 8;

pub const BACKINGS: [Backing; BACKING_COUNT] = [
    Backing::Sram,
    Backing::Rom,
    Backing::FlashData,
    Backing::FlashInsn,
    Backing::RtcFast,
    Backing::RtcSlow,
    Backing::Psram,
    Backing::GuestCall,
];

impl Backing {
    pub fn name(self) -> &'static str {
        match self {
            Backing::Sram => "sram",
            Backing::Rom => "rom",
            Backing::FlashData => "flash_data",
            Backing::FlashInsn => "flash_insn",
            Backing::RtcFast => "rtc_fast",
            Backing::RtcSlow => "rtc_slow",
            Backing::Psram => "psram",
            Backing::GuestCall => "guest_call",
        }
    }

    /// Default size; flash backings grow to the image's declared flash size.
    pub const fn default_size(self) -> u32 {
        match self {
            Backing::Sram => 0x000B_0000,
            Backing::Rom => 0x0008_0000,
            Backing::FlashData | Backing::FlashInsn => 0x0040_0000,
            Backing::RtcFast | Backing::RtcSlow => 0x0000_2000,
            Backing::Psram => 0x0040_0000,
            Backing::GuestCall => 0x0000_8000,
        }
    }
}

/// A guest address range mapped at construction onto a backing.
pub struct MemRegion {
    pub start: u32,
    pub end: u32,
    pub backing: Backing,
    pub backing_offset: u32,
    pub name: &'static str,
}

pub const MEMORY_REGIONS: [MemRegion; 10] = [
    MemRegion {
        start: 0x3F40_0000,
        end: 0x3F80_0000,
        backing: Backing::FlashData,
        backing_offset: 0,
        name: "flash_data",
    },
    MemRegion {
        start: 0x3F80_0000,
        end: 0x3FC0_0000,
        backing: Backing::Psram,
        backing_offset: 0,
        name: "psram",
    },
    MemRegion {
        start: 0x3FF8_0000,
        end: 0x3FF8_2000,
        backing: Backing::RtcFast,
        backing_offset: 0,
        name: "rtc_dram",
    },
    MemRegion {
        start: 0x3FF9_0000,
        end: 0x3FFA_0000,
        backing: Backing::Rom,
        backing_offset: 0x0007_0000,
        name: "rom_data",
    },
    MemRegion {
        start: 0x3FFA_0000,
        end: 0x4000_0000,
        backing: Backing::Sram,
        backing_offset: 0,
        name: "sram_data",
    },
    MemRegion {
        start: 0x4000_0000,
        end: 0x4007_0000,
        backing: Backing::Rom,
        backing_offset: 0,
        name: "rom",
    },
    MemRegion {
        start: 0x4007_0000,
        end: 0x400C_0000,
        backing: Backing::Sram,
        backing_offset: 0x0006_0000,
        name: "sram_insn",
    },
    MemRegion {
        start: 0x400C_0000,
        end: 0x400C_2000,
        backing: Backing::RtcFast,
        backing_offset: 0,
        name: "rtc_iram",
    },
    MemRegion {
        start: 0x400D_0000,
        end: 0x4040_0000,
        backing: Backing::FlashInsn,
        backing_offset: 0,
        name: "flash_insn",
    },
    MemRegion {
        start: 0x5000_0000,
        end: 0x5000_2000,
        backing: Backing::RtcSlow,
        backing_offset: 0,
        name: "rtc_slow",
    },
];

/// The SRAM as the data bus sees it (`sram_data` above): never remapped,
/// and not executable.
pub const DATA_SRAM: std::ops::Range<u32> = 0x3FFA_0000..0x4000_0000;

/// The external RAM on the data bus (`psram` above): not executable, and
/// remapped only if the guest asks the ROM to.
pub const DATA_PSRAM: std::ops::Range<u32> = 0x3F80_0000..0x3FC0_0000;

/// RTC slow memory, which the ULP runs from.
pub const RTC_SLOW_START: u32 = 0x5000_0000;

/// MMIO window, and the AHB alias window that reaches the same registers.
pub const PERIPHERAL_START: u32 = 0x3FF0_0000;
pub const PERIPHERAL_END: u32 = 0x3FF8_0000;
pub const PERIPHERAL_ALIAS_START: u32 = 0x6000_0000;
pub const PERIPHERAL_ALIAS_END: u32 = 0x6004_0000;
pub const PERIPHERAL_ALIAS_DELTA: i64 = -0x200C_0000;

/// Executable address ranges (half-open).
pub const EXECUTABLE: [(u32, u32); 3] = [
    (0x4000_0000, 0x400C_2000), // ROM, cache, IRAM, RTC fast
    (0x400D_0000, 0x40C0_0000), // flash MMU instruction buses
    (0x5000_0000, 0x5000_2000), // RTC slow
];

pub const RESET_VECTOR: u32 = 0x4000_0400;
pub const VECBASE_RESET: u32 = 0x4000_0000;
pub const CONFIGID0: u32 = 0xC2BC_FFFE;
pub const CONFIGID1: u32 = 0x1CC5_FE96;
pub const BOOTSTRAP_STACK_TOP: [u32; 2] = [0x3FFE_0000, 0x3FFE_8000];

/// Interrupt level of each CPU interrupt line.
pub const INTERRUPT_LEVEL: [u8; 32] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 7, 3, 5, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 3, 4, 3, 4, 5,
];

pub const IRAM_START: u32 = 0x4008_0000;
pub const IRAM_END: u32 = 0x400A_A000;
pub const DRAM_START: u32 = 0x3FFA_E000;
pub const DRAM_END: u32 = 0x4000_0000;
pub const DROM_START: u32 = 0x3F40_0000;
pub const DROM_END: u32 = 0x3F80_0000;
pub const IROM_START: u32 = 0x400D_0000;
pub const IROM_END: u32 = 0x4040_0000;

/// First instruction address used by firmware (below it is ROM).
pub const FIRMWARE_INSN_ADDR_LOW: u32 = 0x4007_0000;

pub const DEFAULT_APP_OFFSET: u32 = 0x0001_0000;
pub const PARTITION_TABLE_OFFSET: u32 = 0x0000_8000;

/// Flash MMU: 256 entries of 64 KiB, PRO and APP tables in DPORT.
pub const FLASH_MMU_PAGE_SIZE: u32 = 0x0001_0000;
pub const FLASH_MMU_ENTRY_COUNT: u32 = 256;
pub const FLASH_MMU_TABLE_BASE: [u32; 2] = [0x3FF1_0000, 0x3FF1_2000];
pub const FLASH_MMU_INVALID_ENTRY: u32 = 0x0000_0100;

/// SPI flash chip.
pub const DEFAULT_JEDEC_ID: u32 = 0x0016_40C8;
pub const MAXIMUM_FLASH_SIZE: u32 = 0x0100_0000;

/// The ROM's live flash descriptor (`g_rom_flashchip`), which the second-stage
/// bootloader leaves initialised.
pub mod rom_flash {
    pub const LIVE_DATA_ADDRESS: u32 = 0x3FFA_E270;
    pub const STRUCT_SIZE: u32 = 24;
    pub const DEVICE_ID_OFFSET: u32 = 0;
    pub const CHIP_SIZE_OFFSET: u32 = 4;
    pub const BLOCK_SIZE_OFFSET: u32 = 8;
    pub const SECTOR_SIZE_OFFSET: u32 = 12;
    pub const PAGE_SIZE_OFFSET: u32 = 16;
    pub const STATUS_MASK_OFFSET: u32 = 20;
    pub const BLOCK_SIZE: u32 = 0x0001_0000;
    pub const SECTOR_SIZE: u32 = 0x0000_1000;
    pub const PAGE_SIZE: u32 = 0x0000_0100;
    pub const STATUS_MASK: u32 = 0x0000_FFFF;
}

/// ESP image chip ID of the classic ESP32.
pub const IMAGE_CHIP_ID: u16 = 0x0000;

/// CPU clock the Agon firmware runs at.
pub const CPU_HZ: u64 = 240_000_000;

pub fn is_executable(addr: u32) -> bool {
    EXECUTABLE
        .iter()
        .any(|&(start, end)| addr >= start && addr < end)
}
