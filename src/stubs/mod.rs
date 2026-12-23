//! ROM and firmware stubs: flexe's `rom_stubs.c` PC hooks.
//!
//! The ESP32 mask ROM is not executed. Every call into it lands on a hook:
//! the registered stubs below, or for any other ROM address the
//! "unregistered" fallback, which returns 0. A scan of the loaded firmware
//! adds native versions of a few hot routines (the canonical window
//! vectors, newlib's memcmp, IDF's `cpu_hal_set_watchpoint`).
//!
//! The table follows flexe's registration order; a later registration at
//! the same address replaces an earlier one, as in flexe.

mod firmware;
mod guest_call;
mod libc;
mod libgcc;

use crate::bus::Bus;
use crate::cpu::{Cpu, ps};
use crate::interp::{self, PcHook};
use crate::periph::rtc;
use crate::rom;
use crate::target::{self, Backing};

pub use firmware::span_safe;

/// The mask ROM's address range; any call into it is hooked.
pub const ROM_BASE: u32 = 0x4000_0000;
pub const ROM_END: u32 = 0x4007_0000;

/// flexe's `VIRTUAL_PHY_NOOP_FN`.
const VIRTUAL_PHY_NOOP_FN: u32 = 0x4006_FFF0;

const UART0_FIFO: u32 = 0x3FF4_0000;
const OUTPUT_LIMIT: usize = 8191;

const MD5_STATE: u32 = 0;
const MD5_BITS: u32 = 16;
const MD5_IN: u32 = 24;

/// What a hook does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stub {
    // Plain stubs: run, then return to the caller.
    Unregistered,
    VoidUnregistered,
    EtsPrintf,
    EtsDelayUs,
    CacheReadEnable,
    CacheReadDisable,
    CacheFlush,
    EtsEfuseGetSpiconfig,
    EtsGetDetectedXtalFreq,
    EtsGetCpuFrequency,
    EtsUpdateCpuFrequency,
    EtsSetAppcpuBootAddr,
    EtsInstallUartPrintf,
    SoftwareReset,
    SoftwareResetCpu,
    Memcmp,
    Udivdi3,
    Umoddi3,
    Divdi3,
    Moddi3,
    Ashldi3,
    Ashrdi3,
    Lshrdi3,
    Adddf3,
    Subdf3,
    Muldf3,
    Divdf3,
    Floatunsidf,
    Floatsidf,
    Fixdfsi,
    Fixunsdfsi,
    Truncdfsf2,
    Extendsfdf2,
    Cmpdf,
    Unorddf2,
    Floatundidf,
    Floatdidf,
    Floatundisf,
    Floatdisf,
    Fixdfdi,
    Bswapsi2,
    Popcountsi2,
    Popcountdi2,
    Clzsi2,
    Ctzsi2,
    Ffssi2,
    RomI2cRead,
    RomI2cReadMask,
    RomI2cWrite,
    RomI2cWriteMask,
    GpioMatrixIn,
    GpioMatrixOut,
    XtosSetIntlevel,
    Crc32Le,
    Crc8,
    Md5Init,
    Md5Update,
    Md5Final,
    MmuInit,
    RomOpen,
    RomStrdup,
    Memcpy,
    Memmove,
    Memset,
    Bzero,
    Memchr,
    Strlen,
    Strcmp,
    Strncmp,
    Strcpy,
    Strncpy,
    Strlcpy,
    Strlcat,
    Strcat,
    Strchr,
    Strrchr,
    Strspn,
    Strcspn,
    Roundup2,
    AsciiWctomb,
    Div,
    Utoa,
    Itoa,
    CacheFlashMmuSet,
    CacheSramMmuSet,
    /// Registered in flexe but not ported: reflexe cannot run it.
    Unported,

    // Conditional stubs: may decline (return 0) and stand for a counted
    // instruction span.
    WindowVector {
        registers: u32,
        underflow: bool,
    },
    IntrMatrixSet,
    RtcGetResetReason,
    NewlibMemcmp,
    Watchpoint,
    /// esp_timer_get_time over a timer group's LACT counter.
    LactGetTime {
        reader: u32,
        config: u32,
        group: u32,
    },
}

enum Reg {
    At(u32, Stub, &'static str),
    PhyTable,
}

/// flexe's `rom_stubs_create` registrations, in order.
const ROM_TABLE: &[Reg] = &[
    Reg::At(0x40007cf8, Stub::Unported, "ets_write_char_uart"),
    Reg::At(0x40007d54, Stub::EtsPrintf, "ets_printf"),
    Reg::At(0x40007d18, Stub::Unported, "ets_install_putc1"),
    Reg::At(0x40008534, Stub::EtsDelayUs, "ets_delay_us"),
    Reg::At(0x40009a84, Stub::CacheReadEnable, "Cache_Read_Enable"),
    Reg::At(0x40009ab8, Stub::CacheReadDisable, "Cache_Read_Disable"),
    Reg::At(0x40009a14, Stub::CacheFlush, "Cache_Flush"),
    Reg::At(
        0x40008658,
        Stub::EtsEfuseGetSpiconfig,
        "ets_efuse_get_spiconfig",
    ),
    Reg::At(
        0x40008588,
        Stub::EtsGetDetectedXtalFreq,
        "ets_get_detected_xtal_freq",
    ),
    Reg::At(0x4000824c, Stub::SoftwareReset, "software_reset"),
    Reg::At(0x4000c2c8, Stub::Memcpy, "memcpy"),
    Reg::At(0x4000c44c, Stub::Memset, "memset"),
    Reg::At(0x400014c0, Stub::Strlen, "strlen"),
    Reg::At(0x4000ab7c, Stub::Roundup2, "roundup2"),
    Reg::At(
        0x4000689c,
        Stub::EtsSetAppcpuBootAddr,
        "ets_set_appcpu_boot_addr",
    ),
    Reg::At(0x400081d4, Stub::RtcGetResetReason, "rtc_get_reset_reason"),
    Reg::At(
        0x40008550,
        Stub::EtsUpdateCpuFrequency,
        "ets_update_cpu_frequency_rom",
    ),
    Reg::At(
        0x4000855c,
        Stub::EtsGetCpuFrequency,
        "ets_get_cpu_frequency",
    ),
    Reg::At(
        0x40007d28,
        Stub::EtsInstallUartPrintf,
        "ets_install_uart_printf",
    ),
    Reg::At(0x4000c3c0, Stub::Memmove, "memmove"),
    Reg::At(0x4000c244, Stub::Memchr, "memchr"),
    Reg::At(0x4000c260, Stub::Memcmp, "memcmp"),
    Reg::At(0x4000c1f4, Stub::Bzero, "bzero"),
    Reg::At(0x40001274, Stub::Strcmp, "strcmp"),
    Reg::At(0x4000c5f4, Stub::Strncmp, "strncmp"),
    Reg::At(0x4000c53c, Stub::Strchr, "strchr"),
    Reg::At(0x40001708, Stub::Strrchr, "strrchr"),
    Reg::At(0x400013ac, Stub::Strcpy, "strcpy"),
    Reg::At(0x400015d4, Stub::Strncpy, "strncpy"),
    Reg::At(0x4000c584, Stub::Strlcpy, "strlcpy"),
    Reg::At(0x40001470, Stub::Strlcat, "strlcat"),
    Reg::At(0x4000c558, Stub::Strcspn, "strcspn"),
    Reg::At(0x4000c648, Stub::Strspn, "strspn"),
    Reg::At(0x40002ed0, Stub::Popcountsi2, "__popcountsi2"),
    Reg::At(0x40002ef8, Stub::Popcountdi2, "__popcountdi2"),
    Reg::At(0x4000c7e8, Stub::Clzsi2, "__clzsi2"),
    Reg::At(0x4000c7f0, Stub::Ctzsi2, "__ctzsi2"),
    Reg::At(0x4000c804, Stub::Ffssi2, "__ffssi2"),
    Reg::At(0x4000cff8, Stub::Udivdi3, "__udivdi3"),
    Reg::At(0x4000d280, Stub::Umoddi3, "__umoddi3"),
    Reg::At(0x4000ca84, Stub::Divdi3, "__divdi3"),
    Reg::At(0x4000cd4c, Stub::Moddi3, "__moddi3"),
    Reg::At(0x40004100, Stub::Unported, "phy_get_romfuncs"),
    // init_phy_romfuncs: the PHY table entries, then the no-op target.
    Reg::PhyTable,
    Reg::At(0x40004148, Stub::RomI2cRead, "rom_i2c_readReg"),
    Reg::At(0x400041a4, Stub::RomI2cWrite, "rom_i2c_writeReg"),
    Reg::At(0x400041c0, Stub::RomI2cReadMask, "rom_i2c_readReg_Mask"),
    Reg::At(0x400041fc, Stub::RomI2cWriteMask, "rom_i2c_writeReg_Mask"),
    Reg::At(
        0x40054298,
        Stub::Unported,
        "btdm_r_import_rf_phy_func_p_get",
    ),
    Reg::At(0x40019af0, Stub::Unported, "btdm_r_ip_func_p_get"),
    Reg::At(0x4005427c, Stub::Unported, "btdm_r_modules_func_p_get"),
    Reg::At(0x40054288, Stub::Unported, "btdm_r_plf_func_p_set"),
    Reg::At(0x40010004, Stub::Unported, "btdm_r_btdm_option_data_p_get"),
    Reg::At(0x4002f494, Stub::Unported, "lc_default_state_tab_p_get"),
    Reg::At(0x4002f488, Stub::Unported, "lc_hci_cmd_handler_tab_p_get"),
    Reg::At(0x40043f64, Stub::Unported, "llcp_pdu_handler_tab_p_get"),
    Reg::At(0x4004c920, Stub::Unported, "llm_hci_cmd_handler_tab_p_get"),
    Reg::At(0x40046058, Stub::Unported, "llc_default_state_tab_p_get"),
    Reg::At(0x4005425c, Stub::Unported, "lm_hci_cmd_handler_tab_p_get"),
    Reg::At(0x40054268, Stub::Unported, "lm_default_state_tab_p_get"),
    Reg::At(0x40042358, Stub::Unported, "llc_hci_cmd_handler_tab_p_get"),
    Reg::At(0x4004e718, Stub::Unported, "llm_default_state_tab_p_get"),
    Reg::At(0x4001c198, Stub::Unported, "lb_default_state_tab_p_get"),
    Reg::At(0x4001c18c, Stub::Unported, "lb_hci_cmd_handler_tab_p_get"),
    Reg::At(0x4003617c, Stub::Unregistered, "r_ld_acl_sniff"),
    Reg::At(0x400185bc, Stub::VoidUnregistered, "r_hci_send_2_host"),
    Reg::At(0x4001cd54, Stub::VoidUnregistered, "r_lc_auth_cmp"),
    Reg::At(0x4001c948, Stub::VoidUnregistered, "r_lc_init"),
    Reg::At(0x400542c4, Stub::VoidUnregistered, "nvds_read"),
    Reg::At(0x40054358, Stub::VoidUnregistered, "nvds_init_memory"),
    Reg::At(0x4000681c, Stub::IntrMatrixSet, "intr_matrix_set"),
    Reg::At(0x40009200, Stub::VoidUnregistered, "uart_tx_one_char"),
    Reg::At(0x40009258, Stub::VoidUnregistered, "uart_tx_flush"),
    Reg::At(0x40009028, Stub::VoidUnregistered, "uart_tx_switch"),
    Reg::At(0x40009edc, Stub::GpioMatrixIn, "gpio_matrix_in"),
    Reg::At(0x40009f0c, Stub::GpioMatrixOut, "gpio_matrix_out"),
    Reg::At(0x40009fdc, Stub::VoidUnregistered, "gpio_pad_select_gpio"),
    Reg::At(0x4000a22c, Stub::VoidUnregistered, "gpio_pad_pullup"),
    Reg::At(0x400095a4, Stub::MmuInit, "mmu_init"),
    Reg::At(0x400095e0, Stub::CacheFlashMmuSet, "cache_flash_mmu_set"),
    Reg::At(0x400097f4, Stub::CacheSramMmuSet, "cache_sram_mmu_set"),
    Reg::At(0x4000143c, Stub::RomStrdup, "strdup"),
    Reg::At(0x40001f44, Stub::Unported, "_findenv_r"),
    Reg::At(0x40056424, Stub::Unported, "qsort"),
    Reg::At(0x40056258, Stub::Utoa, "utoa"),
    Reg::At(0x40056348, Stub::Div, "div"),
    Reg::At(0x400566b4, Stub::Itoa, "itoa"),
    Reg::At(0x40056678, Stub::Itoa, "__itoa"),
    Reg::At(0x40058ef0, Stub::AsciiWctomb, "__ascii_wctomb"),
    Reg::At(0x4000c518, Stub::Strcat, "strcat"),
    Reg::At(0x40001e38, Stub::Unported, "__sinit"),
    Reg::At(0x40001e90, Stub::Unported, "__sfp"),
    Reg::At(0x40001118, Stub::Unported, "__sread"),
    Reg::At(0x40001150, Stub::Unported, "__swrite"),
    Reg::At(0x40001184, Stub::Unported, "__sseek"),
    Reg::At(0x400011b8, Stub::Unported, "__sclose"),
    Reg::At(0x40001fec, Stub::Unported, "_fclose_r"),
    Reg::At(0x400020ac, Stub::Unported, "fclose"),
    Reg::At(0x40001e08, Stub::VoidUnregistered, "__sfp_lock_acquire"),
    Reg::At(0x40001e14, Stub::VoidUnregistered, "__sfp_lock_release"),
    Reg::At(0x40001e20, Stub::VoidUnregistered, "__sinit_lock_acquire"),
    Reg::At(0x40001e2c, Stub::VoidUnregistered, "__sinit_lock_release"),
    Reg::At(0x40001fbc, Stub::Unported, "_getenv_r"),
    Reg::At(0x400591e0, Stub::Unported, "__sflush_r"),
    Reg::At(0x40059320, Stub::Unported, "_fflush_r"),
    Reg::At(0x40002590, Stub::Adddf3, "__adddf3"),
    Reg::At(0x400026e4, Stub::Subdf3, "__subdf3"),
    Reg::At(0x4006358c, Stub::Muldf3, "__muldf3"),
    Reg::At(0x40002954, Stub::Divdf3, "__divdf3"),
    Reg::At(0x4000c938, Stub::Floatunsidf, "__floatunsidf"),
    Reg::At(0x4000c944, Stub::Floatsidf, "__floatsidf"),
    Reg::At(0x4000c978, Stub::Floatundidf, "__floatundidf"),
    Reg::At(0x4000c988, Stub::Floatdidf, "__floatdidf"),
    Reg::At(0x4000c8b0, Stub::Floatundisf, "__floatundisf"),
    Reg::At(0x4000c8c0, Stub::Floatdisf, "__floatdisf"),
    Reg::At(0x40002ac4, Stub::Fixdfdi, "__fixdfdi"),
    Reg::At(0x40002a78, Stub::Fixdfsi, "__fixdfsi"),
    Reg::At(0x40002b30, Stub::Fixunsdfsi, "__fixunsdfsi"),
    Reg::At(0x40002b90, Stub::Truncdfsf2, "__truncdfsf2"),
    Reg::At(0x40002c34, Stub::Extendsfdf2, "__extendsfdf2"),
    Reg::At(0x400636a8, Stub::Cmpdf, "__nedf2"),
    Reg::At(0x400636dc, Stub::Cmpdf, "__gtdf2"),
    Reg::At(0x40063704, Stub::Cmpdf, "__ledf2"),
    Reg::At(0x40063768, Stub::Cmpdf, "__gedf2"),
    Reg::At(0x40063790, Stub::Cmpdf, "__ltdf2"),
    Reg::At(0x400637f4, Stub::Unorddf2, "__unorddf2"),
    Reg::At(0x40064ae0, Stub::Bswapsi2, "__bswapsi2"),
    Reg::At(0x4000c818, Stub::Ashldi3, "__ashldi3"),
    Reg::At(0x4000c830, Stub::Ashrdi3, "__ashrdi3"),
    Reg::At(0x4000c84c, Stub::Lshrdi3, "__lshrdi3"),
    Reg::At(0x4005cfec, Stub::Crc32Le, "esp_rom_crc32_le"),
    Reg::At(0x4005d144, Stub::Crc8, "esp_crc8"),
    Reg::At(0x4005ef30, Stub::Unported, "tinfl_decompress"),
    Reg::At(0x40062bc8, Stub::Unregistered, "spi_flash_clk_cfg"),
    Reg::At(
        0x40062a6c,
        Stub::VoidUnregistered,
        "esp_rom_spiflash_attach",
    ),
    Reg::At(0x40008264, Stub::SoftwareResetCpu, "software_reset_cpu"),
    Reg::At(0x40009b24, Stub::VoidUnregistered, "gpio_output_set"),
    Reg::At(0x40009b5c, Stub::VoidUnregistered, "gpio_output_set_high"),
    Reg::At(0x40008208, Stub::VoidUnregistered, "set_rtc_memory_crc"),
    Reg::At(0x4000bfdc, Stub::XtosSetIntlevel, "_xtos_set_intlevel"),
    Reg::At(0x400092d0, Stub::Unregistered, "uart_rx_one_char"),
    Reg::At(0x4000c728, Stub::VoidUnregistered, "__dummy_lock"),
    Reg::At(0x4000c730, Stub::Unregistered, "__dummy_lock_try"),
    Reg::At(0x4005da7c, Stub::Md5Init, "esp_rom_md5_init"),
    Reg::At(0x4005da9c, Stub::Md5Update, "esp_rom_md5_update"),
    Reg::At(0x4005db1c, Stub::Md5Final, "esp_rom_md5_final"),
    Reg::At(0x40001778, Stub::VoidUnregistered, "close"),
    Reg::At(0x4000178c, Stub::RomOpen, "open"),
    Reg::At(0x400017dc, Stub::Unregistered, "read"),
    Reg::At(0x4000181c, Stub::Unregistered, "write"),
];

#[derive(Clone, Copy, Debug)]
pub struct Hook {
    pub stub: Stub,
    pub name: &'static str,
}

/// The PC hooks of one machine, shared by both cores.
pub struct RomStubs {
    hooks: crate::hash::FastMap<u32, Hook>,
    /// A bit per hashed PC with a hook: `may_hook` checks it before the map.
    hook_filter: Vec<u64>,
    /// Registration order, for comparison with flexe's table.
    pub registered: Vec<(u32, &'static str)>,
    /// The internal analog-I2C register bank (APLL, BBPLL, ...).
    pub analog_i2c: Box<[[u8; 256]; 256]>,
    /// The APLL output the analog registers configure, in Hz (0: off).
    pub apll_hz: u32,
    pub cpu_freq_mhz: u32,
    pub app_cpu_boot_addr: u32,
    /// Text the ROM printf produced.
    pub output: Vec<u8>,
    pub unregistered_calls: u64,
    /// Guest calls in progress (they nest: a callee may call the ROM).
    guest_call_depth: u32,
}

impl RomStubs {
    /// The ROM table, then the hooks found by scanning the loaded firmware.
    pub fn new(bus: &mut Bus) -> RomStubs {
        let mut stubs = RomStubs {
            hooks: Default::default(),
            hook_filter: vec![0; HOOK_FILTER_BITS / 64],
            registered: Vec::new(),
            analog_i2c: Box::new([[0; 256]; 256]),
            apll_hz: 0,
            cpu_freq_mhz: 160,
            app_cpu_boot_addr: 0,
            output: Vec::new(),
            unregistered_calls: 0,
            guest_call_depth: 0,
        };

        for reg in ROM_TABLE {
            match *reg {
                Reg::At(addr, stub, name) => stubs.register(addr, stub, name),
                Reg::PhyTable => {
                    for &addr in rom::ESP32_REV0_PHY_ROMFUNCS.iter().filter(|&&a| a != 0) {
                        stubs.register(addr, Stub::Unregistered, "virtual_phy_romfunc");
                    }
                    stubs.register(
                        VIRTUAL_PHY_NOOP_FN,
                        Stub::Unregistered,
                        "virtual_phy_operation",
                    );
                }
            }
        }

        firmware::register_firmware_hooks(&mut stubs, bus);
        stubs
    }

    pub fn register(&mut self, addr: u32, stub: Stub, name: &'static str) {
        self.hooks.insert(addr, Hook { stub, name });
        let bit = hook_filter_bit(addr);
        self.hook_filter[bit / 64] |= 1 << (bit % 64);
        self.registered.push((addr, name));
    }

    /// The hook flexe would run at `pc`, if any: a registered one, or the
    /// unregistered fallback anywhere in the ROM.
    pub fn hook_at(&self, pc: u32) -> Option<Hook> {
        match self.hooks.get(&pc) {
            Some(&hook) => Some(hook),
            None if (ROM_BASE..ROM_END).contains(&pc) => Some(Hook {
                stub: Stub::Unregistered,
                name: "UNREGISTERED",
            }),
            None => None,
        }
    }

    /// Run `stub`. Returns flexe's hook result: 1 for a plain stub, the
    /// instruction span (or 0 to decline) for a conditional one.
    pub fn run(&mut self, stub: Stub, cpu: &mut Cpu, bus: &mut Bus) -> i32 {
        match stub {
            Stub::WindowVector {
                registers,
                underflow,
            } => {
                let insns = if registers == 4 { 5 } else { registers + 2 };
                // A trace of flexe's has its dispatches, which stop for
                // every event pass.
                let fits = if bus.dispatch_observer.is_some() {
                    span_safe(cpu, insns)
                } else {
                    firmware::exact_span_safe(cpu, insns)
                };
                if !cpu.breakpoints.is_empty()
                    || !fits
                    || !interp::fast_window_vector(cpu, bus, registers, underflow)
                {
                    return 0;
                }
                firmware::charge(cpu, insns);
                insns as i32
            }
            Stub::NewlibMemcmp => firmware::newlib_memcmp(cpu, bus),
            Stub::Watchpoint => firmware::set_watchpoint(cpu, bus),
            Stub::LactGetTime {
                reader,
                config,
                group,
            } => firmware::lact_get_time(cpu, bus, reader, config, group),
            Stub::Unported => panic!("ROM stub at {:#010x} is not ported", cpu.pc),
            _ => {
                self.run_plain(stub, cpu, bus);
                1
            }
        }
    }

    fn run_plain(&mut self, stub: Stub, cpu: &mut Cpu, bus: &mut Bus) {
        match stub {
            Stub::Unregistered => ret(cpu, 0),
            Stub::IntrMatrixSet => {
                let core = arg(cpu, bus, 0);
                let source = arg(cpu, bus, 1);
                let cpu_int = arg(cpu, bus, 2);
                if core <= 1 && cpu_int < 32 {
                    bus.periph.intr_matrix_set(core as usize, cpu_int, source);
                }
                ret_void(cpu);
            }
            Stub::RtcGetResetReason => ret(cpu, bus.periph.rtc.reset_cause),
            Stub::MmuInit => {
                let core = arg(cpu, bus, 0);
                if core <= 1 {
                    let table = target::FLASH_MMU_TABLE_BASE[core as usize];
                    for e in 0..target::FLASH_MMU_ENTRY_COUNT {
                        bus.write32(table + e * 4, target::FLASH_MMU_INVALID_ENTRY);
                    }
                }
                ret_void(cpu);
            }
            Stub::RomOpen => {
                let result = self.rom_open(cpu, bus);
                ret(cpu, result);
            }
            Stub::RomStrdup => {
                let result = self.rom_strdup(cpu, bus);
                ret(cpu, result);
            }
            Stub::Memcpy
            | Stub::Memmove
            | Stub::Memset
            | Stub::Bzero
            | Stub::Memchr
            | Stub::Strlen
            | Stub::Strcmp
            | Stub::Strncmp
            | Stub::Strcpy
            | Stub::Strncpy
            | Stub::Strlcpy
            | Stub::Strlcat
            | Stub::Strcat
            | Stub::Strchr
            | Stub::Strrchr
            | Stub::Strspn
            | Stub::Strcspn
            | Stub::Roundup2
            | Stub::AsciiWctomb
            | Stub::Div
            | Stub::Utoa
            | Stub::Itoa => libc::run(stub, cpu, bus),
            Stub::CacheFlashMmuSet => {
                let result = cache_flash_mmu_set(cpu, bus);
                ret(cpu, result);
            }
            Stub::CacheSramMmuSet => {
                let result = cache_sram_mmu_set(cpu, bus);
                ret(cpu, result);
            }
            Stub::VoidUnregistered
            | Stub::CacheReadEnable
            | Stub::CacheReadDisable
            | Stub::CacheFlush
            | Stub::EtsInstallUartPrintf => ret_void(cpu),
            Stub::EtsEfuseGetSpiconfig => ret(cpu, 0),
            Stub::EtsGetDetectedXtalFreq => ret(cpu, 40_000_000),
            Stub::EtsGetCpuFrequency => ret(cpu, self.cpu_freq_mhz),
            Stub::EtsUpdateCpuFrequency => {
                let freq = arg(cpu, bus, 0);
                self.cpu_freq_mhz = freq;
                bus.write32(rom::G_TICKS_PER_US_PRO, freq);
                ret_void(cpu);
            }
            Stub::EtsSetAppcpuBootAddr => {
                // Without ELF symbols flexe knows no s_cpu_up flag to set.
                self.app_cpu_boot_addr = arg(cpu, bus, 0);
                ret_void(cpu);
            }
            Stub::SoftwareReset => software_reset(cpu, bus, rtc::SW_SYS_RST),
            Stub::SoftwareResetCpu => {
                let mask = if arg(cpu, bus, 0) == 0 {
                    rtc::SW_PROCPU_RST
                } else {
                    rtc::SW_APPCPU_RST
                };
                software_reset(cpu, bus, mask);
            }
            Stub::EtsPrintf => {
                let before = self.output.len();
                let written = self.printf(cpu, bus);
                debug_assert!(self.output.len() >= before);
                ret(cpu, written);
            }
            Stub::EtsDelayUs => {
                let us = arg(cpu, bus, 0);
                cpu.virtual_time_us += us as u64;
                let cycles = us as u64 * cpu_freq_mhz(bus) as u64;
                interp::advance_idle_cycles(cpu, bus, cycles);
                ret_void(cpu);
            }
            Stub::Memcmp => {
                let (a, b, n) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
                let mut result = 0;
                for i in 0..n {
                    let x = bus.read8(a.wrapping_add(i));
                    let y = bus.read8(b.wrapping_add(i));
                    if x != y {
                        result = (x as i32 - y as i32) as u32;
                        break;
                    }
                }
                ret(cpu, result);
            }
            Stub::RomI2cRead => {
                let v = self.analog_i2c[arg(cpu, bus, 0) as u8 as usize]
                    [arg(cpu, bus, 2) as u8 as usize];
                ret(cpu, v as u32);
            }
            Stub::RomI2cReadMask => {
                let (msb, lsb) = (arg(cpu, bus, 3), arg(cpu, bus, 4));
                let mask = analog_i2c_mask(msb, lsb);
                let v = self.analog_i2c[arg(cpu, bus, 0) as u8 as usize]
                    [arg(cpu, bus, 2) as u8 as usize];
                ret(
                    cpu,
                    if mask != 0 {
                        (v & mask) as u32 >> lsb
                    } else {
                        0
                    },
                );
            }
            Stub::RomI2cWrite => {
                let (block, reg, value) = (
                    arg(cpu, bus, 0) as u8,
                    arg(cpu, bus, 2) as u8,
                    arg(cpu, bus, 3) as u8,
                );
                self.analog_i2c_write(bus, block, reg, value);
                ret_void(cpu);
            }
            Stub::RomI2cWriteMask => {
                let (block, reg) = (arg(cpu, bus, 0) as u8, arg(cpu, bus, 2) as u8);
                let (msb, lsb) = (arg(cpu, bus, 3), arg(cpu, bus, 4));
                let mask = analog_i2c_mask(msb, lsb);
                if mask != 0 {
                    let old = self.analog_i2c[block as usize][reg as usize];
                    let value = (old & !mask) | ((arg(cpu, bus, 5) << lsb) as u8 & mask);
                    self.analog_i2c_write(bus, block, reg, value);
                }
                ret_void(cpu);
            }
            Stub::GpioMatrixIn => {
                let (gpio, signal, invert) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
                if signal < 256 {
                    let value = (gpio & 0x3F) | ((invert & 1) << 6) | (1 << 7);
                    bus.write32(0x3FF4_4130 + signal * 4, value);
                }
                ret_void(cpu);
            }
            Stub::GpioMatrixOut => {
                let (gpio, signal) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
                let (out_invert, oen_invert) = (arg(cpu, bus, 2), arg(cpu, bus, 3));
                if gpio < 40 {
                    let value =
                        (signal & 0x1FF) | ((out_invert & 1) << 9) | ((oen_invert & 1) << 11);
                    bus.write32(0x3FF4_4530 + gpio * 4, value);
                }
                ret_void(cpu);
            }
            Stub::XtosSetIntlevel => {
                let old = cpu.ps;
                let level = arg(cpu, bus, 0);
                cpu.ps = (cpu.ps & !0xF) | (level & 0xF);
                cpu.request_irq_check();
                ret(cpu, old);
            }
            Stub::Crc32Le => {
                let crc = arg(cpu, bus, 0);
                let (buf, len) = (arg(cpu, bus, 1), arg(cpu, bus, 2));
                let data: Vec<u8> = (0..len).map(|i| bus.read8(buf.wrapping_add(i))).collect();
                ret(cpu, crate::loader::crc32_le(crc, &data));
            }
            Stub::Crc8 => {
                let (buf, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
                let mut crc = 0u8;
                for i in 0..len {
                    crc ^= bus.read8(buf.wrapping_add(i));
                    for _ in 0..8 {
                        crc = if crc & 0x80 != 0 {
                            (crc << 1) ^ 0x07
                        } else {
                            crc << 1
                        };
                    }
                }
                ret(cpu, crc as u32);
            }
            Stub::Md5Init => {
                let ctx = arg(cpu, bus, 0);
                for (i, v) in [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476]
                    .into_iter()
                    .enumerate()
                {
                    bus.write32(ctx + MD5_STATE + i as u32 * 4, v);
                }
                bus.write32(ctx + MD5_BITS, 0);
                bus.write32(ctx + MD5_BITS + 4, 0);
                for i in 0..64 {
                    bus.write8(ctx + MD5_IN + i, 0);
                }
                ret_void(cpu);
            }
            Stub::Md5Update => {
                let (ctx, data, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
                md5_update(bus, ctx, data, len);
                ret_void(cpu);
            }
            Stub::Md5Final => {
                let (digest, ctx) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
                md5_final(bus, digest, ctx);
                ret_void(cpu);
            }
            _ => libgcc::run(stub, cpu, bus),
        }
    }

    fn analog_i2c_write(&mut self, bus: &mut Bus, block: u8, reg: u8, value: u8) {
        let (block, reg) = (block as usize, reg as usize);
        let old = self.analog_i2c[block][reg];
        if block == 0x6D && reg == 3 {
            return; // the calibration result is read-only
        }
        self.analog_i2c[block][reg] = value;

        if block == 0x6D && reg == 0 {
            // CAL_RSTB low resets; CAL_START high starts a calibration.
            if value & 0x10 == 0 || value & 0x20 != 0 {
                self.analog_i2c[block][3] &= !0x80;
            } else if old & 0x20 != 0 {
                self.analog_i2c[block][3] |= 0x80;
            }
        }

        if block == 0x6D {
            let apll = &self.analog_i2c[block];
            let coeff =
                ((4 + (apll[7] & 0x3F) as u64) << 16) | ((apll[8] as u64) << 8) | apll[9] as u64;
            let divider = ((apll[4] & 0x1F) as u64 + 2) * 2 * 65536;
            self.apll_hz = if apll[3] & 0x80 != 0 {
                (40_000_000 * coeff / divider) as u32
            } else {
                0
            };
            bus.periph.set_apll_frequency(&bus.mem, self.apll_hz);
        }
    }

    /// flexe's `mini_printf`: returns the number of characters produced
    /// (each also goes to the UART0 FIFO).
    fn printf(&mut self, cpu: &Cpu, bus: &mut Bus) -> u32 {
        let mut out = Vec::new();
        let mut fmt = arg(cpu, bus, 0);
        let mut argn = 1;
        let mut next = |bus: &mut Bus| {
            let c = bus.read8(fmt);
            fmt = fmt.wrapping_add(1);
            c
        };

        'outer: loop {
            let mut ch = next(bus);
            if ch == 0 {
                break;
            }
            if ch != b'%' {
                out.push(ch);
                continue;
            }

            ch = next(bus);
            if ch == 0 {
                break;
            }
            if ch == b'%' {
                out.push(b'%');
                continue;
            }

            let mut pad = b' ';
            let mut left = false;
            if ch == b'-' {
                left = true;
                ch = next(bus);
                if ch == 0 {
                    break;
                }
            }
            if ch == b'0' && !left {
                pad = b'0';
                ch = next(bus);
                if ch == 0 {
                    break;
                }
            }

            let mut width = 0usize;
            while ch.is_ascii_digit() {
                width = width * 10 + (ch - b'0') as usize;
                ch = next(bus);
                if ch == 0 {
                    break 'outer;
                }
            }
            if ch == b'.' {
                ch = next(bus);
                while ch.is_ascii_digit() {
                    ch = next(bus);
                }
                if ch == 0 {
                    break;
                }
            }

            let mut long_long = false;
            if ch == b'l' {
                ch = next(bus);
                if ch == 0 {
                    break;
                }
                if ch == b'l' {
                    long_long = true;
                    ch = next(bus);
                    if ch == 0 {
                        break;
                    }
                }
            } else if ch == b'h' {
                ch = next(bus);
                if ch == 0 {
                    break;
                }
                if ch == b'h' {
                    ch = next(bus);
                    if ch == 0 {
                        break;
                    }
                }
            } else if ch == b'z' {
                ch = next(bus);
                if ch == 0 {
                    break;
                }
            }

            let (val, val64) = if long_long {
                if argn % 2 != 0 {
                    argn += 1;
                }
                let lo = arg(cpu, bus, argn);
                let hi = arg(cpu, bus, argn + 1);
                argn += 2;
                let v = ((hi as u64) << 32) | lo as u64;
                (v as u32, v)
            } else {
                let v = arg(cpu, bus, argn);
                argn += 1;
                (v, v as u64)
            };

            let digits = |mut v: u64, radix: u64, upper: bool| {
                let set: &[u8] = if upper {
                    b"0123456789ABCDEF"
                } else {
                    b"0123456789abcdef"
                };
                let mut d = Vec::new();
                loop {
                    d.push(set[(v % radix) as usize]);
                    v /= radix;
                    if v == 0 {
                        break;
                    }
                }
                d.reverse();
                d
            };
            let pad_out = |out: &mut Vec<u8>, body: &[u8], width: usize| {
                if !left {
                    out.extend(std::iter::repeat_n(pad, width.saturating_sub(body.len())));
                }
                out.extend_from_slice(body);
                if left {
                    out.extend(std::iter::repeat_n(b' ', width.saturating_sub(body.len())));
                }
            };

            match ch {
                b'd' | b'i' => {
                    let (neg, magnitude) = if long_long {
                        let v = val64 as i64;
                        (v < 0, v.unsigned_abs())
                    } else {
                        let v = val as i32;
                        (v < 0, v.unsigned_abs() as u64)
                    };
                    let d = digits(magnitude, 10, false);
                    let total = d.len() + neg as usize;
                    if !left {
                        out.extend(std::iter::repeat_n(pad, width.saturating_sub(total)));
                    }
                    if neg {
                        out.push(b'-');
                    }
                    out.extend_from_slice(&d);
                    if left {
                        out.extend(std::iter::repeat_n(b' ', width.saturating_sub(total)));
                    }
                }
                b'u' => pad_out(
                    &mut out,
                    &digits(if long_long { val64 } else { val as u64 }, 10, false),
                    width,
                ),
                b'x' | b'X' | b'p' => {
                    let v = if long_long { val64 } else { val as u64 };
                    pad_out(&mut out, &digits(v, 16, ch == b'X'), width);
                }
                b's' => {
                    let mut s = Vec::new();
                    let mut p = val;
                    loop {
                        let c = bus.read8(p);
                        if c == 0 {
                            break;
                        }
                        s.push(c);
                        p = p.wrapping_add(1);
                    }
                    // Padding is always spaces here, as in flexe.
                    if !left {
                        out.extend(std::iter::repeat_n(b' ', width.saturating_sub(s.len())));
                    }
                    out.extend_from_slice(&s);
                    if left {
                        out.extend(std::iter::repeat_n(b' ', width.saturating_sub(s.len())));
                    }
                }
                b'c' => out.push(val as u8),
                _ => {
                    out.push(b'%');
                    out.push(ch);
                }
            }
        }

        let before = self.output.len();
        for &c in &out {
            if self.output.len() < OUTPUT_LIMIT {
                self.output.push(c);
            }
            bus.write32(UART0_FIFO, c as u32);
        }
        (self.output.len() - before) as u32
    }
}

impl PcHook for RomStubs {
    #[inline]
    fn may_hook(&self, pc: u32) -> bool {
        let bit = hook_filter_bit(pc);
        (ROM_BASE..ROM_END).contains(&pc)
            || (self.hook_filter[bit / 64] & (1 << (bit % 64)) != 0 && self.hooks.contains_key(&pc))
    }

    fn call(&mut self, cpu: &mut Cpu, bus: &mut Bus, pc: u32) -> i32 {
        let Some(hook) = self.hook_at(pc) else {
            return 0;
        };
        if hook.name == "UNREGISTERED" {
            self.unregistered_calls += 1;
        }
        self.run(hook.stub, cpu, bus)
    }

    fn window_vector(&self, pc: u32) -> bool {
        matches!(
            self.hooks.get(&pc),
            Some(Hook {
                stub: Stub::WindowVector { .. },
                ..
            })
        )
    }

    fn native(&self, pc: u32) -> Option<crate::interp::NativeStub> {
        match self.hook_at(pc)?.stub {
            Stub::XtosSetIntlevel => Some(crate::interp::NativeStub::SetIntlevel),
            _ => None,
        }
    }
}

const HOOK_FILTER_BITS: usize = 1 << 16;

#[inline(always)]
fn hook_filter_bit(pc: u32) -> usize {
    ((pc ^ (pc >> 16)) as usize) & (HOOK_FILTER_BITS - 1)
}

/// The CPU clock flexe's stubs use: `g_ticks_per_us_pro` when plausible.
pub fn cpu_freq_mhz(bus: &Bus) -> u32 {
    let mhz = bus.mem.ram_read32(rom::G_TICKS_PER_US_PRO).unwrap_or(0);
    if (10..=240).contains(&mhz) { mhz } else { 160 }
}

fn analog_i2c_mask(msb: u32, lsb: u32) -> u8 {
    if msb > 7 || lsb > msb {
        return 0;
    }
    (((1u32 << (msb - lsb + 1)) - 1) << lsb) as u8
}

// ===== ROM syscalls (flexe `rom_syscall_*`) =====

/// Where the ROM finds ESP-IDF's syscall table for each core.
const ROM_SYSCALL_TABLE_APP_PTR: u32 = 0x3FFA_E020;
const ROM_SYSCALL_TABLE_PRO_PTR: u32 = 0x3FFA_E024;
const ROM_SYSCALL_GETREENT_OFF: u32 = 0x00;
const ROM_SYSCALL_MALLOC_R_OFF: u32 = 0x04;
const ROM_SYSCALL_FREE_R_OFF: u32 = 0x08;
const ROM_SYSCALL_OPEN_R_OFF: u32 = 0x50;
const ROM_SYSCALL_CALL_LIMIT: u32 = 2_000_000;
/// The longest string strdup will scan for its NUL.
const ROM_STRING_SCAN_LIMIT: u32 = 16 << 20;

/// Whether `size` bytes from `addr` are all mapped memory.
fn range_mapped(bus: &Bus, addr: u32, size: u32) -> bool {
    if addr == 0 || size == 0 || addr > u32::MAX - (size - 1) {
        return false;
    }
    let last = (addr + size - 1) & !0xFFF;
    (addr & !0xFFF..=last)
        .step_by(0x1000)
        .all(|page| bus.mem.is_mapped(page))
}

fn rom_syscall_target_valid(target: u32) -> bool {
    (0x4007_0000..0x400A_0000).contains(&target) || (0x400C_0000..0x4040_0000).contains(&target)
}

/// This core's syscall table, if the firmware has installed one.
fn rom_syscall_table(cpu: &Cpu, bus: &mut Bus) -> Option<u32> {
    let ptr = if cpu.core_id == 1 {
        ROM_SYSCALL_TABLE_APP_PTR
    } else {
        ROM_SYSCALL_TABLE_PRO_PTR
    };
    let table = bus.read32(ptr);
    (0x3FF8_0000..0x4000_0000).contains(&table).then_some(table)
}

impl RomStubs {
    /// The table's function at `offset`, if it lies in firmware code.
    fn rom_syscall(&self, cpu: &Cpu, bus: &mut Bus, offset: u32) -> Option<u32> {
        let table = rom_syscall_table(cpu, bus)?;
        let target = bus.read32(table + offset);
        rom_syscall_target_valid(target).then_some(target)
    }

    /// The calling task's newlib reent, from the table's `__getreent`.
    fn rom_getreent(&mut self, cpu: &mut Cpu, bus: &mut Bus) -> Option<u32> {
        let getreent = self.rom_syscall(cpu, bus, ROM_SYSCALL_GETREENT_OFF)?;
        self.guest_call8(cpu, bus, getreent, &[], ROM_SYSCALL_CALL_LIMIT)
    }

    /// open(path, flags, mode): `_open_r` with the caller's reent.
    fn rom_open(&mut self, cpu: &mut Cpu, bus: &mut Bus) -> u32 {
        let args = [arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2)];
        let Some(open_r) = self.rom_syscall(cpu, bus, ROM_SYSCALL_OPEN_R_OFF) else {
            return u32::MAX;
        };
        if self
            .rom_syscall(cpu, bus, ROM_SYSCALL_GETREENT_OFF)
            .is_none()
        {
            return u32::MAX;
        }
        let Some(reent) = self.rom_getreent(cpu, bus) else {
            return u32::MAX;
        };

        let call_args = [reent, args[0], args[1], args[2]];
        self.guest_call8(cpu, bus, open_r, &call_args, ROM_SYSCALL_CALL_LIMIT)
            .unwrap_or(u32::MAX)
    }

    /// strdup(s): a copy in memory from the table's `_malloc_r`.
    fn rom_strdup(&mut self, cpu: &mut Cpu, bus: &mut Bus) -> u32 {
        let src = arg(cpu, bus, 0);
        if src == 0 || rom_syscall_table(cpu, bus).is_none() {
            return 0;
        }

        // The whole string, NUL included, must be mapped.
        let mut len = 0;
        loop {
            if len == ROM_STRING_SCAN_LIMIT || src > u32::MAX - len || !bus.mem.is_mapped(src + len)
            {
                return 0;
            }
            if bus.read8(src + len) == 0 {
                break;
            }
            len += 1;
        }

        let Some(malloc_r) = self.rom_syscall(cpu, bus, ROM_SYSCALL_MALLOC_R_OFF) else {
            return 0;
        };
        if self
            .rom_syscall(cpu, bus, ROM_SYSCALL_GETREENT_OFF)
            .is_none()
        {
            return 0;
        }
        let Some(reent) = self.rom_getreent(cpu, bus) else {
            return 0;
        };
        let Some(dst) = self.guest_call8(
            cpu,
            bus,
            malloc_r,
            &[reent, len + 1],
            ROM_SYSCALL_CALL_LIMIT,
        ) else {
            return 0;
        };

        if !range_mapped(bus, dst, len + 1) {
            if dst != 0
                && let Some(free_r) = self.rom_syscall(cpu, bus, ROM_SYSCALL_FREE_R_OFF)
            {
                self.guest_call8(cpu, bus, free_r, &[reent, dst], ROM_SYSCALL_CALL_LIMIT);
            }
            return 0;
        }
        for i in 0..=len {
            let b = bus.read8(src + i);
            bus.write8(dst + i, b);
        }
        dst
    }
}

// ===== Cache MMU (flexe `stub_cache_*_mmu_set`) =====

/// First flash MMU entry for `num` 64 KiB pages at `vaddr`, or the ROM's
/// error code: 4 when the pages overrun their region, 5 outside any.
fn cache_flash_mmu_vaddr_entry(vaddr: u32, num: u32) -> Result<u32, u32> {
    const REGIONS: [(u32, u32, u32); 4] = [
        (0x3F40_0000, 0x3F80_0000, 0),   // DROM0
        (0x400D_0000, 0x4040_0000, 64),  // IRAM0
        (0x4040_0000, 0x4080_0000, 128), // IRAM1
        (0x4080_0000, 0x40C0_0000, 192), // IROM0
    ];

    let end = vaddr as u64 + num as u64 * 0x10000;
    for (low, high, entry_base) in REGIONS {
        if vaddr < low || vaddr >= high {
            continue;
        }
        if end > high as u64 {
            return Err(4);
        }
        return Ok(entry_base + ((vaddr & 0x3F_FFFF) >> 16));
    }
    Err(5)
}

/// cache_flash_mmu_set(cpu_no, pid, vaddr, paddr, psize, num): byte
/// addresses, psize in KiB, each entry a whole 64 KiB page.
fn cache_flash_mmu_set(cpu: &Cpu, bus: &mut Bus) -> u32 {
    let core = arg(cpu, bus, 0);
    let pid = arg(cpu, bus, 1);
    let vaddr = arg(cpu, bus, 2);
    let paddr = arg(cpu, bus, 3);
    let psize = arg(cpu, bus, 4);
    let num = arg(cpu, bus, 5);

    if (vaddr | paddr) & 0xFFFF != 0 {
        return 1;
    }
    if psize != 64 {
        return 3;
    }
    if core > 1 || pid > 1 {
        return 2;
    }

    let entry = match cache_flash_mmu_vaddr_entry(vaddr, num) {
        Ok(entry) => entry,
        Err(code) => return code,
    };
    if paddr as u64 + num as u64 * 0x10000 > 0x100_0000 {
        return 4;
    }

    let table = target::FLASH_MMU_TABLE_BASE[core as usize];
    let physical_page = paddr >> 16;
    for i in 0..num {
        bus.write32(table + (entry + i) * 4, physical_page + i);
    }
    0
}

/// cache_sram_mmu_set(cpu_no, pid, vaddr, paddr, psize, num): map external
/// RAM in 4, 8, 16 or 32 KiB pages.
fn cache_sram_mmu_set(cpu: &Cpu, bus: &mut Bus) -> u32 {
    let core = arg(cpu, bus, 0);
    let pid = arg(cpu, bus, 1);
    let vaddr = arg(cpu, bus, 2);
    let paddr = arg(cpu, bus, 3);
    let psize = arg(cpu, bus, 4);
    let num = arg(cpu, bus, 5);

    if !matches!(psize, 4 | 8 | 16 | 32) {
        return 3;
    }
    let page_size = psize * 1024;
    if (vaddr | paddr) & (page_size - 1) != 0 {
        return 1;
    }
    if core > 1 || pid > 7 {
        return 2;
    }

    let map_size = page_size as u64 * num as u64;
    if num == 0 || map_size > u32::MAX as u64 {
        return 4;
    }
    let map_size = map_size as u32;
    let psram_size = bus.mem.backing_size(Backing::Psram);
    if paddr > psram_size || map_size > psram_size - paddr {
        return 4;
    }

    let vend = vaddr as u64 + map_size as u64;
    let in_psram = target::MEMORY_REGIONS
        .iter()
        .any(|r| r.backing == Backing::Psram && vaddr >= r.start && vend <= r.end as u64);
    if !in_psram {
        return 5;
    }
    if bus
        .mem
        .map_backing_range(vaddr, Backing::Psram, paddr, map_size)
        .is_err()
    {
        return 4;
    }
    0
}

/// The ROM's `software_reset` and `software_reset_cpu`: set `mask` in
/// RTC_CNTL_OPTIONS0, as `esp_restart` itself would. A reboot stops the
/// caller, which on hardware never runs past the write, and the session
/// resets after the batch; anything else (the APP CPU's reset) returns.
fn software_reset(cpu: &mut Cpu, bus: &mut Bus, mask: u32) {
    let options = bus.read32(rtc::OPTIONS0_REG);
    bus.write32(rtc::OPTIONS0_REG, options | mask);

    if bus.periph.rtc.reset_requested {
        cpu.running = false;
    } else {
        ret_void(cpu);
    }
}

// ===== Calling convention (flexe `rom_arg` / `rom_return*`) =====

/// Argument `n` of a call into a stub: the caller's outgoing registers, or
/// its stack beyond them.
pub fn arg(cpu: &Cpu, bus: &mut Bus, n: u32) -> u32 {
    let reg = ps::callinc(cpu.ps) * 4 + 2 + n;
    if reg < 16 {
        return cpu.a(reg);
    }
    bus.read32(cpu.a(1).wrapping_add((reg - 16) * 4))
}

fn return_to_caller(cpu: &mut Cpu) {
    let ci = ps::callinc(cpu.ps);
    let link = cpu.a(ci * 4);
    cpu.pc = 0x4000_0000 | (link & 0x3FFF_FFFF);
    if ci > 0 {
        cpu.ps &= !(3 << ps::CALLINC_SHIFT);
    }
}

pub fn ret(cpu: &mut Cpu, value: u32) {
    let ci = ps::callinc(cpu.ps);
    cpu.set_a(ci * 4 + 2, value);
    return_to_caller(cpu);
}

pub fn ret64(cpu: &mut Cpu, value: u64) {
    let ci = ps::callinc(cpu.ps);
    cpu.set_a(ci * 4 + 2, value as u32);
    cpu.set_a(ci * 4 + 3, (value >> 32) as u32);
    return_to_caller(cpu);
}

pub fn ret_void(cpu: &mut Cpu) {
    return_to_caller(cpu);
}

// ===== MD5 (the ROM's MD5Context layout) =====

fn md5_process(bus: &mut Bus, ctx: u32) {
    let mut state = [0u32; 4];
    for (i, s) in state.iter_mut().enumerate() {
        *s = bus.read32(ctx + MD5_STATE + i as u32 * 4);
    }
    let mut block = [0u32; 16];
    for (i, w) in block.iter_mut().enumerate() {
        *w = bus.read32(ctx + MD5_IN + i as u32 * 4);
    }

    md5_transform(&mut state, &block);
    for (i, s) in state.iter().enumerate() {
        bus.write32(ctx + MD5_STATE + i as u32 * 4, *s);
    }
}

/// The MD5 compression function (RFC 1321).
fn md5_transform(state: &mut [u32; 4], x: &[u32; 16]) {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];

    let [mut a, mut b, mut c, mut d] = *state;
    for (i, &shift) in S.iter().enumerate() {
        let (f, g) = match i / 16 {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let k = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
        let rotated = a
            .wrapping_add(f)
            .wrapping_add(k)
            .wrapping_add(x[g])
            .rotate_left(shift);
        a = d;
        d = c;
        c = b;
        b = b.wrapping_add(rotated);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

fn md5_update(bus: &mut Bus, ctx: u32, data: u32, mut len: u32) {
    let lo = bus.read32(ctx + MD5_BITS);
    let hi = bus.read32(ctx + MD5_BITS + 4);
    let mut used = (lo >> 3) & 0x3F;
    let bits = (((hi as u64) << 32) | lo as u64).wrapping_add((len as u64) << 3);
    bus.write32(ctx + MD5_BITS, bits as u32);
    bus.write32(ctx + MD5_BITS + 4, (bits >> 32) as u32);

    let mut off = 0;
    if used > 0 {
        let fill = (64 - used).min(len);
        for i in 0..fill {
            let b = bus.read8(data + i);
            bus.write8(ctx + MD5_IN + used + i, b);
        }
        used += fill;
        off += fill;
        len -= fill;
        if used == 64 {
            md5_process(bus, ctx);
        }
    }

    while len >= 64 {
        for i in 0..64 {
            let b = bus.read8(data + off + i);
            bus.write8(ctx + MD5_IN + i, b);
        }
        md5_process(bus, ctx);
        off += 64;
        len -= 64;
    }

    for i in 0..len {
        let b = bus.read8(data + off + i);
        bus.write8(ctx + MD5_IN + i, b);
    }
}

fn md5_final(bus: &mut Bus, digest: u32, ctx: u32) {
    let lo = bus.read32(ctx + MD5_BITS);
    let used = (lo >> 3) & 0x3F;

    bus.write8(ctx + MD5_IN + used, 0x80);
    for i in used + 1..64 {
        bus.write8(ctx + MD5_IN + i, 0);
    }
    if used >= 56 {
        md5_process(bus, ctx);
        for i in 0..56 {
            bus.write8(ctx + MD5_IN + i, 0);
        }
    }

    let hi = bus.read32(ctx + MD5_BITS + 4);
    bus.write32(ctx + MD5_IN + 56, lo);
    bus.write32(ctx + MD5_IN + 60, hi);
    md5_process(bus, ctx);

    for i in 0..4 {
        let v = bus.read32(ctx + MD5_STATE + i * 4);
        for (j, b) in v.to_le_bytes().into_iter().enumerate() {
            bus.write8(digest + i * 4 + j as u32, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::Memory;
    use crate::periph::Peripherals;
    use md5::{Digest, Md5};

    const CTX: u32 = 0x3FFB_0000;
    const DATA: u32 = 0x3FFB_1000;
    const DIGEST: u32 = 0x3FFB_0800;

    /// The ROM MD5 stubs, fed in uneven pieces, agree with the md-5 crate.
    #[test]
    fn md5_matches_reference() {
        let mut bus = Bus::new(Memory::new(4 << 20).unwrap(), Peripherals::new());
        for len in [0usize, 1, 55, 56, 63, 64, 65, 200, 1000] {
            let data: Vec<u8> = (0..len).map(|i| (i * 7 + len) as u8).collect();
            for (i, &b) in data.iter().enumerate() {
                bus.write8(DATA + i as u32, b);
            }

            for (i, v) in [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476]
                .into_iter()
                .enumerate()
            {
                bus.write32(CTX + MD5_STATE + i as u32 * 4, v);
            }
            bus.write32(CTX + MD5_BITS, 0);
            bus.write32(CTX + MD5_BITS + 4, 0);

            let mut done = 0;
            for piece in [3usize, 61, 64, 100].into_iter().cycle() {
                let n = piece.min(len - done);
                md5_update(&mut bus, CTX, DATA + done as u32, n as u32);
                done += n;
                if done == len {
                    break;
                }
            }
            md5_final(&mut bus, DIGEST, CTX);

            let ours: Vec<u8> = (0..16).map(|i| bus.read8(DIGEST + i)).collect();
            assert_eq!(ours, Md5::digest(&data).to_vec(), "length {len}");
        }
    }

    #[test]
    fn crc32_le_check_value() {
        // The standard CRC-32 check value; the inversions are internal.
        assert_eq!(crate::loader::crc32_le(0, b"123456789"), 0xCBF4_3926);
    }

    const STACK: u32 = 0x3FFC_0000;
    const RETURN_TO: u32 = 0x400D_1234;

    fn machine() -> (Cpu, Bus, RomStubs) {
        let mut bus = Bus::new(Memory::new(4 << 20).unwrap(), Peripherals::new());
        let stubs = RomStubs::new(&mut bus);
        (Cpu::new(), bus, stubs)
    }

    /// Call the ROM function at `addr` as CALL8 would, and return its a2
    /// and a3 as the caller sees them.
    fn call(m: &mut (Cpu, Bus, RomStubs), addr: u32, args: &[u32]) -> (u32, u32) {
        enter(m, addr, args);

        let cpu = &m.0;
        assert_eq!(cpu.pc, RETURN_TO);
        (cpu.a(10), cpu.a(11))
    }

    /// Enter the ROM function at `addr` with `args`, as CALL8 would, without
    /// expecting it to return.
    fn enter(m: &mut (Cpu, Bus, RomStubs), addr: u32, args: &[u32]) {
        let (cpu, bus, stubs) = m;
        cpu.windowbase = 0;
        cpu.windowstart = 1;
        cpu.ps = ps::WOE | (2 << ps::CALLINC_SHIFT);
        cpu.set_a(1, STACK);
        cpu.set_a(8, (2 << 30) | (RETURN_TO & 0x3FFF_FFFF));
        for (i, &a) in args.iter().enumerate() {
            cpu.set_a(10 + i as u32, a);
        }
        cpu.pc = addr;
        cpu.pc_written = true;
        cpu.running = true;

        assert_ne!(stubs.call(cpu, bus, addr), 0, "no stub at {addr:#x}");
    }

    /// `software_reset` asks for a reset of the digital system, as
    /// `esp_restart` does, and the caller goes no further.
    #[test]
    fn software_reset_requests_a_system_reset() {
        let mut m = machine();
        enter(&mut m, 0x4000824c, &[]);

        let rtc = &m.1.periph.rtc;
        assert!(rtc.reset_requested);
        assert_eq!(rtc.requested_reset_cause, crate::periph::rtc::RESET_SW_SYS);
        assert!(!m.0.running);
    }

    /// `software_reset_cpu(0)` resets the PRO CPU; `software_reset_cpu(1)`
    /// touches only the APP CPU, so the caller carries on.
    #[test]
    fn software_reset_cpu_resets_the_cpu_named() {
        let mut m = machine();
        enter(&mut m, 0x40008264, &[0]);

        let rtc = &m.1.periph.rtc;
        assert!(rtc.reset_requested);
        assert_eq!(rtc.requested_reset_cause, crate::periph::rtc::RESET_SW_CPU);
        assert!(!m.0.running);

        let mut m = machine();
        enter(&mut m, 0x40008264, &[1]);

        assert!(!m.1.periph.rtc.reset_requested);
        assert!(m.0.running);
        assert_eq!(m.0.pc, RETURN_TO);
    }

    #[test]
    fn bit_builtins() {
        let mut m = machine();
        assert_eq!(call(&mut m, 0x40064ae0, &[0x1234_5678]).0, 0x7856_3412);
        assert_eq!(call(&mut m, 0x40002ed0, &[0xF0F0_0001]).0, 9);
        assert_eq!(call(&mut m, 0x40002ef8, &[0xFFFF_FFFF, 0x1]).0, 33);
        assert_eq!(call(&mut m, 0x4000c7e8, &[0x0001_0000]).0, 15);
        assert_eq!(call(&mut m, 0x4000c7e8, &[0]).0, 32);
        assert_eq!(call(&mut m, 0x4000c7f0, &[0x0001_0000]).0, 16);
        assert_eq!(call(&mut m, 0x4000c7f0, &[0]).0, 32);
        assert_eq!(call(&mut m, 0x4000c804, &[0x0001_0000]).0, 17);
        assert_eq!(call(&mut m, 0x4000c804, &[0]).0, 0);
    }

    #[test]
    fn long_long_conversions() {
        let mut m = machine();
        let double = |(lo, hi): (u32, u32)| f64::from_bits(lo as u64 | (hi as u64) << 32);

        let big = 0xFFFF_FFFF_FFFF_F800u64;
        let r = call(&mut m, 0x4000c978, &[big as u32, (big >> 32) as u32]);
        assert_eq!(double(r), big as f64);
        let r = call(&mut m, 0x4000c988, &[-3i64 as u32, (-3i64 >> 32) as u32]);
        assert_eq!(double(r), -3.0);
        let r = call(&mut m, 0x4000c8b0, &[0, 1]);
        assert_eq!(f32::from_bits(r.0), 4_294_967_296.0);
        let r = call(&mut m, 0x4000c8c0, &[-2i64 as u32, (-2i64 >> 32) as u32]);
        assert_eq!(f32::from_bits(r.0), -2.0);

        let fix = |m: &mut _, d: f64| {
            let bits = d.to_bits();
            let (lo, hi) = call(m, 0x40002ac4, &[bits as u32, (bits >> 32) as u32]);
            lo as u64 | (hi as u64) << 32
        };
        assert_eq!(fix(&mut m, -5.9), -5i64 as u64);
        assert_eq!(fix(&mut m, 1e300), 0x8000_0000_0000_0000);
        assert_eq!(fix(&mut m, f64::NAN), 0x8000_0000_0000_0000);
    }

    #[test]
    fn crc8_matches_esp_idf() {
        let mut m = machine();
        for (i, b) in b"123456789".iter().enumerate() {
            m.1.write8(DATA + i as u32, *b);
        }
        // CRC-8 (poly 0x07, init 0) check value.
        assert_eq!(call(&mut m, 0x4005d144, &[DATA, 9]).0, 0xF4);
    }

    #[test]
    fn flash_mmu_stubs() {
        let mut m = machine();
        let entry = |m: &(Cpu, Bus, RomStubs), core, e| m.1.periph.dport.flash_mmu_entry(core, e);

        call(&mut m, 0x400095a4, &[1]);
        for e in 0..256 {
            assert_eq!(entry(&m, 1, e), target::FLASH_MMU_INVALID_ENTRY);
        }

        let set = 0x400095e0;
        assert_eq!(
            call(&mut m, set, &[1, 0, 0x3F40_0000, 0x3_0000, 64, 2]).0,
            0
        );
        assert_eq!((entry(&m, 1, 0), entry(&m, 1, 1)), (3, 4));
        assert_eq!(
            call(&mut m, set, &[1, 1, 0x400D_0000, 0x5_0000, 64, 1]).0,
            0
        );
        assert_eq!(entry(&m, 1, 64 + 13), 5);

        assert_eq!(call(&mut m, set, &[1, 0, 0x3F40_8000, 0, 64, 1]).0, 1);
        assert_eq!(call(&mut m, set, &[1, 2, 0x3F40_0000, 0, 64, 1]).0, 2);
        assert_eq!(call(&mut m, set, &[1, 0, 0x3F40_0000, 0, 32, 1]).0, 3);
        assert_eq!(call(&mut m, set, &[1, 0, 0x3F7F_0000, 0, 64, 2]).0, 4);
        assert_eq!(
            call(&mut m, set, &[1, 0, 0x3F40_0000, 0xFF_0000, 64, 2]).0,
            4
        );
        assert_eq!(call(&mut m, set, &[1, 0, 0x5000_0000, 0, 64, 1]).0, 5);
    }

    #[test]
    fn sram_mmu_stub() {
        let mut m = machine();
        let set = 0x400097f4;
        assert_eq!(call(&mut m, set, &[0, 0, 0x3F80_0000, 0x8000, 32, 1]).0, 0);
        m.1.write32(0x3F80_0000, 0xDEAD_BEEF);
        assert_eq!(m.1.read32(0x3F80_8000), 0xDEAD_BEEF);

        assert_eq!(call(&mut m, set, &[0, 0, 0x3F80_0000, 0, 2, 1]).0, 3);
        assert_eq!(call(&mut m, set, &[0, 0, 0x3F80_1000, 0, 32, 1]).0, 1);
        assert_eq!(call(&mut m, set, &[2, 0, 0x3F80_0000, 0, 32, 1]).0, 2);
        assert_eq!(call(&mut m, set, &[0, 0, 0x3F80_0000, 0, 32, 0]).0, 4);
        assert_eq!(
            call(&mut m, set, &[0, 0, 0x3F80_0000, 0x40_0000, 32, 1]).0,
            4
        );
        assert_eq!(call(&mut m, set, &[0, 0, 0x3FC0_0000, 0, 32, 1]).0, 5);
    }

    /// ROM open reaches `_open_r` through the syscall table, and an
    /// `_open_r` that itself calls ROM open gets its own stack page back
    /// when the inner call returns.
    #[test]
    fn rom_open_nests_guest_calls() {
        const TABLE: u32 = 0x3FFB_2000;
        const GETREENT: u32 = 0x4009_0000;
        const OPEN_R: u32 = 0x4009_0104;

        let mut m = machine();
        let bus = &mut m.1;
        let load = |bus: &mut Bus, at: u32, code: &[u8]| {
            for (i, &b) in code.iter().enumerate() {
                bus.write8(at + i as u32, b);
            }
        };

        // __getreent: return 0x123.
        load(
            bus,
            GETREENT,
            &[0x36, 0x41, 0x00, 0x22, 0xA1, 0x23, 0x90, 0x00, 0x00],
        );

        // _open_r(reent, path, flags, mode): with flags 0 return reent +
        // path; otherwise return open(0x77, 0, 0) + path, the path kept on
        // the stack across the call.
        bus.write32(OPEN_R - 4, 0x4000_178c);
        load(
            bus,
            OPEN_R,
            &[
                0x36, 0x41, 0x00, // entry a1, 32
                0x32, 0x61, 0x00, // s32i a3, a1, 0
                0x16, 0x74, 0x01, // beqz a4, inner
                0x81, 0xFC, 0xFF, // l32r a8, open
                0xA2, 0xA0, 0x77, // movi a10, 0x77
                0xB2, 0xA0, 0x00, // movi a11, 0
                0xC2, 0xA0, 0x00, // movi a12, 0
                0xE0, 0x08, 0x00, // callx8 a8
                0x32, 0x21, 0x00, // l32i a3, a1, 0
                0x30, 0x2A, 0x80, // add a2, a10, a3
                0x90, 0x00, 0x00, // retw
                0x30, 0x22, 0x80, // inner: add a2, a2, a3
                0x90, 0x00, 0x00, // retw
            ],
        );

        bus.write32(TABLE + ROM_SYSCALL_GETREENT_OFF, GETREENT);
        bus.write32(TABLE + ROM_SYSCALL_OPEN_R_OFF, OPEN_R);
        bus.write32(ROM_SYSCALL_TABLE_PRO_PTR, TABLE);

        assert_eq!(call(&mut m, 0x4000178c, &[0x1000, 0, 0]).0, 0x1123);
        assert_eq!(
            call(&mut m, 0x4000178c, &[0x1000, 1, 0]).0,
            0x1000 + 0x123 + 0x77
        );
        assert_eq!(m.2.guest_call_depth, 0);
        assert!(!m.1.mem.is_mapped(0x7FFF_0000));
    }

    const S1: u32 = 0x3FFB_4000;
    const S2: u32 = 0x3FFB_4100;
    const OUT: u32 = 0x3FFB_4200;

    fn put(bus: &mut Bus, at: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            bus.write8(at + i as u32, b);
        }
    }

    fn get(bus: &mut Bus, at: u32, len: u32) -> Vec<u8> {
        (0..len).map(|i| bus.read8(at + i)).collect()
    }

    #[test]
    fn memory_functions() {
        let mut m = machine();
        put(&mut m.1, S1, b"abcdefgh");

        assert_eq!(call(&mut m, 0x4000c2c8, &[OUT, S1, 5]).0, OUT);
        assert_eq!(get(&mut m.1, OUT, 6), b"abcde\0");

        assert_eq!(call(&mut m, 0x4000c44c, &[OUT, 0x17A, 3]).0, OUT);
        assert_eq!(get(&mut m.1, OUT, 4), b"zzzd");

        call(&mut m, 0x4000c1f4, &[OUT, 2]);
        assert_eq!(get(&mut m.1, OUT, 3), b"\0\0z");

        // Overlapping both ways.
        put(&mut m.1, OUT, b"123456");
        call(&mut m, 0x4000c3c0, &[OUT + 2, OUT, 4]);
        assert_eq!(get(&mut m.1, OUT, 6), b"121234");
        put(&mut m.1, OUT, b"123456");
        call(&mut m, 0x4000c3c0, &[OUT, OUT + 2, 4]);
        assert_eq!(get(&mut m.1, OUT, 6), b"345656");

        assert_eq!(call(&mut m, 0x4000c244, &[S1, b'd' as u32, 8]).0, S1 + 3);
        assert_eq!(call(&mut m, 0x4000c244, &[S1, b'd' as u32, 3]).0, 0);
    }

    #[test]
    fn string_functions() {
        let mut m = machine();
        put(&mut m.1, S1, b"hello, world\0");
        put(&mut m.1, S2, b"help\0");

        assert_eq!(call(&mut m, 0x400014c0, &[S1]).0, 12);
        assert_eq!(
            call(&mut m, 0x40001274, &[S1, S2]).0 as i32,
            b'l' as i32 - b'p' as i32
        );
        assert_eq!(call(&mut m, 0x40001274, &[S2, S2]).0, 0);
        assert_eq!(call(&mut m, 0x4000c5f4, &[S1, S2, 3]).0, 0);
        assert_eq!(call(&mut m, 0x4000c5f4, &[S1, S2, 4]).0 as i32, -4);

        assert_eq!(call(&mut m, 0x4000c53c, &[S1, b'o' as u32]).0, S1 + 4);
        assert_eq!(call(&mut m, 0x40001708, &[S1, b'o' as u32]).0, S1 + 8);
        assert_eq!(call(&mut m, 0x4000c53c, &[S1, b'q' as u32]).0, 0);
        assert_eq!(call(&mut m, 0x40001708, &[S1, 0]).0, S1 + 12);

        assert_eq!(call(&mut m, 0x4000c648, &[S1, S2]).0, 4);
        assert_eq!(call(&mut m, 0x4000c558, &[S1, S2]).0, 0);
        put(&mut m.1, S2 + 0x10, b", \0");
        assert_eq!(call(&mut m, 0x4000c558, &[S1, S2 + 0x10]).0, 5);

        put(&mut m.1, OUT, &[0xAA; 16]);
        assert_eq!(call(&mut m, 0x400013ac, &[OUT, S2]).0, OUT);
        assert_eq!(get(&mut m.1, OUT, 6), b"help\0\xAA");
        assert_eq!(call(&mut m, 0x4000c518, &[OUT, S2]).0, OUT);
        assert_eq!(get(&mut m.1, OUT, 10), b"helphelp\0\xAA");

        put(&mut m.1, OUT, &[0xAA; 16]);
        call(&mut m, 0x400015d4, &[OUT, S2, 7]);
        assert_eq!(get(&mut m.1, OUT, 8), b"help\0\0\0\xAA");
        // No terminator when the source is at least n long.
        call(&mut m, 0x400015d4, &[OUT, S1, 3]);
        assert_eq!(get(&mut m.1, OUT, 4), b"help");

        put(&mut m.1, OUT, &[0xAA; 16]);
        assert_eq!(call(&mut m, 0x4000c584, &[OUT, S1, 6]).0, 12);
        assert_eq!(get(&mut m.1, OUT, 7), b"hello\0\xAA");
        assert_eq!(call(&mut m, 0x40001470, &[OUT, S2, 8]).0, 9);
        assert_eq!(get(&mut m.1, OUT, 8), b"hellohe\0");
        assert_eq!(call(&mut m, 0x40001470, &[OUT, S2, 3]).0, 7);
    }

    #[test]
    fn number_functions() {
        let mut m = machine();
        let string = |m: &mut (Cpu, Bus, RomStubs)| {
            let len = libc::string_length(&mut m.1, OUT);
            String::from_utf8(get(&mut m.1, OUT, len)).unwrap()
        };

        assert_eq!(call(&mut m, 0x40056258, &[0xDEAD_BEEF, OUT, 16]).0, OUT);
        assert_eq!(string(&mut m), "deadbeef");
        call(&mut m, 0x40056258, &[0, OUT, 2]);
        assert_eq!(string(&mut m), "0");
        call(&mut m, 0x40056258, &[5, OUT, 37]);
        assert_eq!(string(&mut m), "");

        call(&mut m, 0x400566b4, &[-1234i32 as u32, OUT, 10]);
        assert_eq!(string(&mut m), "-1234");
        call(&mut m, 0x40056678, &[i32::MIN as u32, OUT, 10]);
        assert_eq!(string(&mut m), "-2147483648");
        call(&mut m, 0x400566b4, &[-1i32 as u32, OUT, 16]);
        assert_eq!(string(&mut m), "ffffffff");

        assert_eq!(
            call(&mut m, 0x40056348, &[-7i32 as u32, 2]),
            (-3i32 as u32, -1i32 as u32)
        );
        assert_eq!(call(&mut m, 0x40056348, &[7, 0]), (0, 0));

        assert_eq!(call(&mut m, 0x4000ab7c, &[13, 8]).0, 16);
        assert_eq!(call(&mut m, 0x4000ab7c, &[13, 0]).0, 13);

        let reent = S2;
        assert_eq!(call(&mut m, 0x40058ef0, &[reent, OUT, 0x41]).0, 1);
        assert_eq!(m.1.read8(OUT), 0x41);
        assert_eq!(call(&mut m, 0x40058ef0, &[reent, OUT, 0x141]).0, u32::MAX);
        assert_eq!(m.1.read32(reent), 138);
        assert_eq!(call(&mut m, 0x40058ef0, &[reent, 0, 0x41]).0, 0);
    }

    /// strdup copies into memory from the syscall table's `_malloc_r`.
    #[test]
    fn rom_strdup_uses_guest_malloc() {
        const TABLE: u32 = 0x3FFB_2000;
        const GETREENT: u32 = 0x4009_0000;
        const MALLOC_R: u32 = 0x4009_0104;
        const HEAP: u32 = 0x3FFB_3000;

        let mut m = machine();
        let bus = &mut m.1;
        put(
            bus,
            GETREENT,
            &[0x36, 0x41, 0x00, 0x22, 0xA1, 0x23, 0x90, 0x00, 0x00],
        );

        // _malloc_r(reent, size): record size at HEAP + 0x100, return HEAP.
        bus.write32(MALLOC_R - 4, HEAP);
        put(
            bus,
            MALLOC_R,
            &[
                0x36, 0x41, 0x00, // entry a1, 32
                0x21, 0xFE, 0xFF, // l32r a2, HEAP
                0x32, 0x62, 0x40, // s32i a3, a2, 0x100
                0x90, 0x00, 0x00, // retw
            ],
        );
        bus.write32(TABLE + ROM_SYSCALL_GETREENT_OFF, GETREENT);
        bus.write32(TABLE + ROM_SYSCALL_MALLOC_R_OFF, MALLOC_R);
        bus.write32(ROM_SYSCALL_TABLE_PRO_PTR, TABLE);
        put(bus, S1, b"copy me\0");
        put(bus, HEAP, &[0xAA; 16]);

        assert_eq!(call(&mut m, 0x4000143c, &[S1]).0, HEAP);
        assert_eq!(get(&mut m.1, HEAP, 9), b"copy me\0\xAA");
        assert_eq!(m.1.read32(HEAP + 0x100), 8);
        assert_eq!(call(&mut m, 0x4000143c, &[0]).0, 0);
    }
}
