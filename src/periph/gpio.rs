//! The classic ESP32 GPIO block and GPIO matrix (flexe `gpio_read` /
//! `gpio_write`), and IO_MUX (flexe `io_mux.c`). Pads are a shadow of
//! levels: outputs as firmware drives them, inputs as the host sets them
//! ([`gpio_set_input`](Peripherals::gpio_set_input)).

use super::{EventSource, Peripherals};
use crate::mem::Memory;

pub const GPIO_BASE: u32 = 0x3FF4_4000;
pub const IO_MUX_BASE: u32 = 0x3FF4_9000;
const GPIO_SD_BASE: u32 = 0x3FF4_4F00;

const PIN_COUNT: usize = 40;
const SIGNAL_COUNT: usize = 256;
const INTR_SOURCE: usize = 22;
const NMI_SOURCE: usize = 23;

const APP_CPU_INTR_ENA: u32 = 1 << 0;
const APP_CPU_NMI_INTR_ENA: u32 = 1 << 1;
const PRO_CPU_INTR_ENA: u32 = 1 << 2;
const PRO_CPU_NMI_INTR_ENA: u32 = 1 << 3;
const SDIO_EXT_INTR_ENA: u32 = 1 << 4;

/// GPIO-matrix input signals that PCNT (units × pulse/control channels)
/// and MCPWM (sync, fault and capture inputs) take: routing one of them
/// rebinds the device, which kicks its events.
const PCNT_SIGNALS: [u32; 32] = [
    39, 40, 43, 44, 47, 48, 51, 52, 55, 56, 71, 72, 75, 76, 79, 80, //
    41, 42, 45, 46, 49, 50, 53, 54, 57, 58, 73, 74, 77, 78, 81, 82,
];
const MCPWM_SIGNALS: [u32; 18] = [
    31, 32, 33, 103, 104, 105, 34, 35, 36, 106, 107, 108, 109, 110, 111, 112, 113, 114,
];

const IO_MUX_REGISTER_COUNT: usize = 64;
const IO_MUX_REGISTER_RESET: u32 = 0x1800;
const IO_MUX_WRITABLE: u32 = 0xFFFF;
const IO_MUX_NONE: u32 = u32::MAX;
/// Each GPIO's IO_MUX register offset.
const IO_MUX_GPIO_OFFSET: [u32; PIN_COUNT] = [
    0x044,
    0x088,
    0x040,
    0x084,
    0x048,
    0x06C,
    0x060,
    0x064,
    0x068,
    0x054, //
    0x058,
    0x05C,
    0x034,
    0x038,
    0x030,
    0x03C,
    0x04C,
    0x050,
    0x070,
    0x074, //
    0x078,
    0x07C,
    0x080,
    0x08C,
    0x090,
    0x024,
    0x028,
    0x02C,
    IO_MUX_NONE,
    IO_MUX_NONE, //
    IO_MUX_NONE,
    IO_MUX_NONE,
    0x01C,
    0x020,
    0x014,
    0x018,
    0x004,
    0x008,
    0x00C,
    0x010,
];

pub struct Gpio {
    pub out: u32,
    pub out1: u32,
    pub enable: u32,
    pub enable1: u32,
    pub input: u32,
    pub input1: u32,
    status: u32,
    status1: u32,
    pin: [u32; PIN_COUNT],
    func_in_sel: [u32; SIGNAL_COUNT],
    func_out_sel: [u32; PIN_COUNT],
}

impl Gpio {
    pub fn new() -> Gpio {
        Gpio {
            out: 0,
            out1: 0,
            enable: 0,
            enable1: 0,
            // Strapping pins GPIO0/5/15 have pull-ups at reset.
            input: (1 << 0) | (1 << 5) | (1 << 15),
            input1: 0,
            status: 0,
            status1: 0,
            pin: [0; PIN_COUNT],
            func_in_sel: [0; SIGNAL_COUNT],
            func_out_sel: [0; PIN_COUNT],
        }
    }

    /// flexe `gpio_latch_active_levels`: a level-triggered pin whose level
    /// holds keeps its status bit set.
    fn latch_active_levels(&mut self) {
        for pin in 0..PIN_COUNT {
            let cfg = self.pin[pin];
            if (cfg >> 13) & 0x1F == 0 {
                continue;
            }
            let int_type = (cfg >> 7) & 7;
            if int_type != 4 && int_type != 5 {
                continue;
            }

            let (input, status) = if pin < 32 {
                (self.input, &mut self.status)
            } else {
                (self.input1, &mut self.status1)
            };
            let mask = 1 << (pin % 32);
            let high = input & mask != 0;
            if (int_type == 4 && !high) || (int_type == 5 && high) {
                *status |= mask;
            }
        }
    }

    /// flexe `gpio_routed_status`: the status bits whose pins route to
    /// `route` (one of the *_INTR_ENA bits).
    fn routed_status(&self, high: bool, route: u32) -> u32 {
        let (status, base, count) = if high {
            (self.status1, 32, 8)
        } else {
            (self.status, 0, 32)
        };
        (0..count)
            .filter(|&bit| {
                status & (1 << bit) != 0 && (self.pin[base + bit] >> 13) & 0x1F & route != 0
            })
            .fold(0, |m, bit| m | 1 << bit)
    }

    fn routed_any(&self, route: u32) -> bool {
        self.routed_status(false, route) | self.routed_status(true, route) != 0
    }
}

impl Default for Gpio {
    fn default() -> Gpio {
        Gpio::new()
    }
}

pub struct IoMux {
    reg: [u32; IO_MUX_REGISTER_COUNT],
    valid: u64,
}

impl IoMux {
    pub fn new() -> IoMux {
        // The control register (offset 0) resets to 0, every pad's to
        // IO_MUX_REGISTER_RESET.
        let mut m = IoMux {
            reg: [0; IO_MUX_REGISTER_COUNT],
            valid: 1,
        };
        for &off in &IO_MUX_GPIO_OFFSET {
            if off != IO_MUX_NONE {
                m.valid |= 1 << (off / 4);
                m.reg[(off / 4) as usize] = IO_MUX_REGISTER_RESET;
            }
        }
        m
    }

    fn index(&self, off: u32) -> Option<usize> {
        let index = (off / 4) as usize;
        (off & 3 == 0 && index < IO_MUX_REGISTER_COUNT && self.valid & (1 << index) != 0)
            .then_some(index)
    }

    pub fn read(&self, addr: u32) -> u32 {
        self.index(addr - IO_MUX_BASE).map_or(0, |i| self.reg[i])
    }

    /// Classic ESP32 has no pad-input listener, so IO_MUX is plain storage.
    pub fn write(&mut self, addr: u32, val: u32) {
        if let Some(i) = self.index(addr - IO_MUX_BASE) {
            self.reg[i] = (self.reg[i] & !IO_MUX_WRITABLE) | (val & IO_MUX_WRITABLE);
        }
    }
}

impl Default for IoMux {
    fn default() -> IoMux {
        IoMux::new()
    }
}

impl Peripherals {
    /// flexe `gpio_intr_update`: GPIO's interrupt and NMI sources, each
    /// driven per core by the pins routed to that core.
    fn gpio_intr_update(&mut self) {
        self.gpio.latch_active_levels();

        let g = &self.gpio;
        let app_intr = g.routed_any(APP_CPU_INTR_ENA);
        let pro_intr = g.routed_any(PRO_CPU_INTR_ENA);
        let app_nmi = g.routed_any(APP_CPU_NMI_INTR_ENA);
        let pro_nmi = g.routed_any(PRO_CPU_NMI_INTR_ENA);

        self.intr.set_pending(INTR_SOURCE, app_intr || pro_intr);
        self.intr.set_pending(NMI_SOURCE, app_nmi || pro_nmi);
        self.intr_update_source_core(0, INTR_SOURCE, pro_intr);
        self.intr_update_source_core(1, INTR_SOURCE, app_intr);
        self.intr_update_source_core(0, NMI_SOURCE, pro_nmi);
        self.intr_update_source_core(1, NMI_SOURCE, app_nmi);
    }

    pub(super) fn gpio_read(&self, addr: u32) -> u32 {
        // Sigma-delta (GPIO_SD): not ported; Agon never uses it.
        if (GPIO_SD_BASE..GPIO_SD_BASE + 0x100).contains(&addr) {
            return 0;
        }

        let g = &self.gpio;
        let off = addr - GPIO_BASE;
        match off {
            0x004 => g.out,
            0x010 => g.out1,
            0x020 => g.enable,
            0x02C => g.enable1,
            // The externally applied level only: an output pin's input
            // buffer is off unless IO_MUX FUN_IE enables it.
            0x03C => g.input,
            0x040 => g.input1,
            // The W1TS/W1TC aliases read back the status.
            0x044 | 0x048 | 0x04C => g.status,
            0x050 | 0x054 | 0x058 => g.status1,
            // Per-destination status: pins 0-31 first, then 32-39.
            0x060 => g.routed_status(false, APP_CPU_INTR_ENA),
            0x064 => g.routed_status(false, APP_CPU_NMI_INTR_ENA),
            0x068 => g.routed_status(false, PRO_CPU_INTR_ENA),
            0x06C => g.routed_status(false, PRO_CPU_NMI_INTR_ENA),
            0x070 => g.routed_status(false, SDIO_EXT_INTR_ENA),
            0x074 => g.routed_status(true, APP_CPU_INTR_ENA),
            0x078 => g.routed_status(true, APP_CPU_NMI_INTR_ENA),
            0x07C => g.routed_status(true, PRO_CPU_INTR_ENA),
            0x080 => g.routed_status(true, PRO_CPU_NMI_INTR_ENA),
            0x084 => g.routed_status(true, SDIO_EXT_INTR_ENA),
            0x088..0x128 => g.pin[((off - 0x088) / 4) as usize],
            0x130..0x530 => g.func_in_sel[((off - 0x130) / 4) as usize],
            0x530..0x5D0 => g.func_out_sel[((off - 0x530) / 4) as usize],
            _ => 0,
        }
    }

    pub(super) fn gpio_write(&mut self, mem: &Memory, addr: u32, val: u32) {
        if (GPIO_SD_BASE..GPIO_SD_BASE + 0x100).contains(&addr) {
            return;
        }

        let g = &mut self.gpio;
        let off = addr - GPIO_BASE;
        match off {
            0x004 => g.out = val,
            0x008 => g.out |= val,
            0x00C => g.out &= !val,
            0x010 => g.out1 = val,
            0x014 => g.out1 |= val,
            0x018 => g.out1 &= !val,
            0x020 => g.enable = val,
            0x024 => g.enable |= val,
            0x028 => g.enable &= !val,
            0x02C => g.enable1 = val,
            0x030 => g.enable1 |= val,
            0x034 => g.enable1 &= !val,
            0x044 => g.status = val,
            0x048 => g.status |= val,
            0x04C => g.status &= !val,
            0x050 => g.status1 = val & 0xFF,
            0x054 => g.status1 |= val & 0xFF,
            0x058 => g.status1 &= !(val & 0xFF),
            _ => {}
        }

        // The interrupt sources follow the latched status.
        if (0x044..=0x058).contains(&off) {
            self.gpio_intr_update();
        }

        match off {
            0x088..0x128 => {
                self.gpio.pin[((off - 0x088) / 4) as usize] = val;
                self.gpio_intr_update();
            }
            0x130..0x530 => {
                let signal = (off - 0x130) / 4;
                self.gpio.func_in_sel[signal as usize] = val;
                if PCNT_SIGNALS.contains(&signal) {
                    self.kick(mem, EventSource::Pcnt);
                }
                if MCPWM_SIGNALS.contains(&signal) {
                    self.kick(mem, EventSource::Mcpwm);
                }
            }
            0x530..0x5D0 => self.gpio.func_out_sel[((off - 0x530) / 4) as usize] = val,
            _ => {}
        }
    }

    /// flexe `periph_gpio_set_input`: the level the outside world puts on
    /// `pin`, raising the pin's interrupt as its GPIO_PINn configures.
    /// (PCNT and MCPWM inputs routed from the pin would also see the edge;
    /// they are not ported.)
    pub fn gpio_set_input(&mut self, pin: usize, level: bool) {
        if pin >= PIN_COUNT {
            return;
        }

        let g = &mut self.gpio;
        let mask = 1 << (pin % 32);
        let input = if pin < 32 {
            &mut g.input
        } else {
            &mut g.input1
        };
        let old = *input & mask != 0;
        if level {
            *input |= mask;
        } else {
            *input &= !mask;
        }
        if level == old {
            return;
        }

        // INT_TYPE [9:7]: 1 rise, 2 fall, 3 any, 4 low, 5 high; INT_ENA [17:13].
        let cfg = g.pin[pin];
        let fire = cfg & (0x1F << 13) != 0
            && match (cfg >> 7) & 7 {
                1 | 5 => level,
                2 | 4 => !level,
                3 => true,
                _ => false,
            };
        if fire {
            if pin < 32 {
                g.status |= mask;
            } else {
                g.status1 |= mask;
            }
        }
        self.gpio_intr_update();
    }

    /// flexe `periph_gpio_pin_level`: the output latch. flexe would give an
    /// MCPWM or sigma-delta signal routed to the pin instead; neither has
    /// outputs here, and the Agon routes neither to a pad.
    pub fn gpio_pin_level(&self, pin: usize) -> bool {
        match pin {
            0..32 => self.gpio.out >> pin & 1 != 0,
            32..40 => self.gpio.out1 >> (pin - 32) & 1 != 0,
            _ => false,
        }
    }

    /// flexe `periph_gpio_output_enabled`.
    pub fn gpio_output_enabled(&self, pin: usize) -> bool {
        match pin {
            0..32 => self.gpio.enable >> pin & 1 != 0,
            32..40 => self.gpio.enable1 >> (pin - 32) & 1 != 0,
            _ => false,
        }
    }
}
