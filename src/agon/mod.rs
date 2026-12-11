//! The Agon board around the ESP32: the PS/2 keyboard and mouse ports
//! (flexe-agon-emulator's `ps2.c`). They run between CPU batches, in step
//! with the ESP32's ULP coprocessor, which runs the firmware's PS/2 program,
//! as the adapter's `vdp_loop` runs them.

pub mod abi;
pub mod connector;
pub mod ps2;
mod ulp_idle;
pub mod vdp;
pub mod vga;

use crate::bus::Bus;
use crate::periph::ulp::{Ulp, UlpBus};
use crate::target::{self, Backing};

pub use ps2::Ps2;

/// The CPU clock the adapter assumes when it paces the ULP: 8 MHz ULP
/// clocks against a 240 MHz CPU.
const CPU_CYCLES_PER_ULP_TICK: u64 = 30;
const ULP_TICKS_PER_US: u64 = 8;

/// Something the board did to the ESP32 that flexe-trace records: the
/// replay compares these with the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardEvent {
    MmioRead {
        addr: u32,
        value: u32,
    },
    MmioWrite {
        addr: u32,
        value: u32,
    },
    GpioInput {
        pin: u8,
        level: bool,
    },
    UlpWake,
    /// A word of RTC slow memory changed during the ULP's run.
    RamWrite {
        addr: u32,
        value: u32,
    },
}

/// The chip as the ULP and the board see it: whole-word accesses as flexe's
/// `mem_read32` / `mem_write32` make them, the GPIO pads and the ULP wake.
/// Accesses bypass the bus's MMIO override: neither is a core.
pub struct Access<'a> {
    bus: &'a mut Bus,
    log: Option<&'a mut Vec<BoardEvent>>,
}

impl Access<'_> {
    fn note(&mut self, e: BoardEvent) {
        if let Some(log) = &mut self.log {
            log.push(e);
        }
    }

    pub fn gpio_set_input(&mut self, pin: usize, level: bool) {
        self.note(BoardEvent::GpioInput {
            pin: pin as u8,
            level,
        });
        self.bus.periph.gpio_set_input(pin, level);
    }

    pub fn gpio_output_enabled(&self, pin: usize) -> bool {
        self.bus.periph.gpio_output_enabled(pin)
    }

    pub fn gpio_pin_level(&self, pin: usize) -> bool {
        self.bus.periph.gpio_pin_level(pin)
    }
}

impl UlpBus for Access<'_> {
    fn read32(&mut self, addr: u32) -> u32 {
        if (target::PERIPHERAL_START..target::PERIPHERAL_END).contains(&addr) {
            let bus = &mut *self.bus;
            let value = bus.periph.read(&mut bus.mem, addr).unwrap_or(0);
            self.note(BoardEvent::MmioRead { addr, value });
            return value;
        }
        self.bus.mem.ram_read32(addr).unwrap_or(0)
    }

    fn write32(&mut self, addr: u32, value: u32) {
        if (target::PERIPHERAL_START..target::PERIPHERAL_END).contains(&addr) {
            let bus = &mut *self.bus;
            bus.periph.write(&mut bus.mem, addr, value, 4);
            self.note(BoardEvent::MmioWrite { addr, value });
            return;
        }
        self.bus.mem.ram_write32(addr, value);
    }

    fn ulp_wake(&mut self) {
        self.note(BoardEvent::UlpWake);
        self.bus.periph.rtc_ulp_wake();
    }
}

pub struct Board {
    pub keyboard: Ps2,
    pub mouse: Ps2,
    /// When set, every event is logged here for the replay to check.
    pub log: Option<Vec<BoardEvent>>,
    rtc_slow_before: Vec<u8>,
    /// The ULP's idle loop, skipped when nothing is logged.
    idle: ulp_idle::Idle,
}

impl Board {
    /// The keyboard on its connector and an empty mouse connector, as
    /// flexe-trace sets them up (`mouse` puts a mouse on it instead).
    pub fn new(bus: &mut Bus, log: bool, mouse: bool) -> Board {
        let mut log = log.then(Vec::new);
        let mut a = Access {
            bus,
            log: log.as_mut(),
        };
        let keyboard = Ps2::keyboard(&mut a);
        let mouse = if mouse {
            Ps2::mouse(&mut a)
        } else {
            Ps2::port(&mut a, 26, 27)
        };
        Board {
            keyboard,
            mouse,
            log,
            rtc_slow_before: Vec::new(),
            idle: ulp_idle::Idle::default(),
        }
    }

    /// After a software reset: the ports' line levels reach the new GPIO
    /// block, and the ULP's idle skipping starts again.
    pub fn reattach(&mut self, bus: &mut Bus) {
        let mut a = Access {
            bus,
            log: self.log.as_mut(),
        };
        self.keyboard.reattach(&mut a);
        self.mouse.reattach(&mut a);
        self.idle = ulp_idle::Idle::default();
    }

    /// How long a released PS/2 line takes to read high, on both ports
    /// ([`ps2::RISE_US`] by default).
    pub fn set_rise_us(&mut self, us: u64) {
        self.keyboard.rise_us = us;
        self.mouse.rise_us = us;
    }

    /// The PS/2 clock: microseconds of ULP time.
    pub fn now_us(bus: &Bus) -> u64 {
        bus.periph.ulp.ticks / ULP_TICKS_PER_US
    }

    /// Run the ULP and the PS/2 devices up to the time of the PRO CPU's
    /// `cycle_count`, as the adapter does after each batch.
    pub fn run_to(&mut self, bus: &mut Bus, cycle_count: u64) -> Result<(), String> {
        // The ULP steps with the chip lent to it through `Access`.
        let mut ulp = std::mem::take(&mut bus.periph.ulp);
        let result = self.run_ulp_to(&mut ulp, bus, cycle_count);
        bus.periph.ulp = ulp;
        result
    }

    fn run_ulp_to(&mut self, ulp: &mut Ulp, bus: &mut Bus, cycle_count: u64) -> Result<(), String> {
        let logging = self.log.is_some();
        if logging {
            self.rtc_slow_before.clear();
            self.rtc_slow_before
                .extend_from_slice(bus.mem.backing(Backing::RtcSlow));
        }

        let mut a = Access {
            bus,
            log: self.log.as_mut(),
        };
        let end = cycle_count / CPU_CYCLES_PER_ULP_TICK;
        while ulp.ticks < end {
            if !logging
                && self
                    .idle
                    .skip(ulp, &mut a, end, [&self.keyboard, &self.mouse])
            {
                continue;
            }
            let us = ulp.ticks / ULP_TICKS_PER_US;
            self.keyboard.tick(&mut a, us);
            self.mouse.tick(&mut a, us);
            let ticks = if logging {
                ulp.step(&mut a)
            } else {
                self.idle.step(ulp, &mut a)
            };
            if ticks == 0 || self.keyboard.fault || self.mouse.fault {
                return Err("ULP/PS2 execution failed".into());
            }
            ulp.ticks += ticks as u64;
        }

        if let Some(log) = &mut self.log {
            let now = bus.mem.backing(Backing::RtcSlow);
            let before = self.rtc_slow_before.as_chunks::<4>().0;
            for (i, (new, old)) in now.as_chunks::<4>().0.iter().zip(before).enumerate() {
                if new != old {
                    log.push(BoardEvent::RamWrite {
                        addr: target::RTC_SLOW_START + 4 * i as u32,
                        value: u32::from_le_bytes(*new),
                    });
                }
            }
        }
        Ok(())
    }
}
