//! A whole emulated ESP32: memory, peripherals and both cores
//! (flexe `flexe_session.c`).

use std::path::Path;

use crate::Error;
use crate::bus::Bus;
use crate::cpu::{self, Cpu};
use crate::jit::{Jit, JitConfig};
use crate::loader::{self, LoadResult};
use crate::mem::Memory;
use crate::periph::Peripherals;
use crate::stubs::RomStubs;
use crate::{interp, rom, target};

#[derive(Clone)]
pub struct Config {
    /// The app image (`firmware.bin`).
    pub firmware: Vec<u8>,
    /// Core 0's stack pointer at entry; zero means the target default.
    pub initial_sp: u32,
    /// Core 0's entry PC; zero means the image's entry point.
    pub entry_override: u32,
}

impl Config {
    pub fn new(firmware: Vec<u8>) -> Config {
        Config {
            firmware,
            initial_sp: 0,
            entry_override: 0,
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Config, Error> {
        let path = path.as_ref();
        let firmware =
            std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        Ok(Config::new(firmware))
    }
}

pub struct Session {
    pub bus: Bus,
    pub cpus: [Cpu; 2],
    pub load: LoadResult,
    pub app_cpu_started: bool,
    pub stubs: RomStubs,
    /// The JIT, shared by both cores; None to interpret only.
    pub jit: Option<Jit>,
    /// A departure from flexe, on by default: [`Session::run_core`] runs
    /// a core on past its budget, by up to [`HANDLER_GRACE`] cycles, until
    /// it leaves an interrupt handler or critical section.
    pub finish_handlers: bool,
    /// Resets had: software resets the firmware asked for, and hard
    /// resets.
    pub resets: u32,
    config: Config,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reset {
    Software,
    Hard,
}

/// The most cycles [`Session::finish_handlers`] lets a core run past its
/// budget.
pub const HANDLER_GRACE: i32 = 10_000;
/// The steps it runs them in.
const HANDLER_STEP: i32 = 100;

/// Whether a core with this PS is in an interrupt or exception handler, or
/// in a critical section: PS.EXCM set or PS.INTLEVEL above 0.
fn in_handler(ps: u32) -> bool {
    ps & 0x1F != 0
}

impl Session {
    pub fn new(config: &Config) -> Result<Session, Error> {
        let info = loader::probe(&config.firmware)?;
        let mem = Memory::new(info.flash_size)?;

        // Peripherals exist before the image loads, so the loader's flash
        // MMU writes reach the DPORT tables.
        let mut bus = Bus::new(mem, Peripherals::new());
        let load = loader::load(&mut bus, &config.firmware)?;
        let (cpus, stubs) = boot(config, &mut bus, &load)?;

        Ok(Session {
            bus,
            cpus,
            load,
            app_cpu_started: false,
            jit: None,
            stubs,
            finish_handlers: true,
            resets: 0,
            config: config.clone(),
        })
    }

    /// The software reset the firmware asked for (flexe
    /// `flexe_session_reset`): the peripherals, ROM stubs and both cores
    /// start again and the image's segments load again, as from the
    /// bootloader. RAM and flash keep what they hold, the RTC domain its
    /// time and store registers, and the clock runs on. The host's sinks,
    /// breakpoints and settings stay; translations go.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.reset_as(Reset::Software)
    }

    /// A reset of the whole chip, as its EN pin gives, which the host asks
    /// for (not in flexe): as [`Session::reset`], but RAM starts as at
    /// power-on ([`Memory::power_on_ram`]), the RTC domain keeps nothing
    /// and RESET_STATE reports a power-on reset. Flash keeps what it holds
    /// and the clock runs on.
    pub fn hard_reset(&mut self) -> Result<(), Error> {
        self.reset_as(Reset::Hard)
    }

    fn reset_as(&mut self, kind: Reset) -> Result<(), Error> {
        let mut old = std::mem::replace(&mut self.bus.periph, Peripherals::new());
        let p = &mut self.bus.periph;
        p.deliver_irqs = old.deliver_irqs;
        p.uart_tx_sink = old.uart_tx_sink.take();
        p.i2s_tx_sink = old.i2s_tx_sink.take();
        p.timg_clock = old.timg_clock;
        p.event_clock = old.event_clock;
        p.ulp.ticks = old.ulp.ticks;
        if kind == Reset::Software {
            p.rtc.after_reset(&old.rtc);
        }
        self.bus.reset_regions();

        if kind == Reset::Hard {
            self.bus.mem.power_on_ram()?;
        }

        let load = loader::reload(&mut self.bus, &self.config.firmware)?;
        let (mut cpus, stubs) = boot(&self.config, &mut self.bus, &load)?;
        for (new, old) in cpus.iter_mut().zip(&mut self.cpus) {
            new.cycle_count = old.cycle_count;
            new.insn_count = old.insn_count;
            new.breakpoints = std::mem::take(&mut old.breakpoints);
        }
        self.cpus = cpus;
        self.load = load;
        self.stubs = stubs;
        self.app_cpu_started = false;
        if let Some(jit) = &mut self.jit {
            jit.flush_all(&mut self.bus);
        }
        self.resets += 1;
        Ok(())
    }

    /// Run `core` for up to `max_cycles` (flexe `flexe_session_run_core`):
    /// instructions retired plus idle cycles. The APP CPU runs only once
    /// DPORT releases it.
    ///
    /// With [`Session::finish_handlers`], a core still in an interrupt
    /// handler or critical section then runs on until it leaves, for up to
    /// [`HANDLER_GRACE`] more cycles. On hardware both cores run at once, so
    /// a handler's work is never stalled for a whole batch while the other
    /// core runs: a race window of a few instructions stays that short.
    /// ESP-IDF's UART driver has one, which otherwise deadlocks the Agon
    /// Platform VDP under heavy VDPSerial traffic.
    pub fn run_core(&mut self, core: usize, max_cycles: i32) -> i32 {
        if max_cycles <= 0 || core > 1 {
            return 0;
        }
        if core == 1 && !self.bus.periph.app_cpu_released() {
            return 0;
        }

        let mut ran = self.run_core_for(core, max_cycles);
        if self.finish_handlers {
            let limit = max_cycles.saturating_add(HANDLER_GRACE);
            while ran < limit && in_handler(self.cpus[core].ps) {
                let n = self.run_core_for(core, HANDLER_STEP.min(limit - ran));
                if n <= 0 {
                    break;
                }
                ran += n;
            }
        }
        ran
    }

    fn run_core_for(&mut self, core: usize, max_cycles: i32) -> i32 {
        let cpu = &mut self.cpus[core];
        match &mut self.jit {
            Some(jit) => interp::run_accel(cpu, &mut self.bus, &mut self.stubs, jit, max_cycles),
            None => interp::run(cpu, &mut self.bus, &mut self.stubs, max_cycles),
        }
    }

    /// Run with the JIT from now on.
    pub fn enable_jit(&mut self, config: &JitConfig) -> Result<(), Error> {
        if self.jit.is_none() {
            self.jit = Some(Jit::new(config)?);
        }
        Ok(())
    }

    /// The work between batches (flexe `flexe_session_post_batch` in native
    /// FreeRTOS mode): start the APP CPU once released, run it for up to the
    /// PRO CPU's lead, then share the later `cycle_count`. Returns what the
    /// APP CPU ran.
    pub fn post_batch(&mut self, batch: i32) -> Result<i32, Error> {
        let released = self.bus.periph.app_cpu_released();
        let boot = self.stubs.app_cpu_boot_addr;
        if !self.app_cpu_started && released && boot != 0 {
            self.cpus[1].pc = boot;
            self.cpus[1].running = true;
            self.app_cpu_started = true;
        }

        let mut ran = 0;
        if self.cpus[1].pc != 0 {
            if released && self.cpus[1].running {
                // A frontend may already have run the APP CPU this batch
                // (its RTC interrupt): charge that work to the batch.
                let (c0, c1) = (self.cpus[0].cycle_count, self.cpus[1].cycle_count);
                let budget = if c1 >= c0 {
                    0
                } else {
                    (c0 - c1).min(batch as u64) as i32
                };
                ran = self.run_core(1, budget);
            }

            let shared = self.cpus[0].cycle_count.max(self.cpus[1].cycle_count);
            self.cpus[0].cycle_count = shared;
            self.cpus[1].cycle_count = shared;
        }

        if self.bus.periph.rtc.reset_requested {
            self.reset()?;
            return Ok(ran);
        }

        // flexe would sleep here. The Agon firmware does not, and reflexe
        // does not model it.
        if self.bus.periph.rtc.sleep_requested {
            return Err(Error::new(
                "the firmware requested sleep, which reflexe does not model",
            ));
        }
        Ok(ran)
    }

    pub fn cpu(&self, core: usize) -> &Cpu {
        &self.cpus[core]
    }

    pub fn cpu_mut(&mut self, core: usize) -> &mut Cpu {
        &mut self.cpus[core]
    }

    pub fn mem(&self) -> &Memory {
        &self.bus.mem
    }

    pub fn periph(&self) -> &Peripherals {
        &self.bus.periph
    }
}

/// Load-independent start-up shared by power-on and reset: both cores as
/// the bootloader leaves them, the ROM's data and stubs, and the devices
/// anchored to the cores.
fn boot(config: &Config, bus: &mut Bus, load: &LoadResult) -> Result<([Cpu; 2], RomStubs), Error> {
    // The ROM flash descriptor reports the image's declared flash size.
    bus.mem.prepare_rom_flash(load.info.flash_size)?;

    // Core 0 enters the app directly. The bootloader would have cleared
    // PS.EXCM; INTLEVEL stays 15 until the app installs its vectors.
    let mut cpu0 = Cpu::new();
    cpu0.pc = if config.entry_override != 0 {
        config.entry_override
    } else {
        load.info.entry_point
    };
    cpu0.ps &= !cpu::ps::EXCM;
    let sp = if config.initial_sp != 0 {
        config.initial_sp
    } else {
        target::BOOTSTRAP_STACK_TOP[0]
    };
    cpu0.set_a(1, sp);
    cpu0.seed_entry_link = true;

    rom::init(bus);
    let stubs = RomStubs::new(bus);

    // Core 1 waits until the app releases it; its boot code starts with
    // ENTRY and needs a valid stack.
    let mut cpu1 = Cpu::new();
    cpu1.core_id = 1;
    cpu1.prid = cpu::PRID_APP;
    cpu1.ps &= !cpu::ps::EXCM;
    cpu1.running = false;
    let sp1 = if config.initial_sp != 0 {
        sp + 0x8000
    } else {
        target::BOOTSTRAP_STACK_TOP[1]
    };
    cpu1.set_a(1, sp1);
    cpu1.seed_entry_link = true;

    bus.periph.attach([cpu0.ccount, cpu1.ccount]);

    bus.periph.spi_attach(&bus.mem);

    Ok(([cpu0, cpu1], stubs))
}
