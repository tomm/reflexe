//! Peripheral models and MMIO dispatch (flexe `peripherals.c`, `memory.c`).
//!
//! As in flexe, one [`Peripherals`] value holds every device's state; each
//! device's registers and behaviour live in a submodule's `impl` block.
//! Devices reach the cores only through [`CoreLink`]: the CCOUNT each core
//! last published, and the interrupt lines and timer events they drive.
//!
//! Only the blocks the Agon VDP firmware touches are modelled; see
//! `tools/flexe-trace/coverage/` for the list and PLAN.md for the schedule.

pub mod clock;
pub mod deferred;
pub mod dport;
pub mod gpio;
pub mod gpspi;
pub mod i2s;
pub mod intr;
pub mod rtc;
pub mod spi;
pub mod timg;
pub mod uart;
pub mod ulp;

#[cfg(test)]
mod tests;

use crate::mem::{Memory, PAGE_SIZE};
use crate::target;

use clock::PeriphClock;

const MMIO_PAGE_COUNT: usize =
    ((target::PERIPHERAL_END - target::PERIPHERAL_START) / PAGE_SIZE) as usize;

/// What a core and the devices share.
#[derive(Clone, Copy, Default)]
pub struct CoreLink {
    /// CCOUNT as the core last published it. A core publishes at the start
    /// of every dispatch, so during an MMIO access it is the accessing
    /// core's CCOUNT, and the other core's current one.
    pub ccount: u32,
    /// Interrupt lines devices raised and lowered since the core last
    /// looked, the later change to a line winning.
    raise: u32,
    lower: u32,
    /// A device asked for an interrupt check (flexe `xtensa_request_irq_check`).
    check: bool,
    /// The level every device-driven line now has.
    pub lines: u32,
    /// The nearest device event in this core's CCOUNT frame, recomputed
    /// when a device's events changed (`kicked`).
    pub event: u32,
    pub kicked: bool,
    /// Something above changed since the core last looked.
    pub dirty: bool,
    /// The core passes over event passes that would change nothing, so it
    /// must look again (`dirty`) when a device changes.
    pub skipping: bool,
    /// The core's last run ended with an event pass due but not made, so
    /// something may be due on the devices' clocks.
    pub overdue: bool,
}

impl CoreLink {
    fn drive(&mut self, mask: u32, on: bool) {
        self.dirty = true;
        if on {
            self.raise |= mask;
            self.lower &= !mask;
            self.lines |= mask;
            self.check = true;
        } else {
            self.lower |= mask;
            self.raise &= !mask;
            self.lines &= !mask;
        }
    }

    /// The line changes since the last call: (raised, lowered, check).
    pub fn take_lines(&mut self) -> (u32, u32, bool) {
        let taken = (self.raise, self.lower, self.check);
        self.raise = 0;
        self.lower = 0;
        self.check = false;
        taken
    }
}

/// The model answering one 4 KiB MMIO page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dev {
    /// flexe's catch-all: reads 0, ignores writes.
    Default,
    /// A device flexe models that reflexe does not yet; reads 0.
    Unported,
    Dport,
    Timg,
    I2s,
    Uart,
    Gpio,
    IoMux,
    Rtc,
    Efuse,
    Syscon,
    Spi,
    GpSpi,
    Wdev,
}

/// flexe's periodic device event sources, in its evaluation order.
#[derive(Clone, Copy)]
pub enum EventSource {
    Timg,
    Lact,
    I2s,
    Ledc,
    Pcnt,
    Mcpwm,
    Deferred,
}

/// The sources whose next event is always none: they only kick.
const EVENTLESS: u32 =
    1 << EventSource::Ledc as u32 | 1 << EventSource::Pcnt as u32 | 1 << EventSource::Mcpwm as u32;

/// All the sources, by bit.
///
/// Those a classic ESP32 registers that the Agon firmware never starts
/// (FRC, UHCI, SDMMC, TWAI, RMT) are left out: unconfigured, they have no
/// events and drop out of the candidates at the first recompute. LEDC and
/// MCPWM stay, though Agon leaves them unconfigured too: their passes are
/// continuous and end in a kick that recomputes both cores' next events,
/// which moves the other core's deadline. PCNT stays as a source with no
/// events: GPIO-matrix routing and DPORT kick it.
const EVENT_SOURCES: u32 = (1 << (EventSource::Deferred as u32 + 1)) - 1;

pub struct Peripherals {
    pub cores: [CoreLink; 2],
    /// Whether devices' interrupt lines reach the cores. A replay that
    /// takes interrupts from a trace turns this off; `CoreLink::lines`
    /// still follows the devices.
    pub deliver_irqs: bool,
    pages: [Dev; MMIO_PAGE_COUNT],

    pub dport: dport::Dport,
    pub intr: intr::IntrMatrix,
    pub timg: timg::Timg,
    pub i2s: i2s::I2s,
    /// Receives I2S transmit data (the VGA signal on I2S1).
    pub i2s_tx_sink: Option<i2s::TxSink>,
    pub uart: [uart::Uart; uart::UART_COUNT],
    /// Receives every byte a UART transmits.
    pub uart_tx_sink: Option<uart::TxSink>,
    deferred: [deferred::Slot; 16],
    pub gpio: gpio::Gpio,
    pub io_mux: gpio::IoMux,
    pub rtc: rtc::Rtc,
    pub spi: spi::Spi,
    pub ulp: ulp::Ulp,
    pub gp_spi: [gpspi::GpSpi; 2],
    /// The radio's WDEV window: storage, with the RNG word.
    wdev: Box<[u32; (PAGE_SIZE / 4) as usize]>,
    random_state: u64,
    pub timg_clock: PeriphClock,
    pub event_clock: PeriphClock,
    event_registered: u32,
    event_candidates: [u32; 2],
    /// An event pass is on, and the kicks in it have yet to recompute the
    /// next events of the cores in `pass_kicks` (by bit).
    in_pass: bool,
    pass_kicks: u32,
}

impl Peripherals {
    pub fn new() -> Peripherals {
        let mut p = Peripherals {
            cores: [CoreLink::default(); 2],
            deliver_irqs: true,
            pages: [Dev::Default; MMIO_PAGE_COUNT],
            dport: dport::Dport::new(),
            intr: intr::IntrMatrix::new(),
            timg: timg::Timg::new(),
            i2s: i2s::I2s::new(),
            i2s_tx_sink: None,
            uart: uart::new_uarts(),
            uart_tx_sink: None,
            deferred: deferred::new_slots(),
            gpio: gpio::Gpio::new(),
            io_mux: gpio::IoMux::new(),
            rtc: rtc::Rtc::new(),
            spi: spi::Spi::new(),
            ulp: ulp::Ulp::default(),
            gp_spi: [gpspi::GpSpi::new(); 2],
            wdev: Box::new([0; (PAGE_SIZE / 4) as usize]),
            random_state: RANDOM_SEED,
            timg_clock: PeriphClock::default(),
            event_clock: PeriphClock::default(),
            event_registered: 0,
            event_candidates: [0; 2],
            in_pass: false,
            pass_kicks: 0,
        };
        for c in &mut p.cores {
            c.event = u32::MAX;
        }

        // Pages flexe gives a device model.
        for &(base, size) in UNPORTED {
            p.register(base, size, Dev::Unported);
        }
        p.register(dport::BASE, PAGE_SIZE, Dev::Dport);
        p.register(dport::MMU_BASE, dport::MMU_SIZE, Dev::Dport);
        p.register(timg::TIMG0_BASE, PAGE_SIZE, Dev::Timg);
        p.register(timg::TIMG1_BASE, PAGE_SIZE, Dev::Timg);
        p.register(i2s::I2S0_BASE, PAGE_SIZE, Dev::I2s);
        p.register(i2s::I2S1_BASE, PAGE_SIZE, Dev::I2s);
        for base in uart::UART_BASES {
            p.register(base, PAGE_SIZE, Dev::Uart);
        }
        p.register(gpio::GPIO_BASE, PAGE_SIZE, Dev::Gpio);
        p.register(gpio::IO_MUX_BASE, PAGE_SIZE, Dev::IoMux);
        p.register(rtc::RTC_BASE, PAGE_SIZE, Dev::Rtc);
        p.register(EFUSE_BASE, PAGE_SIZE, Dev::Efuse);
        p.register(SYSCON_BASE, PAGE_SIZE, Dev::Syscon);
        for base in spi::HOST_BASES {
            p.register(base, PAGE_SIZE, Dev::Spi);
        }
        for base in gpspi::HOST_BASES {
            p.register(base, PAGE_SIZE, Dev::GpSpi);
        }
        p.register(WDEV_BASE, PAGE_SIZE, Dev::Wdev);
        p
    }

    /// flexe `periph_attach_cpus`: anchor the shared clocks at the cores'
    /// CCOUNTs and register the event sources.
    pub fn attach(&mut self, ccount: [u32; 2]) {
        for (c, &cc) in ccount.iter().enumerate() {
            self.cores[c].ccount = cc;
        }
        self.event_clock.anchor(ccount);
        self.timg_clock.anchor(ccount);
        self.timg.anchor(self.timg_clock.cycles);

        self.event_registered = EVENT_SOURCES;
        self.event_candidates = [EVENT_SOURCES; 2];
    }

    /// How far `core` is behind the devices' clocks: for that many cycles
    /// they stand still, if the other core does.
    pub fn clock_lag(&self, core: usize) -> u64 {
        let ccounts = self.ccounts();
        let timg = self.timg_clock.lag(ccounts, core);
        self.event_clock.lag(ccounts, core).min(timg)
    }

    pub fn ccounts(&self) -> [u32; 2] {
        [self.cores[0].ccount, self.cores[1].ccount]
    }

    fn register(&mut self, base: u32, size: u32, dev: Dev) {
        let first = ((base - target::PERIPHERAL_START) / PAGE_SIZE) as usize;
        let count = size.div_ceil(PAGE_SIZE) as usize;
        self.pages[first..first + count].fill(dev);
    }

    fn page(&self, addr: u32) -> Option<Dev> {
        if !(target::PERIPHERAL_START..target::PERIPHERAL_END).contains(&addr) {
            return None;
        }
        Some(self.pages[((addr - target::PERIPHERAL_START) / PAGE_SIZE) as usize])
    }

    /// Whether a model answers `addr` (alias already translated).
    pub fn is_modeled(&self, addr: u32) -> bool {
        self.page(addr).is_some()
    }

    /// Whether reflexe's model of `addr` is flexe's, so its reads can be
    /// checked against a trace.
    /// flexe `periph_app_cpu_released`: DPORT holds the APP CPU in reset
    /// until the firmware releases it (classic ESP32 has no RTC stall).
    pub fn app_cpu_released(&self) -> bool {
        !self.dport.app_cpu_in_reset
    }

    pub fn is_ported(&self, addr: u32) -> bool {
        self.page(addr).is_some_and(|d| d != Dev::Unported)
    }

    /// A word read.
    pub fn read(&mut self, mem: &mut Memory, addr: u32) -> Option<u32> {
        Some(match self.page(addr)? {
            Dev::Default | Dev::Unported => 0,
            Dev::Dport => self.dport_read(addr),
            Dev::Timg => self.timg_read(mem, addr),
            Dev::I2s => self.i2s_read(addr),
            Dev::Uart => self.uart_read(mem, addr),
            Dev::Gpio => self.gpio_read(addr),
            Dev::IoMux => self.io_mux.read(addr),
            Dev::Rtc => self.rtc_read(mem, addr),
            Dev::Efuse => efuse_read(addr),
            Dev::Syscon => syscon_read(addr),
            Dev::Spi => self.spi_read(addr),
            Dev::GpSpi => self.gp_spi_read(addr),
            Dev::Wdev => self.wdev_read(addr),
        })
    }

    /// A write of `size` bytes. Returns false when no model answers.
    pub fn write(&mut self, mem: &mut Memory, addr: u32, val: u32, size: u32) -> bool {
        let _ = size;
        let Some(dev) = self.page(addr) else {
            return false;
        };
        for link in &mut self.cores {
            link.dirty |= link.skipping;
        }

        match dev {
            Dev::Default | Dev::Unported => {}
            Dev::Dport => self.dport_write(mem, addr, val),
            Dev::Timg => self.timg_write(mem, addr, val),
            Dev::I2s => self.i2s_write(mem, addr, val),
            Dev::Uart => self.uart_write(mem, addr, val),
            Dev::Gpio => self.gpio_write(mem, addr, val),
            Dev::IoMux => self.io_mux.write(addr, val),
            Dev::Rtc => self.rtc_write(mem, addr, val),
            // EFUSE and SYSCON ignore writes.
            Dev::Efuse | Dev::Syscon => {}
            Dev::Spi => self.spi_write(mem, addr, val),
            Dev::GpSpi => self.gp_spi_write(addr, val),
            Dev::Wdev => self.wdev[((addr - WDEV_BASE) / 4) as usize] = val,
        }
        true
    }

    /// A device's events changed (flexe `periph_event_source_changed` and
    /// the kick's `xtensa_recompute_next_timer` on both cores).
    pub fn kick(&mut self, mem: &Memory, source: EventSource) {
        self.kick_cores(mem, source, &[0, 1]);
    }

    /// [`kick`](Self::kick), recomputing only `cores`' next events.
    pub fn kick_cores(&mut self, mem: &Memory, source: EventSource, cores: &[usize]) {
        let bit = 1 << source as u32;
        self.event_candidates[0] |= bit;
        self.event_candidates[1] |= bit;
        for &core in cores {
            if self.in_pass {
                self.pass_kicks |= 1 << core;
            } else {
                self.kick_core(mem, core);
            }
        }
    }

    fn kick_core(&mut self, mem: &Memory, core: usize) {
        self.cores[core].event = self.next_event(mem, core);
        self.cores[core].kicked = true;
        self.cores[core].dirty = true;
    }

    /// flexe `periph_next_event_hook`: the nearest device event in `core`'s
    /// CCOUNT frame, or `u32::MAX`. Drops sources with nothing due from the
    /// core's candidates until they are kicked again.
    pub fn next_event(&mut self, mem: &Memory, core: usize) -> u32 {
        // The sources with no events of their own are dropped at once, as
        // asking each would drop it.
        let candidates = self.event_candidates[core] & self.event_registered;
        self.event_candidates[core] &= !(candidates & EVENTLESS);

        // In the bits' order, the first of equals winning.
        let mut best = (u32::MAX, u32::MAX);
        self.nearer(mem, EventSource::Timg, core, candidates, &mut best);
        self.nearer(mem, EventSource::Lact, core, candidates, &mut best);
        self.nearer(mem, EventSource::I2s, core, candidates, &mut best);
        self.nearer(mem, EventSource::Deferred, core, candidates, &mut best);
        best.1
    }

    /// Have `best`, a distance and the event there, be the next event of
    /// `source` if that is a candidate and nearer.
    #[inline(always)]
    fn nearer(
        &mut self,
        mem: &Memory,
        source: EventSource,
        core: usize,
        candidates: u32,
        best: &mut (u32, u32),
    ) {
        let bit = 1 << source as u32;
        if candidates & bit == 0 {
            return;
        }
        let event = match source {
            EventSource::Timg => self.timg_next_fire(mem, core),
            EventSource::Lact => self.lact_next_fire(mem, core),
            EventSource::I2s => self.i2s_next_fire(core),
            EventSource::Ledc | EventSource::Pcnt | EventSource::Mcpwm => u32::MAX,
            EventSource::Deferred => self.deferred_next_fire(core),
        };
        if event == u32::MAX {
            self.event_candidates[core] &= !bit;
            return;
        }
        let distance = event.wrapping_sub(self.cores[core].ccount);
        let distance = if (distance as i32) < 0 { 0 } else { distance };
        if distance < best.0 {
            *best = (distance, event);
        }
    }

    /// flexe `periph_event_hook`: run every candidate source's events (and
    /// every continuous source's) on `core`'s behalf. Returns whether that
    /// recomputed the core's own next event.
    ///
    /// Time stands still for a pass, and a source kicks when its events
    /// change. So of all that its kicks recompute, only what comes last
    /// matters, and that is what they would find at the end.
    pub fn eval_events(&mut self, mem: &mut Memory, core: usize) -> bool {
        self.in_pass = true;
        self.pass_kicks = 0;
        self.eval_sources(mem, core);
        self.in_pass = false;
        for core in 0..2 {
            if self.pass_kicks & 1 << core != 0 {
                self.kick_core(mem, core);
            }
        }
        self.pass_kicks & 1 << core != 0
    }

    /// The candidates in the bits' order, and among them the continuous
    /// sources (LACT, LEDC and MCPWM), due or not.
    fn eval_sources(&mut self, mem: &mut Memory, core: usize) {
        let registered = self.event_registered;
        let candidates = self.event_candidates[core] & registered;
        let has = |set: u32, source: EventSource| set & 1 << source as u32 != 0;

        if has(candidates, EventSource::Timg) {
            self.timg_eval_events(mem);
        }
        if has(registered, EventSource::Lact) {
            self.lact_eval_events(mem);
        }
        if has(candidates, EventSource::I2s) {
            self.i2s_eval_events(mem);
        }

        // Unconfigured, LEDC and MCPWM only kick at the end of each pass,
        // MCPWM for the PRO CPU alone. Its kick there follows LEDC's with
        // nothing between (PCNT's evaluation does nothing), and recomputes
        // the same next events over LEDC's candidate too: LEDC's own
        // recomputation is lost, so only its candidate bits are set.
        let mcpwm = core == 0 && has(registered, EventSource::Mcpwm);
        if has(registered, EventSource::Ledc) {
            if mcpwm {
                let bit = 1 << EventSource::Ledc as u32;
                self.event_candidates[0] |= bit;
                self.event_candidates[1] |= bit;
            } else {
                self.kick(mem, EventSource::Ledc);
            }
        }
        if mcpwm {
            self.kick(mem, EventSource::Mcpwm);
        }
        if has(candidates, EventSource::Deferred) {
            self.deferred_eval_events(mem);
        }
    }
}

const EFUSE_BASE: u32 = 0x3FF5_A000;
const SYSCON_BASE: u32 = 0x3FF6_6000;

/// flexe's classic EFUSE: a fixed MAC address and chip revision 1.
fn efuse_read(addr: u32) -> u32 {
    match addr - EFUSE_BASE {
        0x044 => 0xAABB_CCDD, // MAC low
        0x048 => 0x0000_EEFF, // MAC high
        0x058 => 1,           // chip revision
        _ => 0,
    }
}

const WDEV_BASE: u32 = 0x3FF7_5000;
const RANDOM_ADDR: u32 = 0x3FF7_5144;
const RANDOM_SEED: u64 = 0x1234_5678_ABCD_EF01;

impl Peripherals {
    /// flexe `radio_read` in the WDEV window: the RNG steps a xorshift64
    /// at each read; other words read back what was written.
    fn wdev_read(&mut self, addr: u32) -> u32 {
        if addr & !3 == RANDOM_ADDR {
            let s = &mut self.random_state;
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            return *s as u32;
        }
        self.wdev[((addr - WDEV_BASE) / 4) as usize]
    }
}

/// flexe's classic SYSCON: only the date register.
fn syscon_read(addr: u32) -> u32 {
    match addr - SYSCON_BASE {
        0x07C => 0x1604_2000,
        _ => 0,
    }
}

/// Pages flexe models that reflexe does not yet. The Agon firmware
/// touches none of them.
const UNPORTED: &[(u32, u32)] = &[
    (0x3FF0_1000, 0x3000), // AES, RSA, SHA
    (0x3FF4_5000, 0x2000), // radio: FE2, FE
    (0x3FF4_7000, 0x1000), // FRC timers
    (0x3FF4_B000, 0x2000), // HINF, UHCI1
    (0x3FF4_E000, 0x1000), // radio: PHY
    (0x3FF5_1000, 0x1000), // radio: BT
    (0x3FF5_3000, 0x7000), // I2C0, UHCI0, SLCHOST, RMT, PCNT, SLC, LEDC
    (0x3FF5_C000, 0x3000), // radio: NRX, BB; MCPWM0
    (0x3FF6_7000, 0x6000), // I2C1, SDMMC, EMAC (2 pages), TWAI, MCPWM1
    (0x3FF7_1000, 0x4000), // radio: BT, BT MAC, Wi-Fi MAC
];

impl Default for Peripherals {
    fn default() -> Peripherals {
        Peripherals::new()
    }
}
