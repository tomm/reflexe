//! The two timer groups (flexe TIMG section): per group two 64-bit general
//! purpose timers, the watchdog's shadow registers, RTC calibration and
//! LACT, the esp_timer timebase. All count the 80 MHz APB clock against
//! the shared CPU-cycle timeline.

use super::dport::{TIMG0_MODULE_BIT, TIMG1_MODULE_BIT};
use super::{EventSource, Peripherals};
use crate::mem::Memory;

pub const TIMG0_BASE: u32 = 0x3FF5_F000;
pub const TIMG1_BASE: u32 = 0x3FF6_0000;

const TIMER_COUNT: usize = 2;
const APB_CLOCK_MHZ: u64 = 80;
const TIMER_STRIDE: u32 = 0x24;
const TIMER_CONFIG_RESET: u32 = 0x6000_2000;
const TIMER_CONFIG_MASK: u32 = 0xFFFF_FC00;
const TIMER_EN: u32 = 1 << 31;
const TIMER_INCREASE: u32 = 1 << 30;
const TIMER_AUTORELOAD: u32 = 1 << 29;
const TIMER_EDGE_INT_EN: u32 = 1 << 12;
const TIMER_LEVEL_INT_EN: u32 = 1 << 11;
const TIMER_ALARM_EN: u32 = 1 << 10;
const INT_VALID_MASK: u32 = 0xF;
const WDT_INT_BIT: u32 = 1 << 2;
const LACT_EN: u32 = 1 << 31;
const LACT_INCREASE: u32 = 1 << 30;
const LACT_AUTORELOAD: u32 = 1 << 29;
const LACT_EDGE_INT_EN: u32 = 1 << 12;
const LACT_LEVEL_INT_EN: u32 = 1 << 11;
const LACT_ALARM_EN: u32 = 1 << 10;
const LACT_INT_BIT: u32 = 1 << 3;
const LACT_CONFIG_RESET: u32 = 0x6000_2300;
const DATE_RESET: u32 = 0x0160_4290;

/// The word holding the CPU's ticks per microsecond.
pub(super) const CPU_TICKS_PER_US_ADDR: u32 = 0x3FFE_01E0;

#[derive(Clone, Copy, Default)]
struct Timer {
    config: u32,
    counter: u64,
    latched: u64,
    alarm: u64,
    load: u64,
    last_cycles: u64,
    tick_remainder: u64,
}

#[derive(Clone, Copy, Default)]
struct Group {
    timer: [Timer; TIMER_COUNT],
    int_ena: u32,
    int_raw: u32,
    date: u32,
    regclk: u32,
}

#[derive(Clone, Copy, Default)]
struct Wdt {
    config: [u32; 6],
    protect: u32,
}

#[derive(Clone, Copy, Default)]
struct Lact {
    config: u32,
    rtc: u32,
    counter: u64,
    alarm: u64,
    load: u64,
    last_cycles: u64,
    tick_remainder: u64,
    level: bool,
    wait: Wait,
}

/// What event passes need of LACT until its alarm. Counting up to a time and
/// then on to another is counting to that one, so passes before the alarm
/// only note how far they would have counted, with [`Lact::settle`] to do it
/// before anything changes that it depends on.
#[derive(Clone, Copy, Default)]
struct Wait {
    /// Counting to an earlier time fires no alarm. Zero: not looked ahead.
    until: u64,
    /// flexe has counted up to here.
    passed: u64,
    /// [`Peripherals::lact_rate`] while it does.
    rate: u64,
}

impl Lact {
    /// Count up to where flexe has, at the rate until then, and wait no more.
    fn settle(&mut self) {
        if self.wait.until == 0 {
            return;
        }
        let elapsed = self.wait.passed - self.last_cycles;
        self.last_cycles = self.wait.passed;
        if self.wait.rate != 0 {
            let (ticks, remainder) = apb_ticks(elapsed, self.tick_remainder, self.wait.rate);
            self.tick_remainder = remainder;
            self.counter = if self.config & LACT_INCREASE != 0 {
                self.counter.wrapping_add(ticks)
            } else {
                self.counter.wrapping_sub(ticks)
            };
        }
        self.wait = Wait::default();
    }

    /// The cycles until the alarm, at `rate`. A compare already passed does
    /// not retrigger.
    fn cycles_left(&self, rate: u64) -> Option<u64> {
        let now = self.counter;
        let increase = self.config & LACT_INCREASE != 0;
        if (increase && self.alarm <= now) || (!increase && self.alarm >= now) {
            return None;
        }
        let ticks = self.alarm.abs_diff(now);
        Some(cycles_until(ticks, self.tick_remainder, rate))
    }

    /// Just counted up to `last_cycles`, at `rate`: look ahead to the alarm.
    fn look_ahead(&mut self, rate: u64) {
        let until = if rate == 0 || self.config & LACT_ALARM_EN == 0 {
            u64::MAX
        } else if self.tick_remainder >= rate {
            // The rate has just gone up: ticks are due with no time passing.
            0
        } else {
            // Past the alarm, the counter may yet come round to it.
            let cycles = self.cycles_left(rate);
            cycles.map_or(0, |n| self.last_cycles.saturating_add(n))
        };
        self.wait = Wait {
            until,
            passed: self.last_cycles,
            rate,
        };
    }
}

#[derive(Clone, Copy, Default)]
struct RtcCal {
    started: bool,
    reads_since: u32,
}

#[derive(Default)]
pub struct Timg {
    group: [Group; 2],
    wdt: [Wdt; 2],
    lact: [Lact; 2],
    rtc_cal: [RtcCal; 2],
    alarm_active: bool,
}

fn timer_level_source(group: usize, timer: usize) -> usize {
    if group == 0 { 14 + timer } else { 18 + timer }
}

fn timer_edge_source(group: usize, timer: usize) -> usize {
    if group == 0 { 58 + timer } else { 62 + timer }
}

fn wdt_level_source(group: usize) -> usize {
    if group == 0 { 16 } else { 20 }
}

fn wdt_edge_source(group: usize) -> usize {
    if group == 0 { 60 } else { 64 }
}

fn lact_level_source(group: usize) -> usize {
    if group == 0 { 17 } else { 21 }
}

fn lact_edge_source(group: usize) -> usize {
    if group == 0 { 61 } else { 65 }
}

fn timer_divider(timer: &Timer) -> u64 {
    match (timer.config >> 13) & 0xFFFF {
        0 => 65536,
        d => d as u64,
    }
}

fn lact_divider(lact: &Lact) -> u64 {
    match (lact.config >> 13) & 0xFFFF {
        0 => 65536,
        d => d.max(2) as u64,
    }
}

/// flexe `timg_cpu_mhz`: unlike the ROM stubs, 240 when unset.
fn cpu_mhz(mem: &Memory) -> u64 {
    let mhz = mem.ram_read32(CPU_TICKS_PER_US_ADDR).unwrap_or(0);
    if (10..=240).contains(&mhz) {
        mhz as u64
    } else {
        240
    }
}

/// APB ticks in `elapsed` CPU cycles plus a carried remainder:
/// (ticks, new remainder).
fn apb_ticks(elapsed: u64, remainder: u64, denominator: u64) -> (u64, u64) {
    let product = if elapsed > (u64::MAX - remainder) / APB_CLOCK_MHZ {
        u64::MAX
    } else {
        remainder + elapsed * APB_CLOCK_MHZ
    };
    (product / denominator, product % denominator)
}

/// CPU cycles until `ticks` more APB ticks, given a carried remainder.
fn cycles_until(ticks: u64, remainder: u64, denominator: u64) -> u64 {
    let needed = ticks.saturating_mul(denominator);
    if needed <= remainder {
        return 1;
    }
    (needed - remainder).div_ceil(APB_CLOCK_MHZ)
}

impl Timg {
    pub fn new() -> Timg {
        let mut t = Timg::default();
        for group in 0..2 {
            t.reset_state(group, 0);
        }
        t
    }

    fn reset_state(&mut self, group: usize, cycles: u64) {
        self.group[group] = Group {
            date: DATE_RESET,
            ..Group::default()
        };
        self.wdt[group] = Wdt::default();
        self.rtc_cal[group] = RtcCal::default();
        self.lact[group] = Lact {
            config: LACT_CONFIG_RESET,
            last_cycles: cycles,
            ..Lact::default()
        };
        for timer in &mut self.group[group].timer {
            *timer = Timer {
                config: TIMER_CONFIG_RESET,
                last_cycles: cycles,
                ..Timer::default()
            };
        }
    }

    /// Count the LACTs up to where flexe has, so that the next look does as
    /// flexe's would. Returns whether either was waiting.
    #[cfg(test)]
    pub fn settle_lacts(&mut self) -> bool {
        let waiting = self.lact.iter().any(|l| l.wait.until != 0);
        for lact in &mut self.lact {
            lact.settle();
        }
        waiting
    }

    /// Re-anchor the counters at the clock's time (flexe
    /// `periph_attach_cpus`).
    pub fn anchor(&mut self, cycles: u64) {
        for group in 0..2 {
            self.lact[group].settle();
            self.lact[group].last_cycles = cycles;
            for timer in &mut self.group[group].timer {
                timer.last_cycles = cycles;
            }
        }
    }
}

impl Peripherals {
    fn timg_group_clocked(&self, group: usize) -> bool {
        let bit = if group == 0 {
            TIMG0_MODULE_BIT
        } else {
            TIMG1_MODULE_BIT
        };
        self.dport.perip_clk_en & bit != 0 && self.dport.perip_rst_en & bit == 0
    }

    fn timg_now(&mut self) -> u64 {
        let ccount = self.ccounts();
        self.timg_clock.now(ccount)
    }

    /// flexe `timg_drive_source`: touch a source only when its level changes.
    fn timg_drive_source(&mut self, source: usize, active: bool) {
        if self.intr.source_level(source) == active {
            return;
        }
        if active {
            self.assert_interrupt(source);
        } else {
            self.deassert_interrupt(source);
        }
    }

    fn timg_update_timer_irq(&mut self, group: usize, timer: usize) {
        let bit = 1 << timer;
        let g = &self.timg.group[group];
        let active = g.int_raw & g.int_ena & bit != 0;
        let config = g.timer[timer].config;
        self.timg_drive_source(
            timer_level_source(group, timer),
            active && config & TIMER_LEVEL_INT_EN != 0,
        );
        self.timg_drive_source(
            timer_edge_source(group, timer),
            active && config & TIMER_EDGE_INT_EN != 0,
        );
    }

    fn timg_update_wdt_irq(&mut self, group: usize) {
        let g = &self.timg.group[group];
        let active = g.int_raw & g.int_ena & WDT_INT_BIT != 0;
        let config = self.timg.wdt[group].config[0];
        self.timg_drive_source(wdt_level_source(group), active && config & (1 << 21) != 0);
        self.timg_drive_source(wdt_edge_source(group), active && config & (1 << 22) != 0);
    }

    fn timg_update_lact_irq(&mut self, group: usize) {
        let g = &self.timg.group[group];
        let active = g.int_raw & g.int_ena & LACT_INT_BIT != 0;
        let config = self.timg.lact[group].config;
        let level = active && config & LACT_LEVEL_INT_EN != 0;
        self.timg.lact[group].level = level;
        self.timg_drive_source(lact_level_source(group), level);
        self.timg_drive_source(
            lact_edge_source(group),
            active && config & LACT_EDGE_INT_EN != 0,
        );
    }

    fn timg_update_group_irqs(&mut self, group: usize) {
        for timer in 0..TIMER_COUNT {
            self.timg_update_timer_irq(group, timer);
        }
        self.timg_update_wdt_irq(group);
        self.timg_update_lact_irq(group);
    }

    fn timg_refresh_alarm_active(&mut self) {
        self.timg.alarm_active = (0..2).any(|group| {
            let g = &self.timg.group[group];
            self.timg_group_clocked(group)
                && (0..TIMER_COUNT).any(|t| {
                    let config = g.timer[t].config;
                    config & TIMER_EN != 0
                        && config & TIMER_ALARM_EN != 0
                        && config & (TIMER_LEVEL_INT_EN | TIMER_EDGE_INT_EN) != 0
                        && g.int_ena & (1 << t) != 0
                })
        });
    }

    fn timg_fire_alarm(&mut self, group: usize, t: usize) {
        let timer = &mut self.timg.group[group].timer[t];
        timer.config &= !TIMER_ALARM_EN;
        if timer.config & TIMER_AUTORELOAD != 0 {
            timer.counter = timer.load;
        }
        self.timg.group[group].int_raw |= 1 << t;
        self.timg_update_timer_irq(group, t);
        self.timg_refresh_alarm_active();
    }

    fn timg_advance_timer_ticks(&mut self, group: usize, t: usize, mut ticks: u64) {
        let mut events = 0u32;
        while ticks != 0 {
            let timer = &mut self.timg.group[group].timer[t];
            let increase = timer.config & TIMER_INCREASE != 0;
            let alarm_enabled = timer.config & TIMER_ALARM_EN != 0;
            let distance = if increase {
                timer.alarm.wrapping_sub(timer.counter)
            } else {
                timer.counter.wrapping_sub(timer.alarm)
            };

            // Equality at the start is not a new edge.
            if !alarm_enabled || distance == 0 || ticks < distance {
                timer.counter = if increase {
                    timer.counter.wrapping_add(ticks)
                } else {
                    timer.counter.wrapping_sub(ticks)
                };
                break;
            }

            timer.counter = timer.alarm;
            ticks -= distance;
            self.timg_fire_alarm(group, t);

            let timer = &mut self.timg.group[group].timer[t];
            events += 1;
            if events > 1_000_000 {
                timer.counter = if timer.config & TIMER_INCREASE != 0 {
                    timer.counter.wrapping_add(ticks)
                } else {
                    timer.counter.wrapping_sub(ticks)
                };
                break;
            }
            if timer.config & TIMER_EN == 0 || !self.timg_group_clocked(group) {
                break;
            }
        }
    }

    fn timg_sync_timer_to(&mut self, mem: &Memory, group: usize, t: usize, now: u64) {
        let clocked = self.timg_group_clocked(group);
        let timer = &mut self.timg.group[group].timer[t];
        let elapsed = now.saturating_sub(timer.last_cycles);
        timer.last_cycles = now;
        if timer.config & TIMER_EN == 0 || !clocked {
            return;
        }

        let denominator = cpu_mhz(mem) * timer_divider(timer);
        let (ticks, remainder) = apb_ticks(elapsed, timer.tick_remainder, denominator);
        timer.tick_remainder = remainder;
        if ticks != 0 {
            self.timg_advance_timer_ticks(group, t, ticks);
        }
    }

    fn timg_sync_group_to(&mut self, mem: &Memory, group: usize, now: u64) {
        for t in 0..TIMER_COUNT {
            self.timg_sync_timer_to(mem, group, t, now);
        }
    }

    /// flexe `timg_sync_all_to(p, timg_now_cycles(p))`.
    pub(super) fn timg_sync_all(&mut self, mem: &Memory) {
        let now = self.timg_now();
        for group in 0..2 {
            self.timg_sync_group_to(mem, group, now);
        }
    }

    pub(super) fn timg_next_fire(&mut self, mem: &Memory, core: usize) -> u32 {
        if !self.timg.alarm_active {
            return u32::MAX;
        }
        self.timg_sync_all(mem);

        let mhz = cpu_mhz(mem);
        let mut best: Option<u64> = None;
        for group in 0..2 {
            if !self.timg_group_clocked(group) {
                continue;
            }
            let g = &self.timg.group[group];
            for (t, timer) in g.timer.iter().enumerate() {
                let config = timer.config;
                if config & TIMER_EN == 0
                    || config & TIMER_ALARM_EN == 0
                    || config & (TIMER_LEVEL_INT_EN | TIMER_EDGE_INT_EN) == 0
                    || g.int_ena & (1 << t) == 0
                {
                    continue;
                }

                let ticks = if config & TIMER_INCREASE != 0 {
                    timer.alarm.wrapping_sub(timer.counter)
                } else {
                    timer.counter.wrapping_sub(timer.alarm)
                };
                if ticks == 0 {
                    continue;
                }
                let distance =
                    cycles_until(ticks, timer.tick_remainder, mhz * timer_divider(timer));
                best = Some(best.map_or(distance, |b| b.min(distance)));
            }
        }

        match best {
            None => u32::MAX,
            Some(d) => self.cores[core]
                .ccount
                .wrapping_add(d.min(i32::MAX as u64 - 1) as u32),
        }
    }

    pub(super) fn timg_eval_events(&mut self, mem: &Memory) {
        if self.timg.alarm_active {
            self.timg_sync_all(mem);
        }
    }

    pub(super) fn timg_kick(&mut self, mem: &Memory) {
        self.timg_refresh_alarm_active();
        self.kick(mem, EventSource::Timg);
    }

    fn lact_kick(&mut self, mem: &Memory) {
        self.kick(mem, EventSource::Lact);
    }

    pub(super) fn timg_reset_group(&mut self, group: usize) {
        for t in 0..TIMER_COUNT {
            self.deassert_interrupt(timer_level_source(group, t));
            self.deassert_interrupt(timer_edge_source(group, t));
        }
        self.deassert_interrupt(wdt_level_source(group));
        self.deassert_interrupt(wdt_edge_source(group));
        self.deassert_interrupt(lact_level_source(group));
        self.deassert_interrupt(lact_edge_source(group));

        let cycles = self.timg_clock.cycles;
        self.timg.reset_state(group, cycles);
    }

    /// flexe `periph_lact_counter_at_ccount`: LACT as `core` would read it
    /// `ahead` cycles from now, without advancing anything.
    pub fn lact_counter_at(
        &self,
        mem: &Memory,
        core: usize,
        group: usize,
        ahead: u32,
    ) -> Option<u64> {
        let now = self.timg_clock.peek_ahead(self.ccounts(), core, ahead)?;
        let rate = self.lact_rate(mem, group);
        let settled;
        let mut lact = &self.timg.lact[group];
        if lact.wait.until != 0 && lact.wait.rate != rate {
            let mut l = *lact;
            l.settle();
            settled = l;
            lact = &settled;
        }

        let mut value = lact.counter;
        if rate != 0 {
            let elapsed = now.saturating_sub(lact.last_cycles);
            let (ticks, _) = apb_ticks(elapsed, lact.tick_remainder, rate);
            value = if lact.config & LACT_INCREASE != 0 {
                value.wrapping_add(ticks)
            } else {
                value.wrapping_sub(ticks)
            };
        }
        Some(value)
    }

    /// What LACT counts by: a tick for every this many of 80 per CPU cycle.
    /// Zero if it does not count.
    fn lact_rate(&self, mem: &Memory, group: usize) -> u64 {
        let lact = &self.timg.lact[group];
        if lact.config & LACT_EN == 0 || !self.timg_group_clocked(group) {
            return 0;
        }
        cpu_mhz(mem) * lact_divider(lact)
    }

    fn lact_sync_to(&mut self, mem: &Memory, group: usize, now: u64) {
        let rate = self.lact_rate(mem, group);
        let lact = &mut self.timg.lact[group];
        if lact.wait.rate == rate {
            lact.wait = Wait::default();
        } else {
            lact.settle();
        }
        let elapsed = now.saturating_sub(lact.last_cycles);
        lact.last_cycles = now;
        if rate == 0 {
            return;
        }

        let (mut ticks, remainder) = apb_ticks(elapsed, lact.tick_remainder, rate);
        lact.tick_remainder = remainder;
        if ticks == 0 {
            return;
        }

        let increase = lact.config & LACT_INCREASE != 0;
        let distance = if increase {
            lact.alarm.wrapping_sub(lact.counter)
        } else {
            lact.counter.wrapping_sub(lact.alarm)
        };
        let fire = lact.config & LACT_ALARM_EN != 0 && distance != 0 && ticks >= distance;
        if !fire {
            lact.counter = if increase {
                lact.counter.wrapping_add(ticks)
            } else {
                lact.counter.wrapping_sub(ticks)
            };
            return;
        }

        lact.counter = lact.alarm;
        ticks -= distance;
        lact.config &= !LACT_ALARM_EN;
        if lact.config & LACT_AUTORELOAD != 0 {
            lact.counter = lact.load;
        }
        self.timg.group[group].int_raw |= LACT_INT_BIT;
        self.timg_update_lact_irq(group);

        // ALARM_EN is one-shot; the rest of the ticks still count.
        let lact = &mut self.timg.lact[group];
        lact.counter = if lact.config & LACT_INCREASE != 0 {
            lact.counter.wrapping_add(ticks)
        } else {
            lact.counter.wrapping_sub(ticks)
        };
    }

    fn lact_counter(&mut self, mem: &Memory, group: usize) -> u64 {
        let now = self.timg_now();
        self.lact_sync_to(mem, group, now);
        self.timg.lact[group].counter
    }

    fn lact_eval_irq(&mut self, mem: &Memory, group: usize) {
        self.lact_counter(mem, group);
        self.timg_update_lact_irq(group);
    }

    /// Whether counting LACT up to `now` finds no alarm due. It is then left
    /// for later.
    fn lact_waits(&mut self, mem: &Memory, group: usize, now: u64) -> bool {
        let rate = self.lact_rate(mem, group);
        let wait = &mut self.timg.lact[group].wait;
        let waits = now < wait.until && rate == wait.rate;
        if waits {
            wait.passed = now;
        }
        waits
    }

    /// LACT has just been counted up to now: see how long it can wait.
    fn lact_look_ahead(&mut self, mem: &Memory, group: usize) {
        let rate = self.lact_rate(mem, group);
        self.timg.lact[group].look_ahead(rate);
    }

    pub(super) fn lact_next_fire(&mut self, mem: &Memory, core: usize) -> u32 {
        let mut best = u32::MAX as u64;
        for group in 0..2 {
            let config = self.timg.lact[group].config;
            if config & LACT_ALARM_EN == 0
                || config & LACT_EN == 0
                || !self.timg_group_clocked(group)
            {
                continue;
            }
            if self.timg.group[group].int_raw & LACT_INT_BIT != 0 {
                continue;
            }

            let now = self.timg_now();
            let cycles = if self.lact_waits(mem, group, now) {
                // It is enabled, so waiting is waiting for the alarm.
                Some(self.timg.lact[group].wait.until - now)
            } else {
                self.lact_sync_to(mem, group, now);
                let divider = lact_divider(&self.timg.lact[group]);
                let cycles = self.timg.lact[group].cycles_left(cpu_mhz(mem) * divider);
                self.lact_look_ahead(mem, group);
                cycles
            };
            let Some(cycles) = cycles else {
                continue;
            };
            let event = (self.cores[core].ccount as u64 + cycles).min(u32::MAX as u64);
            best = best.min(event);
        }
        best as u32
    }

    pub(super) fn lact_eval_events(&mut self, mem: &Memory) {
        let now = self.timg_now();
        for group in 0..2 {
            if !self.lact_waits(mem, group, now) {
                self.lact_eval_irq(mem, group);
                self.lact_look_ahead(mem, group);
            }
        }
    }

    pub(super) fn timg_read(&mut self, mem: &Memory, addr: u32) -> u32 {
        let group = (addr >= TIMG1_BASE) as usize;
        let off = addr - if group == 1 { TIMG1_BASE } else { TIMG0_BASE };
        let now = self.timg_now();
        self.timg_sync_group_to(mem, group, now);

        if off < 0x48 {
            let timer = &self.timg.group[group].timer[(off / TIMER_STRIDE) as usize];
            return match off % TIMER_STRIDE {
                0x00 => timer.config,
                0x04 => timer.latched as u32,
                0x08 => (timer.latched >> 32) as u32,
                0x10 => timer.alarm as u32,
                0x14 => (timer.alarm >> 32) as u32,
                0x18 => timer.load as u32,
                0x1C => (timer.load >> 32) as u32,
                _ => 0,
            };
        }

        match off {
            0x048..=0x05C => self.timg.wdt[group].config[((off - 0x48) / 4) as usize],
            0x064 => self.timg.wdt[group].protect,
            0x068 => {
                // RTCCALICFG: not ready on the first read after a start.
                let cal = &mut self.timg.rtc_cal[group];
                if cal.started {
                    cal.reads_since += 1;
                    if cal.reads_since <= 1 {
                        return 0;
                    }
                    cal.started = false;
                }
                0x8000
            }
            // RTCCALICFG1: about 267 XTAL cycles per slow clock.
            0x06C => 267 << 7,
            0x070 => self.timg.lact[group].config,
            0x074 => self.timg.lact[group].rtc,
            0x078 => self.lact_counter(mem, group) as u32,
            0x07C => (self.lact_counter(mem, group) >> 32) as u32,
            0x084 => self.timg.lact[group].alarm as u32,
            0x088 => (self.timg.lact[group].alarm >> 32) as u32,
            0x08C => self.timg.lact[group].load as u32,
            0x090 => (self.timg.lact[group].load >> 32) as u32,
            0x098 => self.timg.group[group].int_ena,
            0x09C => {
                self.lact_eval_irq(mem, group);
                self.timg.group[group].int_raw
            }
            0x0A0 => {
                self.lact_eval_irq(mem, group);
                self.timg.group[group].int_raw & self.timg.group[group].int_ena
            }
            0x0F8 => self.timg.group[group].date,
            0x0FC => self.timg.group[group].regclk,
            _ => 0,
        }
    }

    pub(super) fn timg_write(&mut self, mem: &Memory, addr: u32, val: u32) {
        let group = (addr >= TIMG1_BASE) as usize;
        let off = addr - if group == 1 { TIMG1_BASE } else { TIMG0_BASE };
        let now = self.timg_now();
        self.timg_sync_group_to(mem, group, now);

        if off < 0x48 {
            let t = (off / TIMER_STRIDE) as usize;
            let timer = &mut self.timg.group[group].timer[t];
            match off % TIMER_STRIDE {
                0x00 => {
                    let old = timer.config;
                    timer.config = val & TIMER_CONFIG_MASK;
                    if (old ^ timer.config) & (0xFFFF << 13) != 0 {
                        timer.tick_remainder = 0;
                    }
                    self.timg_update_timer_irq(group, t);
                    self.timg_kick(mem);
                }
                0x0C => timer.latched = timer.counter,
                0x10 => {
                    timer.alarm = (timer.alarm & !0xFFFF_FFFF) | val as u64;
                    self.timg_kick(mem);
                }
                0x14 => {
                    timer.alarm = (timer.alarm & 0xFFFF_FFFF) | (val as u64) << 32;
                    self.timg_kick(mem);
                }
                0x18 => timer.load = (timer.load & !0xFFFF_FFFF) | val as u64,
                0x1C => timer.load = (timer.load & 0xFFFF_FFFF) | (val as u64) << 32,
                0x20 => {
                    timer.counter = timer.load;
                    timer.tick_remainder = 0;
                    self.timg_kick(mem);
                }
                _ => {}
            }
            return;
        }

        match off {
            0x048 => {
                self.timg.wdt[group].config[0] = val;
                self.timg_update_wdt_irq(group);
            }
            0x04C..=0x05C => self.timg.wdt[group].config[((off - 0x48) / 4) as usize] = val,
            0x064 => self.timg.wdt[group].protect = val,
            0x068 => {
                self.timg.rtc_cal[group] = RtcCal {
                    started: true,
                    reads_since: 0,
                }
            }
            0x070 => {
                self.lact_sync_to(mem, group, now);
                let lact = &mut self.timg.lact[group];
                let old = lact.config;
                lact.config = val;
                if (old ^ val) & (0xFFFF << 13) != 0 {
                    lact.tick_remainder = 0;
                }
                self.lact_eval_irq(mem, group);
                self.lact_kick(mem);
            }
            0x074 => self.timg.lact[group].rtc = val,
            0x084 | 0x088 => {
                let lact = &mut self.timg.lact[group];
                lact.settle();
                lact.alarm = if off == 0x084 {
                    (lact.alarm & !0xFFFF_FFFF) | val as u64
                } else {
                    (lact.alarm & 0xFFFF_FFFF) | (val as u64) << 32
                };
                self.lact_eval_irq(mem, group);
                self.lact_kick(mem);
            }
            0x08C => {
                let lact = &mut self.timg.lact[group];
                lact.load = (lact.load & !0xFFFF_FFFF) | val as u64;
            }
            0x090 => {
                let lact = &mut self.timg.lact[group];
                lact.load = (lact.load & 0xFFFF_FFFF) | (val as u64) << 32;
            }
            0x094 => {
                let lact = &mut self.timg.lact[group];
                lact.settle();
                lact.counter = lact.load;
                lact.last_cycles = now;
                lact.tick_remainder = 0;
                self.lact_eval_irq(mem, group);
                self.lact_kick(mem);
            }
            0x098 | 0x0A4 => {
                let g = &mut self.timg.group[group];
                if off == 0x098 {
                    g.int_ena = val & INT_VALID_MASK;
                } else {
                    g.int_raw &= !(val & INT_VALID_MASK);
                }
                self.lact_counter(mem, group);
                self.timg_update_group_irqs(group);
                self.timg_kick(mem);
            }
            0x0F8 => self.timg.group[group].date = val & 0x0FFF_FFFF,
            0x0FC => self.timg.group[group].regclk = val & (1 << 31),
            _ => {}
        }
    }
}
