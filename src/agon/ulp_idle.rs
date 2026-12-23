//! Skipping the ULP's idle polling, exactly.
//!
//! Between CPU batches the ULP runs alone with the PS/2 devices, and its
//! PS/2 program spends most of that time going round a loop that finds
//! nothing to do. What a step does is a function of the ULP's state and of
//! the words it reads. So a pass of the program from a state back to that
//! state repeats itself, step for step and from any of its steps, as long
//! as:
//!
//! - every word it read still reads the same,
//! - every word it wrote already held what it wrote, so memory does not
//!   change, and it wrote only RTC slow memory,
//! - it read only RTC slow memory and registers that only the CPU or the
//!   board change,
//! - it did not wake the CPU,
//! - both PS/2 devices stay quiet, so their ticks do nothing.
//!
//! Such steps are then skipped: the ULP takes the state it would reach,
//! with its clocks and instructions counted, and nothing else changes.

use super::{Access, Ps2, ULP_TICKS_PER_US};
use crate::periph::ulp::{Ulp, UlpBus};
use crate::target::Backing;

/// RTC slow memory, where the ULP's program and data live.
const RTC_SLOW: std::ops::Range<u32> = 0x5000_0000..0x5000_2000;

/// Registers a skipped pass may read: RTCIO's RTC_GPIO_IN (the pads, which
/// only the CPU and the PS/2 devices change) and SENS_SAR_START_FORCE
/// (which only the CPU and the ULP's own start change).
const STEADY_REGISTERS: [u32; 2] = [0x3FF4_8424, 0x3FF4_882C];

/// A pass longer than this is not an idle loop worth recording.
const MAX_STEPS: usize = 256;

/// Steps to wait after a pass that cannot be skipped before recording
/// another.
const COOLDOWN: u32 = 1024;

/// Everything about the ULP that decides what it does next, but its clocks.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    r: [u16; 4],
    pc: u16,
    stage: u8,
    running: bool,
    zero: bool,
    overflow: bool,
}

impl State {
    fn of(ulp: &Ulp) -> State {
        State {
            r: ulp.r,
            pc: ulp.pc,
            stage: ulp.stage,
            running: ulp.running,
            zero: ulp.zero,
            overflow: ulp.overflow,
        }
    }

    fn set(&self, ulp: &mut Ulp) {
        ulp.r = self.r;
        ulp.pc = self.pc;
        ulp.stage = self.stage;
        ulp.running = self.running;
        ulp.zero = self.zero;
        ulp.overflow = self.overflow;
    }
}

/// A step of a pass: the state before it, and the ULP clocks and
/// instructions from the pass's start to it.
#[derive(Clone, Copy)]
struct Step {
    state: State,
    ticks: u64,
    instructions: u64,
}

/// A pass from its first step's state back to it: its steps, its length,
/// and what it read and wrote, which had these values throughout.
#[derive(Default)]
struct Pass {
    steps: Vec<Step>,
    ticks: u64,
    instructions: u64,
    /// In RTC slow memory: runs of bytes, by their offsets.
    runs: Vec<(usize, Vec<u8>)>,
    registers: Vec<(u32, u32)>,
}

impl Pass {
    /// Whether the pass would go the same way now, and change nothing.
    fn holds(&self, a: &mut Access) -> bool {
        let slow = a.bus.mem.backing(Backing::RtcSlow);
        let run_holds = |(at, bytes): &(usize, Vec<u8>)| slow[*at..].starts_with(bytes);
        self.runs.iter().all(run_holds)
            && self.registers.iter().all(|&(addr, v)| a.read32(addr) == v)
    }

    /// Take the words the pass read and wrote. False if one had two values.
    fn set_words(&mut self, mut words: Vec<(u32, u32)>) -> bool {
        words.sort_unstable();
        words.dedup();
        if words.windows(2).any(|w| w[0].0 == w[1].0) {
            return false;
        }
        for (addr, v) in words {
            if !RTC_SLOW.contains(&addr) {
                self.registers.push((addr, v));
                continue;
            }
            let at = (addr - RTC_SLOW.start) as usize;
            match self.runs.last_mut() {
                Some((from, bytes)) if *from + bytes.len() == at => bytes.extend(v.to_le_bytes()),
                _ => self.runs.push((at, v.to_le_bytes().to_vec())),
            }
        }
        true
    }

    /// The ULP clocks and instructions from step `from` on to step `to`,
    /// going round.
    fn between(&self, from: usize, to: usize) -> (u64, u64) {
        let (a, b) = (&self.steps[from], &self.steps[to]);
        if to >= from {
            (b.ticks - a.ticks, b.instructions - a.instructions)
        } else {
            (
                self.ticks - a.ticks + b.ticks,
                self.instructions - a.instructions + b.instructions,
            )
        }
    }
}

impl Pass {
    /// The first step, going round from step `from`, that is `ticks` or more
    /// after it; None if that is `from` itself, a lap later.
    fn first_after(&self, from: usize, ticks: u64) -> Option<usize> {
        let start = self.steps[from].ticks;
        let (before, on) = self.steps.split_at(from);
        let k = on.partition_point(|s| s.ticks - start < ticks);
        if k < on.len() {
            return Some(from + k);
        }
        let k = before.partition_point(|s| self.ticks - start + s.ticks < ticks);
        (k < from).then_some(k)
    }
}

/// A pass being recorded, and whether it can be skipped so far.
struct Recording {
    pass: Pass,
    /// Each word read or written, and its value.
    words: Vec<(u32, u32)>,
    ticks0: u64,
    instructions0: u64,
    steady: bool,
}

/// The ULP's bus during a recorded step: the accesses go through, and are
/// noted.
struct Recorder<'r, 'a> {
    a: &'r mut Access<'a>,
    rec: &'r mut Recording,
}

impl UlpBus for Recorder<'_, '_> {
    fn read32(&mut self, addr: u32) -> u32 {
        let v = self.a.read32(addr);
        if !RTC_SLOW.contains(&addr) && !STEADY_REGISTERS.contains(&addr) {
            self.rec.steady = false;
        }
        self.rec.words.push((addr, v));
        v
    }

    fn write32(&mut self, addr: u32, value: u32) {
        if !RTC_SLOW.contains(&addr) || self.a.read32(addr) != value {
            self.rec.steady = false;
        }
        self.rec.words.push((addr, value));
        self.a.write32(addr, value);
    }

    fn ulp_wake(&mut self) {
        self.rec.steady = false;
        self.a.ulp_wake();
    }
}

/// The last pass found to be skippable, and the one being recorded.
#[derive(Default)]
pub(super) struct Idle {
    pass: Option<Pass>,
    /// The step of the pass the ULP was last left at.
    at: usize,
    recording: Option<Recording>,
    cooldown: u32,
    /// Steps since the ULP was last at a step of the pass: when the program
    /// has moved on, the pass goes.
    misses: u32,
}

impl Idle {
    /// Skip the steps from the ULP's state that start before `end` (ULP
    /// clocks), if it is at a step of a known pass that holds and the PS/2
    /// devices stay quiet meanwhile. Returns whether it skipped any.
    pub(super) fn skip(
        &mut self,
        ulp: &mut Ulp,
        a: &mut Access,
        end: u64,
        devices: [&Ps2; 2],
    ) -> bool {
        let state = State::of(ulp);
        self.finish_recording(ulp, state);

        let Some(pass) = &self.pass else {
            self.maybe_record(ulp);
            return false;
        };
        // Mostly where it was left.
        let is_at = |s: &Step| s.state == state;
        let from = if pass.steps.get(self.at).is_some_and(is_at) {
            Some(self.at)
        } else {
            pass.steps.iter().position(is_at)
        };
        let Some(from) = from else {
            self.misses += 1;
            if self.misses > COOLDOWN {
                self.pass = None;
            }
            return false;
        };
        self.misses = 0;

        let us = ulp.ticks / ULP_TICKS_PER_US;
        let mut quiet_until = u64::MAX;
        for d in devices {
            match d.quiet_until(a, us) {
                Some(until) => quiet_until = quiet_until.min(until),
                None => return false,
            }
        }
        if !pass.holds(a) {
            self.pass = None;
            return false;
        }

        // Every skipped step starts before the bound: the batch's end, and
        // the first microsecond a device may wake. The ULP stops at the
        // first step that does not.
        let bound = end.min(quiet_until.saturating_mul(ULP_TICKS_PER_US));
        let room = bound.saturating_sub(ulp.ticks);
        let laps = room / pass.ticks;
        let rest = room - laps * pass.ticks;
        let (to, lap) = match pass.first_after(from, rest) {
            Some(k) => (k, laps),
            None => (from, laps + 1),
        };
        let (ticks, instructions) = pass.between(from, to);
        let ticks = lap * pass.ticks + ticks;
        if ticks == 0 {
            return false;
        }
        pass.steps[to].state.set(ulp);
        self.at = to;
        ulp.ticks += ticks;
        ulp.instructions += lap * pass.instructions + instructions;
        true
    }

    /// End a recording whose pass came back to where it started: keep it
    /// if it can be skipped.
    fn finish_recording(&mut self, ulp: &Ulp, state: State) {
        let back = self
            .recording
            .as_ref()
            .and_then(|r| r.pass.steps.first())
            .is_some_and(|s| s.state == state);
        if !back {
            return;
        }
        let mut r = self.recording.take().expect("checked above");
        if r.steady && r.pass.set_words(r.words) {
            r.pass.ticks = ulp.ticks - r.ticks0;
            r.pass.instructions = ulp.instructions - r.instructions0;
            self.pass = Some(r.pass);
            self.misses = 0;
        } else {
            self.cooldown = COOLDOWN;
        }
    }

    /// Start recording at the next step, unless recently refused.
    fn maybe_record(&mut self, ulp: &Ulp) {
        if self.recording.is_some() {
            return;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }
        self.recording = Some(Recording {
            pass: Pass::default(),
            words: Vec::new(),
            ticks0: ulp.ticks,
            instructions0: ulp.instructions,
            steady: true,
        });
    }

    /// One ULP step, recorded if a pass is being recorded.
    pub(super) fn step(&mut self, ulp: &mut Ulp, a: &mut Access) -> u32 {
        let Some(rec) = &mut self.recording else {
            return ulp.step(a);
        };
        if rec.pass.steps.len() == MAX_STEPS {
            self.recording = None;
            self.cooldown = COOLDOWN;
            return ulp.step(a);
        }
        rec.pass.steps.push(Step {
            state: State::of(ulp),
            ticks: ulp.ticks - rec.ticks0,
            instructions: ulp.instructions - rec.instructions0,
        });
        ulp.step(&mut Recorder { a, rec })
    }
}
