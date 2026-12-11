//! One-shot device callbacks on the shared timeline (flexe
//! `periph_schedule_deferred_us` and the DEFERRED event source).

use super::{EventSource, Peripherals};
use crate::mem::Memory;

const SLOT_COUNT: usize = 16;

/// flexe identifies a deferred callback by (function, context).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Deferred {
    UartRxTimeout(usize),
}

#[derive(Clone, Copy, Default)]
pub struct Slot {
    what: Option<Deferred>,
    deadline: u64,
    armed: bool,
}

pub fn new_slots() -> [Slot; SLOT_COUNT] {
    [Slot::default(); SLOT_COUNT]
}

/// flexe `xtensa_cpu_freq_mhz` on the PRO CPU: the firmware's
/// ticks-per-microsecond word, else the target's 160 MHz default.
fn cpu_freq_mhz(mem: &Memory) -> u64 {
    let mhz = mem
        .ram_read32(super::timg::CPU_TICKS_PER_US_ADDR)
        .unwrap_or(0);
    if (10..=240).contains(&mhz) {
        mhz as u64
    } else {
        160
    }
}

impl Peripherals {
    /// Run `what` `delay_us` microseconds from now, replacing a pending
    /// run of it. Fails silently, as flexe does, when every slot is armed.
    pub(super) fn schedule_deferred_us(&mut self, mem: &Memory, delay_us: u64, what: Deferred) {
        // A slot already holding `what` wins over the first free one.
        let mut slot = None;
        for (i, s) in self.deferred.iter().enumerate() {
            if s.what == Some(what) {
                slot = Some(i);
                break;
            }
            if slot.is_none() && !s.armed {
                slot = Some(i);
            }
        }
        let Some(slot) = slot else {
            return;
        };

        let delay = delay_us.saturating_mul(cpu_freq_mhz(mem));
        let now = self.event_clock.now(self.ccounts());
        self.deferred[slot] = Slot {
            what: Some(what),
            deadline: now.saturating_add(delay),
            armed: true,
        };
        self.kick(mem, EventSource::Deferred);
    }

    /// flexe `periph_cancel_deferred`. Kicks even when nothing was pending.
    pub(super) fn cancel_deferred(&mut self, mem: &Memory, what: Deferred) {
        for s in &mut self.deferred {
            if s.what == Some(what) {
                *s = Slot::default();
            }
        }
        self.kick(mem, EventSource::Deferred);
    }

    pub(super) fn deferred_next_fire(&mut self, core: usize) -> u32 {
        let best = self
            .deferred
            .iter()
            .filter(|s| s.armed)
            .map(|s| s.deadline)
            .min();
        match best {
            Some(deadline) => self
                .event_clock
                .deadline_ccount(self.ccounts(), core, deadline),
            None => u32::MAX,
        }
    }

    pub(super) fn deferred_eval_events(&mut self, mem: &mut Memory) {
        let now = self.event_clock.now(self.ccounts());
        for i in 0..SLOT_COUNT {
            let s = self.deferred[i];
            if !s.armed || s.deadline > now {
                continue;
            }

            // flexe disarms but keeps (function, context) in the slot.
            self.deferred[i].armed = false;
            match s.what {
                Some(Deferred::UartRxTimeout(n)) => self.uart_rx_timeout_fire(n),
                None => {}
            }
        }
        self.kick(mem, EventSource::Deferred);
    }
}
