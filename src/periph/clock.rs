//! flexe's shared monotonic peripheral cycle clock (`periph_clock_t`).
//!
//! The two cores advance their own CCOUNT independently, so a device clock
//! accumulates each core's elapsed CCOUNT and publishes the maximum.
//! Sampling is idempotent and monotone: both cores may sample freely
//! without advancing a device twice.

#[derive(Clone, Copy, Default, Debug)]
pub struct PeriphClock {
    pub cycles: u64,
    core_cycles: [u64; 2],
    last_ccount: [u32; 2],
    valid: [bool; 2],
}

impl PeriphClock {
    /// Re-anchor at the cores' current CCOUNTs (flexe `periph_attach_cpus`).
    pub fn anchor(&mut self, ccount: [u32; 2]) {
        for core in 0..2 {
            self.core_cycles[core] = self.cycles;
            self.last_ccount[core] = ccount[core];
            self.valid[core] = true;
        }
    }

    /// flexe `periph_clock_now`: advance to the cores' CCOUNTs.
    #[inline]
    pub fn now(&mut self, ccount: [u32; 2]) -> u64 {
        // An event pass asks several times at one moment.
        if ccount == self.last_ccount && self.valid == [true; 2] {
            return self.cycles;
        }
        for (core, &now) in ccount.iter().enumerate() {
            if !self.valid[core] {
                self.last_ccount[core] = now;
                self.core_cycles[core] = self.cycles;
                self.valid[core] = true;
                continue;
            }

            let elapsed = now.wrapping_sub(self.last_ccount[core]);
            if elapsed < i32::MAX as u32 {
                self.core_cycles[core] = self.core_cycles[core].saturating_add(elapsed as u64);
            }
            self.last_ccount[core] = now;
            self.cycles = self.cycles.max(self.core_cycles[core]);
        }
        self.cycles
    }

    /// flexe `periph_clock_peek`: the time `now` would give, unchanged.
    pub fn peek(&self, ccount: [u32; 2]) -> u64 {
        let mut best = self.cycles;
        for (core, &now) in ccount.iter().enumerate() {
            if !self.valid[core] {
                continue;
            }
            let elapsed = now.wrapping_sub(self.last_ccount[core]);
            if elapsed >= i32::MAX as u32 {
                continue;
            }
            best = best.max(self.core_cycles[core].saturating_add(elapsed as u64));
        }
        best
    }

    /// How far `core` is behind the clock: 0 if it leads, or if its next
    /// sample would not simply add to it.
    pub fn lag(&self, ccount: [u32; 2], core: usize) -> u64 {
        let elapsed = ccount[core].wrapping_sub(self.last_ccount[core]);
        if !self.valid[core] || elapsed >= i32::MAX as u32 {
            return 0;
        }
        let own = self.core_cycles[core].saturating_add(elapsed as u64);

        // `peek`, but for this core, which does not lag itself.
        let mut now = self.cycles;
        let other = core ^ 1;
        let elapsed = ccount[other].wrapping_sub(self.last_ccount[other]);
        if self.valid[other] && elapsed < i32::MAX as u32 {
            now = now.max(self.core_cycles[other].saturating_add(elapsed as u64));
        }
        now.saturating_sub(own)
    }

    /// [`peek`](Self::peek) with `core` `ahead` cycles further on (flexe
    /// `periph_lact_counter_at_ccount`'s sampling). None when the future
    /// CCOUNT is not ahead of the clock's anchor.
    pub fn peek_ahead(&self, ccount: [u32; 2], core: usize, ahead: u32) -> Option<u64> {
        let mut now = self.peek(ccount);
        if self.valid[core] {
            let future = ccount[core].wrapping_add(ahead);
            let elapsed = future.wrapping_sub(self.last_ccount[core]);
            if elapsed >= i32::MAX as u32 {
                return None;
            }
            now = now.max(self.core_cycles[core].saturating_add(elapsed as u64));
        }
        Some(now)
    }

    /// flexe `periph_deadline_ccount`: a deadline on this clock in `core`'s
    /// CCOUNT frame.
    pub fn deadline_ccount(&mut self, ccount: [u32; 2], core: usize, deadline: u64) -> u32 {
        let now = self.now(ccount);
        let delta = deadline.saturating_sub(now).min(i32::MAX as u64);
        ccount[core].wrapping_add(delta as u32)
    }
}
