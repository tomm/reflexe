//! Synchronous guest calls from ROM stubs (flexe `guest_call8`).
//!
//! A stub that stands for a ROM routine calling back into the firmware (the
//! newlib syscall table, for one) runs the callee here: CALL8 on a private
//! stack, interpreted to its return, with the interrupted core's
//! architectural state restored afterwards. Guest memory writes and elapsed
//! time stay.
//!
//! Calls nest when a callee calls the ROM. Each level runs on a fresh page
//! at the same address, and the outer level's page returns afterwards.

use super::RomStubs;
use crate::bus::Bus;
use crate::cpu::{Cpu, SpillState, ps};
use crate::interp;
use crate::target::Backing;

const STACK_BASE: u32 = 0x7FFF_0000;
const STACK_SIZE: u32 = 0x1000;
const STACK_TOP: u32 = STACK_BASE + STACK_SIZE;
const STACK_ROOT: u32 = STACK_TOP - 48;
const SENTINEL: u32 = 0x4000_1FF8;
const MAX_ARGS: usize = 6;

/// Nesting levels with a stack page of their own in the backing.
const MAX_DEPTH: u32 = Backing::GuestCall.default_size() / STACK_SIZE;

/// Everything a guest call may change that the interrupted code owns.
struct Saved {
    ar: [u32; 64],
    mr: [u32; 4],
    fr: [u32; 16],
    window_callsize: [u8; 16],
    spill: Box<SpillState>,
    pc: u32,
    prev_pc: u32,
    ps: u32,
    windowbase: u32,
    windowstart: u32,
    sar: u32,
    lbeg: u32,
    lend: u32,
    lcount: u32,
    br: u32,
    acclo: u32,
    acchi: u32,
    expstate: u32,
    threadptr: u32,
    fcr: u32,
    fsr: u32,
    f64r_lo: u32,
    f64r_hi: u32,
    f64s: u32,
    cpenable: u32,
    running: bool,
    halted: bool,
    exception: bool,
    pc_written: bool,
    irq_check: bool,
}

impl Saved {
    fn take(cpu: &Cpu) -> Saved {
        Saved {
            ar: cpu.ar.all(),
            mr: cpu.mr,
            fr: cpu.fr,
            window_callsize: cpu.ar.callsizes(),
            spill: cpu.spill.clone(),
            pc: cpu.pc,
            prev_pc: cpu.prev_pc,
            ps: cpu.ps,
            windowbase: cpu.windowbase,
            windowstart: cpu.windowstart,
            sar: cpu.sar,
            lbeg: cpu.lbeg,
            lend: cpu.lend,
            lcount: cpu.lcount,
            br: cpu.br,
            acclo: cpu.acclo,
            acchi: cpu.acchi,
            expstate: cpu.expstate,
            threadptr: cpu.threadptr,
            fcr: cpu.fcr,
            fsr: cpu.fsr,
            f64r_lo: cpu.f64r_lo,
            f64r_hi: cpu.f64r_hi,
            f64s: cpu.f64s,
            cpenable: cpu.cpenable,
            running: cpu.running,
            halted: cpu.halted,
            exception: cpu.exception,
            pc_written: cpu.pc_written,
            irq_check: cpu.irq_check,
        }
    }

    /// Put the state back. A completed call stands for event delivery,
    /// which wakes WAITI, so it leaves the core unhalted.
    fn restore(self, cpu: &mut Cpu, completed: bool) {
        cpu.ar.set_all(&self.ar);
        cpu.mr = self.mr;
        cpu.fr = self.fr;
        cpu.ar.set_callsizes(&self.window_callsize);
        cpu.spill = self.spill;
        cpu.pc = self.pc;
        cpu.prev_pc = self.prev_pc;
        cpu.ps = self.ps;
        cpu.windowbase = self.windowbase;
        cpu.windowstart = self.windowstart;
        cpu.sar = self.sar;
        cpu.lbeg = self.lbeg;
        cpu.lend = self.lend;
        cpu.lcount = self.lcount;
        cpu.br = self.br;
        cpu.acclo = self.acclo;
        cpu.acchi = self.acchi;
        cpu.expstate = self.expstate;
        cpu.threadptr = self.threadptr;
        cpu.fcr = self.fcr;
        cpu.fsr = self.fsr;
        cpu.f64r_lo = self.f64r_lo;
        cpu.f64r_hi = self.f64r_hi;
        cpu.f64s = self.f64s;
        cpu.cpenable = self.cpenable;
        cpu.running = self.running;
        cpu.halted = if completed { false } else { self.halted };
        cpu.exception = self.exception;
        cpu.pc_written = self.pc_written;
        cpu.irq_check = self.irq_check;
        cpu.window_hazard_refresh();
    }
}

impl RomStubs {
    /// Call the firmware function at `entry` with CALL8 and up to six
    /// arguments; its a2 on return, or None if it faulted, stopped or ran
    /// past `limit` dispatches.
    pub(super) fn guest_call8(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        entry: u32,
        args: &[u32],
        limit: u32,
    ) -> Option<u32> {
        let depth = self.guest_call_depth;
        if entry == 0 || limit == 0 || args.len() > MAX_ARGS || depth >= MAX_DEPTH {
            return None;
        }

        let page = depth * STACK_SIZE;
        bus.mem.backing_mut(Backing::GuestCall)[page as usize..(page + STACK_SIZE) as usize]
            .fill(0);
        bus.mem
            .set_data_page(STACK_BASE, Some((Backing::GuestCall, page)));
        self.guest_call_depth += 1;
        let saved = Saved::take(cpu);

        cpu.ar.set_all(&[0; 64]);
        cpu.ar.set_callsizes(&[0; 16]);
        *cpu.spill = SpillState::default();
        cpu.windowbase = 0;
        cpu.windowstart = 1;
        cpu.ps = ps::WOE | 15 | (2 << ps::CALLINC_SHIFT);

        // ESP-IDF's SET_STACK bootstrap frame: the overflow and underflow
        // vectors follow the caller SP at [a1-12].
        bus.write32(STACK_ROOT - 12, STACK_TOP);
        cpu.set_a(1, STACK_ROOT);
        cpu.set_a(8, (2 << 30) | (SENTINEL & 0x3FFF_FFFF));
        for (i, &a) in args.iter().enumerate() {
            cpu.set_a(10 + i as u32, a);
        }
        cpu.pc = entry;
        cpu.running = true;
        cpu.halted = false;
        cpu.exception = false;
        cpu.pc_written = true;
        cpu.irq_check = false;
        cpu.window_hazard_refresh();

        let mut result = None;
        for _ in 0..limit {
            if cpu.pc == SENTINEL {
                result = Some(cpu.a(10));
                break;
            }
            if !cpu.running || cpu.exception {
                break;
            }
            interp::step(cpu, bus, self);
        }

        saved.restore(cpu, result.is_some());
        self.guest_call_depth -= 1;
        let outer = (depth > 0).then(|| (Backing::GuestCall, page - STACK_SIZE));
        bus.mem.set_data_page(STACK_BASE, outer);
        result
    }
}
