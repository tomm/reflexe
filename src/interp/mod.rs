//! The Xtensa LX6 interpreter: a port of flexe's `xtensa.c`.
//!
//! It is the reference engine and the JIT's fallback, so it reproduces
//! flexe's behaviour exactly, quirks included. flexe's predecode table, cached
//! dispatch and poll-spin collapse are left out. The first two only change
//! speed. Poll-spin changes timing, and the lockstep reference runs without it.

mod exec;
mod fp;
mod window;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use window::CANONICAL_VECTORS;
pub use window::{canonical_window_vector, fast_window_vector, window_vectors_are_canonical};

use crate::bus::Bus;
use crate::cpu::{Cpu, exccause, ps, vecofs};
use crate::target;

/// Interrupt lines driven by CCOMPARE0..2.
const CCOMPARE_LINES: [u32; 3] = [6, 15, 16];

/// Code run in place of guest code at chosen PCs (ROM stubs and the like).
pub trait PcHook {
    /// A cheap filter, checked at every control-flow target. False
    /// positives are allowed; `call` decides.
    fn may_hook(&self, pc: u32) -> bool;

    /// Run the hook at `pc`. Returns the number of guest instructions it
    /// stands for, or 0 to execute the instruction at `pc` normally.
    fn call(&mut self, cpu: &mut Cpu, bus: &mut Bus, pc: u32) -> i32;

    /// The hook at `pc`, if an accelerator may run it as its own code:
    /// one that always handles its call, as one dispatch.
    fn native(&self, _pc: u32) -> Option<NativeStub> {
        None
    }

    /// Whether the hook at `pc` is a window overflow or underflow vector's.
    fn window_vector(&self, _pc: u32) -> bool {
        false
    }
}

/// A hook an accelerator runs itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeStub {
    /// `_xtos_set_intlevel`: PS.INTLEVEL from the first argument, the old
    /// PS returned, and an interrupt check.
    SetIntlevel,
}

/// Runs guest code faster than single dispatches: a JIT. [`run_accel`]
/// offers it each dispatch; it either declines or stands for a whole number
/// of dispatches, leaving the CPU exactly as they would have.
pub trait Accel {
    /// Run from the CPU's PC for at most `room` dispatches, or decline
    /// with 0. Hooks are the interpreter's to call: an accelerator declines
    /// where one may apply, or makes the interpreter's dispatches itself.
    fn run<H: PcHook>(&mut self, cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, room: u32) -> u32;
}

/// No accelerator: plain interpretation.
pub struct NoAccel;

impl Accel for NoAccel {
    #[inline(always)]
    fn run<H: PcHook>(&mut self, _: &mut Cpu, _: &mut Bus, _: &mut H, _: u32) -> u32 {
        0
    }
}

/// No hooks.
pub struct NoHooks;

impl PcHook for NoHooks {
    fn may_hook(&self, _pc: u32) -> bool {
        false
    }

    fn call(&mut self, _cpu: &mut Cpu, _bus: &mut Bus, _pc: u32) -> i32 {
        0
    }
}

#[inline(always)]
fn branch_to(cpu: &mut Cpu, addr: u32) {
    cpu.pc = addr;
    cpu.pc_written = true;
}

#[inline(always)]
fn sign_extend(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

// ===== Timers and devices =====

/// Publish the core's CCOUNT to the devices and take what they did to it:
/// interrupt lines raised or lowered, and a new nearest device event.
#[inline(always)]
pub fn link_sync(cpu: &mut Cpu, bus: &mut Bus) {
    let link = &mut bus.periph.cores[cpu.core_id as usize & 1];
    link.ccount = cpu.ccount;
    if link.dirty {
        link_apply(cpu, bus);
    }
}

#[cold]
fn link_apply(cpu: &mut Cpu, bus: &mut Bus) {
    let link = &mut bus.periph.cores[cpu.core_id as usize & 1];
    link.dirty = false;
    link.skipping = false;
    cpu.settle_event();
    let (raise, lower, check) = link.take_lines();
    cpu.interrupt = (cpu.interrupt & !lower) | raise;
    if check {
        cpu.request_irq_check();
    }
    if link.kicked {
        link.kicked = false;
        let event = link.event;
        cpu.next_timer_event = nearest_event(cpu, event);
    }
}

/// Recompute the nearest timer event: CCOMPARE or a device's (flexe
/// `xtensa_recompute_next_timer`).
pub fn recompute_next_timer(cpu: &mut Cpu, bus: &mut Bus) {
    link_sync(cpu, bus);
    let device = bus.periph.next_event(&bus.mem, cpu.core_id as usize & 1);
    cpu.skip_step = 0;
    cpu.next_timer_event = nearest_event(cpu, device);
    link_sync(cpu, bus);
}

/// The nearer of the CCOMPARE events and `device`. A compare already in
/// the past is due now; zero means disarmed; a latched compare is no
/// longer an event.
fn nearest_event(cpu: &Cpu, device: u32) -> u32 {
    let mut best: Option<(u32, u32)> = None;
    for (i, &line) in CCOMPARE_LINES.iter().enumerate() {
        let compare = cpu.ccompare[i];
        if compare == 0 || cpu.interrupt & (1 << line) != 0 {
            continue;
        }

        let distance = compare.wrapping_sub(cpu.ccount);
        let distance = if (distance as i32) < 0 { 0 } else { distance };
        if best.is_none_or(|(d, _)| distance < d) {
            best = Some((distance, compare));
        }
    }

    if device != u32::MAX {
        let distance = device.wrapping_sub(cpu.ccount);
        let distance = if (distance as i32) < 0 { 0 } else { distance };
        if best.is_none_or(|(d, _)| distance < d) {
            best = Some((distance, device));
        }
    }
    best.map_or(u32::MAX, |(_, event)| event)
}

/// Raise every CCOMPARE interrupt whose time has come (CCOUNT at or past
/// the compare value, so overshooting never loses a tick).
pub fn fire_timers(cpu: &mut Cpu, bus: &mut Bus) {
    let old = cpu.interrupt;
    cpu.skip_step = 0;
    for (i, &line) in CCOMPARE_LINES.iter().enumerate() {
        let compare = cpu.ccompare[i];
        if compare != 0 && (cpu.ccount.wrapping_sub(compare) as i32) >= 0 {
            cpu.interrupt |= 1 << line;
        }
    }

    if cpu.interrupt != old {
        cpu.request_irq_check();
    }

    link_sync(cpu, bus);
    let core = cpu.core_id as usize & 1;
    if bus.periph.eval_events(&mut bus.mem, core) {
        // Applying it is all that recomputing it again would do.
        link_sync(cpu, bus);
    } else {
        recompute_next_timer(cpu, bus);
    }
    if cpu.skip_events {
        skip_idle_passes(cpu, bus);
    }
}

/// Pass over the event passes to come that would change nothing.
///
/// Device deadlines are on a clock that follows whichever core is ahead,
/// and an event is set as far ahead of this core as the deadline is of the
/// clock. While this core lags the clock, the pass there finds the clock
/// where it was, so nothing due, and sets the next one as far ahead again:
/// hundreds in a row, where the lag is long and the deadline near. They are
/// at every `step` cycles from here. The first that matters is the first to
/// come after the lag is made up, or sooner a CCOMPARE's.
///
/// That holds until a device, an interrupt line or a compare changes, or the
/// other core runs. Then [`Cpu::settle_event`] finds the pass that flexe
/// would have next.
#[inline(always)]
fn skip_idle_passes(cpu: &mut Cpu, bus: &mut Bus) {
    let core = cpu.core_id as usize & 1;
    let step = cpu.next_timer_event.wrapping_sub(cpu.ccount);
    if cpu.next_timer_event == u32::MAX || step as i32 <= 0 {
        return;
    }
    let lag = bus.periph.clock_lag(core);
    if lag >= step as u64 {
        skip_passes(cpu, bus, cpu.ccount, step, lag);
    }
}

/// [`skip_idle_passes`] at the start of a run, when the next pass is still
/// to come. The other core has run since the last, so the clock and the
/// deadline are not what they were then.
#[inline(always)]
fn foresee_idle_passes(cpu: &mut Cpu, bus: &mut Bus) {
    let core = cpu.core_id as usize & 1;
    let first = cpu.next_timer_event.wrapping_sub(cpu.ccount);
    if cpu.next_timer_event == u32::MAX || first as i32 <= 0 {
        return;
    }
    let lag = bus.periph.clock_lag(core);
    if lag < first as u64 || bus.periph.cores[core ^ 1].overdue {
        return;
    }

    // The core ahead has made every pass due up to the clock. So nothing is
    // due there, which `next_event` might raise too soon; the first pass
    // finds nothing either, and sets the next as far ahead as the deadline
    // is of the clock.
    let device = bus.periph.next_event(&bus.mem, core);
    let step = device.wrapping_sub(cpu.ccount);
    if device != u32::MAX && step as i32 > 0 {
        skip_passes(cpu, bus, cpu.next_timer_event, step, lag - first as u64);
    }
}

/// Pass over the passes that change nothing at every `step` cycles after
/// `from`, where one did or will not, and the core lags the clock by `lag`.
#[inline(always)]
fn skip_passes(cpu: &mut Cpu, bus: &mut Bus, from: u32, step: u32, lag: u64) {
    // A compare that is no later is what the event is.
    let compare = CCOMPARE_LINES
        .iter()
        .zip(&cpu.ccompare)
        .filter(|&(line, &compare)| compare != 0 && cpu.interrupt & (1 << line) == 0)
        .map(|(_, compare)| compare.wrapping_sub(from) as u64)
        .min()
        .unwrap_or(u64::MAX);
    if compare <= step as u64 {
        return;
    }

    // CCOUNT must not wrap on the way: events are compared unwrapped.
    let distance = ((lag / step as u64 + 1) * step as u64).min(compare);
    let event = from as u64 + distance;
    if event >= u32::MAX as u64 {
        return;
    }
    cpu.skip_from = from;
    cpu.skip_step = step;
    cpu.next_timer_event = event as u32;
    bus.periph.cores[cpu.core_id as usize & 1].skipping = true;
}

// ===== Special registers =====

/// WSR/XSR.
pub fn sr_write(cpu: &mut Cpu, bus: &mut Bus, n: u32, val: u32) {
    use crate::cpu::sr;

    match n {
        sr::LBEG => cpu.lbeg = val,
        sr::LEND => cpu.lend = val,
        sr::LCOUNT => cpu.lcount = val,
        sr::SAR => cpu.sar = val & 0x3F,
        sr::BR => cpu.br = val & 0xFFFF,
        sr::LITBASE => cpu.litbase = val,
        sr::SCOMPARE1 => cpu.scompare1 = val,
        sr::ACCLO => cpu.acclo = val,
        sr::ACCHI => cpu.acchi = val & 0xFF,
        32..=35 => cpu.mr[(n - sr::MR0) as usize] = val,
        sr::WINDOWBASE => {
            cpu.windowbase = val & 0xF;
            cpu.window_hazard_refresh();
        }
        sr::WINDOWSTART => {
            cpu.windowstart = val & 0xFFFF;
            cpu.window_hazard_refresh();
        }
        sr::IBREAKENABLE => cpu.ibreakenable = val,
        sr::MEMCTL => cpu.memctl = val,
        sr::ATOMCTL => cpu.atomctl = val,
        128 | 129 => cpu.ibreaka[(n - sr::IBREAKA0) as usize] = val,
        144 | 145 => cpu.dbreaka[(n - sr::DBREAKA0) as usize] = val,
        160 | 161 => cpu.dbreakc[(n - sr::DBREAKC0) as usize] = val,
        177..=183 => cpu.epc[(n - sr::EPC1) as usize] = val,
        sr::DEPC => cpu.depc = val,
        194..=199 => cpu.eps[(n - sr::EPS2 + 1) as usize] = val,
        209..=215 => cpu.excsave[(n - sr::EXCSAVE1) as usize] = val,
        sr::CPENABLE => cpu.cpenable = val,
        sr::INTSET => {
            cpu.interrupt |= val;
            cpu.request_irq_check();
        }
        sr::INTCLEAR => {
            cpu.settle_event();
            cpu.interrupt &= !val;
        }
        sr::INTENABLE => {
            cpu.intenable = val;
            cpu.request_irq_check();
        }
        // PS holds the interrupt mask, so a write can unmask a pending
        // interrupt.
        sr::PS => {
            cpu.ps = val;
            cpu.request_irq_check();
        }
        sr::VECBASE => cpu.vecbase = val,
        sr::EXCCAUSE => cpu.exccause = val,
        sr::DEBUGCAUSE => cpu.debugcause = val,
        sr::CCOUNT => {
            cpu.settle_event();
            cpu.ccount = val;
        }
        sr::ICOUNT => cpu.icount = val,
        sr::ICOUNTLEVEL => cpu.icountlevel = val,
        sr::EXCVADDR => cpu.excvaddr = val,
        240..=242 => {
            let i = (n - sr::CCOMPARE0) as usize;
            cpu.ccompare[i] = val;
            cpu.interrupt &= !(1 << CCOMPARE_LINES[i]);
            recompute_next_timer(cpu, bus);
        }
        244..=247 => cpu.misc[(n - sr::MISC0) as usize] = val,
        _ => {}
    }
}

/// Advance an idle core's clock by `cycles`, firing each timer event on the
/// way (flexe `xtensa_advance_idle_cycles`). Stops stepping event by event
/// once an interrupt is pending, as the guest must run to see it.
pub fn advance_idle_cycles(cpu: &mut Cpu, bus: &mut Bus, mut cycles: u64) {
    link_sync(cpu, bus);
    while cycles > 0 {
        let next = cpu.next_timer_event;
        if next == u32::MAX {
            break;
        }

        let distance = if (cpu.ccount.wrapping_sub(next) as i32) >= 0 {
            0
        } else {
            next.wrapping_sub(cpu.ccount)
        };
        if distance as u64 > cycles {
            break;
        }
        cpu.ccount = cpu.ccount.wrapping_add(distance);
        cycles -= distance as u64;
        fire_timers(cpu, bus);

        if cpu.next_timer_event == next || cpu.interrupt & cpu.intenable != 0 {
            break;
        }
    }

    if cycles > 0 {
        cpu.ccount = cpu.ccount.wrapping_add(cycles as u32);
        fire_timers(cpu, bus);
    }
}

// ===== Exceptions and interrupts =====

/// Take an exception: to the double-exception vector if PS.EXCM is set,
/// else the kernel or user vector. A vector in unmapped memory stops the CPU.
pub fn raise_exception(cpu: &mut Cpu, bus: &Bus, cause: u32, fault_pc: u32, vaddr: u32) {
    cpu.exccause = cause;
    cpu.excvaddr = vaddr;

    let vec = if ps::excm(cpu.ps) {
        cpu.depc = fault_pc;
        cpu.vecbase.wrapping_add(vecofs::DOUBLE_EXC)
    } else {
        cpu.epc[0] = fault_pc;
        let user = cpu.ps & ps::UM != 0;
        cpu.ps |= ps::EXCM;
        cpu.vecbase.wrapping_add(if user {
            vecofs::USER_EXC
        } else {
            vecofs::KERNEL_EXC
        })
    };

    if !bus.mem.is_mapped(vec) {
        cpu.exception = true;
        cpu.running = false;
        return;
    }
    branch_to(cpu, vec);
}

/// Deliver the highest-level pending interrupt above the current level.
pub fn check_interrupts(cpu: &mut Cpu, bus: &mut Bus) {
    let mut pending = cpu.interrupt & cpu.intenable;
    if pending == 0 {
        return;
    }

    let current = cpu.effective_intlevel();
    let mut best = 0;
    while pending != 0 {
        let level = cpu.int_level[pending.trailing_zeros() as usize] as u32;
        if level > current && level > best {
            best = level;
        }
        pending &= pending - 1;
    }
    if best == 0 {
        return;
    }

    // The legacy synthesized-window mode flushes the register file, as the
    // guest's interrupt prologue would.
    if !cpu.real_window_vectors {
        window::flush_windows(cpu, bus);
    }

    if best == 1 {
        let pc = cpu.pc;
        raise_exception(cpu, bus, exccause::LEVEL1_INT, pc, 0);
        return;
    }

    let i = (best - 1) as usize;
    cpu.epc[i] = cpu.pc;
    cpu.eps[i] = cpu.ps;
    cpu.ps = (cpu.ps & !ps::INTLEVEL_MASK) | best | ps::EXCM;

    const VECTORS: [u32; 8] = [
        0,
        0,
        vecofs::LEVEL2_INT,
        vecofs::LEVEL3_INT,
        vecofs::LEVEL4_INT,
        vecofs::LEVEL5_INT,
        vecofs::DEBUG_EXC,
        vecofs::NMI,
    ];
    let vec = cpu.vecbase.wrapping_add(VECTORS[best as usize]);
    if !bus.mem.is_mapped(vec) {
        cpu.exception = true;
        cpu.running = false;
        return;
    }
    branch_to(cpu, vec);
}

// ===== Fetch =====

/// Fetch the instruction at `addr`: its bits and length (2 or 3), or None
/// if any byte is unmapped.
#[inline(always)]
pub fn fetch(bus: &Bus, addr: u32) -> Option<(u32, u32)> {
    // Within a page every byte is mapped if the first is: one read.
    if addr & 0xFFF <= 0xFFC {
        let w = bus.mem.ram_read32(addr)?;
        return Some(if w & 0x8 != 0 {
            (w & 0xFFFF, 2)
        } else {
            (w & 0xFF_FFFF, 3)
        });
    }

    let b0 = bus.mem.ram_read8(addr)? as u32;
    let len = if b0 & 0x8 != 0 { 2 } else { 3 };
    if addr > u32::MAX - (len - 1) {
        return None;
    }

    let b1 = bus.mem.ram_read8(addr + 1)? as u32;
    if len == 2 {
        return Some((b0 | (b1 << 8), 2));
    }
    let b2 = bus.mem.ram_read8(addr + 2)? as u32;
    Some((b0 | (b1 << 8) | (b2 << 16), 3))
}

// ===== Stepping =====

/// What one dispatch did, beyond retiring an instruction.
pub const STEP_STOP: i32 = -1;

fn invalid_pc(cpu: &mut Cpu, last_pc: u32) -> i32 {
    cpu.prev_pc = last_pc;
    cpu.running = false;
    cpu.exception = true;
    STEP_STOP
}

/// End-of-instruction work shared by every path: timers, then interrupts.
#[inline(always)]
pub(crate) fn retire(cpu: &mut Cpu, bus: &mut Bus) {
    link_sync(cpu, bus);
    cpu.ccount = cpu.ccount.wrapping_add(1);
    cpu.cycle_count += 1;

    if cpu.ccount >= cpu.next_timer_event {
        fire_timers(cpu, bus);
    }
    if cpu.irq_check {
        cpu.irq_check = false;
        if cpu.interrupt & cpu.intenable != 0 {
            check_interrupts(cpu, bus);
        }
    }
}

/// Count a dispatch that ends without looking at the timers. An event pass
/// due just then happens an instruction later, and the ones after it follow
/// from there: too late for the passes foreseen ([`skip_idle_passes`]).
#[inline(always)]
pub(crate) fn count_unchecked(cpu: &mut Cpu) {
    let next = cpu.ccount.wrapping_add(1);
    if cpu.skip_step != 0 && cpu.flexe_event() == next {
        cpu.next_timer_event = next;
        cpu.skip_step = 0;
    }
    cpu.ccount = next;
    cpu.cycle_count += 1;
}

/// One interpreter dispatch (flexe `xtensa_step_impl`). Returns
/// [`STEP_STOP`] if the CPU stopped (exception, breakpoint, BREAK), 0 after
/// an ordinary instruction, or a hook's instruction count when above 1.
pub fn step_dispatch<H: PcHook>(cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H) -> i32 {
    step_dispatch_in(cpu, bus, hooks, 0)
}

/// [`step_dispatch`] with `span_room` instructions left in the batch, which
/// hooks may not overrun (flexe's `native_span_room`; 0 is unbounded).
pub fn step_dispatch_in<H: PcHook>(
    cpu: &mut Cpu,
    bus: &mut Bus,
    hooks: &mut H,
    span_room: u32,
) -> i32 {
    if let Some(observe) = &mut bus.dispatch_observer {
        observe(crate::bus::Observed::Dispatch(cpu));
    }
    let r = dispatch(cpu, bus, hooks, span_room);
    // The other core and the devices see the CCOUNT the dispatch left.
    bus.periph.cores[cpu.core_id as usize & 1].ccount = cpu.ccount;
    r
}

#[inline(always)]
fn dispatch<H: PcHook>(cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, span_room: u32) -> i32 {
    let last_pc = cpu.prev_pc;
    cpu.prev_pc = cpu.pc;
    link_sync(cpu, bus);

    if cpu.halted {
        cpu.ccount = cpu.ccount.wrapping_add(1);
        cpu.cycle_count += 1;
        if cpu.ccount >= cpu.next_timer_event {
            fire_timers(cpu, bus);
        }
        if cpu.interrupt & cpu.intenable != 0 {
            cpu.halted = false;
            check_interrupts(cpu, bus);
        }
        return if cpu.exception { STEP_STOP } else { 0 };
    }

    // Hooks sit at function entries, reached only by control transfers.
    let pc_written = cpu.pc_written;
    if pc_written && hooks.may_hook(cpu.pc) {
        let pc = cpu.pc;
        cpu.native_span_room = span_room;
        let handled = hooks.call(cpu, bus, pc);
        cpu.native_span_room = 0;
        if handled != 0 {
            retire(cpu, bus);
            cpu.window_hazard_refresh();
            if cpu.exception {
                return STEP_STOP;
            }
            return if handled > 1 { handled } else { 0 };
        }
    }

    if !cpu.breakpoints.is_empty() {
        cpu.breakpoint_hit = false;
        if cpu.breakpoints.contains(&cpu.pc) {
            if !target::is_executable(cpu.pc) {
                return invalid_pc(cpu, last_pc);
            }
            cpu.breakpoint_hit = true;
            cpu.breakpoint_hit_addr = cpu.pc;
            return STEP_STOP;
        }
    }

    if !target::is_executable(cpu.pc) {
        return invalid_pc(cpu, last_pc);
    }
    let Some((insn, len)) = fetch(bus, cpu.pc) else {
        let pc = cpu.pc;
        raise_exception(cpu, bus, exccause::IFETCH_ERROR, pc, 0);
        return if cpu.exception { STEP_STOP } else { 0 };
    };

    if pc_written {
        cpu.pc_written = false;
    }

    // An access to a4..a15 that reaches a live window faults into the
    // guest's overflow vector; the instruction re-executes after RFWO.
    if cpu.window_hazard != 0 && window::access_check(cpu, bus, insn, len) {
        count_unchecked(cpu);
        return if cpu.exception { STEP_STOP } else { 0 };
    }

    cpu.pc = cpu.pc.wrapping_add(len);
    let debug_break = exec::execute(cpu, bus, insn, len);
    if debug_break {
        // BREAK stops at its own boundary, before loops and interrupts.
        count_unchecked(cpu);
        return STEP_STOP;
    }

    finish_dispatch(cpu, bus);
    if cpu.exception { STEP_STOP } else { 0 }
}

/// Single-step (flexe `xtensa_step`): one dispatch, then timers and
/// interrupts unconditionally. Returns 0, or [`STEP_STOP`].
pub fn step<H: PcHook>(cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H) -> i32 {
    if cpu.debug_break {
        return STEP_STOP;
    }

    cpu.window_hazard_refresh();
    let was_halted = cpu.halted;
    let r = step_dispatch(cpu, bus, hooks);
    if !was_halted {
        cpu.insn_count += if r > 1 { r as u64 } else { 1 };
    }

    if cpu.ccount >= cpu.next_timer_event {
        fire_timers(cpu, bus);
    }
    if cpu.interrupt & cpu.intenable != 0 {
        check_interrupts(cpu, bus);
    }
    if r < 0 { STEP_STOP } else { 0 }
}

/// Idle a WAITI core for `cycles` as [`run`] does, firing timers only at
/// their events (unlike [`advance_idle_cycles`], no fire at the end), and
/// without waking it: a replay sees the wake as the core's next dispatch.
pub fn idle_halted(cpu: &mut Cpu, bus: &mut Bus, cycles: u32) {
    link_sync(cpu, bus);
    let mut left = cycles;
    while left > 0 {
        let mut advance = left;
        let mut fire_event = false;
        if cpu.next_timer_event != u32::MAX {
            let distance = if (cpu.ccount.wrapping_sub(cpu.next_timer_event) as i32) >= 0 {
                1
            } else {
                cpu.next_timer_event.wrapping_sub(cpu.ccount)
            };
            if distance <= left {
                advance = distance;
                fire_event = true;
            }
        }

        cpu.ccount = cpu.ccount.wrapping_add(advance);
        cpu.cycle_count += advance as u64;
        left -= advance;
        if fire_event {
            fire_timers(cpu, bus);
        }
    }
    bus.periph.cores[cpu.core_id as usize & 1].ccount = cpu.ccount;
}

/// Idle a WAITI core for at most `cycles` as [`run`] does, waking it (and
/// taking the interrupt) as soon as one is pending. Returns the cycles
/// idled.
pub fn idle_halted_wake(cpu: &mut Cpu, bus: &mut Bus, cycles: u32) -> u32 {
    link_sync(cpu, bus);
    let idled = run_halted(cpu, bus, cycles.min(i32::MAX as u32) as i32);
    bus.periph.cores[cpu.core_id as usize & 1].ccount = cpu.ccount;
    idled as u32
}

/// Skip a WAITI core to its next event, for at most `max_cycles`.
fn run_halted(cpu: &mut Cpu, bus: &mut Bus, max_cycles: i32) -> i32 {
    let mut executed = 0;
    while cpu.halted && cpu.running && executed < max_cycles {
        // Lines other cores and devices drove reach this core here, as
        // flexe's devices write its interrupt register directly.
        link_sync(cpu, bus);
        let remaining = max_cycles - executed;
        let mut advance = remaining;
        let mut fire_event = false;

        if cpu.interrupt & cpu.intenable != 0 {
            advance = 1;
        } else if cpu.next_timer_event != u32::MAX {
            let distance = if (cpu.ccount.wrapping_sub(cpu.next_timer_event) as i32) >= 0 {
                1
            } else {
                cpu.next_timer_event.wrapping_sub(cpu.ccount)
            };
            if distance <= remaining as u32 {
                advance = distance as i32;
                fire_event = true;
            }
        }

        cpu.ccount = cpu.ccount.wrapping_add(advance as u32);
        cpu.cycle_count += advance as u64;
        executed += advance;

        if fire_event {
            fire_timers(cpu, bus);
        }
        if cpu.interrupt & cpu.intenable != 0 {
            cpu.halted = false;
            check_interrupts(cpu, bus);
        }
    }

    // The devices see the idle time, as flexe's read CCOUNT directly.
    bus.periph.cores[cpu.core_id as usize & 1].ccount = cpu.ccount;
    executed
}

/// Execute one instruction as a dispatch's middle does, PC already past it
/// and the window check done. Returns true for BREAK/BREAK.N.
pub(crate) fn execute(cpu: &mut Cpu, bus: &mut Bus, insn: u32, len: u32) -> bool {
    exec::execute(cpu, bus, insn, len)
}

/// Whether the window overflow vectors are where the CPU looks, so that
/// accesses fault and ENTRY raises an overflow rather than spilling for
/// itself. None if only some of them are.
pub(crate) fn window_vectors_ready(cpu: &Cpu, bus: &Bus) -> Option<bool> {
    let ready = |vec| window::vectors_ready(cpu, bus, vec);
    let first = ready(vecofs::WINDOW_OVERFLOW4);
    let rest = [vecofs::WINDOW_OVERFLOW8, vecofs::WINDOW_OVERFLOW12];
    rest.iter().all(|&v| ready(v) == first).then_some(first)
}

/// The highest logical window (0..3) an instruction's AR operands touch.
pub(crate) fn operand_need(cpu: &Cpu, insn: u32, len: u32) -> u32 {
    window::operand_need(cpu, insn, len)
}

/// The rest of a dispatch after its instruction executed: the
/// zero-overhead loop back-edge, then retirement.
#[inline(always)]
pub(crate) fn finish_dispatch(cpu: &mut Cpu, bus: &mut Bus) {
    if cpu.lcount > 0 && cpu.pc == cpu.lend && !cpu.pc_written {
        cpu.lcount -= 1;
        cpu.pc = cpu.lbeg;
        cpu.pc_written = true;
    }
    retire(cpu, bus);
}

/// Run up to `max_cycles` (flexe `xtensa_run`): instructions retired plus
/// idle cycles skipped in WAITI. Stops early on a stop condition, WAITI with
/// nothing to wake it, or a spinlock handoff.
pub fn run<H: PcHook>(cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, max_cycles: i32) -> i32 {
    run_accel(cpu, bus, hooks, &mut NoAccel, max_cycles)
}

/// [`run`], offering each dispatch to `accel` first.
pub fn run_accel<H: PcHook, A: Accel>(
    cpu: &mut Cpu,
    bus: &mut Bus,
    hooks: &mut H,
    accel: &mut A,
    max_cycles: i32,
) -> i32 {
    if cpu.debug_break {
        return 0;
    }

    cpu.window_hazard_refresh();
    cpu.core_handoff = false;
    cpu.skip_events = true;
    if max_cycles > 0 {
        link_sync(cpu, bus);
        foresee_idle_passes(cpu, bus);
    }
    let mut idle_total = 0;
    let mut exec_total = 0;

    loop {
        let remaining = max_cycles - exec_total - idle_total;
        if remaining <= 0 {
            break;
        }

        if cpu.halted {
            let idled = run_halted(cpu, bus, remaining);
            if idled <= 0 {
                break;
            }
            idle_total += idled;
            if cpu.halted {
                break;
            }
            continue;
        }

        // Counted in guest instructions, so a hook standing for a whole
        // block uses up its share of the batch.
        let mut executed = 0;
        while executed < remaining {
            let ran = accel.run(cpu, bus, hooks, (remaining - executed) as u32);
            if ran > 0 {
                executed += ran as i32;
                // An accelerator's dispatches may end in BREAK.
                if !cpu.running
                    || cpu.halted
                    || cpu.core_handoff
                    || cpu.exception
                    || cpu.debug_break
                {
                    break;
                }
                continue;
            }

            let r = step_dispatch_in(cpu, bus, hooks, (remaining - executed) as u32);
            if r != 0 {
                if r < 0 {
                    executed += 1;
                    break;
                }
                executed += r - 1;
            }

            if !cpu.running || cpu.halted || cpu.core_handoff {
                executed += 1;
                break;
            }
            executed += 1;
        }

        exec_total += executed;
        if executed == 0
            || !cpu.running
            || cpu.core_handoff
            || cpu.debug_break
            || cpu.breakpoint_hit
        {
            break;
        }
    }

    // The other core may move the clock before this one runs again.
    cpu.skip_events = false;
    cpu.settle_event();
    let link = &mut bus.periph.cores[cpu.core_id as usize & 1];
    link.skipping = false;
    let event = cpu.next_timer_event;
    link.overdue = event != u32::MAX && event.wrapping_sub(cpu.ccount) as i32 <= 0;

    cpu.insn_count += exec_total as u64;
    idle_total + exec_total
}
