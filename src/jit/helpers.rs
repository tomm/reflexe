//! The functions generated code calls to run an instruction it does not
//! translate.

use super::emit::set_limits;
use super::window::settle;
use super::{count_to, dispatch_on, window_distance};
use crate::bus::Bus;
use crate::cpu::Cpu;
use crate::interp::{self, PcHook};

/// An instruction for the interpreter, and what [`step`] needs to know about
/// the rest of the trace.
#[repr(C)]
pub struct Cont {
    pub pc: u32,
    pub raw: u32,
    pub len: u32,
    /// The range of PCs after the inner instructions that follow (all but
    /// the last), where a loop end would cut the trace. Empty if lo > hi.
    pub lend_lo: u32,
    pub lend_hi: u32,
    /// For [`load`] and [`store`]: how many instructions the trace runs from
    /// this one before it looks at the time again.
    pub need: u32,
}

/// Run one instruction as the middle of the interpreter's dispatch does,
/// with `ccount` instructions retired before it.
///
/// # Safety
/// `cpu` comes from a live trace, and `cont` from its code.
unsafe fn run<'a>(cpu: *mut Cpu, ccount: u32, cont: *const Cont) -> (&'a mut Cpu, &'a mut Bus) {
    // SAFETY: the trace holds the only references for the call.
    let (cpu, c) = unsafe { (&mut *cpu, &*cont) };
    let bus = unsafe { &mut *cpu.chain.bus };
    cpu.ccount = ccount;
    count_to(cpu, ccount);
    // As a dispatch's `link_sync`, which finds nothing to apply.
    bus.periph.cores[cpu.core_id as usize & 1].ccount = ccount;
    cpu.window_hazard_refresh();
    cpu.prev_pc = c.pc;
    cpu.pc = c.pc.wrapping_add(c.len);
    cpu.pc_written = false;

    let stopped = interp::execute(cpu, bus, c.raw, c.len);
    debug_assert!(!stopped, "BREAK is never translated");
    (cpu, bus)
}

/// Run a trace's last instruction.
///
/// # Safety
/// As [`run`].
pub unsafe extern "C" fn execute(cpu: *mut Cpu, ccount: u32, cont: *const Cont) {
    unsafe { run(cpu, ccount, cont) };
}

/// Run one instruction, then say whether the trace can go on (1) or must
/// return (0), as if the instruction were its last.
///
/// Going on means retiring the instruction here, which must then be all
/// that retiring does, but for applying the device link: no timer due, no
/// interrupt to take, no loop back-edge. And the rest of the trace must
/// still be what the interpreter would run: no exception, halt or handoff,
/// no transfer, CCOUNT and WINDOWBASE as the trace assumed, no loop end
/// ahead, and no write to translated code. The trace looks at the time left
/// and the windows ahead for itself.
///
/// # Safety
/// As [`run`].
pub unsafe extern "C" fn step(cpu: *mut Cpu, ccount: u32, cont: *const Cont) -> u32 {
    let (wb, generation) = unsafe { ((*cpu).windowbase, (*(*cpu).chain.bus).mem.map_generation()) };
    let (cpu, bus) = unsafe { run(cpu, ccount, cont) };
    let c = unsafe { &*cont };

    // As retiring it does.
    interp::link_sync(cpu, bus);

    let next = c.pc.wrapping_add(c.len);
    let ok = cpu.pc == next
        && !cpu.pc_written
        && !cpu.exception
        && !cpu.halted
        && cpu.running
        && !cpu.core_handoff
        && cpu.ccount == ccount
        && cpu.windowbase == wb
        && (ccount as u64 + 1) < cpu.next_timer_event as u64
        && !(cpu.lcount > 0
            && (cpu.lend == next || (c.lend_lo <= cpu.lend && cpu.lend <= c.lend_hi)))
        && !bus.mem.code_written()
        && bus.mem.map_generation() == generation
        && !(cpu.irq_check && cpu.irq_is_deliverable(cpu.ps));
    if !ok {
        return 0;
    }
    let Some(dist) = window_distance(cpu, bus) else {
        return 0;
    };
    let at = cpu.ar.row_of(wb);
    if !settle(cpu, at, dist) {
        return 0;
    }

    // Retire it: an interrupt check with nothing to take only clears.
    cpu.irq_check = false;
    cpu.chain.dist = dist;
    set_limits(cpu);
    1
}

/// What became of a device access, in the high word of its result. Zero: it
/// is done, and the trace goes on.
///
/// Done, and the trace goes on if there is no interrupt to take.
pub const ACCESS_CHECK: u32 = 1;
/// Done, and the trace must return, as [`step`] has it.
pub const ACCESS_LEAVE: u32 = 2;
/// Not done: it is the interpreter's.
pub const ACCESS_REFUSED: u32 = 3;

/// Load a word from a device, at the instruction `cont`, with `ccount`
/// instructions retired before it. The registers the trace has yet to store
/// are not looked at, and nothing has changed for the trace if it goes on.
///
/// # Safety
/// As [`run`].
pub unsafe extern "C" fn load(cpu: *mut Cpu, ccount: u32, addr: u32, cont: *const Cont) -> u64 {
    let mut v = 0;
    let how = unsafe { access(cpu, ccount, addr, cont, |bus| v = bus.read32(addr)) };
    (how as u64) << 32 | v as u64
}

/// [`load`]'s store.
///
/// # Safety
/// As [`run`].
pub unsafe extern "C" fn store(
    cpu: *mut Cpu,
    ccount: u32,
    addr: u32,
    cont: *const Cont,
    v: u32,
) -> u64 {
    let how = unsafe { access(cpu, ccount, addr, cont, |bus| bus.write32(addr, v)) };
    (how as u64) << 32
}

#[inline(always)]
unsafe fn access(
    cpu: *mut Cpu,
    ccount: u32,
    addr: u32,
    cont: *const Cont,
    access: impl FnOnce(&mut Bus),
) -> u32 {
    // SAFETY: the trace holds the only references for the call.
    let (cpu, c) = unsafe { (&mut *cpu, &*cont) };
    let bus = unsafe { &mut *cpu.chain.bus };
    if bus.refuses(addr) {
        return ACCESS_REFUSED;
    }

    let core = cpu.core_id as usize & 1;
    let generation = bus.mem.map_generation();
    cpu.ccount = ccount;
    count_to(cpu, ccount);
    bus.periph.cores[core].ccount = ccount;
    access(bus);

    let same = !bus.mem.code_written() && bus.mem.map_generation() == generation;
    if same && !bus.periph.cores[core].dirty {
        return 0;
    }

    interp::link_sync(cpu, bus);
    set_limits(cpu);
    let left = cpu.chain.real_limit.wrapping_sub(ccount) as i32;
    if !same || left < c.need as i32 {
        cpu.prev_pc = c.pc;
        cpu.pc = c.pc.wrapping_add(c.len);
        cpu.pc_written = false;
        return ACCESS_LEAVE;
    }

    let check = std::mem::replace(&mut cpu.irq_check, false);
    if check && cpu.interrupt & cpu.intenable != 0 {
        ACCESS_CHECK
    } else {
        0
    }
}

/// Whether an interrupt check would take an interrupt, with this PS.
///
/// # Safety
/// `cpu` comes from a live trace.
pub unsafe extern "C" fn irq_due(cpu: *const Cpu, ps: u32) -> u32 {
    // SAFETY: the trace holds the only references for the call.
    let cpu = unsafe { &*cpu };
    cpu.irq_is_deliverable(ps) as u32
}

/// Set in [`hook`]'s result when the chain goes on.
pub const WENT_ON: u64 = 1 << 32;

/// Run the hook at the CPU's PC, where the chain arrived with `ccount`
/// instructions retired: a whole dispatch, timers and interrupts included.
/// The chain goes on only from a transfer, as its next trace or hook is one
/// for arriving there.
///
/// # Safety
/// `cpu` comes from a live chain, whose hooks are an `H`.
pub unsafe extern "C" fn hook<H: PcHook>(cpu: *mut Cpu, ccount: u32) -> u64 {
    // SAFETY: the chain holds the only references for the call.
    let cpu = unsafe { &mut *cpu };
    let (bus, hooks) = unsafe { (&mut *cpu.chain.bus, &mut *cpu.chain.hooks.cast::<H>()) };
    cpu.ccount = ccount;
    let left = cpu.chain.real_limit.wrapping_sub(ccount) as i32;
    if left <= 0 || cpu.chain.observed || !cpu.breakpoints.is_empty() {
        return 0;
    }

    count_to(cpu, ccount);
    cpu.window_hazard_refresh();
    let generation = bus.mem.map_generation();
    let (room, mut ran) = (cpu.chain.room, cpu.chain.ran);
    let on = dispatch_on(cpu, bus, hooks, room, &mut ran);
    cpu.chain.ran = ran;
    cpu.chain.counted = cpu.ccount;
    if !on || !cpu.pc_written || bus.mem.code_written() || bus.mem.map_generation() != generation {
        return 0;
    }
    let Some(dist) = window_distance(cpu, bus) else {
        return 0;
    };
    let at = cpu.ar.row_of(cpu.windowbase);
    if !settle(cpu, at, dist) {
        return 0;
    }
    cpu.chain.regs = cpu.ar.address(at);
    cpu.chain.dist = dist;
    set_limits(cpu);
    WENT_ON | cpu.ccount as u64
}
