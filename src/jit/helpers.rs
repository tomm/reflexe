//! The functions generated code calls to run an instruction it does not
//! translate.

use super::emit::Ctx;
use super::{count_to, window_distance};
use crate::bus::Bus;
use crate::cpu::Cpu;
use crate::interp;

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
}

/// Run one instruction as the middle of the interpreter's dispatch does,
/// with `ccount` instructions retired before it.
///
/// # Safety
/// `ctx` and `cpu` come from a live trace, and `cont` from its code.
unsafe fn run<'a>(
    ctx: *mut Ctx,
    cpu: *mut Cpu,
    ccount: u32,
    cont: *const Cont,
) -> (&'a mut Ctx, &'a mut Cpu, &'a mut Bus) {
    // SAFETY: the trace holds the only references for the call.
    let (ctx, cpu, c) = unsafe { (&mut *ctx, &mut *cpu, &*cont) };
    let bus = unsafe { &mut *ctx.bus };
    cpu.ccount = ccount;
    count_to(ctx, cpu, ccount);
    // As a dispatch's `link_sync`, which finds nothing to apply.
    bus.periph.cores[cpu.core_id as usize & 1].ccount = ccount;
    cpu.window_hazard_refresh();
    cpu.prev_pc = c.pc;
    cpu.pc = c.pc.wrapping_add(c.len);
    cpu.pc_written = false;

    let stopped = interp::execute(cpu, bus, c.raw, c.len);
    debug_assert!(!stopped, "BREAK is never translated");
    (ctx, cpu, bus)
}

/// Run a trace's last instruction.
///
/// # Safety
/// As [`run`].
pub unsafe extern "C" fn execute(ctx: *mut Ctx, cpu: *mut Cpu, ccount: u32, cont: *const Cont) {
    unsafe { run(ctx, cpu, ccount, cont) };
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
pub unsafe extern "C" fn step(ctx: *mut Ctx, cpu: *mut Cpu, ccount: u32, cont: *const Cont) -> u32 {
    let (wb, generation) = unsafe { ((*cpu).windowbase, (*(*ctx).bus).mem.map_generation()) };
    let (ctx, cpu, bus) = unsafe { run(ctx, cpu, ccount, cont) };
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

    // Retire it: an interrupt check with nothing to take only clears.
    cpu.irq_check = false;
    ctx.dist = dist;
    ctx.set_limits(cpu);
    1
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
