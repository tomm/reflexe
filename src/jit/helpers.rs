//! The functions generated code calls to run an instruction it does not
//! translate. They first publish the core's CCOUNT, which generated code has
//! stored, to the devices, as a dispatch's `link_sync` would have.

use super::emit::Ctx;
use crate::bus::{Bus, Observed};
use crate::cpu::{Cpu, ps};
use crate::interp::{self, PcHook};

/// # Safety
/// `ctx` and `cpu` come from a live block call.
unsafe fn parts<'a>(ctx: *mut Ctx, cpu: *mut Cpu) -> (&'a mut Bus, &'a mut Cpu) {
    // SAFETY: the caller holds the only references to both for the call.
    let (bus, cpu) = unsafe { (&mut *(*ctx).bus, &mut *cpu) };
    bus.periph.cores[cpu.core_id as usize & 1].ccount = cpu.ccount;
    (bus, cpu)
}

/// Run one instruction with the interpreter. The block has stored PC (past
/// the instruction), PREV_PC, CCOUNT and its registers.
pub unsafe extern "C" fn execute(ctx: *mut Ctx, cpu: *mut Cpu, raw: u32, len: u32) {
    let (bus, cpu) = unsafe { parts(ctx, cpu) };
    let stopped = interp::execute(cpu, bus, raw, len);
    debug_assert!(!stopped, "BREAK is never translated");
}

/// What [`step`] needs to know about the rest of the block, fixed at
/// compile time.
#[repr(C)]
pub struct Cont {
    /// The PC after the helper's instruction.
    pub next: u32,
    /// Instructions after it.
    pub rest: u32,
    /// The highest logical window they touch.
    pub need: u32,
    /// The range of PCs after the inner instructions that follow (all but
    /// the last), where a loop end would cut the block. Empty if lo > hi.
    pub lend_lo: u32,
    pub lend_hi: u32,
}

/// Run one instruction with the interpreter, then say whether the block can
/// go on (1) or must return (0), as if the instruction were its last.
///
/// Going on means retiring the instruction here, which must then be all
/// that retiring does: no device link to apply, no timer due, no interrupt
/// to take, no loop back-edge. And the rest of the block must still be what
/// the interpreter would run: no exception, halt or handoff, no transfer,
/// CCOUNT as the block assumed, no window-overflow fault or loop end ahead,
/// and no write to translated code. A moved window is fine: the block
/// reloads its registers from it.
///
/// # Safety
/// `ctx` and `cpu` come from a live block call, and `cont` from the block.
pub unsafe extern "C" fn step(
    ctx: *mut Ctx,
    cpu: *mut Cpu,
    raw: u32,
    len: u32,
    cont: *const Cont,
) -> u32 {
    let (bus, cpu) = unsafe { parts(ctx, cpu) };
    let c = unsafe { &*cont };
    let ccount = cpu.ccount;
    let generation = bus.mem.map_generation();

    let stopped = interp::execute(cpu, bus, raw, len);
    debug_assert!(!stopped, "BREAK is never translated");

    let core = cpu.core_id as usize & 1;
    let ok = cpu.pc == c.next
        && !cpu.pc_written
        && !cpu.exception
        && !cpu.halted
        && cpu.running
        && !cpu.core_handoff
        && !bus.periph.cores[core].dirty
        && cpu.ccount == ccount
        && (ccount as u64 + c.rest as u64) < cpu.next_timer_event as u64
        && !(cpu.window_hazard != 0
            && ps::woe(cpu.ps)
            && !ps::excm(cpu.ps)
            && c.need != 0
            && cpu.window_hazard as u32 & ((1 << c.need) - 1) != 0)
        && !(cpu.lcount > 0
            && (cpu.lend == c.next || (c.lend_lo <= cpu.lend && cpu.lend <= c.lend_hi)))
        && !bus.mem.code_written()
        && bus.mem.map_generation() == generation
        && !(cpu.irq_check && cpu.interrupt & cpu.intenable != 0);
    if !ok {
        return 0;
    }

    // Retire it: an interrupt check with nothing to take only clears.
    cpu.irq_check = false;
    let ctx = unsafe { &mut *ctx };
    ctx.refresh(cpu);
    ctx.vectors = interp::window_overflow_vectors_ready(cpu, bus) as u8;
    1
}

/// A window trap during a chain (see `emit::build_trap_exit`): with `k`
/// instructions of the exiting block run and the last not yet retired (or
/// none, at k = 0), run the trap as the wrapper would, if it would come
/// straight back to it: retire the last instruction, then the dispatch at
/// the PC and the window vector's hook after (`super::trap_dispatches`).
/// Returns 0 if the wrapper must do it (nothing changed), 1 if the trap ran
/// and the chain must return, 2 if it ran and the chain may go on.
///
/// # Safety
/// `ctx` and `cpu` come from a live block call, whose `ctx.hooks` is an
/// `H`.
pub unsafe extern "C" fn trap<H: PcHook>(ctx: *mut Ctx, cpu: *mut Cpu, k: u32) -> u32 {
    // SAFETY: the caller holds the only references for the call.
    let (ctx, cpu) = unsafe { (&mut *ctx, &mut *cpu) };
    let bus = unsafe { &mut *ctx.bus };
    let hooks = unsafe { &mut *(ctx.hooks as *mut H) };
    let core = cpu.core_id as usize & 1;
    let total = ctx.done + k;

    // Retiring the last instruction must only count it, and the wrapper
    // must then go straight on to the trap: no device link, interrupt
    // check, timer, loop back-edge or stop in the way, and room for it.
    let quiet = cpu.running
        && !cpu.halted
        && !cpu.core_handoff
        && !cpu.exception
        && cpu.breakpoints.is_empty()
        && !cpu.irq_check
        && !bus.periph.cores[core].dirty
        && cpu.lcount == 0
        && (k == 0 || cpu.ccount.wrapping_add(1) < cpu.next_timer_event)
        && total < ctx.room;
    if !quiet {
        return 0;
    }
    if k > 0 {
        cpu.ccount = cpu.ccount.wrapping_add(1);
    }
    ctx.done = total;

    // The observer sees the chain so far, then the trap's own dispatches.
    if let Some(observe) = &mut bus.dispatch_observer {
        let n = total - ctx.seen;
        if n > 0 {
            // SAFETY: set by the wrapper whenever an observer is.
            let before = unsafe { (*ctx.before).as_ref() }.expect("a state to report");
            observe(Observed::Dispatch(before));
            if n > 1 {
                observe(Observed::Unseen(n - 1));
            }
        }
    }

    let generation = bus.mem.map_generation();
    let ran = super::trap_dispatches(cpu, bus, hooks, ctx.room - total);
    ctx.done += ran;
    ctx.dispatched += ran;
    ctx.traps += 1;
    if bus.dispatch_observer.is_some() {
        // SAFETY: as above.
        unsafe { *ctx.before = Some(cpu.clone()) };
        ctx.seen = ctx.done;
    }

    // Going on means the wrapper would run a block next, as the chain
    // will: nothing for it to do first.
    let on = cpu.running
        && !cpu.halted
        && !cpu.core_handoff
        && !cpu.exception
        && !cpu.irq_check
        && !bus.periph.cores[core].dirty
        && !bus.mem.code_written()
        && bus.mem.map_generation() == generation
        && ctx.done < ctx.room;
    if !on {
        return 1;
    }

    // The trap's cycles need not match its instructions, so the budget
    // counts on from here.
    ctx.ccount_base = cpu.ccount.wrapping_sub(ctx.done);
    ctx.refresh(cpu);
    ctx.vectors = interp::window_overflow_vectors_ready(cpu, bus) as u8;
    2
}
