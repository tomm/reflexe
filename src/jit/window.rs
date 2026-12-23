//! Window faults inside a chain: the instruction that faults and the window
//! vector after it, both as the interpreter's dispatches run them, where the
//! vector is a canonical one that a hook runs as one operation
//! ([`interp::fast_window_vector`]).
//!
//! Each function changes nothing and says so (0) if anything else may be due
//! before the vector is done; the chain then leaves, for the interpreter.

use super::emit::Ctx;
use super::window_distance;
use crate::bus::Bus;
use crate::cpu::{Cpu, ps, vecofs};
use crate::mem::Memory;

/// A distance to the next live window beyond this is no distance: windows are
/// not checked.
pub const FARTHEST: i32 = 16;

/// What a function here returns if it ran the vector, with the CCOUNT after
/// it in the low half.
const DONE: u64 = 1 << 32;

/// Instructions the vector for `count` registers takes, RFWO or RFWU
/// included.
fn vector_insns(count: usize) -> u32 {
    if count == 4 { 5 } else { count as u32 + 2 }
}

/// Whether the instruction after `ccount` can fault and the vector run, with
/// nothing due before the end. `checked`: the fault's dispatch looks at the
/// timers.
fn may_run(ctx: &Ctx, cpu: &mut Cpu, ccount: u32, insns: u32, checked: bool) -> bool {
    let start = ccount.wrapping_add(1);
    if !ctx.native_vectors
        || ctx.real_limit.wrapping_sub(start) as i32 <= insns as i32
        || cpu.irq_is_deliverable(cpu.ps)
    {
        return false;
    }

    // The hook takes an event half the range away for one overdue.
    let event = cpu.next_timer_event;
    if event != u32::MAX && event.wrapping_sub(start) > i32::MAX as u32 {
        return false;
    }

    // Idle event passes: see `interp::count_unchecked`, and the hook, which
    // has flexe's dispatches where they are observed.
    if cpu.skip_step != 0 && (!checked || ctx.observed) {
        cpu.ccount = ccount;
        let event = cpu.flexe_event().wrapping_sub(start);
        if event == 0 || ctx.observed && event <= insns {
            return false;
        }
    }
    true
}

/// What the fault and its vector leave but for the registers and
/// WINDOWSTART, with `insns` instructions in the vector at offset `vector`.
fn finish(ctx: &mut Ctx, cpu: &mut Cpu, ccount: u32, pc: u32, vector: u32, insns: u32) -> u64 {
    cpu.epc[0] = pc;
    cpu.ps = (cpu.ps & !(0xF << ps::OWB_SHIFT)) | (cpu.windowbase << ps::OWB_SHIFT);
    cpu.irq_check = false;
    cpu.prev_pc = cpu.vecbase.wrapping_add(vector);
    cpu.pc = pc;
    cpu.pc_written = true;
    ctx.folded += insns - 1;
    ctx.faults += 1;
    DONE | ccount.wrapping_add(1 + insns) as u64
}

/// The registers of window `w`, which may wrap, starting at its a0.
#[inline(always)]
fn ar(cpu: &Cpu, w: u32, r: usize) -> u32 {
    cpu.ar[(w as usize * 4 + r) & 63]
}

/// Where the save area of `N` words ending `below` bytes under `top` is.
#[inline(always)]
fn read<const N: usize>(mem: &Memory, top: u32, below: u32) -> Option<[u32; N]> {
    mem.ram_words(top.checked_sub(below)?)
}

/// What [`distance`] returns where chains cannot run.
pub const NOWHERE: i32 = i32::MIN;

/// [`window_distance`], after a change to PS.
///
/// # Safety
/// `ctx` and `cpu` come from a live chain.
pub unsafe extern "C" fn distance(ctx: *mut Ctx, cpu: *mut Cpu) -> i32 {
    // SAFETY: the chain holds the only references for the call.
    let (cpu, bus) = unsafe { (&*cpu, &*(*ctx).bus) };
    window_distance(cpu, bus).unwrap_or(NOWHERE)
}

/// An access in window order faults on the nearest live window ahead, and the
/// overflow vector spills it.
///
/// # Safety
/// `ctx` and `cpu` come from a live chain, whose windows are checked. The
/// instruction at `pc` is next and faults.
pub unsafe extern "C" fn overflow(ctx: *mut Ctx, cpu: *mut Cpu, ccount: u32, pc: u32) -> u64 {
    // SAFETY: the chain holds the only references for the call.
    let (ctx, cpu) = unsafe { (&mut *ctx, &mut *cpu) };
    let bus: &mut Bus = unsafe { &mut *ctx.bus };
    spill(ctx, cpu, bus, ccount, pc).unwrap_or(0)
}

#[inline(always)]
fn spill(ctx: &mut Ctx, cpu: &mut Cpu, bus: &mut Bus, ccount: u32, pc: u32) -> Option<u64> {
    let around = (cpu.windowstart | cpu.windowstart << 16) >> cpu.windowbase;
    let ahead = (around >> 1).trailing_zeros() + 1;
    // Its callee is the next live window after it.
    let next = (around >> ahead >> 1).trailing_zeros() + 1;
    if ahead > 15 {
        return None;
    }
    let size = next.min(3);
    let count = size as usize * 4;
    let insns = vector_insns(count);
    if !may_run(ctx, cpu, ccount, insns, false) {
        return None;
    }

    let w = (cpu.windowbase + ahead) & 15;
    let top = ar(cpu, w, count + 1);
    let mem = &mut bus.mem;
    let core: [u32; 4] = std::array::from_fn(|r| ar(cpu, w, r));
    let core_at = mem.plain_words(top.checked_sub(16)?, 4)?;
    if count > 4 {
        let [extra_top] = read(mem, core[1], 12)?;
        let below = if count == 8 { 32 } else { 48 };
        let extra_at = mem.plain_words(extra_top.checked_sub(below)?, count - 4)?;
        let extra: [u32; 8] = std::array::from_fn(|r| ar(cpu, w, r + 4));
        mem.store_words(core_at, &core);
        mem.store_words(extra_at, &extra[..count - 4]);
        // The vector leaves the link in the spilled window's a0.
        cpu.ar[(w as usize * 4) & 63] = extra_top;
    } else {
        mem.store_words(core_at, &core);
    }

    cpu.windowstart &= !(1 << w);
    ctx.dist = (ahead + next) as i32;
    let vector = vecofs::WINDOW_OVERFLOW4 + (size - 1) * 0x80;
    Some(finish(ctx, cpu, ccount, pc, vector, insns))
}

/// The RETW at `pc` faults, as its caller's window is not live, and the
/// underflow vector fills it.
///
/// # Safety
/// As [`overflow`].
pub unsafe extern "C" fn underflow(ctx: *mut Ctx, cpu: *mut Cpu, ccount: u32, pc: u32) -> u64 {
    // SAFETY: the chain holds the only references for the call.
    let (ctx, cpu) = unsafe { (&mut *ctx, &mut *cpu) };
    let bus: &mut Bus = unsafe { &mut *ctx.bus };
    fill(ctx, cpu, bus, ccount, pc).unwrap_or(0)
}

#[inline(always)]
fn fill(ctx: &mut Ctx, cpu: &mut Cpu, bus: &mut Bus, ccount: u32, pc: u32) -> Option<u64> {
    let size = ar(cpu, cpu.windowbase, 0) >> 30;
    if size == 0 {
        return None;
    }
    let w = cpu.windowbase.wrapping_sub(size) & 15;
    let count = size as usize * 4;
    let insns = vector_insns(count);
    if cpu.windowstart & (1 << w) != 0 || !may_run(ctx, cpu, ccount, insns, true) {
        return None;
    }

    let mem = &bus.mem;
    let core: [u32; 4] = read(mem, ar(cpu, w, count + 1), 16)?;
    let mut extra = [0; 8];
    if count > 4 {
        let [extra_top] = read(mem, core[1], 12)?;
        if count == 8 {
            extra[..4].copy_from_slice(&read::<4>(mem, extra_top, 32)?);
        } else {
            extra = read(mem, extra_top, 48)?;
        }
    }

    for r in 0..count {
        let v = if r < 4 { core[r] } else { extra[r - 4] };
        cpu.ar[(w as usize * 4 + r) & 63] = v;
    }
    cpu.windowstart |= 1 << w;
    let vector = vecofs::WINDOW_UNDERFLOW4 + (size - 1) * 0x80;
    Some(finish(ctx, cpu, ccount, pc, vector, insns))
}
