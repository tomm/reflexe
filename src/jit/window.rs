//! Window faults inside a chain: the instruction that faults and the window
//! vector after it, both as the interpreter's dispatches run them, where the
//! vector is a canonical one that a hook runs as one operation
//! ([`interp::fast_window_vector`]).
//!
//! Each function changes nothing and says so (0) if anything else may be due
//! before the vector is done; the chain then leaves, for the interpreter.

use super::window_distance;
use crate::bus::Bus;
use crate::cpu::{Cpu, ps, vecofs};
use crate::mem::Memory;
use crate::regfile::RegFile;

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
fn may_run(cpu: &mut Cpu, ccount: u32, insns: u32, checked: bool) -> bool {
    let start = ccount.wrapping_add(1);
    if !cpu.chain.native_vectors
        || cpu.chain.real_limit.wrapping_sub(start) as i32 <= insns as i32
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
    if cpu.skip_step != 0 && (!checked || cpu.chain.observed) {
        cpu.ccount = ccount;
        let event = cpu.flexe_event().wrapping_sub(start);
        if event == 0 || cpu.chain.observed && event <= insns {
            return false;
        }
    }
    true
}

/// What the fault and its vector leave but for the registers and
/// WINDOWSTART, with `insns` instructions in the vector at offset `vector`.
fn finish(cpu: &mut Cpu, ccount: u32, pc: u32, vector: u32, insns: u32) -> u64 {
    cpu.epc[0] = pc;
    cpu.ps = (cpu.ps & !(0xF << ps::OWB_SHIFT)) | (cpu.windowbase << ps::OWB_SHIFT);
    cpu.irq_check = false;
    cpu.prev_pc = cpu.vecbase.wrapping_add(vector);
    cpu.pc = pc;
    cpu.pc_written = true;
    cpu.chain.folded += insns - 1;
    cpu.chain.faults += 1;
    DONE | ccount.wrapping_add(1 + insns) as u64
}

/// Have the register file's ring be as generated code takes it to be, with
/// the current window in row `at` and the next live one `dist` ahead: from
/// that one, as last seen, up to all the rows between. Code then reaches what
/// it may without looking, and only a spill or a fill turns the ring. Where
/// windows are not checked, it is enough that code sees all four of its own.
/// False if that takes rows there are not: chains start with room for a while
/// ([`crate::regfile::RegFile::recentre`]).
#[inline(always)]
pub fn settle(cpu: &mut Cpu, at: usize, dist: i32) -> bool {
    let at = at as i32;
    let first = cpu.ar.first() as i32;
    if dist <= FARTHEST {
        cpu.ar.turn_to(at + dist - 16)
    } else if (first..=first + 12).contains(&at) {
        true
    } else {
        cpu.ar.turn_to(at - 12)
    }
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
/// `cpu` comes from a live chain.
pub unsafe extern "C" fn distance(cpu: *mut Cpu) -> i32 {
    // SAFETY: the chain holds the only references for the call.
    let (cpu, bus) = unsafe { (&mut *cpu, &*(*cpu).chain.bus) };
    match window_distance(cpu, bus) {
        Some(dist) if settle(cpu, cpu.ar.row_of(cpu.windowbase), dist) => dist,
        _ => NOWHERE,
    }
}

/// The distance to the next live window after a ROTW to the current one,
/// whose registers generated code takes to be at `regs`. It need not be live.
///
/// # Safety
/// `cpu` comes from a live chain, whose windows are checked.
pub unsafe extern "C" fn rotated(cpu: *mut Cpu, regs: *const u32) -> i32 {
    // SAFETY: the chain holds the only references for the call.
    let cpu = unsafe { &mut *cpu };
    let around = (cpu.windowstart | cpu.windowstart << 16) >> (cpu.windowbase & 15);
    let ahead = (around >> 1).trailing_zeros() as i32 + 1;
    if ahead > FARTHEST {
        return NOWHERE;
    }
    match settle(cpu, cpu.ar.row_at(regs), ahead) {
        true => ahead,
        false => NOWHERE,
    }
}

/// An access in window order faults on the nearest live window ahead, and the
/// overflow vector spills it.
///
/// # Safety
/// `cpu` comes from a live chain, whose windows are checked. The
/// instruction at `pc` is next and faults.
pub unsafe extern "C" fn overflow(cpu: *mut Cpu, ccount: u32, pc: u32) -> u64 {
    // SAFETY: the chain holds the only references for the call.
    let cpu = unsafe { &mut *cpu };
    let bus: &mut Bus = unsafe { &mut *cpu.chain.bus };
    spill(cpu, bus, ccount, pc).unwrap_or(0)
}

#[inline(always)]
fn spill(cpu: &mut Cpu, bus: &mut Bus, ccount: u32, pc: u32) -> Option<u64> {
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
    if !may_run(cpu, ccount, insns, false) {
        return None;
    }

    // The ring begins with the window to spill, and ends, once that is done,
    // with it and those free after it.
    let w = (cpu.windowbase + ahead) & 15;
    let at = cpu.ar.first();
    debug_assert_eq!(at, cpu.ar.row_of(w));
    let turned = at as i32 + next as i32;
    if ahead + next > 16 || !RegFile::reaches(turned) {
        return None;
    }

    let [_, top, _, _] = *cpu.ar.row(at + size as usize);
    let mem = &mut bus.mem;
    let core = *cpu.ar.row(at);
    let core_at = mem.plain_words(top.checked_sub(16)?, 4)?;
    if count > 4 {
        let [extra_top] = read(mem, core[1], 12)?;
        let below = if count == 8 { 32 } else { 48 };
        let extra_at = mem.plain_words(extra_top.checked_sub(below)?, count - 4)?;
        mem.store_words(core_at, &core);
        mem.store_words(extra_at, cpu.ar.row(at + 1));
        if count > 8 {
            mem.store_words(extra_at + 16, cpu.ar.row(at + 2));
        }
        // The vector leaves the link in the spilled window's a0.
        cpu.ar.row_mut(at)[0] = extra_top;
    } else {
        mem.store_words(core_at, &core);
    }

    cpu.ar.turn_to(turned);
    cpu.windowstart &= !(1 << w);
    cpu.chain.dist = (ahead + next) as i32;
    let vector = vecofs::WINDOW_OVERFLOW4 + (size - 1) * 0x80;
    Some(finish(cpu, ccount, pc, vector, insns))
}

/// The RETW at `pc` faults, as its caller's window is not live, and the
/// underflow vector fills it.
///
/// # Safety
/// As [`overflow`].
pub unsafe extern "C" fn underflow(cpu: *mut Cpu, ccount: u32, pc: u32) -> u64 {
    // SAFETY: the chain holds the only references for the call.
    let cpu = unsafe { &mut *cpu };
    let bus: &mut Bus = unsafe { &mut *cpu.chain.bus };
    fill(cpu, bus, ccount, pc).unwrap_or(0)
}

#[inline(always)]
fn fill(cpu: &mut Cpu, bus: &mut Bus, ccount: u32, pc: u32) -> Option<u64> {
    let from = cpu.ar.row_of(cpu.windowbase);
    let [a0, top, _, _] = *cpu.ar.row(from);
    let size = a0 >> 30;
    if size == 0 {
        return None;
    }
    let w = cpu.windowbase.wrapping_sub(size) & 15;
    let count = size as usize * 4;
    let insns = vector_insns(count);
    if cpu.windowstart & (1 << w) != 0 || !may_run(cpu, ccount, insns, true) {
        return None;
    }

    let mem = &bus.mem;
    let core: [u32; 4] = read(mem, top, 16)?;
    let mut extra = [[0; 4]; 2];
    if count > 4 {
        let [extra_top] = read(mem, core[1], 12)?;
        let below = if count == 8 { 32 } else { 48 };
        extra[0] = read(mem, extra_top, below)?;
        if count > 8 {
            extra[1] = read(mem, extra_top, 32)?;
        }
    }

    // The caller's rows are before this one's, where the ring may not be yet.
    let at = from as i32 - size as i32;
    if at < cpu.ar.first() as i32 && !cpu.ar.turn_to(at) {
        return None;
    }
    let at = at as usize;
    *cpu.ar.row_mut(at) = core;
    for i in 1..size as usize {
        *cpu.ar.row_mut(at + i) = extra[i - 1];
    }
    cpu.windowstart |= 1 << w;
    let vector = vecofs::WINDOW_UNDERFLOW4 + (size - 1) * 0x80;
    Some(finish(cpu, ccount, pc, vector, insns))
}
