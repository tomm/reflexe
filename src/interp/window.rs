//! Register windows (flexe `xtensa.c`, window sections).
//!
//! Once the application has moved VECBASE to its own vectors, window
//! overflow and underflow fault into them as on hardware. Before that, and
//! whenever `real_window_vectors` is off, flexe synthesizes the spill and
//! fill in the emulator; that path is reproduced here with its bookkeeping.

use super::{branch_to, exec::insn_fields, raise_exception};
use crate::bus::Bus;
use crate::cpu::{Cpu, SPILL_STACK_DEPTH, exccause, ps, vecofs};

#[inline(always)]
fn phys_read(cpu: &Cpu, widx: u32, reg: u32) -> u32 {
    cpu.ar[((widx * 4 + reg) & 63) as usize]
}

#[inline(always)]
fn phys_write(cpu: &mut Cpu, widx: u32, reg: u32, val: u32) {
    cpu.ar[((widx * 4 + reg) & 63) as usize] = val;
}

/// The application's window vectors are in place (VECBASE moved out of the
/// ROM into IRAM or flash, and mapped).
pub(super) fn vectors_ready(cpu: &Cpu, bus: &Bus, vecofs: u32) -> bool {
    (0x4007_0000..0x4040_0000).contains(&cpu.vecbase)
        && bus.mem.is_mapped(cpu.vecbase.wrapping_add(vecofs))
}

fn raise_window_exception(cpu: &mut Cpu, fault_pc: u32, handler_wb: u32, vecofs: u32) {
    cpu.epc[0] = fault_pc;
    cpu.ps =
        (cpu.ps & !(0xF << ps::OWB_SHIFT)) | ((cpu.windowbase & 0xF) << ps::OWB_SHIFT) | ps::EXCM;
    cpu.windowbase = handler_wb & 0xF;
    cpu.window_hazard_refresh();
    branch_to(cpu, cpu.vecbase.wrapping_add(vecofs));
}

/// Underflow vector for the call size in the returning frame's a0 (a task's
/// bottom frame, with none, uses the 4-register form).
fn vec_offset(a0: u32, underflow: bool) -> u32 {
    let n = match (a0 >> 30) & 3 {
        0 => 1,
        n => n,
    };
    let base = if underflow {
        vecofs::WINDOW_UNDERFLOW4
    } else {
        vecofs::WINDOW_OVERFLOW4
    };
    base + (n - 1) * 0x80
}

/// Overflow vector for the colliding window `w`: the distance to the next
/// live window says whether its callee's SP is a5, a9 or a13.
fn overflow_vec(cpu: &Cpu, w: u32) -> u32 {
    let mut d = 1;
    while d < 16 {
        if cpu.windowstart & (1 << ((w + d) & 0xF)) != 0 {
            break;
        }
        d += 1;
    }
    vecofs::WINDOW_OVERFLOW4 + (d.min(3) - 1) * 0x80
}

/// The first live window among WB+1..WB+`reach`.
fn first_live_window(cpu: &Cpu, reach: u32) -> Option<u32> {
    (1..=reach)
        .map(|adjacent| (cpu.windowbase + adjacent) & 0xF)
        .find(|&w| cpu.windowstart & (1 << w) != 0)
}

pub(super) fn try_overflow_exception(cpu: &mut Cpu, bus: &Bus, fault_pc: u32, need: u32) -> bool {
    if need == 0 || !cpu.real_window_vectors || !ps::woe(cpu.ps) || ps::excm(cpu.ps) {
        return false;
    }

    let Some(hit) = first_live_window(cpu, need.min(3)) else {
        return false;
    };
    let vec = overflow_vec(cpu, hit);
    if !vectors_ready(cpu, bus, vec) {
        return false;
    }
    raise_window_exception(cpu, fault_pc, hit, vec);
    true
}

pub(super) fn try_entry_overflow_exception(cpu: &mut Cpu, bus: &Bus, fault_pc: u32) -> bool {
    if !cpu.real_window_vectors || !ps::woe(cpu.ps) || ps::excm(cpu.ps) {
        return false;
    }

    let Some(hit) = first_live_window(cpu, ps::callinc(cpu.ps)) else {
        return false;
    };
    let vec = overflow_vec(cpu, hit);
    if !vectors_ready(cpu, bus, vec) {
        return false;
    }
    raise_window_exception(cpu, fault_pc, hit, vec);
    true
}

fn need2(a: u32, b: u32) -> u32 {
    a.max(b) >> 2
}

fn need3(a: u32, b: u32, c: u32) -> u32 {
    a.max(b).max(c) >> 2
}

/// The highest logical window (0..3) an instruction's AR operands touch
/// (flexe `window_operand_need`).
pub(super) fn operand_need(cpu: &Cpu, insn: u32, len: u32) -> u32 {
    let (op0, t, s, r, op1, op2) = insn_fields(insn);

    if len == 2 {
        return match op0 {
            0x8 | 0x9 => need2(s, t),
            0xA => need3(r, s, t),
            0xB => need2(r, s),
            0xC => s >> 2,
            0xD if r == 0 => need2(s, t),
            _ => 0,
        };
    }

    let m = (insn >> 6) & 3;
    let n = (insn >> 4) & 3;
    match op0 {
        0 => match op1 {
            0 => match op2 {
                0 => match r {
                    0 if m == 2 && n == 2 => s >> 2,
                    0 if m == 3 => need2(s, n * 4),
                    1 => need2(s, t),
                    6 => t >> 2,
                    _ => 0,
                },
                1..=3 => need3(r, s, t),
                4 => match r {
                    0..=3 => s >> 2,
                    6 | 7 | 14 | 15 => need2(s, t),
                    _ => 0,
                },
                6 => need2(r, t),
                8.. => need3(r, s, t),
                _ => 0,
            },
            1 => match op2 {
                0 | 1 => need2(r, s),
                2..=4 => need2(r, t),
                6 => t >> 2,
                8 | 12 | 13 => need3(r, s, t),
                9 | 11 => need2(r, t),
                10 => need2(r, s),
                _ => 0,
            },
            2 => match op2 {
                6 | 7 | 8 | 10.. => need3(r, s, t),
                _ => 0,
            },
            3 => match op2 {
                0 | 1 => t >> 2,
                2 | 3 => need2(r, s),
                4..=11 => need3(r, s, t),
                12 | 13 => need2(r, s),
                14 => r >> 2,
                15 => t >> 2,
                _ => 0,
            },
            4 | 5 => need2(r, t),
            8 => match op2 {
                0 | 1 | 4 | 5 => need2(s, t),
                _ => 0,
            },
            9 => match op2 {
                0 | 4 => need2(s, t),
                _ => 0,
            },
            10 => match op2 {
                8..=11 | 14 => r >> 2,
                12 | 13 => s >> 2,
                15 if t == 4 => r >> 2,
                15 if t == 5 => s >> 2,
                _ => 0,
            },
            11 => match op2 {
                8..=11 => t >> 2,
                _ => 0,
            },
            _ => 0,
        },
        1 => t >> 2,
        2 => match r {
            0xA => t >> 2,
            0x0 | 0x1 | 0x2 | 0x4 | 0x5 | 0x6 | 0xB..=0xF => need2(s, t),
            0x7 => s >> 2,
            _ => 0,
        },
        3 => s >> 2,
        4 => {
            if op2 & 0xC == 8 {
                return need2(s, t);
            }
            match (op2 >> 2) & 3 {
                0 => need2(s, t),
                1 => s >> 2,
                2 => t >> 2,
                _ => 0,
            }
        }
        5 => n,
        6 => match n {
            0 => 0,
            1 | 2 => s >> 2,
            _ => match m {
                0 => need2(s, (ps::callinc(cpu.ps) << 2) | (s & 3)),
                1 if (8..=10).contains(&r) => s >> 2,
                1 => 0,
                _ => s >> 2,
            },
        },
        7 => match r {
            6 | 7 | 14 | 15 => s >> 2,
            _ => need2(s, t),
        },
        _ => 0,
    }
}

/// The per-instruction window check. Returns true if the instruction faulted
/// into an overflow vector instead of executing.
pub(super) fn access_check(cpu: &mut Cpu, bus: &Bus, insn: u32, len: u32) -> bool {
    if !ps::woe(cpu.ps) || ps::excm(cpu.ps) {
        return false;
    }

    let need = operand_need(cpu, insn, len);
    if need == 0 || cpu.window_hazard as u32 & ((1 << need) - 1) == 0 {
        return false;
    }
    let pc = cpu.pc;
    try_overflow_exception(cpu, bus, pc, need)
}

// ===== Synthesized spill and fill =====

/// A window's creation call size: recorded at ENTRY, else from its a0,
/// else CALL8.
fn callsize_of(cpu: &Cpu, widx: u32) -> u32 {
    match cpu.window_callsize[(widx & 0xF) as usize] as u32 {
        0 => match phys_read(cpu, widx, 0) >> 30 {
            0 => 2,
            n => n,
        },
        n => n,
    }
}

/// The window that `widx` called: walk back from WINDOWBASE along creation
/// call sizes; failing that, the next live window up the ring.
fn find_callee(cpu: &Cpu, widx: u32) -> u32 {
    let mut w = cpu.windowbase;
    for _ in 0..16 {
        let caller = w.wrapping_sub(callsize_of(cpu, w)) & 0xF;
        if caller == widx {
            return w;
        }
        w = caller;
        if w == cpu.windowbase {
            break;
        }
    }

    (1..16)
        .map(|i| (widx + i) & 0xF)
        .find(|&c| cpu.windowstart & (1 << c) != 0)
        .unwrap_or(widx)
}

/// Spill window `widx` to its callee's stack frame, as the overflow vectors
/// would, and record it for the matching fill.
pub(super) fn synth_spill(cpu: &mut Cpu, bus: &mut Bus, widx: u32) {
    let callee = find_callee(cpu, widx);
    let callsize = callsize_of(cpu, callee);
    let base = phys_read(cpu, callee, 1);
    let si = (widx & 0xF) as usize;
    cpu.spill.base[si] = base;

    // Nothing consumes the records once fills use the guest's vectors.
    let record = !(cpu.real_window_vectors && vectors_ready(cpu, bus, vecofs::WINDOW_UNDERFLOW4));
    if record {
        let d = cpu.spill.stack[si].depth;
        if d < SPILL_STACK_DEPTH {
            cpu.spill.stack[si].base[d] = base;
            cpu.spill.stack[si].depth = d + 1;
        }
    }

    // a0..a3 go below the callee's SP; a4..a11 below the caller's
    // save-area link at [caller_sp - 12].
    for i in 0..4 {
        bus.write32(
            base.wrapping_sub(16).wrapping_add(i * 4),
            phys_read(cpu, widx, i),
        );
    }
    if callsize >= 2 {
        let caller_sp = phys_read(cpu, widx, 1);
        let extra_top = bus.read32(caller_sp.wrapping_sub(12));
        let below = if callsize == 3 { 48 } else { 32 };
        for i in 0..4 {
            bus.write32(
                extra_top.wrapping_sub(below).wrapping_add(i * 4),
                phys_read(cpu, widx, 4 + i),
            );
        }
        if callsize == 3 {
            for i in 0..4 {
                bus.write32(
                    extra_top.wrapping_sub(32).wrapping_add(i * 4),
                    phys_read(cpu, widx, 8 + i),
                );
            }
        }
    }

    // The top record is this spill when one was pushed; otherwise flexe
    // still overwrites whatever record is on top.
    let depth = cpu.spill.stack[si].depth;
    if depth > 0 && depth <= SPILL_STACK_DEPTH {
        let d = depth - 1;
        for i in 0..4 {
            cpu.spill.stack[si].core[d][i] = phys_read(cpu, widx, i as u32);
        }
        for i in 0..8 {
            cpu.spill.stack[si].extra[d][i] = phys_read(cpu, widx, 4 + i as u32);
        }
    }

    cpu.windowstart &= !(1 << (widx & 0xF));
    cpu.window_hazard_refresh();
}

/// ENTRY's synthesized overflow: spill every live window from WB+1 to the
/// callee's WB+3.
pub(super) fn synth_overflow_check(cpu: &mut Cpu, bus: &mut Bus, callinc: u32) {
    for i in 1..=callinc + 3 {
        let w = (cpu.windowbase + i) & 0xF;
        if cpu.windowstart & (1 << w) != 0 {
            synth_spill(cpu, bus, w);
        }
    }
}

/// Spill every window but the current one (interrupt entry, legacy mode).
pub(super) fn flush_windows(cpu: &mut Cpu, bus: &mut Bus) {
    for w in 1..16 {
        let idx = (cpu.windowbase + w) & 0xF;
        if cpu.windowstart & (1 << idx) != 0 {
            synth_spill(cpu, bus, idx);
        }
    }
}

/// Refill window `ret_wb` for a RETW from `owb`, preferring the spill record
/// that matches the callee's SP over the stack copy.
fn synth_fill(cpu: &mut Cpu, bus: &mut Bus, ret_wb: u32, owb: u32, callsize: u32) {
    let base = phys_read(cpu, owb, 1);

    let found = cpu.spill.stack.iter().enumerate().find_map(|(s, stack)| {
        let d = stack.base[..stack.depth].iter().rposition(|&b| b == base)?;
        Some((s, d))
    });
    if let Some((s, d)) = found {
        cpu.spill.stack[s].depth = d;
    }

    for i in 0..4 {
        let v = match found {
            Some((s, d)) => cpu.spill.stack[s].core[d][i as usize],
            None => bus.read32(base.wrapping_sub(16).wrapping_add(i * 4)),
        };
        phys_write(cpu, ret_wb, i, v);
    }

    // a0's top bits give the restored window's true call size.
    let healed = phys_read(cpu, ret_wb, 0) >> 30;
    if healed != 0 {
        cpu.window_callsize[(ret_wb & 0xF) as usize] = healed as u8;
    }

    if callsize >= 2 {
        let caller_sp = phys_read(cpu, ret_wb, 1);
        let extra_top = bus.read32(caller_sp.wrapping_sub(12));
        let below = if callsize == 3 { 48 } else { 32 };
        for i in 0..4 {
            let v = match found {
                Some((s, d)) => cpu.spill.stack[s].extra[d][i as usize],
                None => bus.read32(extra_top.wrapping_sub(below).wrapping_add(i * 4)),
            };
            phys_write(cpu, ret_wb, 4 + i, v);
        }
        if callsize == 3 {
            for i in 0..4 {
                let v = match found {
                    Some((s, d)) => cpu.spill.stack[s].extra[d][4 + i as usize],
                    None => bus.read32(extra_top.wrapping_sub(32).wrapping_add(i * 4)),
                };
                phys_write(cpu, ret_wb, 8 + i, v);
            }
        }
    }

    cpu.windowstart |= 1 << (ret_wb & 0xF);
    cpu.window_hazard_refresh();
}

/// RETW and RETW.N.
pub(super) fn exec_retw(cpu: &mut Cpu, bus: &mut Bus, len: u32) {
    let a0 = cpu.a(0);
    let mut n = (a0 >> 30) & 3;
    if n == 0 {
        // A frame whose a0 carries no call size: use the one ENTRY recorded.
        n = cpu.window_callsize[cpu.windowbase as usize] as u32;
        if n == 0 {
            n = 4;
        }
    }

    let next_pc = (cpu.pc & 0xC000_0000) | (a0 & 0x3FFF_FFFF);
    let owb = cpu.windowbase;
    let ret_wb = owb.wrapping_sub(n) & 0xF;
    let need_fill = cpu.windowstart & (1 << ret_wb) == 0;

    if need_fill {
        let vec = vec_offset(a0, true);
        if cpu.real_window_vectors
            && ps::woe(cpu.ps)
            && !ps::excm(cpu.ps)
            && vectors_ready(cpu, bus, vec)
        {
            // RFWU returns to this RETW, which then finds its caller live.
            let fault_pc = cpu.pc.wrapping_sub(len);
            raise_window_exception(cpu, fault_pc, ret_wb, vec);
            return;
        }
        synth_fill(cpu, bus, ret_wb, owb, n);
    }

    cpu.windowstart &= !(1 << owb);
    cpu.windowbase = ret_wb;
    cpu.window_hazard_refresh();
    branch_to(cpu, next_pc);
}

/// ENTRY.
pub(super) fn exec_entry(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let s = (insn >> 8) & 0xF;
    let callinc = ps::callinc(cpu.ps);
    let frame_size = ((insn >> 12) & 0xFFF) << 3;
    let new_reg = (callinc << 2) | (s & 3);
    let caller_sp = cpu.a(s);
    let new_sp = caller_sp.wrapping_sub(frame_size);

    // The ISA's ENTRY check covers every window the rotation passes over.
    // ENTRY is restartable, so nothing may change before it faults.
    let vectored = cpu.real_window_vectors
        && ps::woe(cpu.ps)
        && !ps::excm(cpu.ps)
        && vectors_ready(cpu, bus, vecofs::WINDOW_OVERFLOW4);
    if vectored {
        let fault_pc = cpu.pc.wrapping_sub(3);
        if try_entry_overflow_exception(cpu, bus, fault_pc) {
            return;
        }
        cpu.set_a(new_reg, new_sp);
    } else {
        cpu.set_a(new_reg, new_sp);
        synth_overflow_check(cpu, bus, callinc);
    }

    // The first frame on a core stands in for the bootloader's call, so it
    // can be spilled: a zero return address ends unwinding, and the caller's
    // SP goes in the save-area link.
    if cpu.seed_entry_link {
        cpu.seed_entry_link = false;
        let in_sram = new_sp >= 16 && sram_range(new_sp - 16, 16);
        if in_sram
            && bus.mem.is_mapped(new_sp - 16)
            && bus.mem.is_mapped(new_sp - 1)
            && bus.read32(new_sp - 12) == 0
        {
            bus.write32(new_sp - 16, 0);
            bus.write32(new_sp - 12, caller_sp);
        }
    }

    let owb = cpu.windowbase;
    cpu.windowbase = (owb + callinc) & 0xF;
    cpu.windowstart |= 1 << cpu.windowbase;
    cpu.window_hazard_refresh();
    cpu.window_callsize[cpu.windowbase as usize] = callinc as u8;

    // ENTRY leaves PS.CALLINC alone; only CALLn/CALLXn write it.
    cpu.ps = (cpu.ps & !(0xF << ps::OWB_SHIFT)) | (owb << ps::OWB_SHIFT);
}

/// Whether `size` bytes at `addr` lie in a memory region backed by SRAM
/// (flexe `flexe_target_range_uses_backing`).
fn sram_range(addr: u32, size: u32) -> bool {
    use crate::target::{Backing, MEMORY_REGIONS};

    let end = addr as u64 + size as u64;
    MEMORY_REGIONS
        .iter()
        .any(|r| r.backing == Backing::Sram && addr >= r.start && end <= r.end as u64)
}

/// MOVSP.
pub(super) fn exec_movsp(cpu: &mut Cpu, bus: &mut Bus, s: u32, t: u32) -> bool {
    if cpu.real_window_vectors {
        // With every possible caller window spilled, the guest's alloca
        // handler must fill one before the SP may move.
        if ps::woe(cpu.ps) && !ps::excm(cpu.ps) {
            let wb = cpu.windowbase;
            let callers = (1 << (wb.wrapping_sub(1) & 15))
                | (1 << (wb.wrapping_sub(2) & 15))
                | (1 << (wb.wrapping_sub(3) & 15));
            if cpu.windowstart & callers == 0 {
                let pc = cpu.pc.wrapping_sub(3);
                raise_exception(cpu, bus, exccause::ALLOCA, pc, 0);
                return false;
            }
        }
        let v = cpu.a(s);
        cpu.set_a(t, v);
        return true;
    }

    for i in 1..=3 {
        let w = cpu.windowbase.wrapping_sub(i) & 15;
        if cpu.windowstart & (1 << w) != 0 {
            synth_spill(cpu, bus, w);
        }
    }

    // Move the base save area, and the spill records that pointed at it.
    let old_sp = cpu.a(1);
    let new_sp = cpu.a(s);
    if old_sp != new_sp {
        for i in 0..12 {
            let v = bus.read32(old_sp.wrapping_sub(48).wrapping_add(i * 4));
            bus.write32(new_sp.wrapping_sub(48).wrapping_add(i * 4), v);
        }
        for i in 0..16 {
            if cpu.spill.base[i] == old_sp {
                cpu.spill.base[i] = new_sp;
            }
            let stack = &mut cpu.spill.stack[i];
            let depth = stack.depth.min(SPILL_STACK_DEPTH);
            for b in &mut stack.base[..depth] {
                if *b == old_sp {
                    *b = new_sp;
                }
            }
        }
    }
    cpu.set_a(t, new_sp);
    true
}

// ===== Canonical window vectors (flexe `window_accel.c`) =====
// The six handlers classic ESP32 toolchains ship. flexe's ROM-stub layer
// runs them natively when VECBASE holds exactly these.

pub(crate) const CANONICAL_VECTORS: [(u32, &[u8]); 6] = [
    (
        vecofs::WINDOW_OVERFLOW4,
        &[
            0x00, 0xC5, 0x49, 0x10, 0xD5, 0x49, 0x20, 0xE5, 0x49, 0x30, 0xF5, 0x49, 0x00, 0x34,
            0x00,
        ],
    ),
    (
        vecofs::WINDOW_UNDERFLOW4,
        &[
            0x00, 0xC5, 0x09, 0x10, 0xD5, 0x09, 0x20, 0xE5, 0x09, 0x30, 0xF5, 0x09, 0x00, 0x35,
            0x00,
        ],
    ),
    (
        vecofs::WINDOW_OVERFLOW8,
        &[
            0x00, 0xC9, 0x49, 0x00, 0xD1, 0x09, 0x10, 0xD9, 0x49, 0x20, 0xE9, 0x49, 0x30, 0xF9,
            0x49, 0x40, 0x80, 0x49, 0x50, 0x90, 0x49, 0x60, 0xA0, 0x49, 0x70, 0xB0, 0x49, 0x00,
            0x34, 0x00,
        ],
    ),
    (
        vecofs::WINDOW_UNDERFLOW8,
        &[
            0x00, 0xC9, 0x09, 0x10, 0xD9, 0x09, 0x20, 0xE9, 0x09, 0x70, 0xD1, 0x09, 0x30, 0xF9,
            0x09, 0x40, 0x87, 0x09, 0x50, 0x97, 0x09, 0x60, 0xA7, 0x09, 0x70, 0xB7, 0x09, 0x00,
            0x35, 0x00,
        ],
    ),
    (
        vecofs::WINDOW_OVERFLOW12,
        &[
            0x00, 0xCD, 0x49, 0x00, 0xD1, 0x09, 0x10, 0xDD, 0x49, 0x20, 0xED, 0x49, 0x30, 0xFD,
            0x49, 0x40, 0x40, 0x49, 0x50, 0x50, 0x49, 0x60, 0x60, 0x49, 0x70, 0x70, 0x49, 0x80,
            0x80, 0x49, 0x90, 0x90, 0x49, 0xA0, 0xA0, 0x49, 0xB0, 0xB0, 0x49, 0x00, 0x34, 0x00,
        ],
    ),
    (
        vecofs::WINDOW_UNDERFLOW12,
        &[
            0x00, 0xCD, 0x09, 0x10, 0xDD, 0x09, 0x20, 0xED, 0x09, 0xB0, 0xD1, 0x09, 0x30, 0xFD,
            0x09, 0x40, 0x4B, 0x09, 0x50, 0x5B, 0x09, 0x60, 0x6B, 0x09, 0x70, 0x7B, 0x09, 0x80,
            0x8B, 0x09, 0x90, 0x9B, 0x09, 0xA0, 0xAB, 0x09, 0xB0, 0xBB, 0x09, 0x00, 0x35, 0x00,
        ],
    ),
];

/// Whether `base` (1 KiB aligned, as VECBASE is) holds all six canonical
/// window vectors.
pub fn window_vectors_are_canonical(bus: &mut Bus, base: u32) -> bool {
    if base & 0x3FF != 0 || base > u32::MAX - 0x16A {
        return false;
    }

    CANONICAL_VECTORS.iter().all(|(offset, code)| {
        code.iter()
            .enumerate()
            .all(|(i, &byte)| bus.read8(base + offset + i as u32) == byte)
    })
}

/// The canonical vector at `pc`, if VECBASE holds the canonical table:
/// (register count, underflow).
pub fn canonical_window_vector(cpu: &Cpu, bus: &mut Bus, pc: u32) -> Option<(u32, bool)> {
    let offset = pc.wrapping_sub(cpu.vecbase);
    if offset > vecofs::WINDOW_UNDERFLOW12
        || !offset.is_multiple_of(0x40)
        || !window_vectors_are_canonical(bus, cpu.vecbase)
    {
        return None;
    }
    Some((4 * (offset / 0x80 + 1), offset & 0x40 != 0))
}

/// `addr` if `bytes` bytes there are mapped RAM within one page.
fn ram_range(bus: &Bus, addr: u32, bytes: u32) -> Option<u32> {
    let same_page = addr <= u32::MAX - (bytes - 1) && addr >> 12 == (addr + bytes - 1) >> 12;
    (same_page && bus.mem.is_mapped(addr)).then_some(addr)
}

/// Run one canonical window vector as a single operation (flexe
/// `xtensa_fast_window_vector`), including RFWO/RFWU. Returns false, having
/// changed nothing, when the fast path does not apply.
pub fn fast_window_vector(
    cpu: &mut Cpu,
    bus: &mut Bus,
    register_count: u32,
    underflow: bool,
) -> bool {
    if !cpu.real_window_vectors || !ps::excm(cpu.ps) || ![4, 8, 12].contains(&register_count) {
        return false;
    }

    let frame_top = cpu.a(register_count + 1);
    if frame_top < 16 {
        return false;
    }
    let Some(core_at) = ram_range(bus, frame_top - 16, 16) else {
        return false;
    };

    let mut core = [0u32; 4];
    let mut extra_top = 0;
    if underflow {
        for (i, word) in core.iter_mut().enumerate() {
            *word = bus.read32(core_at + i as u32 * 4);
        }
        if register_count > 4 {
            if core[1] < 12 {
                return false;
            }
            let Some(link) = ram_range(bus, core[1] - 12, 4) else {
                return false;
            };
            extra_top = bus.read32(link);
        }
    } else {
        for (i, word) in core.iter_mut().enumerate() {
            *word = cpu.a(i as u32);
        }
        if register_count > 4 {
            let stack = cpu.a(1);
            if stack < 12 {
                return false;
            }
            let Some(link) = ram_range(bus, stack - 12, 4) else {
                return false;
            };
            extra_top = bus.read32(link);
        }
    }

    let extra_count = register_count - 4;
    let mut extra = [0u32; 8];
    let mut extra_at = 0;
    if register_count > 4 {
        let extra_offset = if register_count == 8 { 32 } else { 48 };
        if extra_top < extra_offset {
            return false;
        }
        let Some(at) = ram_range(bus, extra_top - extra_offset, extra_count * 4) else {
            return false;
        };
        extra_at = at;
        for (i, word) in extra.iter_mut().take(extra_count as usize).enumerate() {
            *word = if underflow {
                bus.read32(at + i as u32 * 4)
            } else {
                cpu.a(i as u32 + 4)
            };
        }
    }

    if underflow {
        for (i, &word) in core.iter().enumerate() {
            cpu.set_a(i as u32, word);
        }
        for i in 0..extra_count {
            cpu.set_a(i + 4, extra[i as usize]);
        }
    } else {
        // The vector's temporary use of a0 as the link register shows.
        bus.write32(core_at, core[0]);
        if register_count > 4 {
            cpu.set_a(0, extra_top);
        }
        for (i, &word) in core.iter().enumerate().skip(1) {
            bus.write32(core_at + i as u32 * 4, word);
        }
        for i in 0..extra_count {
            bus.write32(extra_at + i * 4, extra[i as usize]);
        }
    }

    let vector_window = cpu.windowbase & 15;
    cpu.ps &= !ps::EXCM;
    cpu.request_irq_check();
    if underflow {
        cpu.windowstart |= 1 << vector_window;
    } else {
        cpu.windowstart &= !(1 << vector_window);
    }
    cpu.windowbase = ps::owb(cpu.ps);
    cpu.window_hazard_refresh();
    branch_to(cpu, cpu.epc[0]);
    true
}
