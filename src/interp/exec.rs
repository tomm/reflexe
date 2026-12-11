//! Instruction execution (flexe `exec_*`). PC has already advanced past the
//! instruction, so fault PCs are `pc - len` and PC-relative targets follow
//! flexe's arithmetic from the advanced PC.

use super::{branch_to, fp, raise_exception, sign_extend, sr_write, window};
use crate::bus::Bus;
use crate::cpu::{Cpu, exccause, ps, ur};

/// DEBUGCAUSE bits for BREAK and BREAK.N.
const DEBUGCAUSE_BREAK: u32 = 1 << 3;
const DEBUGCAUSE_BREAKN: u32 = 1 << 4;

/// ESP-IDF spinlock owner words are the raw PRID values.
const SPINLOCK_FREE: u32 = 0xB33F_FFFF;
const SPINLOCK_OWNER: [u32; 2] = [0xCDCD, 0xABAB];

const B4CONST: [i32; 16] = [-1, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256];
const B4CONSTU: [u32; 16] = [
    32768, 65536, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256,
];

/// (op0, t, s, r, op1, op2).
#[inline(always)]
pub(super) fn insn_fields(insn: u32) -> (u32, u32, u32, u32, u32, u32) {
    (
        insn & 0xF,
        (insn >> 4) & 0xF,
        (insn >> 8) & 0xF,
        (insn >> 12) & 0xF,
        (insn >> 16) & 0xF,
        (insn >> 20) & 0xF,
    )
}

#[inline(always)]
fn set_br(cpu: &mut Cpu, bit: u32, value: bool) {
    cpu.br = (cpu.br & !(1 << bit)) | ((value as u32) << bit);
}

/// Execute one instruction. Returns true for BREAK/BREAK.N, which stop the
/// CPU at their own boundary.
///
/// A load or store that region protection refuses (see
/// [`Bus::region_protection`]) leaves the registers as they were and raises
/// LoadProhibited or StoreProhibited at the instruction.
#[inline(always)]
pub(super) fn execute(cpu: &mut Cpu, bus: &mut Bus, insn: u32, len: u32) -> bool {
    bus.access_fault = None;
    let stopped = execute_insn(cpu, bus, insn, len);
    if let Some(fault) = bus.access_fault.take() {
        let cause = if fault.store {
            exccause::STORE_PROHIBITED
        } else {
            exccause::LOAD_PROHIBITED
        };
        let pc = cpu.pc.wrapping_sub(len);
        raise_exception(cpu, bus, cause, pc, fault.addr);
    }
    stopped
}

#[inline(always)]
fn execute_insn(cpu: &mut Cpu, bus: &mut Bus, insn: u32, len: u32) -> bool {
    if len == 2 {
        return exec_narrow(cpu, bus, insn);
    }

    match insn & 0xF {
        0 => return exec_qrst(cpu, bus, insn),
        1 => {
            // L32R
            let t = (insn >> 4) & 0xF;
            let imm16 = (insn >> 8) & 0xFFFF;
            let addr = (cpu.pc & !3).wrapping_add(0xFFFC_0000 | (imm16 << 2));
            let v = bus.read32(addr);
            cpu.set_a(t, v);
        }
        2 => exec_lsai(cpu, bus, insn),
        3 => fp::exec_lsci(cpu, bus, insn),
        4 => exec_mac16(cpu, bus, insn),
        5 => exec_calln(cpu, insn),
        6 => exec_si(cpu, bus, insn),
        7 => exec_b(cpu, insn),
        _ => {}
    }
    false
}

fn exec_narrow(cpu: &mut Cpu, bus: &mut Bus, insn: u32) -> bool {
    let (op0, t, s, r, _, _) = insn_fields(insn);

    match op0 {
        0x8 => {
            // L32I.N
            let v = bus.read32(cpu.a(s).wrapping_add(r << 2));
            if bus.faulted() {
                return false;
            }
            cpu.set_a(t, v);
        }
        0x9 => bus.write32(cpu.a(s).wrapping_add(r << 2), cpu.a(t)),
        0xA => cpu.set_a(r, cpu.a(s).wrapping_add(cpu.a(t))),
        0xB => {
            // ADDI.N: an immediate of 0 encodes -1.
            let imm = if t == 0 { u32::MAX } else { t };
            cpu.set_a(r, cpu.a(s).wrapping_add(imm));
        }
        0xC => {
            if (t >> 2) & 3 < 2 {
                // MOVI.N: -32..95.
                let imm7 = ((t & 7) << 4) | r;
                let v = if imm7 >= 96 {
                    imm7 as i32 - 128
                } else {
                    imm7 as i32
                };
                cpu.set_a(s, v as u32);
            } else {
                let imm6 = ((t & 3) << 4) | r;
                let zero = cpu.a(s) == 0;
                let beqz = (t >> 2) & 3 == 2;
                if zero == beqz {
                    branch_to(cpu, cpu.pc.wrapping_add(imm6 + 2));
                }
            }
        }
        0xD => match r {
            0 => cpu.set_a(t, cpu.a(s)),
            15 => match t {
                0 => branch_to(cpu, cpu.a(0)),
                1 => window::exec_retw(cpu, bus, 2),
                2 => {
                    cpu.debugcause = DEBUGCAUSE_BREAKN;
                    cpu.debug_break = true;
                    return true;
                }
                6 => {
                    let pc = cpu.pc.wrapping_sub(2);
                    raise_exception(cpu, bus, exccause::ILLEGAL, pc, 0);
                }
                _ => {}
            },
            _ => {}
        },
        _ => {}
    }
    false
}

/// RST0 group, ST0 specials (op1 = 0, op2 = 0).
fn exec_st0(cpu: &mut Cpu, bus: &mut Bus, insn: u32) -> bool {
    let (_, t, s, r, _, _) = insn_fields(insn);

    match r {
        0 => {
            let m = (insn >> 6) & 3;
            let n = (insn >> 4) & 3;
            if s == 0 && t == 0 {
                let pc = cpu.pc.wrapping_sub(3);
                raise_exception(cpu, bus, exccause::ILLEGAL, pc, 0);
            } else if m == 2 && n == 0 {
                branch_to(cpu, cpu.a(0));
            } else if m == 2 && n == 1 {
                window::exec_retw(cpu, bus, 3);
            } else if m == 2 && n == 2 {
                branch_to(cpu, cpu.a(s));
            } else if m == 3 {
                // CALLX0/4/8/12
                let target = cpu.a(s);
                if n > 0 {
                    cpu.ps = (cpu.ps & !(3 << ps::CALLINC_SHIFT)) | (n << ps::CALLINC_SHIFT);
                    cpu.set_a(n * 4, (n << 30) | (cpu.pc & 0x3FFF_FFFF));
                } else {
                    cpu.set_a(0, cpu.pc);
                }
                branch_to(cpu, target);
            }
        }
        1 => {
            window::exec_movsp(cpu, bus, s, t);
        }
        2 => {
            // SYNC group. ISYNC is a translation-coherence point for the
            // JIT; the interpreter fetches coherently.
            if !sync_encoding_valid(insn) {
                let pc = cpu.pc.wrapping_sub(3);
                raise_exception(cpu, bus, exccause::ILLEGAL, pc, 0);
            }
        }
        3 => match t {
            0 => match s {
                0 => {
                    // RFE
                    cpu.ps &= !ps::EXCM;
                    cpu.request_irq_check();
                    branch_to(cpu, cpu.epc[0]);
                }
                4 => {
                    // RFWO
                    cpu.ps &= !ps::EXCM;
                    cpu.request_irq_check();
                    cpu.windowstart &= !(1 << cpu.windowbase);
                    cpu.windowbase = ps::owb(cpu.ps);
                    cpu.window_hazard_refresh();
                    branch_to(cpu, cpu.epc[0]);
                }
                5 => {
                    // RFWU
                    cpu.ps &= !ps::EXCM;
                    cpu.request_irq_check();
                    cpu.windowstart |= 1 << cpu.windowbase;
                    cpu.windowbase = ps::owb(cpu.ps);
                    cpu.window_hazard_refresh();
                    branch_to(cpu, cpu.epc[0]);
                }
                _ => {}
            },
            1 => {
                // RFI. flexe deliberately does not re-check interrupts here.
                if (1..=7).contains(&s) {
                    cpu.ps = cpu.eps[(s - 1) as usize];
                    branch_to(cpu, cpu.epc[(s - 1) as usize]);
                }
            }
            _ => {}
        },
        4 => {
            cpu.debugcause = DEBUGCAUSE_BREAK;
            cpu.debug_break = true;
            return true;
        }
        5 => {
            // SYSCALL. Before the guest's window vectors exist, flexe
            // spills the register file itself instead.
            if !cpu.real_window_vectors && ps::woe(cpu.ps) {
                for w in 0..16 {
                    if w != cpu.windowbase && cpu.windowstart & (1 << w) != 0 {
                        window::synth_spill(cpu, bus, w);
                    }
                }
            } else {
                let pc = cpu.pc.wrapping_sub(3);
                raise_exception(cpu, bus, exccause::SYSCALL, pc, 0);
            }
        }
        6 => {
            // RSIL
            cpu.set_a(t, cpu.ps);
            cpu.ps = (cpu.ps & !0xF) | (s & 0xF);
            cpu.request_irq_check();
        }
        7 => {
            // WAITI
            cpu.ps = (cpu.ps & !ps::INTLEVEL_MASK) | s;
            cpu.halted = true;
        }
        8 => set_br(cpu, t, (cpu.br >> s) & 0xF != 0),
        9 => set_br(cpu, t, (cpu.br >> s) & 0xF == 0xF),
        10 => set_br(cpu, t, (cpu.br >> s) & 0xFF != 0),
        11 => set_br(cpu, t, (cpu.br >> s) & 0xFF == 0xFF),
        _ => {}
    }
    false
}

/// RST0 SYNC encodings: T selects the barrier, S must be zero.
fn sync_encoding_valid(insn: u32) -> bool {
    (insn >> 8) & 0xF == 0 && matches!((insn >> 4) & 0xF, 0 | 1 | 2 | 3 | 8 | 12 | 13 | 15)
}

fn exec_qrst(cpu: &mut Cpu, bus: &mut Bus, insn: u32) -> bool {
    let (_, t, s, r, op1, op2) = insn_fields(insn);

    match op1 {
        0 => match op2 {
            0 => return exec_st0(cpu, bus, insn),
            1 => cpu.set_a(r, cpu.a(s) & cpu.a(t)),
            2 => cpu.set_a(r, cpu.a(s) | cpu.a(t)),
            3 => cpu.set_a(r, cpu.a(s) ^ cpu.a(t)),
            4 => match r {
                0 => cpu.sar = cpu.a(s) & 0x1F,
                1 => cpu.sar = 32 - (cpu.a(s) & 0x1F),
                2 => cpu.sar = (cpu.a(s) & 3) * 8,
                3 => cpu.sar = 32 - (cpu.a(s) & 3) * 8,
                4 => cpu.sar = s | ((t & 1) << 4),
                8 => {
                    // ROTW
                    if !cpu.real_window_vectors && ps::woe(cpu.ps) {
                        window::synth_overflow_check(cpu, bus, 0);
                    }
                    cpu.windowbase = (cpu.windowbase as i32 + sign_extend(t, 4)) as u32 & 0xF;
                    cpu.window_hazard_refresh();
                }
                14 => {
                    // NSA
                    let v = cpu.a(s);
                    let v = if (v as i32) < 0 { !v } else { v };
                    cpu.set_a(t, if v != 0 { v.leading_zeros() } else { 31 });
                }
                15 => cpu.set_a(t, cpu.a(s).leading_zeros()),
                6 => cpu.set_a(t, 0), // RER: no external registers
                _ => {}
            },
            // WDTLB: the data region attribute (Region Protection). The
            // other TLB instructions change nothing reflexe models.
            5 if r == 14 => bus.dtlb[(cpu.a(s) >> 29) as usize] = (cpu.a(t) & 0xF) as u8,
            6 => match s {
                0 => cpu.set_a(r, cpu.a(t).wrapping_neg()),
                1 => cpu.set_a(r, (cpu.a(t) as i32).wrapping_abs() as u32),
                _ => {}
            },
            8 => cpu.set_a(r, cpu.a(s).wrapping_add(cpu.a(t))),
            9 => cpu.set_a(r, (cpu.a(s) << 1).wrapping_add(cpu.a(t))),
            10 => cpu.set_a(r, (cpu.a(s) << 2).wrapping_add(cpu.a(t))),
            11 => cpu.set_a(r, (cpu.a(s) << 3).wrapping_add(cpu.a(t))),
            12 => cpu.set_a(r, cpu.a(s).wrapping_sub(cpu.a(t))),
            13 => cpu.set_a(r, (cpu.a(s) << 1).wrapping_sub(cpu.a(t))),
            14 => cpu.set_a(r, (cpu.a(s) << 2).wrapping_sub(cpu.a(t))),
            15 => cpu.set_a(r, (cpu.a(s) << 3).wrapping_sub(cpu.a(t))),
            _ => {}
        },
        1 => exec_rst1(cpu, bus, insn),
        2 => exec_rst2(cpu, bus, insn),
        3 => exec_rst3(cpu, bus, insn),
        4 | 5 => {
            // EXTUI
            let shift = s | ((op1 & 1) << 4);
            let mask = (1u32 << (op2 + 1)) - 1;
            cpu.set_a(r, (cpu.a(t) >> shift) & mask);
        }
        8 => fp::exec_lscx(cpu, bus, insn),
        9 => {
            // L32E / S32E: r is a negative word offset.
            let addr = cpu.a(s).wrapping_add(((r << 2) as i32 - 64) as u32);
            match op2 {
                0 => {
                    let v = bus.read32(addr);
                    if !bus.faulted() {
                        cpu.set_a(t, v);
                    }
                }
                4 => bus.write32(addr, cpu.a(t)),
                _ => {}
            }
        }
        10 => fp::exec_fp0(cpu, insn),
        11 => fp::exec_fp1(cpu, insn),
        _ => {}
    }
    false
}

fn exec_rst1(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, _, op2) = insn_fields(insn);

    match op2 {
        0 | 1 => {
            // SLLI
            let sa = 32 - (((op2 & 1) << 4) | t);
            cpu.set_a(r, if sa >= 32 { 0 } else { cpu.a(s) << sa });
        }
        2 | 3 => {
            let sa = ((op2 & 1) << 4) | s;
            cpu.set_a(r, ((cpu.a(t) as i32) >> sa) as u32);
        }
        4 => cpu.set_a(r, cpu.a(t) >> s),
        6 => {
            // XSR
            let n = (insn >> 8) & 0xFF;
            let old = cpu.a(t);
            cpu.set_a(t, cpu.sr_read(n));
            sr_write(cpu, bus, n, old);
        }
        8 => {
            // SRC
            let concat = ((cpu.a(s) as u64) << 32) | cpu.a(t) as u64;
            cpu.set_a(r, (concat >> (cpu.sar & 0x3F)) as u32);
        }
        9 => {
            let sa = cpu.sar & 0x3F;
            cpu.set_a(r, if sa >= 32 { 0 } else { cpu.a(t) >> sa });
        }
        10 => {
            let concat = (cpu.a(s) as u64) << 32;
            cpu.set_a(r, (concat >> (cpu.sar & 0x3F)) as u32);
        }
        11 => {
            let sa = cpu.sar & 0x3F;
            let v = cpu.a(t) as i32;
            cpu.set_a(r, (if sa >= 32 { v >> 31 } else { v >> sa }) as u32);
        }
        12 => cpu.set_a(r, (cpu.a(s) & 0xFFFF) * (cpu.a(t) & 0xFFFF)),
        13 => {
            let a = cpu.a(s) as i16 as i32;
            let b = cpu.a(t) as i16 as i32;
            cpu.set_a(r, a.wrapping_mul(b) as u32);
        }
        _ => {}
    }
}

fn exec_rst2(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, _, op2) = insn_fields(insn);
    let bs = (cpu.br >> s) & 1;
    let bt = (cpu.br >> t) & 1;

    match op2 {
        0 => set_br(cpu, r, bs & bt != 0),
        1 => set_br(cpu, r, bs & !bt & 1 != 0),
        2 => set_br(cpu, r, bs | bt != 0),
        3 => set_br(cpu, r, (bs | (!bt & 1)) != 0),
        4 => set_br(cpu, r, bs ^ bt != 0),
        6 => cpu.set_a(r, ((cpu.a(s) as i32) < (cpu.a(t) as i32)) as u32),
        7 => cpu.set_a(r, (cpu.a(s) < cpu.a(t)) as u32),
        8 => cpu.set_a(r, cpu.a(s).wrapping_mul(cpu.a(t))),
        10 => cpu.set_a(r, ((cpu.a(s) as u64 * cpu.a(t) as u64) >> 32) as u32),
        11 => {
            let p = cpu.a(s) as i32 as i64 * cpu.a(t) as i32 as i64;
            cpu.set_a(r, (p >> 32) as u32);
        }
        12..=15 => {
            let divisor = cpu.a(t);
            if divisor == 0 {
                let pc = cpu.pc.wrapping_sub(3);
                raise_exception(cpu, bus, exccause::DIVIDE_BY_ZERO, pc, 0);
                return;
            }

            let dividend = cpu.a(s);
            let v = match op2 {
                12 => dividend / divisor,
                13 => (dividend as i32).wrapping_div(divisor as i32) as u32,
                14 => dividend % divisor,
                _ => (dividend as i32).wrapping_rem(divisor as i32) as u32,
            };
            cpu.set_a(r, v);
        }
        _ => {}
    }
}

fn exec_rst3(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, _, op2) = insn_fields(insn);

    match op2 {
        0 => cpu.set_a(t, cpu.sr_read((insn >> 8) & 0xFF)),
        1 => sr_write(cpu, bus, (insn >> 8) & 0xFF, cpu.a(t)),
        2 => cpu.set_a(r, sign_extend(cpu.a(s), t + 8) as u32),
        3 => {
            // CLAMPS
            let bits = t + 7;
            let hi = (1i32 << bits) - 1;
            let lo = -(1i32 << bits);
            cpu.set_a(r, (cpu.a(s) as i32).clamp(lo, hi) as u32);
        }
        4 => cpu.set_a(r, (cpu.a(s) as i32).min(cpu.a(t) as i32) as u32),
        5 => cpu.set_a(r, (cpu.a(s) as i32).max(cpu.a(t) as i32) as u32),
        6 => cpu.set_a(r, cpu.a(s).min(cpu.a(t))),
        7 => cpu.set_a(r, cpu.a(s).max(cpu.a(t))),
        8..=13 => {
            let vt = cpu.a(t);
            let take = match op2 {
                8 => vt == 0,
                9 => vt != 0,
                10 => (vt as i32) < 0,
                11 => (vt as i32) >= 0,
                12 => (cpu.br >> t) & 1 == 0,
                _ => (cpu.br >> t) & 1 != 0,
            };
            if take {
                cpu.set_a(r, cpu.a(s));
            }
        }
        14 => {
            // RUR
            let v = match (s << 4) | t {
                ur::EXPSTATE => cpu.expstate,
                ur::THREADPTR => cpu.threadptr,
                ur::FCR => cpu.fcr,
                ur::FSR => cpu.fsr,
                ur::F64R_LO => cpu.f64r_lo,
                ur::F64R_HI => cpu.f64r_hi,
                ur::F64S => cpu.f64s,
                _ => 0,
            };
            cpu.set_a(r, v);
        }
        15 => {
            // WUR
            let v = cpu.a(t);
            match (r << 4) | s {
                ur::EXPSTATE => cpu.expstate = v,
                ur::THREADPTR => cpu.threadptr = v,
                ur::FCR => cpu.fcr = v,
                ur::FSR => cpu.fsr = v,
                ur::F64R_LO => cpu.f64r_lo = v,
                ur::F64R_HI => cpu.f64r_hi = v,
                ur::F64S => cpu.f64s = v,
                _ => {}
            }
        }
        _ => {}
    }
}

fn exec_lsai(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, _, _) = insn_fields(insn);
    let imm8 = (insn >> 16) & 0xFF;
    let base = cpu.a(s);

    match r {
        0x0 => {
            let v = bus.read8(base.wrapping_add(imm8)) as u32;
            if !bus.faulted() {
                cpu.set_a(t, v);
            }
        }
        0x1 => {
            let v = bus.read16(base.wrapping_add(imm8 << 1)) as u32;
            if !bus.faulted() {
                cpu.set_a(t, v);
            }
        }
        0x2 | 0xB => {
            // L32I, L32AI
            let v = bus.read32(base.wrapping_add(imm8 << 2));
            if !bus.faulted() {
                cpu.set_a(t, v);
            }
        }
        0x4 => bus.write8(base.wrapping_add(imm8), cpu.a(t) as u8),
        0x5 => bus.write16(base.wrapping_add(imm8 << 1), cpu.a(t) as u16),
        0x6 | 0xF => bus.write32(base.wrapping_add(imm8 << 2), cpu.a(t)), // S32I, S32RI
        0x9 => {
            let v = bus.read16(base.wrapping_add(imm8 << 1)) as i16 as i32 as u32;
            if !bus.faulted() {
                cpu.set_a(t, v);
            }
        }
        0xE => {
            // S32C1I
            let addr = base.wrapping_add(imm8 << 2);
            let old = bus.read32(addr);
            if bus.faulted() {
                return;
            }
            if old == cpu.scompare1 {
                bus.write32(addr, cpu.a(t));
            } else if cpu.scompare1 == SPINLOCK_FREE
                && old == SPINLOCK_OWNER[1 - (cpu.core_id as usize & 1)]
            {
                cpu.core_handoff = true;
            }
            cpu.set_a(t, old);
        }
        0xA => {
            let imm12 = sign_extend((s << 8) | imm8, 12);
            cpu.set_a(t, imm12 as u32);
        }
        0xC => cpu.set_a(t, base.wrapping_add(sign_extend(imm8, 8) as u32)),
        0xD => cpu.set_a(t, base.wrapping_add((sign_extend(imm8, 8) * 256) as u32)),
        _ => {} // 0x7: cache operations
    }
}

fn exec_calln(cpu: &mut Cpu, insn: u32) {
    let n = (insn >> 4) & 3;
    let offset = sign_extend((insn >> 6) & 0x3FFFF, 18) as u32;
    let original_pc = cpu.pc.wrapping_sub(3);
    let target = ((original_pc >> 2).wrapping_add(offset).wrapping_add(1)) << 2;

    if n > 0 {
        cpu.ps = (cpu.ps & !(3 << ps::CALLINC_SHIFT)) | (n << ps::CALLINC_SHIFT);
        cpu.set_a(n * 4, (n << 30) | (cpu.pc & 0x3FFF_FFFF));
    } else {
        cpu.set_a(0, cpu.pc);
    }
    branch_to(cpu, target);
}

fn exec_si(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let n = (insn >> 4) & 3;
    let m = (insn >> 6) & 3;
    let s = (insn >> 8) & 0xF;
    let r = (insn >> 12) & 0xF;
    let imm8 = (insn >> 16) & 0xFF;

    match n {
        0 => {
            // J
            let offset = sign_extend((insn >> 6) & 0x3FFFF, 18) as u32;
            branch_to(cpu, cpu.pc.wrapping_add(offset).wrapping_add(1));
        }
        1 => {
            let imm12 = sign_extend((insn >> 12) & 0xFFF, 12) as u32;
            let target = cpu.pc.wrapping_add(imm12).wrapping_add(1);
            let v = cpu.a(s) as i32;
            let taken = match m {
                0 => v == 0,
                1 => v != 0,
                2 => v < 0,
                _ => v >= 0,
            };
            if taken {
                branch_to(cpu, target);
            }
        }
        2 => {
            let target = cpu
                .pc
                .wrapping_add(sign_extend(imm8, 8) as u32)
                .wrapping_add(1);
            let v = cpu.a(s) as i32;
            let c = B4CONST[r as usize];
            let taken = match m {
                0 => v == c,
                1 => v != c,
                2 => v < c,
                _ => v >= c,
            };
            if taken {
                branch_to(cpu, target);
            }
        }
        _ => match m {
            0 => window::exec_entry(cpu, bus, insn),
            1 => match r {
                0 | 1 => {
                    // BF, BT
                    let target = cpu
                        .pc
                        .wrapping_add(sign_extend(imm8, 8) as u32)
                        .wrapping_add(1);
                    if (cpu.br & (1 << s) != 0) == (r == 1) {
                        branch_to(cpu, target);
                    }
                }
                8..=10 => {
                    // LOOP, LOOPNEZ, LOOPGTZ: LEND = PC + zext(imm8) + 4.
                    let loop_end = cpu.pc.wrapping_add(imm8).wrapping_add(1);
                    cpu.lend = loop_end;
                    cpu.lbeg = cpu.pc;
                    let count = cpu.a(s);
                    let skip = match r {
                        8 => false,
                        9 => count == 0,
                        _ => (count as i32) <= 0,
                    };
                    if skip {
                        branch_to(cpu, loop_end);
                    } else {
                        cpu.lcount = count.wrapping_sub(1);
                    }
                }
                _ => {}
            },
            2 | 3 => {
                // BLTUI, BGEUI
                let target = cpu
                    .pc
                    .wrapping_add(sign_extend(imm8, 8) as u32)
                    .wrapping_add(1);
                let below = cpu.a(s) < B4CONSTU[r as usize];
                if below == (m == 2) {
                    branch_to(cpu, target);
                }
            }
            _ => unreachable!(),
        },
    }
}

fn exec_b(cpu: &mut Cpu, insn: u32) {
    let (_, t, s, r, _, _) = insn_fields(insn);
    let vs = cpu.a(s);
    let vt = cpu.a(t);

    let taken = match r {
        0 => vs & vt == 0,
        1 => vs == vt,
        2 => (vs as i32) < (vt as i32),
        3 => vs < vt,
        4 => !vs & vt == 0,
        5 => vs & (1 << (vt & 31)) == 0,
        6 | 7 => vs & (1 << (t | ((r & 1) << 4))) == 0,
        8 => vs & vt != 0,
        9 => vs != vt,
        10 => (vs as i32) >= (vt as i32),
        11 => vs >= vt,
        12 => !vs & vt != 0,
        13 => vs & (1 << (vt & 31)) != 0,
        _ => vs & (1 << (t | ((r & 1) << 4))) != 0,
    };
    if taken {
        let offset = sign_extend((insn >> 16) & 0xFF, 8) as u32;
        branch_to(cpu, cpu.pc.wrapping_add(offset).wrapping_add(1));
    }
}

// ===== MAC16 =====

fn mac16_half(val: u32, hi: bool) -> i32 {
    if hi {
        (val >> 16) as i16 as i32
    } else {
        val as i16 as i32
    }
}

fn exec_mac16(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, op1, op2) = insn_fields(insn);

    // LDDEC / LDINC
    if (op2 == 4 || op2 == 5) && op1 & 0xC == 0 {
        let addr = cpu.a(s);
        let v = bus.read32(addr);
        if bus.faulted() {
            return;
        }
        cpu.mr[(r >> 2) as usize] = v;
        cpu.set_a(
            s,
            if op2 == 4 {
                addr.wrapping_sub(4)
            } else {
                addr.wrapping_add(4)
            },
        );
        return;
    }

    // flexe indexes MR with the whole field, reading past it for encodings
    // no valid instruction has; masking changes nothing for valid ones.
    let mx = ((s >> 1) & 3) as usize;
    let my = ((t >> 1) & 3) as usize;
    let (src1, src2) = match (op2 >> 2) & 3 {
        0 => (cpu.a(s), cpu.a(t)),
        1 => (cpu.a(s), cpu.mr[my]),
        2 => (cpu.mr[mx], cpu.a(t)),
        _ => (cpu.mr[mx], cpu.mr[my]),
    };
    let sel = op1 & 3;
    let h1 = mac16_half(src1, sel >> 1 != 0);
    let h2 = mac16_half(src2, sel & 1 != 0);

    let mut acc = (((cpu.acchi as i8 as i64) << 32) as u64 | cpu.acclo as u64) as i64;
    match (op1 >> 2) & 3 {
        3 => acc = (h1 as u16 as u32 * h2 as u16 as u32) as i64,
        0 => acc = h1 as i64 * h2 as i64,
        1 => acc = acc.wrapping_add(h1 as i64 * h2 as i64),
        _ => acc = acc.wrapping_sub(h1 as i64 * h2 as i64),
    }

    // MULA.xx.yy.LDDEC/LDINC: a refused load leaves the accumulator too.
    if op2 & 0xC == 8 {
        let addr = cpu.a(s);
        let v = bus.read32(addr);
        if bus.faulted() {
            return;
        }
        cpu.mr[(r >> 2) as usize] = v;
        cpu.set_a(
            s,
            if op2 & 1 != 0 {
                addr.wrapping_add(4)
            } else {
                addr.wrapping_sub(4)
            },
        );
    }
    cpu.acclo = acc as u32;
    cpu.acchi = ((acc >> 32) & 0xFF) as u32;
}
