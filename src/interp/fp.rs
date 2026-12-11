//! Floating-point coprocessor (flexe `exec_fp0`, `exec_fp1` and the FP loads
//! and stores). Registers hold raw single-precision bits; arithmetic uses the
//! host's IEEE single precision, as flexe does.

use super::exec::insn_fields;
use crate::bus::Bus;
use crate::cpu::Cpu;

/// CONST.S values (ISA table 7-3); reserved entries are +0.0.
const FP_CONST: [u32; 16] = [
    0x0000_0000,
    0x3F80_0000,
    0x4000_0000,
    0x3F00_0000,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

const POSITIVE_INFINITY: u32 = 0x7F80_0000;

#[inline(always)]
fn f(cpu: &Cpu, i: u32) -> f32 {
    f32::from_bits(cpu.fr[i as usize])
}

#[inline(always)]
fn set_f(cpu: &mut Cpu, i: u32, v: f32) {
    cpu.fr[i as usize] = v.to_bits();
}

/// C's `(int32_t)` of a float as GCC compiles it for x86-64 (CVTTSS2SI):
/// NaN and out-of-range values give INT32_MIN.
fn to_i32(v: f32) -> u32 {
    if v.is_nan() || v >= 2_147_483_648.0 || v < -2_147_483_648.0 {
        0x8000_0000
    } else {
        v as i32 as u32
    }
}

/// C's `(uint32_t)` of a float as GCC compiles it for x86-64: a 64-bit
/// CVTTSS2SI truncated to 32 bits, so negatives wrap and NaN or values
/// beyond the 64-bit range give 0.
fn to_u32(v: f32) -> u32 {
    if v.is_nan() || v >= 9_223_372_036_854_775_808.0 || v < -9_223_372_036_854_775_808.0 {
        0
    } else {
        v as i64 as u32
    }
}

fn scaled(cpu: &Cpu, s: u32, t: u32) -> f32 {
    let v = f(cpu, s);
    if t != 0 { v * (1u32 << t) as f32 } else { v }
}

pub(super) fn exec_fp0(cpu: &mut Cpu, insn: u32) {
    let (_, t, s, r, _, op2) = insn_fields(insn);

    match op2 {
        0 => set_f(cpu, r, f(cpu, s) + f(cpu, t)),
        1 => set_f(cpu, r, f(cpu, s) - f(cpu, t)),
        2 => set_f(cpu, r, f(cpu, s) * f(cpu, t)),
        4 => set_f(cpu, r, f(cpu, r) + f(cpu, s) * f(cpu, t)),
        5 => set_f(cpu, r, f(cpu, r) - f(cpu, s) * f(cpu, t)),
        6 => set_f(cpu, r, f(cpu, s).mul_add(f(cpu, t), f(cpu, r))), // MADDN.S
        7 => {}                                                      // DIVN.S
        8 => cpu.set_a(r, to_i32(scaled(cpu, s, t).round())),
        9 => cpu.set_a(r, to_i32(scaled(cpu, s, t).trunc())),
        10 => cpu.set_a(r, to_i32(scaled(cpu, s, t).floor())),
        11 => cpu.set_a(r, to_i32(scaled(cpu, s, t).ceil())),
        12 | 13 => {
            // FLOAT.S, UFLOAT.S
            let a = cpu.a(s);
            let v = if op2 == 12 { a as i32 as f32 } else { a as f32 };
            set_f(cpu, r, if t != 0 { v / (1u32 << t) as f32 } else { v });
        }
        14 => cpu.set_a(r, to_u32(scaled(cpu, s, t))),
        15 => exec_fp1op(cpu, r, s, t),
        _ => {}
    }
}

/// FP1OP, selected by t.
fn exec_fp1op(cpu: &mut Cpu, r: u32, s: u32, t: u32) {
    let fs = f(cpu, s);

    match t {
        0 => cpu.fr[r as usize] = cpu.fr[s as usize],
        1 => set_f(cpu, r, fs.abs()),
        3 => cpu.fr[r as usize] = FP_CONST[s as usize],
        4 => cpu.set_a(r, cpu.fr[s as usize]),
        5 => cpu.fr[r as usize] = cpu.a(s),
        6 => set_f(cpu, r, -fs),
        7 | 8 => {
            // DIV0.S, RECIP0.S: the exact reciprocal.
            if fs == 0.0 {
                cpu.fr[r as usize] = POSITIVE_INFINITY;
            } else {
                set_f(cpu, r, 1.0 / fs);
            }
        }
        9 => set_f(cpu, r, fs.sqrt()),
        10 => {
            if fs <= 0.0 {
                cpu.fr[r as usize] = POSITIVE_INFINITY;
            } else {
                set_f(cpu, r, 1.0 / fs.sqrt());
            }
        }
        11 => cpu.fr[r as usize] = (cpu.fr[s as usize] & 0x807F_FFFF) | (127 << 23),
        // flexe collapses the DIV.S and SQRT.S sequences: MK* computes the
        // exact result, ADDEXPM forwards it and DIVN does nothing.
        12 => set_f(cpu, r, fs.sqrt()),
        13 => set_f(cpu, r, fs / f(cpu, r)),
        14 => {
            // ADDEXP.S
            let rbits = cpu.fr[r as usize];
            let sbits = cpu.fr[s as usize];
            let exp = (((rbits >> 23) & 0xFF) as i32 + ((sbits >> 23) & 0xFF) as i32 - 127)
                .clamp(0, 255) as u32;
            cpu.fr[r as usize] = ((rbits & 0x807F_FFFF) | (exp << 23)) ^ (sbits & 0x8000_0000);
        }
        15 => cpu.fr[r as usize] = cpu.fr[s as usize],
        _ => {}
    }
}

pub(super) fn exec_fp1(cpu: &mut Cpu, insn: u32) {
    let (_, t, s, r, _, op2) = insn_fields(insn);
    let (a, b) = (f(cpu, s), f(cpu, t));
    let unordered = a.is_nan() || b.is_nan();

    let compare = match op2 {
        1 => Some(unordered),
        2 => Some(!unordered && a == b),
        3 => Some(unordered || a == b),
        4 => Some(!unordered && a < b),
        5 => Some(unordered || a < b),
        6 => Some(!unordered && a <= b),
        7 => Some(unordered || a <= b),
        _ => None,
    };
    if let Some(result) = compare {
        cpu.br = (cpu.br & !(1 << r)) | ((result as u32) << r);
        return;
    }

    let take = match op2 {
        8 => cpu.a(t) == 0,
        9 => cpu.a(t) != 0,
        10 => (cpu.a(t) as i32) < 0,
        11 => (cpu.a(t) as i32) >= 0,
        12 => (cpu.br >> t) & 1 == 0,
        13 => (cpu.br >> t) & 1 != 0,
        _ => false,
    };
    if take {
        cpu.fr[r as usize] = cpu.fr[s as usize];
    }
}

/// LSCI (op0 = 3): LSI, SSI, LSIU, SSIU.
pub(super) fn exec_lsci(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, _, _) = insn_fields(insn);
    let addr = cpu.a(s).wrapping_add(((insn >> 16) & 0xFF) << 2);

    match r {
        0 | 8 => {
            let v = bus.read32(addr);
            if bus.faulted() {
                return;
            }
            cpu.fr[t as usize] = v;
            if r == 8 {
                cpu.set_a(s, addr);
            }
        }
        4 | 12 => {
            bus.write32(addr, cpu.fr[t as usize]);
            if r == 12 && !bus.faulted() {
                cpu.set_a(s, addr);
            }
        }
        _ => {}
    }
}

/// LSCX (op0 = 0, op1 = 8): LSX, LSXP, SSX, SSXP.
pub(super) fn exec_lscx(cpu: &mut Cpu, bus: &mut Bus, insn: u32) {
    let (_, t, s, r, _, op2) = insn_fields(insn);
    let base = cpu.a(s);
    let index = cpu.a(t);

    match op2 {
        0 | 1 => {
            let v = bus.read32(if op2 == 0 {
                base.wrapping_add(index)
            } else {
                base
            });
            if bus.faulted() {
                return;
            }
            cpu.fr[r as usize] = v;
            if op2 == 1 {
                cpu.set_a(s, base.wrapping_add(index));
            }
        }
        4 => bus.write32(base.wrapping_add(index), cpu.fr[r as usize]),
        5 => {
            bus.write32(base, cpu.fr[r as usize]);
            if !bus.faulted() {
                cpu.set_a(s, base.wrapping_add(index));
            }
        }
        _ => {}
    }
}
