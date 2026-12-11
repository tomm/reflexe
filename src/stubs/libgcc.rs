//! libgcc's 64-bit integer and soft-double routines in the ROM, run on the
//! host's IEEE doubles as flexe does.

use super::{Stub, arg, ret, ret64};
use crate::bus::Bus;
use crate::cpu::Cpu;

fn arg64(cpu: &Cpu, bus: &mut Bus, n: u32) -> u64 {
    arg(cpu, bus, n) as u64 | ((arg(cpu, bus, n + 1) as u64) << 32)
}

fn arg_double(cpu: &Cpu, bus: &mut Bus, pair: u32) -> f64 {
    f64::from_bits(arg64(cpu, bus, pair * 2))
}

fn ret_double(cpu: &mut Cpu, d: f64) {
    ret64(cpu, d.to_bits());
}

/// C's `(int32_t)` of a double as GCC compiles it for x86-64 (CVTTSD2SI):
/// NaN and out-of-range values give INT32_MIN.
fn double_to_i32(d: f64) -> u32 {
    if d.is_nan() || d >= 2_147_483_648.0 || d <= -2_147_483_649.0 {
        0x8000_0000
    } else {
        d as i32 as u32
    }
}

/// C's `(int64_t)` of a double as GCC compiles it for x86-64 (CVTTSD2SI):
/// NaN and out-of-range values give INT64_MIN.
fn double_to_i64(d: f64) -> u64 {
    if d.is_nan() || d >= 9_223_372_036_854_775_808.0 || d < -9_223_372_036_854_775_808.0 {
        0x8000_0000_0000_0000
    } else {
        d as i64 as u64
    }
}

/// C's `(uint32_t)` of a double as GCC compiles it for x86-64: a 64-bit
/// CVTTSD2SI truncated to 32 bits.
fn double_to_u32(d: f64) -> u32 {
    if d.is_nan() || d >= 9_223_372_036_854_775_808.0 || d < -9_223_372_036_854_775_808.0 {
        0
    } else {
        d as i64 as u32
    }
}

pub(super) fn run(stub: Stub, cpu: &mut Cpu, bus: &mut Bus) {
    match stub {
        Stub::Udivdi3 | Stub::Umoddi3 => {
            let (a, b) = (arg64(cpu, bus, 0), arg64(cpu, bus, 2));
            let v = match (b, stub) {
                (0, _) => 0,
                (_, Stub::Udivdi3) => a / b,
                _ => a % b,
            };
            ret64(cpu, v);
        }
        Stub::Divdi3 | Stub::Moddi3 => {
            let (a, b) = (arg64(cpu, bus, 0) as i64, arg64(cpu, bus, 2) as i64);
            let v = match (b, stub) {
                (0, _) => 0,
                (_, Stub::Divdi3) => a.wrapping_div(b),
                _ => a.wrapping_rem(b),
            };
            ret64(cpu, v as u64);
        }
        Stub::Ashldi3 | Stub::Lshrdi3 => {
            let (v, sh) = (arg64(cpu, bus, 0), arg(cpu, bus, 2));
            let v = match (sh, stub) {
                (64.., _) => 0,
                (_, Stub::Ashldi3) => v << sh,
                _ => v >> sh,
            };
            ret64(cpu, v);
        }
        Stub::Ashrdi3 => {
            let (v, sh) = (arg64(cpu, bus, 0) as i64, arg(cpu, bus, 2));
            ret64(cpu, (if sh >= 64 { v >> 63 } else { v >> sh }) as u64);
        }
        Stub::Adddf3 => ret_double(cpu, arg_double(cpu, bus, 0) + arg_double(cpu, bus, 1)),
        Stub::Subdf3 => ret_double(cpu, arg_double(cpu, bus, 0) - arg_double(cpu, bus, 1)),
        Stub::Muldf3 => ret_double(cpu, arg_double(cpu, bus, 0) * arg_double(cpu, bus, 1)),
        Stub::Divdf3 => ret_double(cpu, arg_double(cpu, bus, 0) / arg_double(cpu, bus, 1)),
        Stub::Floatunsidf => ret_double(cpu, arg(cpu, bus, 0) as f64),
        Stub::Floatsidf => ret_double(cpu, arg(cpu, bus, 0) as i32 as f64),
        Stub::Fixdfsi => ret(cpu, double_to_i32(arg_double(cpu, bus, 0))),
        Stub::Fixunsdfsi => ret(cpu, double_to_u32(arg_double(cpu, bus, 0))),
        Stub::Truncdfsf2 => ret(cpu, (arg_double(cpu, bus, 0) as f32).to_bits()),
        Stub::Extendsfdf2 => ret_double(cpu, f32::from_bits(arg(cpu, bus, 0)) as f64),
        Stub::Cmpdf => {
            let (a, b) = (arg_double(cpu, bus, 0), arg_double(cpu, bus, 1));
            let r: i32 = if a.is_nan() || b.is_nan() || a > b {
                1
            } else if a < b {
                -1
            } else {
                0
            };
            ret(cpu, r as u32);
        }
        Stub::Unorddf2 => {
            let (a, b) = (arg_double(cpu, bus, 0), arg_double(cpu, bus, 1));
            ret(cpu, (a.is_nan() || b.is_nan()) as u32);
        }
        Stub::Floatundidf => ret_double(cpu, arg64(cpu, bus, 0) as f64),
        Stub::Floatdidf => ret_double(cpu, arg64(cpu, bus, 0) as i64 as f64),
        Stub::Floatundisf => ret(cpu, (arg64(cpu, bus, 0) as f32).to_bits()),
        Stub::Floatdisf => ret(cpu, (arg64(cpu, bus, 0) as i64 as f32).to_bits()),
        Stub::Fixdfdi => ret64(cpu, double_to_i64(arg_double(cpu, bus, 0))),
        Stub::Bswapsi2 => ret(cpu, arg(cpu, bus, 0).swap_bytes()),
        Stub::Popcountsi2 => ret(cpu, arg(cpu, bus, 0).count_ones()),
        Stub::Popcountdi2 => ret(cpu, arg64(cpu, bus, 0).count_ones()),
        Stub::Clzsi2 => ret(cpu, arg(cpu, bus, 0).leading_zeros()),
        Stub::Ctzsi2 => ret(cpu, arg(cpu, bus, 0).trailing_zeros()),
        Stub::Ffssi2 => {
            let v = arg(cpu, bus, 0);
            ret(cpu, if v == 0 { 0 } else { v.trailing_zeros() + 1 });
        }
        _ => unreachable!("{stub:?} is not a libgcc stub"),
    }
}
