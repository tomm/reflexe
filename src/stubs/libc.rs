//! newlib's string, memory and number-to-string routines in the ROM
//! (flexe `stub_mem*`, `stub_str*`, `stub_*itoa`, `stub_div`).
//!
//! Bytes go through the bus one at a time, so MMIO and code-write tracking
//! see every access. flexe copies whole pages through host pointers where
//! it can, with the same result in guest memory.

use super::{Stub, arg, ret, ret_void, ret64};
use crate::bus::Bus;
use crate::cpu::Cpu;

/// ESP newlib's EILSEQ.
const EILSEQ: u32 = 138;

/// Length of the NUL-terminated string at `s`.
pub(super) fn string_length(bus: &mut Bus, s: u32) -> u32 {
    let mut len = 0;
    while bus.read8(s.wrapping_add(len)) != 0 {
        len += 1;
    }
    len
}

/// Whether the string at `s`, its NUL included, holds `value`.
fn string_contains(bus: &mut Bus, s: u32, value: u8) -> bool {
    let mut off = 0;
    loop {
        let c = bus.read8(s.wrapping_add(off));
        if c == value {
            return true;
        }
        if c == 0 {
            return false;
        }
        off += 1;
    }
}

fn copy_forward(bus: &mut Bus, dst: u32, src: u32, len: u32) {
    for i in 0..len {
        let b = bus.read8(src.wrapping_add(i));
        bus.write8(dst.wrapping_add(i), b);
    }
}

/// C's `(int)(a - b)` for two bytes.
fn byte_difference(a: u8, b: u8) -> u32 {
    (a as i32 - b as i32) as u32
}

/// Write `value` in `base` (2..=36, lower-case digits) at `buf`, with a
/// leading '-' if `negative`; return `buf`.
fn write_integer_string(bus: &mut Bus, mut value: u32, buf: u32, base: u32, negative: bool) -> u32 {
    if !(2..=36).contains(&base) {
        bus.write8(buf, 0);
        return buf;
    }

    let mut digits = Vec::with_capacity(34);
    loop {
        let d = (value % base) as u8;
        digits.push(if d < 10 { b'0' + d } else { b'a' + d - 10 });
        value /= base;
        if value == 0 {
            break;
        }
    }
    if negative {
        digits.push(b'-');
    }

    for (i, &c) in digits.iter().rev().enumerate() {
        bus.write8(buf + i as u32, c);
    }
    bus.write8(buf + digits.len() as u32, 0);
    buf
}

pub(super) fn run(stub: Stub, cpu: &mut Cpu, bus: &mut Bus) {
    match stub {
        Stub::Memcpy => {
            let (dst, src, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
            copy_forward(bus, dst, src, len);
            ret(cpu, dst);
        }
        Stub::Memmove => {
            let (dst, src, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
            if dst < src || dst >= src.wrapping_add(len) {
                copy_forward(bus, dst, src, len);
            } else {
                for i in (0..len).rev() {
                    let b = bus.read8(src.wrapping_add(i));
                    bus.write8(dst.wrapping_add(i), b);
                }
            }
            ret(cpu, dst);
        }
        Stub::Memset => {
            let (dst, val, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1) as u8, arg(cpu, bus, 2));
            for i in 0..len {
                bus.write8(dst.wrapping_add(i), val);
            }
            ret(cpu, dst);
        }
        Stub::Bzero => {
            let (dst, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
            for i in 0..len {
                bus.write8(dst.wrapping_add(i), 0);
            }
            ret_void(cpu);
        }
        Stub::Memchr => {
            let (s, value, len) = (arg(cpu, bus, 0), arg(cpu, bus, 1) as u8, arg(cpu, bus, 2));
            let found = (0..len)
                .map(|i| s.wrapping_add(i))
                .find(|&a| bus.read8(a) == value);
            ret(cpu, found.unwrap_or(0));
        }
        Stub::Strlen => {
            let s = arg(cpu, bus, 0);
            let len = string_length(bus, s);
            ret(cpu, len);
        }
        Stub::Strcmp | Stub::Strncmp => {
            let (s1, s2) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
            let limit = if stub == Stub::Strncmp {
                arg(cpu, bus, 2)
            } else {
                u32::MAX
            };

            let mut result = 0;
            for i in 0..limit {
                let a = bus.read8(s1.wrapping_add(i));
                let b = bus.read8(s2.wrapping_add(i));
                if a != b || a == 0 {
                    result = byte_difference(a, b);
                    break;
                }
            }
            ret(cpu, result);
        }
        Stub::Strcpy => {
            let (dst, src) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
            let len = string_length(bus, src);
            copy_forward(bus, dst, src, len + 1);
            ret(cpu, dst);
        }
        Stub::Strncpy => {
            let (dst, src, n) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
            let mut pad = false;
            for i in 0..n {
                let c = if pad {
                    0
                } else {
                    bus.read8(src.wrapping_add(i))
                };
                bus.write8(dst.wrapping_add(i), c);
                pad |= c == 0;
            }
            ret(cpu, dst);
        }
        Stub::Strlcpy => {
            let (dst, src, size) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
            let len = string_length(bus, src);
            if size > 0 {
                let copy = len.min(size - 1);
                copy_forward(bus, dst, src, copy);
                bus.write8(dst.wrapping_add(copy), 0);
            }
            ret(cpu, len);
        }
        Stub::Strlcat => {
            let (dst, src, size) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
            let mut dst_len = 0;
            while dst_len < size && bus.read8(dst.wrapping_add(dst_len)) != 0 {
                dst_len += 1;
            }
            let src_len = string_length(bus, src);
            if dst_len == size {
                ret(cpu, size.wrapping_add(src_len));
                return;
            }

            let end = dst.wrapping_add(dst_len);
            let copy = src_len.min(size - dst_len - 1);
            copy_forward(bus, end, src, copy);
            bus.write8(end.wrapping_add(copy), 0);
            ret(cpu, dst_len + src_len);
        }
        Stub::Strcat => {
            let (dst, src) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
            let end = dst.wrapping_add(string_length(bus, dst));
            let len = string_length(bus, src);
            copy_forward(bus, end, src, len + 1);
            ret(cpu, dst);
        }
        Stub::Strchr | Stub::Strrchr => {
            let (s, value) = (arg(cpu, bus, 0), arg(cpu, bus, 1) as u8);
            let mut found = 0;
            let mut off = 0u32;
            loop {
                let at = s.wrapping_add(off);
                let c = bus.read8(at);
                if c == value {
                    found = at;
                    if stub == Stub::Strchr {
                        break;
                    }
                }
                if c == 0 {
                    break;
                }
                off += 1;
            }
            ret(cpu, found);
        }
        Stub::Strspn | Stub::Strcspn => {
            let (s, set) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
            let accept = stub == Stub::Strspn;
            let mut len = 0;
            loop {
                let c = bus.read8(s.wrapping_add(len));
                if c == 0 || string_contains(bus, set, c) != accept {
                    break;
                }
                len += 1;
            }
            ret(cpu, len);
        }
        Stub::Roundup2 => {
            let (x, align) = (arg(cpu, bus, 0), arg(cpu, bus, 1));
            let rounded = if align == 0 {
                x
            } else {
                x.wrapping_add(align - 1) & !(align - 1)
            };
            ret(cpu, rounded);
        }
        Stub::AsciiWctomb => {
            let (reent, dst, wc) = (
                arg(cpu, bus, 0),
                arg(cpu, bus, 1),
                arg(cpu, bus, 2) & 0xFFFF,
            );
            if dst == 0 {
                ret(cpu, 0);
            } else if wc <= 0xFF {
                bus.write8(dst, wc as u8);
                ret(cpu, 1);
            } else {
                if reent != 0 {
                    bus.write32(reent, EILSEQ);
                }
                ret(cpu, u32::MAX);
            }
        }
        Stub::Div => {
            let (n, d) = (
                arg(cpu, bus, 0) as i32 as i64,
                arg(cpu, bus, 1) as i32 as i64,
            );
            let (q, r) = if d == 0 { (0, 0) } else { (n / d, n % d) };
            ret64(cpu, (q as u32 as u64) | ((r as u32 as u64) << 32));
        }
        Stub::Utoa => {
            let (value, buf, base) = (arg(cpu, bus, 0), arg(cpu, bus, 1), arg(cpu, bus, 2));
            let r = write_integer_string(bus, value, buf, base, false);
            ret(cpu, r);
        }
        Stub::Itoa => {
            let (value, buf, base) = (arg(cpu, bus, 0) as i32, arg(cpu, bus, 1), arg(cpu, bus, 2));
            let negative = base == 10 && value < 0;
            let magnitude = if negative {
                (value as u32).wrapping_neg()
            } else {
                value as u32
            };
            let r = write_integer_string(bus, magnitude, buf, base, negative);
            ret(cpu, r);
        }
        _ => unreachable!("{stub:?} is not a libc stub"),
    }
}
