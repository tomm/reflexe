//! Hooks found by scanning the loaded firmware (flexe's
//! `rom_stubs_hook_firmware_addrs`): native runs of hot, relocatable
//! routines that reproduce their exact architectural effect and
//! instruction count.

use super::{RomStubs, Stub, arg};
use crate::bus::Bus;
use crate::cpu::{Cpu, ps, vecofs};
use crate::interp;
use crate::loader::crc32_le;

/// The span of IRAM flexe scans.
const SCAN_LOW: u32 = 0x4007_0000;
const SCAN_HIGH: u32 = 0x400C_0000;

const MEMCMP_SIZE: u32 = 82;
const MEMCMP_CRC32: u32 = 0xD01D_841B;
const MEMCMP_PREFIX: [u8; 16] = [
    0x36, 0x41, 0x00, 0xB6, 0x44, 0x12, 0x30, 0x82, 0x20, 0x80, 0x80, 0x14, 0xCC, 0x98, 0x82, 0xC4,
];

const WATCHPOINT_SIZE: u32 = 89;
const WATCHPOINT_READ_L32R: u32 = 55;
const WATCHPOINT_WRITE_L32R: u32 = 63;
const WATCHPOINT_SIGNATURE: [u8; 89] = [
    0x36, 0x41, 0x00, 0x0C, 0x18, 0xBD, 0x05, 0xCD, 0x08, 0x8C, 0xB5, 0x0B, 0x55, 0x92, 0xA0, 0x00,
    0x50, 0x98, 0x93, 0x90, 0xC0, 0x74, 0xBD, 0x08, 0x3C, 0xF8, 0x0C, 0x0A, 0x52, 0xA0, 0x01, 0x0C,
    0x79, 0x76, 0x89, 0x0D, 0x00, 0x1A, 0x40, 0x00, 0xD5, 0xA1, 0xD7, 0x14, 0x04, 0xF0, 0x88, 0x11,
    0x1B, 0xAA, 0x80, 0x80, 0x54, 0x8C, 0x4C, 0x51, 0x53, 0xC0, 0x50, 0x88, 0x20, 0x8C, 0x4B, 0x51,
    0x59, 0xC0, 0x50, 0x88, 0x20, 0x8C, 0x72, 0x30, 0x91, 0x13, 0x80, 0xA1, 0x13, 0x1D, 0xF0, 0x00,
    0x30, 0x90, 0x13, 0x80, 0xA0, 0x13, 0xC6, 0xFC, 0xFF,
];

const WINDOW_VECTORS: [(u32, u32, bool, &str); 6] = [
    (vecofs::WINDOW_OVERFLOW4, 4, false, "WindowOverflow4"),
    (vecofs::WINDOW_UNDERFLOW4, 4, true, "WindowUnderflow4"),
    (vecofs::WINDOW_OVERFLOW8, 8, false, "WindowOverflow8"),
    (vecofs::WINDOW_UNDERFLOW8, 8, true, "WindowUnderflow8"),
    (vecofs::WINDOW_OVERFLOW12, 12, false, "WindowOverflow12"),
    (vecofs::WINDOW_UNDERFLOW12, 12, true, "WindowUnderflow12"),
];

pub(super) fn register_firmware_hooks(stubs: &mut RomStubs, bus: &mut Bus) {
    // Every 1 KiB-aligned IRAM base holding the canonical vector table.
    let mut base = SCAN_LOW;
    while base + vecofs::WINDOW_UNDERFLOW12 + 42 <= SCAN_HIGH {
        if interp::window_vectors_are_canonical(bus, base) {
            for (offset, registers, underflow, name) in WINDOW_VECTORS {
                stubs.register(
                    base + offset,
                    Stub::WindowVector {
                        registers,
                        underflow,
                    },
                    name,
                );
            }
        }
        base += 0x400;
    }

    let mut cursor = SCAN_LOW;
    while let Some(addr) = find_memcmp(bus, cursor) {
        stubs.register(addr, Stub::NewlibMemcmp, "newlib_memcmp");
        cursor = addr + MEMCMP_SIZE;
    }

    let mut addr = SCAN_LOW;
    while addr <= SCAN_HIGH - WATCHPOINT_SIZE {
        if peek(bus, addr, 1) == Some(0x36) && watchpoint_matches(bus, addr) {
            stubs.register(addr, Stub::Watchpoint, "cpu_hal_set_watchpoint");
            addr += WATCHPOINT_SIZE;
            continue;
        }
        addr += 1;
    }

    // esp_timer_get_time over a timer group's LACT counter
    // (esp_timer_stubs_hook_firmware), registered only where no hook is.
    let mut entry = SCAN_LOW;
    while entry <= SCAN_HIGH - LACT_ACCESSOR_SIZE {
        if peek(bus, entry, 1) == Some(0x36)
            && let Some(stub) = lact_accessor(bus, entry)
        {
            if stubs.hook_at(entry).is_none() {
                stubs.register(entry, stub, "esp_timer_get_time");
            }
            entry += LACT_ACCESSOR_SIZE;
            continue;
        }
        entry += 1;
    }
}

const LACT_ACCESSOR_SIZE: u32 = 20;
const TIMG_BASE: [u32; 2] = [0x3FF5_F000, 0x3FF6_0000];
const TIMG_LACT_CONFIG: u32 = 0x70;

const LACT_OUTER_SUFFIX: [u8; 14] = [
    0x10, 0x2B, 0x01, 0xA0, 0xA1, 0x41, 0xA0, 0x22, 0x20, 0xB0, 0x31, 0x41, 0x1D, 0xF0,
];
const LACT_READER: [u8; 74] = [
    0x36, 0x41, 0x00, 0x21, 0xD3, 0xE8, 0x0C, 0x1A, 0x91, 0xD1, 0xE8, 0xC0, 0x20, 0x00, 0x38, 0x09,
    0xC0, 0x20, 0x00, 0x88, 0x02, 0x80, 0x8D, 0xF4, 0xAA, 0x88, 0x21, 0xCE, 0xE8, 0xC0, 0x20, 0x00,
    0xA9, 0x02, 0x76, 0x88, 0x07, 0xC0, 0x20, 0x00, 0x28, 0x09, 0x27, 0x93, 0xFF, 0xA1, 0xCA, 0xE8,
    0x91, 0xC7, 0xE8, 0xC0, 0x20, 0x00, 0x38, 0x0A, 0xC0, 0x20, 0x00, 0x88, 0x09, 0x87, 0x92, 0x04,
    0xC0, 0x20, 0x00, 0x1D, 0xF0, 0x2D, 0x08, 0x06, 0xFA, 0xFF,
];
const LACT_READER_RELOCATIONS: [u32; 10] = [4, 5, 9, 10, 27, 28, 46, 47, 49, 50];

/// The CALLn at `pc`: (call increment, target).
fn call_target(bus: &Bus, pc: u32) -> Option<(u32, u32)> {
    let insn = peek(bus, pc, 3)?;
    if insn & 0xF != 5 {
        return None;
    }
    let offset = (((insn >> 6) << 14) as i32 >> 14) as u32;
    Some((
        (insn >> 4) & 3,
        ((pc >> 2).wrapping_add(offset).wrapping_add(1)) << 2,
    ))
}

/// flexe `idf_lact_accessor_matches`: IDF's esp_timer_get_time wrapper and
/// the LACT reader it calls, with every literal naming one timer group.
fn lact_accessor(bus: &Bus, entry: u32) -> Option<Stub> {
    if !bytes_match(bus, entry, &[0x36, 0x41, 0x00], &[])
        || !bytes_match(bus, entry + 6, &LACT_OUTER_SUFFIX, &[])
    {
        return None;
    }

    let (callinc, reader) = call_target(bus, entry + 3)?;
    if callinc != 2 || !bytes_match(bus, reader, &LACT_READER, &LACT_READER_RELOCATIONS) {
        return None;
    }

    let literal = |offset| l32r_target(bus, reader + offset).and_then(|lit| peek(bus, lit, 4));
    let config = literal(3)?;
    let group = TIMG_BASE
        .iter()
        .position(|&b| config == b + TIMG_LACT_CONFIG)? as u32;
    let consistent = literal(8)? == config + 8
        && literal(45)? == config + 12
        && literal(26)? == config + 16
        && literal(48)? == config + 8;
    consistent.then_some(Stub::LactGetTime {
        reader,
        config,
        group,
    })
}

/// Little-endian bytes at `addr`, if all are mapped RAM.
fn peek(bus: &Bus, addr: u32, n: u32) -> Option<u32> {
    let mut v = 0;
    for i in 0..n {
        v |= (bus.mem.ram_read8(addr.checked_add(i)?)? as u32) << (8 * i);
    }
    Some(v)
}

fn bytes_match(bus: &Bus, addr: u32, pattern: &[u8], ignored: &[u32]) -> bool {
    pattern.iter().enumerate().all(|(i, &b)| {
        let at = bus.mem.ram_read8(addr.wrapping_add(i as u32));
        at.is_some() && (ignored.contains(&(i as u32)) || at == Some(b))
    })
}

fn find_memcmp(bus: &Bus, start: u32) -> Option<u32> {
    let last = SCAN_HIGH - MEMCMP_SIZE;
    (start..=last).find(|&addr| {
        bus.mem.ram_read8(addr) == Some(MEMCMP_PREFIX[0])
            && bytes_match(bus, addr, &MEMCMP_PREFIX, &[])
            && {
                let body: Option<Vec<u8>> = (0..MEMCMP_SIZE)
                    .map(|i| bus.mem.ram_read8(addr + i))
                    .collect();
                body.is_some_and(|b| crc32_le(0, &b) == MEMCMP_CRC32)
            }
    })
}

/// The literal an L32R at `pc` loads from.
fn l32r_target(bus: &Bus, pc: u32) -> Option<u32> {
    let insn = peek(bus, pc, 3)?;
    if insn & 0xF != 1 {
        return None;
    }
    Some(((pc + 3) & !3).wrapping_add(0xFFFC_0000 | ((insn >> 8) << 2)))
}

fn watchpoint_matches(bus: &Bus, addr: u32) -> bool {
    let ignored = [
        WATCHPOINT_READ_L32R + 1,
        WATCHPOINT_READ_L32R + 2,
        WATCHPOINT_WRITE_L32R + 1,
        WATCHPOINT_WRITE_L32R + 2,
    ];
    if !bytes_match(bus, addr, &WATCHPOINT_SIGNATURE, &ignored) {
        return false;
    }

    let literal = |offset| l32r_target(bus, addr + offset).and_then(|lit| peek(bus, lit, 4));
    literal(WATCHPOINT_READ_L32R) == Some(0x4000_0000)
        && literal(WATCHPOINT_WRITE_L32R) == Some(0x8000_0000)
}

// ===== Span accounting (flexe `fw_native_span_safe`, `fw_charge_stub_path`) =====

/// Whether `insns` instructions can run as one native step: within the
/// batch, with no deliverable interrupt waiting and no timer event inside.
pub fn span_safe(cpu: &Cpu, insns: u32) -> bool {
    span_before(cpu, insns, cpu.flexe_event())
}

/// [`span_safe`] for a hook that leaves the machine as its instructions
/// would: an event pass that changes nothing may fall inside.
pub fn exact_span_safe(cpu: &Cpu, insns: u32) -> bool {
    span_before(cpu, insns, cpu.next_timer_event)
}

fn span_before(cpu: &Cpu, insns: u32, event: u32) -> bool {
    if cpu.native_span_room != 0 && cpu.native_span_room < insns {
        return false;
    }
    if cpu.irq_check && cpu.interrupt & cpu.intenable != 0 {
        return false;
    }
    event == u32::MAX
        || ((cpu.ccount.wrapping_sub(event) as i32) < 0 && event.wrapping_sub(cpu.ccount) > insns)
}

/// Charge all but the dispatch's own instruction.
pub fn charge(cpu: &mut Cpu, insns: u32) {
    if insns > 1 {
        cpu.ccount = cpu.ccount.wrapping_add(insns - 1);
        cpu.cycle_count += (insns - 1) as u64;
    }
}

fn link_return(cpu: &mut Cpu, link: u32) {
    cpu.pc = 0x4000_0000 | (link & 0x3FFF_FFFF);
}

// ===== newlib's optimized memcmp =====

/// flexe `stub_newlib_optimized_memcmp`: the result, the routine's final
/// caller-clobbered registers and its exact dynamic instruction count.
pub(super) fn newlib_memcmp(cpu: &mut Cpu, bus: &mut Bus) -> i32 {
    let wb = cpu.windowbase & 15;
    let callinc = ps::callinc(cpu.ps);
    if (callinc != 1 && callinc != 2)
        || cpu.seed_entry_link
        || !cpu.breakpoints.is_empty()
        || cpu.windowstart & (1 << wb) == 0
    {
        return 0;
    }

    let return_link = cpu.a(callinc * 4);
    if return_link >> 30 != callinc {
        return 0;
    }
    if (1..=callinc + 2).any(|i| cpu.windowstart & (1 << ((wb + i) & 15)) != 0) {
        return 0;
    }

    let mut lhs = arg(cpu, bus, 0);
    let mut rhs = arg(cpu, bus, 1);
    let mut remaining = arg(cpu, bus, 2);
    if remaining != 0 && (lhs > u32::MAX - (remaining - 1) || rhs > u32::MAX - (remaining - 1)) {
        return 0;
    }

    let mapped = |bus: &Bus, a: u32| bus.mem.ram_read8(a).is_some();
    let mut a8;
    let mut a9 = cpu.a(callinc * 4 + 9);
    let mut a10 = cpu.a(callinc * 4 + 10);
    let mut insns: u64;

    'words: {
        if remaining < 4 {
            insns = 2; // ENTRY, taken BLTUI
        } else if (lhs | rhs) & 3 != 0 {
            insns = 5; // through the taken alignment BNEZ
        } else {
            insns = 9; // word-loop setup
            a8 = ((remaining - 4) >> 2) + 1;
            while remaining >= 4 {
                if !mapped(bus, lhs) || !mapped(bus, rhs) {
                    return 0;
                }
                a10 = bus.read32(lhs);
                a9 = bus.read32(rhs);
                if a10 != a9 {
                    insns += 3; // two L32I and the taken BNE
                    break 'words;
                }
                lhs += 4;
                rhs += 4;
                remaining -= 4;
                a8 = a8.wrapping_sub(1);
                insns += 8;
            }
            insns += 1; // jump out of the completed word loop
        }
    }

    // The byte loop: MOVI, the jump to its test, and the test.
    a8 = 0;
    insns += 3;
    let mut result = 0i32;
    'bytes: {
        if remaining == 0 {
            insns += 2; // MOVI zero, RETW.N
            break 'bytes;
        }
        for i in 0..remaining {
            if !mapped(bus, lhs + i) || !mapped(bus, rhs + i) {
                return 0;
            }
            a9 = bus.read8(lhs + i) as u32;
            a10 = i + 1;
            a8 = bus.read8(rhs + i) as u32;
            if a9 != a8 {
                result = a9 as i32 - a8 as i32;
                insns += 9; // the mismatching iteration through RETW.N
                break 'bytes;
            }
            a8 = a10;
            insns += 8;
        }
        insns += 2;
    }

    if insns > i32::MAX as u64 || !span_safe(cpu, insns as u32) {
        return 0;
    }

    // ENTRY a1,32, the routine's final registers, and RETW.N, without
    // rotating the caller's window away and back.
    let base = callinc * 4;
    cpu.set_a(base + 1, cpu.a(1).wrapping_sub(32));
    cpu.set_a(base + 2, result as u32);
    cpu.set_a(base + 3, rhs);
    cpu.set_a(base + 4, remaining);
    cpu.set_a(base + 8, a8);
    cpu.set_a(base + 9, a9);
    cpu.set_a(base + 10, a10);
    cpu.window_callsize[((wb + callinc) & 15) as usize] = callinc as u8;
    cpu.ps = (cpu.ps & !(0xF << ps::OWB_SHIFT)) | (wb << ps::OWB_SHIFT);
    link_return(cpu, return_link);
    cpu.pc_written = true;
    charge(cpu, insns as u32);
    insns as i32
}

// ===== IDF cpu_hal_set_watchpoint =====

/// flexe `stub_idf_cpu_hal_set_watchpoint`.
pub(super) fn set_watchpoint(cpu: &mut Cpu, bus: &mut Bus) -> i32 {
    let entry = cpu.pc;
    if ps::callinc(cpu.ps) != 2 || cpu.seed_entry_link || !cpu.breakpoints.is_empty() {
        return 0;
    }

    let wb = cpu.windowbase & 15;
    let live = cpu.windowstart;
    if live & (1 << wb) == 0 || (1..=5).any(|i| live & (1 << ((wb + i) & 15)) != 0) {
        return 0;
    }

    let id = arg(cpu, bus, 0);
    let address = arg(cpu, bus, 1);
    let size = arg(cpu, bus, 2);
    let trigger = arg(cpu, bus, 3);
    let read = trigger != 1;
    let write = trigger != 0;

    let matched = (0..7).find(|&i| size == 1 << i).unwrap_or(7);
    let control = ((0x3F << matched) & 0x3F)
        | if read { 0x4000_0000 } else { 0 }
        | if write { 0x8000_0000 } else { 0 };

    let prefix = if trigger == 0 { 10 } else { 15 };
    let loop_insns = if matched < 7 { 5 * matched + 3 } else { 35 };
    let suffix = if id == 0 { 8 } else { 7 } + if read { 2 } else { 0 } + if write { 2 } else { 0 };
    let insns = prefix + loop_insns + suffix;
    if !span_safe(cpu, insns) {
        return 0;
    }

    let loop_index = matched.min(6);
    cpu.set_a(9, cpu.a(1).wrapping_sub(32));
    cpu.set_a(13, if write { 0x8000_0000 } else { 0x4000_0000 });
    cpu.set_a(16, control);
    cpu.set_a(17, 7);
    cpu.set_a(18, matched);
    cpu.set_a(19, write as u32);
    cpu.set_a(20, read as u32);
    cpu.set_a(21, 1 << loop_index);

    cpu.sar = 32 - loop_index;
    cpu.lbeg = entry + 0x24;
    cpu.lend = entry + 0x32;
    cpu.lcount = if matched < 7 { 6 - matched } else { 0 };
    let slot = (id != 0) as usize;
    cpu.dbreaka[slot] = address;
    cpu.dbreakc[slot] = control;

    cpu.window_callsize[((wb + 2) & 15) as usize] = 2;
    cpu.ps = (cpu.ps & !(0xF << ps::OWB_SHIFT)) | (wb << ps::OWB_SHIFT);
    let link = cpu.a(8);
    link_return(cpu, link);
    charge(cpu, insns);
    insns as i32
}

// ===== esp_timer_get_time over LACT =====

const LACT_MAX_INSNS: u32 = 160;
const LACT_DIVIDER: u32 = 40;

/// flexe `stub_idf_lact_esp_timer_get_time`: IDF's accessor polls the LACT
/// counter until an APB/divider tick arrives, so its length depends on the
/// tick phase. Predict each of its counter reads at the instruction that
/// makes it, and leave the state both RETWs leave.
pub(super) fn lact_get_time(
    cpu: &mut Cpu,
    bus: &mut Bus,
    reader: u32,
    config_addr: u32,
    group: u32,
) -> i32 {
    if ps::callinc(cpu.ps) != 2
        || cpu.seed_entry_link
        || !cpu.breakpoints.is_empty()
        || (cpu.irq_check && cpu.interrupt & cpu.intenable != 0)
    {
        return 0;
    }

    let wb = cpu.windowbase & 15;
    let caller_sp = cpu.a(1);
    if (1..=6).any(|i| cpu.windowstart & (1 << ((wb + i) & 15)) != 0) {
        return 0;
    }

    let event = cpu.flexe_event();
    if event != u32::MAX
        && ((cpu.ccount.wrapping_sub(event) as i32) >= 0
            || event.wrapping_sub(cpu.ccount) <= LACT_MAX_INSNS)
    {
        return 0;
    }

    let config = bus.read32(config_addr);
    let divider = (config >> 13) & 0xFFFF;
    if divider != LACT_DIVIDER || config & (3 << 30) != 3 << 30 {
        return 0;
    }

    let core = cpu.core_id as usize & 1;
    let group = group as usize;
    bus.periph.cores[core].ccount = cpu.ccount;
    let at = |bus: &Bus, ahead: u32| bus.periph.lact_counter_at(&bus.mem, core, group, ahead);

    let Some(snapshot) = at(bus, 7) else {
        return 0;
    };
    let low_start = snapshot as u32;

    // LOW is sampled every third instruction from the 18th. The predicate
    // is monotone over the span, so bisect for the first changed sample.
    let mut lo_iteration = 0;
    let mut hi_iteration = divider;
    let mut poll_delta = 17 + 3 * hi_iteration;
    let Some(mut snapshot) = at(bus, poll_delta) else {
        return 0;
    };
    if snapshot as u32 != low_start {
        while lo_iteration < hi_iteration {
            let mid = lo_iteration + (hi_iteration - lo_iteration) / 2;
            let Some(s) = at(bus, 17 + 3 * mid) else {
                return 0;
            };
            if s as u32 == low_start {
                lo_iteration = mid + 1;
            } else {
                hi_iteration = mid;
            }
        }
        poll_delta = 17 + 3 * lo_iteration;
        let Some(s) = at(bus, poll_delta) else {
            return 0;
        };
        snapshot = s;
    }
    let mut low = snapshot as u32;

    // A consistent HIGH:LOW pair; a rollover between the LOW reads takes
    // the seven-instruction retry.
    let mut high = 0;
    let mut low_delta = 0;
    for retry in 0..2 {
        let high_delta = poll_delta + 5 + 7 * retry;
        low_delta = high_delta + 2;
        let (Some(h), Some(l)) = (at(bus, high_delta), at(bus, low_delta)) else {
            return 0;
        };
        high = (h >> 32) as u32;
        let checked_low = l as u32;
        let consistent = checked_low == low;
        low = checked_low;
        if consistent {
            break;
        }
        if retry == 1 {
            return 0;
        }
    }

    // Nine instructions follow the final LOW read, the ENTRY included.
    let total = low_delta + 9;
    if cpu.native_span_room != 0 && cpu.native_span_room < total {
        return 0;
    }

    let us = (((high as u64) << 32) | low as u64) >> 1;
    cpu.set_a(10, us as u32);
    cpu.set_a(11, (us >> 32) as u32);

    // State surviving both RETWs, inactive windows included: a later spill
    // can expose them.
    cpu.set_a(9, caller_sp.wrapping_sub(32));
    cpu.set_a(16, (2 << 30) | (cpu.pc.wrapping_add(6) & 0x3FFF_FFFF));
    cpu.set_a(17, caller_sp.wrapping_sub(64));
    cpu.set_a(18, us as u32);
    cpu.set_a(19, high);
    cpu.set_a(24, low);
    cpu.set_a(25, config_addr + 8);
    cpu.set_a(26, config_addr + 12);

    cpu.lbeg = reader + 37;
    cpu.lend = reader + 45;
    cpu.lcount = divider - lo_iteration;
    cpu.window_callsize[((wb + 2) & 15) as usize] = 2;
    cpu.window_callsize[((wb + 4) & 15) as usize] = 2;
    cpu.ps = (cpu.ps & !(0xF << ps::OWB_SHIFT)) | (((wb + 2) & 15) << ps::OWB_SHIFT);
    let a0 = cpu.a(8);
    cpu.pc = (cpu.pc & 0xC000_0000) | (a0 & 0x3FFF_FFFF);

    charge(cpu, total);
    total as i32
}
