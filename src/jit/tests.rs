//! Differential tests: random code run as translated blocks (chained once
//! linked) must leave the machine exactly as the same number of interpreter
//! dispatches.

use super::*;
use crate::interp::NoHooks;
use crate::mem::Memory;
use crate::periph::Peripherals;
use crate::target::BACKINGS;
use crate::trace::State;

const BASE: u32 = 0x4008_0000;
const DRAM: u32 = 0x3FFB_0000;
const VECBASE: u32 = 0x4008_2000;

/// xorshift64*: deterministic and dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() % n as u64) as u32
    }

    fn reg(&mut self) -> u32 {
        self.below(16)
    }
}

/// A random instruction, most from forms the JIT translates natively.
fn random_insn(rng: &mut Rng, mem_base: u32) -> (u32, u32) {
    let t = rng.reg();
    let s = rng.reg();
    let r = rng.reg();
    let imm8 = rng.below(256);
    let rrr = |op2: u32, op1: u32, r: u32, s: u32, t: u32| {
        (op2 << 20) | (op1 << 16) | (r << 12) | (s << 8) | (t << 4)
    };

    match rng.below(27) {
        // RST0..RST3 and EXTUI with random fields.
        0..=5 => {
            let op1 = [0, 0, 1, 2, 3, 4, 5][rng.below(7) as usize];
            (rrr(rng.below(16), op1, r, s, t), 3)
        }
        // Narrow ALU and moves.
        6 | 7 => {
            let op0 = [0xA, 0xB, 0xC, 0xD][rng.below(4) as usize];
            let t = if op0 == 0xC { rng.below(8) } else { t };
            let r = if op0 == 0xD { 0 } else { r };
            ((r << 12) | (s << 8) | (t << 4) | op0, 2)
        }
        // MOVI, ADDI, ADDMI.
        8 => {
            let r = [0xA, 0xC, 0xD][rng.below(3) as usize];
            ((imm8 << 16) | (r << 12) | (s << 8) | (t << 4) | 2, 3)
        }
        // Loads and stores off the data pointer (or, rarely, anything).
        9..=12 => {
            let base = if rng.below(16) == 0 { s } else { mem_base };
            let r = [0, 1, 2, 4, 5, 6, 9, 0xB, 0xF][rng.below(9) as usize];
            let t = if t == mem_base { 2 } else { t };
            ((imm8 << 16) | (r << 12) | (base << 8) | (t << 4) | 2, 3)
        }
        13 => {
            let narrow = rng.below(2);
            let t = if t == mem_base { 3 } else { t };
            ((r << 12) | (mem_base << 8) | (t << 4) | (8 + narrow), 2)
        }
        // L32R into the literal area before the code.
        14 | 20 => (((0x1_0000 - rng.below(64)) << 8) | (t << 4) | 1, 3),
        // RSIL.
        15 => (rrr(0, 0, 6, rng.below(16), t), 3),
        // RSR of a special register, mostly one read natively; WSR/XSR.PS.
        16 => {
            let sr =
                [235, 234, 230, 228, 226, 12, 177, 209, 72, 73, 3, 1, 0][rng.below(13) as usize];
            let sr = if sr == 0 { rng.below(256) } else { sr };
            let op = [0, 0, 0, 1, 6][rng.below(5) as usize];
            let op2 = if op == 6 { 1 } else { op };
            let op1 = if op == 6 { 6 } else { 3 };
            ((op2 << 20) | (op1 << 16) | (sr << 8) | (t << 4), 3)
        }
        // WSR to registers that change what may run next: INTENABLE, PS,
        // CCOMPARE0/1, LEND, LCOUNT; or XSR.PS.
        18 => {
            let sr = [228, 230, 240, 241, 1, 2][rng.below(6) as usize];
            let op1 = if sr == 230 && rng.below(2) == 0 { 6 } else { 3 };
            ((1 << 20) | (op1 << 16) | (sr << 8) | (t << 4), 3)
        }
        // LOOP, LOOPNEZ, LOOPGTZ, whose end may fall inside the block.
        19 => (
            (rng.below(24) << 16) | ((8 + rng.below(3)) << 12) | (s << 8) | 0x76,
            3,
        ),
        // S32C1I off the data pointer.
        17 => {
            let t = if t == mem_base { 2 } else { t };
            (
                (rng.below(64) << 16) | (0xE << 12) | (mem_base << 8) | (t << 4) | 2,
                3,
            )
        }
        // Anything at all: helpers, FP, MAC16, special registers.
        _ => {
            let w = rng.next() as u32 & 0xFF_FFFF;
            if w & 8 != 0 { (w & 0xFFFF, 2) } else { (w, 3) }
        }
    }
}

/// A random terminator: a branch, jump, call or return.
fn random_end(rng: &mut Rng) -> (u32, u32) {
    match rng.below(6) {
        0 => return (0x00_0090, 3), // RETW
        1 => return (0xF01D, 2),    // RETW.N
        _ => {}
    }
    let w = match rng.below(4) {
        0 => 7 | (rng.below(1 << 20) << 4),
        1 => 6 | (rng.below(1 << 20) << 4),
        2 => 5 | (rng.below(1 << 20) << 4),
        _ => (rng.below(4) << 6) | (rng.below(16) << 8) | (2 << 6), // RET/JX/CALLX
    };
    (w & 0xFF_FFFF, 3)
}

struct Machine {
    cpu: Cpu,
    bus: Bus,
}

/// Words S32C1I and SCOMPARE1 meet in ESP-IDF's spinlocks.
const SPIN_WORDS: [u32; 5] = [0, 1, 0xB33F_FFFF, 0xCDCD, 0xABAB];

fn machine(seed: u64, code: &[u8]) -> Machine {
    let mut rng = Rng(seed);
    let mut bus = Bus::new(Memory::new(4 << 20).unwrap(), Peripherals::new());
    bus.mem.load(BASE - 256, &vec![0; 256]).unwrap();
    for i in 0..64 {
        bus.mem
            .ram_write32(BASE - 256 + i * 4, rng.next() as u32)
            .then_some(())
            .unwrap();
    }
    bus.mem.load(BASE, code).unwrap();
    for i in 0..1024 {
        let w = if rng.below(4) == 0 {
            SPIN_WORDS[rng.below(5) as usize]
        } else {
            rng.next() as u32
        };
        bus.mem.ram_write32(DRAM + i * 4, w);
    }

    let mut cpu = Cpu::new();
    cpu.pc = BASE;
    cpu.vecbase = VECBASE;
    cpu.ccount = rng.next() as u32 >> 2;
    for a in cpu.ar.iter_mut() {
        *a = match rng.below(7) {
            0 => rng.below(64),
            // In the code, for WSR.LEND.
            4 => BASE + rng.below(64),
            1 => DRAM + rng.below(0x800),
            // Near CCOUNT, for CCOMPARE; or a level-1 interrupt's bit.
            2 => cpu.ccount.wrapping_add(rng.below(40)),
            3 => 1 << rng.below(6),
            _ => rng.next() as u32,
        };
    }
    cpu.windowbase = rng.below(16);
    cpu.windowstart = (rng.below(0x10000) | (1 << cpu.windowbase)) & 0xFFFF;
    cpu.ps = rng.next() as u32 & 0x0007_0F3F;
    if rng.below(2) == 0 {
        // Interrupts deliverable: no EXCM, INTLEVEL 0.
        cpu.ps &= !0x1F;
    }
    cpu.sar = rng.below(64);
    cpu.br = rng.below(0x10000);
    cpu.real_window_vectors = rng.below(2) == 0;
    cpu.pc_written = true;
    cpu.core_id = rng.below(2);
    cpu.prid = [0xCDCD, 0xABAB][cpu.core_id as usize];
    cpu.scompare1 = SPIN_WORDS[rng.below(5) as usize];
    if rng.below(3) == 0 {
        // Mostly a level-1 line, as WSR.INTENABLE from a register may
        // enable.
        cpu.interrupt = 1
            << if rng.below(4) == 0 {
                rng.below(32)
            } else {
                rng.below(6)
            };
        cpu.intenable = if rng.below(2) == 0 { cpu.interrupt } else { 0 };
    }
    cpu.next_timer_event = if rng.below(4) == 0 {
        cpu.ccount.wrapping_add(rng.below(40))
    } else {
        u32::MAX
    };
    cpu.window_hazard_refresh();

    // The data pointer, a0..a15 relative to the window.
    let base = cpu.windowbase * 4 + 1;
    cpu.ar[(base & 63) as usize] = DRAM + 0x100 + rng.below(0x100) * 4;
    Machine { cpu, bus }
}

fn full_state(m: &Machine) -> String {
    let c = &m.cpu;
    format!(
        "{:?} ar {:x?} pc {:#x} prev {:#x} pw {} ccount {:#x} cycles {} sar {} br {:#x} ps {:#x} \
         wb {} ws {:#x} lcount {} intr {:#x} exc {} exccause {} epc {:x?} halted {} \
         irq_check {} handoff {} intenable {:#x} scompare1 {:#x} next_event {:#x} running {} \
         hazard {}",
        State::of(c),
        c.ar,
        c.pc,
        c.prev_pc,
        c.pc_written,
        c.ccount,
        c.cycle_count,
        c.sar,
        c.br,
        c.ps,
        c.windowbase,
        c.windowstart,
        c.lcount,
        c.interrupt,
        c.exception,
        c.exccause,
        c.epc,
        c.halted,
        c.irq_check,
        c.core_handoff,
        c.intenable,
        c.scompare1,
        c.next_timer_event,
        c.running,
        c.window_hazard
    )
}

fn memory_differs(a: &Machine, b: &Machine) -> Option<String> {
    for backing in BACKINGS {
        let (x, y) = (a.bus.mem.backing(backing), b.bus.mem.backing(backing));
        if x == y {
            continue;
        }
        if let Some(i) = (0..x.len()).find(|&i| x[i] != y[i]) {
            return Some(format!(
                "{} differs at {i:#x}: interpreter {:#x}, JIT {:#x}",
                backing.name(),
                x[i],
                y[i]
            ));
        }
    }
    None
}

#[test]
fn random_blocks_match_the_interpreter() {
    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut ran = 0;
    let mut translated_insns = 0;
    let mut chained = 0;

    for case in 0..5_000u64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (case * 0x1000_0001));
        let mem_base = 1;
        let mut code = Vec::new();
        let count = 2 + rng.below(20);
        // A function's ENTRY first, some of the time.
        if rng.below(4) == 0 {
            let w = (rng.below(8) << 12) | (1 << 8) | 0x36;
            code.extend_from_slice(&w.to_le_bytes()[..3]);
        }
        for _ in 0..count {
            let (w, len) = random_insn(&mut rng, mem_base);
            code.extend_from_slice(&w.to_le_bytes()[..len as usize]);
        }
        match rng.below(4) {
            0 | 1 => {
                let (w, len) = random_end(&mut rng);
                code.extend_from_slice(&w.to_le_bytes()[..len as usize]);
            }
            // J back to the start: a loop, whose block chains to itself.
            2 => {
                let pc = BASE + code.len() as u32;
                let offset = BASE.wrapping_sub(pc + 4) & 0x3_FFFF;
                let w = (offset << 6) | 6;
                code.extend_from_slice(&w.to_le_bytes()[..3]);
            }
            _ => {}
        }

        let seed = rng.next();
        // A zero-overhead loop ending inside the block, some of the time.
        let looping =
            (rng.below(4) == 0).then(|| (BASE + rng.below(code.len() as u32), 1 + rng.below(3)));
        let fresh = || {
            let mut m = machine(seed, &code);
            if let Some((end, count)) = looping {
                m.cpu.lcount = count;
                m.cpu.lend = end;
                m.cpu.lbeg = BASE;
            }
            m
        };
        let code_hex: Vec<String> = code.iter().map(|b| format!("{b:02x}")).collect();

        // A fresh translation for each case: the code differs every time.
        // A first run translates the blocks along the path and links
        // their exits; on the same machine afresh, they then chain.
        let mut warm = fresh();
        jit.sync_all(&mut warm.bus);
        for _ in 0..8 {
            if jit.run(&mut warm.cpu, &mut warm.bus, &mut NoHooks, 1000) == 0 {
                interp::step_dispatch(&mut warm.cpu, &mut warm.bus, &mut NoHooks);
            }
        }

        // Then rounds as `run_accel` runs them: the JIT if it will, else
        // one dispatch.
        let mut interp_m = fresh();
        let mut jit_m = fresh();
        let code_area = |m: &Machine| {
            (BASE - 256..BASE + 0x1000)
                .step_by(4)
                .map(|a| m.bus.mem.ram_read32(a))
                .collect::<Vec<_>>()
        };
        if code_area(&warm) != code_area(&jit_m) {
            // The code rewrote itself: what was translated is not what a
            // fresh machine holds.
            jit.sync_all(&mut warm.bus);
        }
        jit.mark_code_in(&mut jit_m.bus);
        for round in 0..8 {
            let before = full_state(&jit_m);
            let chains = jit.stats.chained;
            let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
            let steps = if k == 0 {
                assert_eq!(
                    full_state(&jit_m),
                    before,
                    "case {case} round {round}: declining changed state"
                );
                interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
                1
            } else {
                ran += 1;
                translated_insns += k as u64;
                chained += jit.stats.chained - chains;
                k
            };

            for _ in 0..steps {
                interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
            }

            let (want, got) = (full_state(&interp_m), full_state(&jit_m));
            assert_eq!(
                want,
                got,
                "case {case} round {round}: {k} instructions from {before}\ncode {}",
                code_hex.join("")
            );
        }
        if let Some(diff) = memory_differs(&interp_m, &jit_m) {
            panic!("case {case}: {diff}\ncode {}", code_hex.join(""));
        }
    }

    eprintln!(
        "{ran} block runs ({chained} chained), {translated_insns} instructions, compiled in {:.2}s",
        jit.stats.compile_seconds
    );
    assert!(chained > 1_000, "only {chained} runs chained");
    assert!(ran > 2_500, "only {ran} cases translated");
    assert!(
        translated_insns > 12_000,
        "only {translated_insns} instructions"
    );
}

/// A helper that moves LEND to its own end: the dispatch after it takes the
/// loop back-edge, so the block must end there.
#[test]
fn helper_setting_lend_at_its_own_end_ends_the_block() {
    // WSR.LEND a2; ADDI a3, a3, 1; ADDI a3, a3, 1.
    let mut code = Vec::new();
    for w in [0x13_0120u32, 0x01_C332, 0x01_C332] {
        code.extend_from_slice(&w.to_le_bytes()[..3]);
    }

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(7, &code), machine(7, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.real_window_vectors = false;
        c.window_hazard_refresh();
        c.interrupt = 0;
        c.next_timer_event = u32::MAX;
        c.set_a(2, BASE + 3);
        c.lcount = 2;
        c.lbeg = BASE + 3;
        c.lend = BASE + 0x100;
    }
    let [interp_m, jit_m] = &mut machines;

    jit.sync_all(&mut jit_m.bus);
    let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
    assert_eq!(k, 1, "the block went on past the loop end");
    interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
    assert_eq!(full_state(interp_m), full_state(jit_m));
    assert_eq!(jit_m.cpu.pc, BASE + 3);
    assert_eq!(jit_m.cpu.lcount, 1);
}

/// ADDI.N a5, a5, 1; RETW.N, returning to itself with call size 1:
/// WINDOWBASE walks down through 0 to the windows that wrap past the end of
/// the register file (15..13), chaining all the way, so each block must
/// find its registers where the window now lies.
#[test]
fn retw_chains_across_the_window_wrap() {
    let code = [0x1B, 0x55, 0x1D, 0xF0].to_vec();
    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(11, &code), machine(11, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.ar = [(1 << 30) | (BASE & 0x3FFF_FFFF); 64];
        c.windowbase = 3;
        c.windowstart = 0xFFFF;
        c.ps = ps::WOE;
        c.lcount = 0;
        c.interrupt = 0;
        c.next_timer_event = u32::MAX;
        c.window_hazard_refresh();
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    let mut chained = 0;
    for round in 0..12 {
        let before = jit.stats.chained;
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
        let steps = if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
            1
        } else {
            chained += jit.stats.chained - before;
            k
        };
        for _ in 0..steps {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
    }
    assert!(chained > 0, "no RETW chained");
}

/// A caller looping on CALL4 to a function whose ENTRY block jumps to a
/// block using a12. Once that chains, window 4 goes live: before ENTRY no
/// window in reach is, so ENTRY runs in the block, but after it the
/// window ahead is live and a12 must fault. The chain must not skip that.
#[test]
fn entry_updates_the_chain_guard() {
    // BASE: ENTRY a1, 32; J T. T: ADDI.N a12, a12, 1; RETW.N.
    // C: CALL4 BASE; J C.
    let t = BASE + 8;
    let c = BASE + 16;
    let call = 5 | 1 << 4 | ((BASE.wrapping_sub((c & !3) + 4) >> 2) & 0x3FFFF) << 6;
    let jump = |from: u32, to: u32| 6 | (to.wrapping_sub(from + 4) & 0x3FFFF) << 6;
    let bytes = |w: u32| [w as u8, (w >> 8) as u8, (w >> 16) as u8];
    let mut code = vec![0u8; 24];
    code[..3].copy_from_slice(&[0x36, 0x41, 0x00]);
    code[3..6].copy_from_slice(&bytes(jump(BASE + 3, t)));
    code[8..12].copy_from_slice(&[0x1B, 0xCC, 0x1D, 0xF0]);
    code[16..19].copy_from_slice(&bytes(call));
    code[19..22].copy_from_slice(&bytes(jump(c + 3, c)));

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(13, &code), machine(13, &code)];
    for m in &mut machines {
        let cpu = &mut m.cpu;
        cpu.pc = c;
        cpu.ar = [DRAM + 0x400; 64];
        cpu.windowbase = 0;
        cpu.windowstart = 1;
        cpu.ps = ps::WOE;
        cpu.real_window_vectors = true;
        cpu.lcount = 0;
        cpu.interrupt = 0;
        cpu.next_timer_event = u32::MAX;
        cpu.window_hazard_refresh();
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    let mut round = 0;
    let mut step = |interp_m: &mut Machine, jit_m: &mut Machine, jit: &mut Jit| {
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
        let steps = if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
            1
        } else {
            k
        };
        for _ in 0..steps {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
        round += 1;
    };
    for _ in 0..30 {
        step(interp_m, jit_m, &mut jit);
    }
    while jit_m.cpu.windowbase != 0 {
        step(interp_m, jit_m, &mut jit);
    }
    assert!(jit.stats.chained > 0, "nothing chained");

    for m in [&mut *interp_m, &mut *jit_m] {
        m.cpu.windowstart |= 1 << 4;
        m.cpu.window_hazard_refresh();
    }
    for _ in 0..6 {
        step(interp_m, jit_m, &mut jit);
    }
    assert!(
        (VECBASE..VECBASE + 0x400).contains(&jit_m.cpu.epc[0]) || jit_m.cpu.epc[0] == t,
        "a12 did not fault: EPC1 {:#x}",
        jit_m.cpu.epc[0]
    );
}

/// A caller looping on CALL8 to a function that only returns. The JIT
/// runs from the callee's RETW, which chains to the return block (ADDI.N
/// a4; J; CALL8). Then window 1 goes live while the callee runs at
/// WINDOWBASE 2: the chain's guard is clear, but after the RETW window 1
/// is the caller's window ahead, so a4 must fault. RETW must bring the
/// guard up to date for the dynamic exit to see it.
#[test]
fn retw_updates_the_chain_guard() {
    // F = BASE: ENTRY a1, 32; RETW.N. C: CALL8 F. R: ADDI.N a4, a4, 1; J C.
    let f = BASE;
    let c = BASE + 16;
    let call = 5 | 2 << 4 | ((f.wrapping_sub((c & !3) + 4) >> 2) & 0x3FFFF) << 6;
    let jump = 6 | ((c.wrapping_sub(c + 5 + 4)) & 0x3FFFF) << 6;
    let bytes = |w: u32| [w as u8, (w >> 8) as u8, (w >> 16) as u8];
    let mut code = vec![0u8; 24];
    code[..5].copy_from_slice(&[0x36, 0x41, 0x00, 0x1D, 0xF0]);
    code[16..19].copy_from_slice(&bytes(call));
    code[19..21].copy_from_slice(&[0x1B, 0x44]);
    code[21..24].copy_from_slice(&bytes(jump));

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(14, &code), machine(14, &code)];
    for m in &mut machines {
        let cpu = &mut m.cpu;
        cpu.pc = c;
        cpu.ar = [DRAM + 0x400; 64];
        cpu.windowbase = 0;
        cpu.windowstart = 1;
        cpu.ps = ps::WOE;
        cpu.real_window_vectors = true;
        cpu.lcount = 0;
        cpu.interrupt = 0;
        cpu.next_timer_event = u32::MAX;
        cpu.window_hazard_refresh();
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    // Each round: interpret both up to and through the ENTRY, then run the
    // JIT. In the last round, window 1 goes live first.
    for round in 0..8 {
        for m in [&mut *interp_m, &mut *jit_m] {
            while m.cpu.pc != f {
                interp::step_dispatch(&mut m.cpu, &mut m.bus, &mut NoHooks);
            }
            interp::step_dispatch(&mut m.cpu, &mut m.bus, &mut NoHooks);
            assert_eq!(m.cpu.windowbase, 2, "round {round}: ENTRY did not rotate");
            if round == 7 {
                m.cpu.windowstart |= 1 << 1;
                m.cpu.window_hazard_refresh();
            }
        }
        if round == 7 {
            assert!(jit.stats.chained > 0, "the RETW never chained");
        }

        // From the RETW; and, until the RETW chains, from the return block
        // too, so that it is compiled for the RETW to link to.
        let mut from = f + 3;
        while jit_m.cpu.pc == from {
            let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
            let steps = if k == 0 {
                interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
                1
            } else {
                k
            };
            for _ in 0..steps {
                interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
            }
            assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
            from = c + 3;
        }
    }
}

/// A loop calling `_xtos_set_intlevel` (as a ROM stub at S) with each
/// level in turn: the stub runs as a block of its own, chained from the
/// call and on to the return, as the interpreter's hook would. With an
/// interrupt pending, one is taken where the level lets it in.
#[test]
fn native_stubs_match_their_hooks() {
    use crate::stubs::{RomStubs, Stub};

    // BASE: ADDI.N a3, a3, 1; MOV.N a10, a3; CALL8 S; J BASE.
    let s = BASE + 0x40;
    let call = 5 | 2 << 4 | ((s >> 2).wrapping_sub(((BASE + 4) >> 2) + 1) & 0x3FFFF) << 6;
    let jump = 6 | (BASE.wrapping_sub(BASE + 7 + 4) & 0x3FFFF) << 6;
    let bytes = |w: u32| [w as u8, (w >> 8) as u8, (w >> 16) as u8];
    let mut code = vec![0x1B, 0x33, 0xAD, 0x03];
    code.extend(bytes(call));
    code.extend(bytes(jump));

    for pending in [0, 1 << 5] {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [machine(14, &code), machine(14, &code)];
        let mut stubs = RomStubs::new(&mut machines[0].bus);
        stubs.register(s, Stub::XtosSetIntlevel, "_xtos_set_intlevel");
        for m in &mut machines {
            let c = &mut m.cpu;
            c.pc = BASE;
            c.ar[3] = 0;
            c.windowbase = 0;
            c.windowstart = 1;
            c.ps = ps::WOE | 0xF;
            c.real_window_vectors = false;
            c.lcount = 0;
            c.interrupt = pending;
            c.intenable = pending;
            c.next_timer_event = u32::MAX;
            c.window_hazard_refresh();
        }
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);

        for round in 0..200 {
            let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, 1000);
            let steps = if k == 0 {
                interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs);
                1
            } else {
                k
            };
            for _ in 0..steps {
                interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut stubs);
            }
            assert_eq!(
                full_state(interp_m),
                full_state(jit_m),
                "pending {pending:#x}, round {round}"
            );
        }
        assert!(jit.stats.chained > 0, "nothing chained");
        if pending == 0 {
            assert!(
                jit_m.cpu.ar[3] > 32,
                "the loop stalled at {}",
                jit_m.cpu.ar[3]
            );
            assert!(jit.stub_blocks.contains_key(&s), "no native stub");
        } else {
            assert!(jit_m.cpu.ps & ps::EXCM != 0, "no interrupt taken");
        }
    }
}

/// A loop calling F, which recurses eleven deep, round the window ring:
/// ENTRY overflows and RETW underflows into the canonical vectors, which
/// the window traps run as the interpreter would, batch room and timer
/// events included, both from the wrapper and inside chains.
#[test]
fn window_traps_match_the_interpreter() {
    window_traps_case(false);
}

/// As [`window_traps_match_the_interpreter`], with CCOMPARE0's interrupt
/// enabled and due just ahead: an interrupt due as a chain reaches a trap
/// is taken where the interpreter takes it, before the trap. The handler
/// (WSR.CCOMPARE0 a0; RFE) clears it and returns.
#[test]
fn window_traps_take_interrupts_as_interpreted() {
    window_traps_case(true);
}

fn window_traps_case(interrupts: bool) {
    use crate::stubs::RomStubs;

    // F: ENTRY a1, 32; ADDI.N a2, a2, -1; BEQZ a2, D; MOV.N a10, a2;
    //    CALL8 F; D: RETW.N.
    // C: MOVI.N a10, 11; CALL8 F; ADDI.N a4, a4, 1; J C.
    let f = BASE;
    let c = BASE + 0x40;
    let call8 = |at: u32| 5 | 2 << 4 | ((f.wrapping_sub((at & !3) + 4) >> 2) & 0x3FFFF) << 6;
    let bytes = |w: u32| [w as u8, (w >> 8) as u8, (w >> 16) as u8];
    let beqz = 6 | 1 << 4 | 2 << 8 | 4 << 12;
    let jump = 6 | (c.wrapping_sub(c + 7 + 4) & 0x3FFFF) << 6;
    let mut code = vec![0u8; 0x49];
    code[..5].copy_from_slice(&[0x36, 0x41, 0x00, 0x0B, 0x22]);
    code[5..8].copy_from_slice(&bytes(beqz));
    code[8..10].copy_from_slice(&[0xAD, 0x02]);
    code[10..13].copy_from_slice(&bytes(call8(f + 10)));
    code[13..15].copy_from_slice(&[0x1D, 0xF0]);
    code[0x40..0x42].copy_from_slice(&[0x0C, 0xBA]);
    code[0x42..0x45].copy_from_slice(&bytes(call8(c + 2)));
    code[0x45..0x47].copy_from_slice(&[0x1B, 0x44]);
    code[0x47..0x4A - 1].copy_from_slice(&bytes(jump)[..2]);
    code.push(bytes(jump)[2]);

    let mut rng = Rng(77);
    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(15, &code), machine(15, &code)];
    for m in &mut machines {
        for (offset, vector) in interp::CANONICAL_VECTORS {
            m.bus.mem.load(VECBASE + offset, vector).unwrap();
        }
        m.bus
            .mem
            .load(VECBASE + 0x300, &[0x00, 0xF0, 0x13, 0x00, 0x30, 0x00])
            .unwrap();
        // The stack, holding pointers into itself.
        for i in 0..0x400 {
            m.bus.mem.ram_write32(DRAM + i * 4, DRAM + 0x800);
        }
        let cpu = &mut m.cpu;
        cpu.pc = c;
        cpu.ar = [DRAM + 0x800; 64];
        cpu.ar[1] = DRAM + 0xC00;
        cpu.windowbase = 0;
        cpu.windowstart = 1;
        cpu.ps = ps::WOE;
        cpu.real_window_vectors = true;
        cpu.lcount = 0;
        cpu.interrupt = 0;
        cpu.intenable = if interrupts { 1 << 6 } else { 0 };
        cpu.ccompare = [0; 3];
        cpu.next_timer_event = u32::MAX;
        cpu.window_hazard_refresh();
    }
    let mut stubs = RomStubs::new(&mut machines[0].bus);
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    let mut taken = 0;
    for round in 0..3000 {
        if rng.below(8) == 0 {
            let at = jit_m.cpu.ccount.wrapping_add(1 + rng.below(24));
            for m in [&mut *jit_m, &mut *interp_m] {
                m.cpu.next_timer_event = at;
                if interrupts && m.cpu.ps & ps::EXCM == 0 {
                    m.cpu.ccompare[0] = at;
                }
            }
        }
        let room = 1 + rng.below(24);

        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, room);
        let steps = if k == 0 {
            interp::step_dispatch_in(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, room).max(1) as u32
        } else {
            k
        };
        let mut ran = 0;
        while ran < steps {
            let r = interp::step_dispatch_in(
                &mut interp_m.cpu,
                &mut interp_m.bus,
                &mut stubs,
                room - ran,
            );
            ran += r.max(1) as u32;
        }
        assert_eq!(ran, steps, "round {round}: dispatch counts");
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
        assert!(!jit_m.cpu.exception, "round {round}: an exception");
        taken += (jit_m.cpu.exccause == crate::cpu::exccause::LEVEL1_INT) as u32;
        jit_m.cpu.exccause = 0;
        interp_m.cpu.exccause = 0;
    }
    if interrupts {
        assert!(taken > 20, "{taken} interrupts taken");
    }
    assert!(jit_m.cpu.ar[4] > DRAM + 0x800 + 20, "the loop stalled");
    assert!(
        jit.stats.window_traps > 100,
        "{} traps",
        jit.stats.window_traps
    );
    assert!(
        jit.stats.chain_traps > 100,
        "{} traps in chains",
        jit.stats.chain_traps
    );
}

/// A JX that alternates between two targets whose links share an entry in
/// the dynamic link table: each must chain to its own block, never to the
/// other's. (Each target's block runs on through its J into the JX, so
/// the JX sits at the end of both.)
#[test]
fn dynamic_links_are_for_their_own_target() {
    // BASE: XOR a3, a3, a6; JX a3. At p and q: ADDI.N a4 (or a5), 1; J BASE.
    let p = BASE + 0x10;
    let q = (BASE + 0x1000..BASE + 0x1F00)
        .step_by(2)
        .find(|&q| emit::dyn_set(q) == emit::dyn_set(p))
        .expect("a colliding target");
    let mut code = vec![0u8; (q - BASE) as usize + 8];
    code[..6].copy_from_slice(&[0x60, 0x33, 0x30, 0xA0, 0x03, 0x00]);
    for (at, reg) in [(p, 0x44), (q, 0x55)] {
        let o = (at - BASE) as usize;
        let offset = BASE.wrapping_sub(at + 2 + 4) & 0x3FFFF;
        let j = 6 | offset << 6;
        code[o..o + 5].copy_from_slice(&[0x1B, reg, j as u8, (j >> 8) as u8, (j >> 16) as u8]);
    }

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(12, &code), machine(12, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.windowbase = 0;
        c.windowstart = 1;
        c.ps = 0;
        c.lcount = 0;
        c.interrupt = 0;
        c.next_timer_event = u32::MAX;
        c.ar[3] = p;
        c.ar[6] = p ^ q;
        c.window_hazard_refresh();
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);
    let counts = (jit_m.cpu.ar[4], jit_m.cpu.ar[5]);

    let mut ran = 0;
    for round in 0..40 {
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
        let steps = if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
            1
        } else {
            ran += 1;
            k
        };
        for _ in 0..steps {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
    }
    assert!(ran > 0, "no block ran");
    assert!(jit_m.cpu.ar[4] != counts.0 && jit_m.cpu.ar[5] != counts.1);
}

/// Two targets of one JX that share a set of the dynamic link table, taken
/// in turn: once both are linked, they keep their own ways, so the chain
/// runs on to the end of the batch rather than missing at every other JX.
#[test]
fn colliding_dynamic_targets_keep_chaining() {
    // As in dynamic_links_are_for_their_own_target.
    let p = BASE + 0x10;
    let q = (BASE + 0x1000..BASE + 0x1F00)
        .step_by(2)
        .find(|&q| emit::dyn_set(q) == emit::dyn_set(p))
        .expect("a colliding target");
    let mut code = vec![0u8; (q - BASE) as usize + 8];
    code[..6].copy_from_slice(&[0x60, 0x33, 0x30, 0xA0, 0x03, 0x00]);
    for (at, reg) in [(p, 0x44), (q, 0x55)] {
        let o = (at - BASE) as usize;
        let offset = BASE.wrapping_sub(at + 2 + 4) & 0x3FFFF;
        let j = 6 | offset << 6;
        code[o..o + 5].copy_from_slice(&[0x1B, reg, j as u8, (j >> 8) as u8, (j >> 16) as u8]);
    }

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(12, &code), machine(12, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.windowbase = 0;
        c.windowstart = 1;
        c.ps = 0;
        c.lcount = 0;
        c.interrupt = 0;
        c.next_timer_event = u32::MAX;
        c.ar[3] = p;
        c.ar[6] = p ^ q;
        c.window_hazard_refresh();
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    let mut longest = 0;
    for round in 0..40 {
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
        let steps = if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
            1
        } else {
            k
        };
        longest = longest.max(k);
        for _ in 0..steps {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
    }
    // Each pass round the loop is 4 instructions; a miss at every other JX
    // would end each chain within a few of them.
    assert!(
        longest >= 900,
        "the longest chain ran {longest} instructions"
    );
}

/// A loop of 20 ADDI.N with CCOMPARE0 due inside it, at each distance:
/// the block stops at a checkpoint before the timer, and the interrupt is
/// raised and taken at the same instruction as by the interpreter.
#[test]
fn blocks_stop_before_a_timer_inside_them() {
    // ADDI.N a4, a4, 1 twenty times; J back to the start.
    let mut code = Vec::new();
    for _ in 0..20 {
        code.extend_from_slice(&[0x1B, 0x44]);
    }
    let offset = BASE.wrapping_sub(BASE + code.len() as u32 + 4) & 0x3_FFFF;
    code.extend_from_slice(&((offset << 6) | 6).to_le_bytes()[..3]);

    let mut stopped = 0;
    for distance in 1..60 {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [machine(13, &code), machine(13, &code)];
        for m in &mut machines {
            let c = &mut m.cpu;
            c.windowbase = 0;
            c.windowstart = 1;
            c.ps = 0;
            c.lcount = 0;
            c.interrupt = 0;
            c.intenable = 1 << 6;
            c.ccompare = [c.ccount.wrapping_add(distance), 0, 0];
            c.window_hazard_refresh();
            interp::recompute_next_timer(c, &mut m.bus);
        }
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);

        for round in 0..12 {
            if jit_m.cpu.pc != BASE && !(BASE..BASE + 0x40).contains(&jit_m.cpu.pc) {
                break;
            }
            let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
            let steps = if k == 0 {
                interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
                1
            } else {
                stopped += (k as usize % 21 != 0 && k < 21) as u32;
                k
            };
            for _ in 0..steps {
                interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
            }
            assert_eq!(
                full_state(interp_m),
                full_state(jit_m),
                "distance {distance}, round {round}"
            );
        }
        assert!(
            jit_m.cpu.interrupt & 1 << 6 != 0,
            "distance {distance}: no timer"
        );
    }
    assert!(stopped > 0, "no block stopped at a checkpoint");
}

/// Hot code chained to itself, then a breakpoint in the middle of it, set
/// while the PC is past it: the JIT drops its code, and the run stops where
/// the interpreter's does.
#[test]
fn breakpoints_stop_translated_code() {
    // ADDI a3, a3, 1 four times; J back to the start.
    let mut code = Vec::new();
    for _ in 0..4 {
        code.extend_from_slice(&0x01_C332u32.to_le_bytes()[..3]);
    }
    let offset = -16i32 as u32 & 0x3_FFFF;
    code.extend_from_slice(&((offset << 6) | 0x06).to_le_bytes()[..3]);

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(13, &code), machine(13, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.real_window_vectors = false;
        c.window_hazard_refresh();
        c.interrupt = 0;
        c.lcount = 0;
        c.next_timer_event = u32::MAX;
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    // Warm: the loop runs chained.
    for _ in 0..4 {
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 50);
        assert!(k > 0, "the loop did not run translated");
        for _ in 0..k {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
    }
    assert!(jit.stats.chained > 0);
    assert_eq!(full_state(interp_m), full_state(jit_m));

    // Past the breakpoint-to-be, so the old block over it comes first.
    for m in [&mut *interp_m, &mut *jit_m] {
        for _ in 0..3 {
            interp::step_dispatch(&mut m.cpu, &mut m.bus, &mut NoHooks);
        }
        assert_eq!(m.cpu.pc, BASE + 9);
        m.cpu.breakpoints.push(BASE + 6);
    }
    let mut steps = 0;
    while !interp_m.cpu.breakpoint_hit {
        interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        steps += 1;
        assert!(steps < 100, "the interpreter missed the breakpoint");
    }
    let mut runs = 0;
    while !jit_m.cpu.breakpoint_hit {
        if jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 50) == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
        }
        runs += 1;
        assert!(runs < 100, "translated code ran over the breakpoint");
    }
    assert_eq!(jit_m.cpu.pc, BASE + 6);
    assert_eq!(full_state(interp_m), full_state(jit_m));
}

/// A block runs on through a J: at the target, a load that may leave the
/// block before it (an unmapped address) must leave the state a jump does,
/// PC written; the J back to the start, already in the block, stays an
/// exit.
#[test]
fn blocks_run_on_through_jumps() {
    // BASE: ADDI.N a4, a4, 1; J T. T: L32I a5, a2, 0; ADDI.N a6, a6, 1;
    // J BASE.
    let t = BASE + 0x40;
    let j = |from: u32, to: u32| {
        let raw = 6 | (to.wrapping_sub(from + 4) & 0x3_FFFF) << 6;
        [raw as u8, (raw >> 8) as u8, (raw >> 16) as u8]
    };
    let mut code = vec![0u8; 0x48];
    code[..2].copy_from_slice(&[0x1B, 0x44]);
    code[2..5].copy_from_slice(&j(BASE + 2, t));
    code[0x40..0x45].copy_from_slice(&[0x52, 0x22, 0x00, 0x1B, 0x66]);
    code[0x45..0x48].copy_from_slice(&j(t + 5, BASE));

    for a2 in [DRAM + 0x100, 0x1000_0000] {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [machine(15, &code), machine(15, &code)];
        for m in &mut machines {
            let c = &mut m.cpu;
            c.windowbase = 0;
            c.windowstart = 1;
            c.ps = 0;
            c.lcount = 0;
            c.interrupt = 0;
            c.next_timer_event = u32::MAX;
            c.ar[2] = a2;
            c.window_hazard_refresh();
        }
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);

        let mut ran = 0;
        for round in 0..12 {
            let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
            let steps = if k == 0 {
                interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
                1
            } else {
                ran += 1;
                k
            };
            for _ in 0..steps {
                interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
            }
            assert_eq!(
                full_state(interp_m),
                full_state(jit_m),
                "a2 {a2:#x} round {round}"
            );
        }
        assert!(ran > 0, "a2 {a2:#x}: no block ran");
    }
}

#[test]
fn translated_loads_from_illegal_regions_fault_as_interpreted() {
    // BASE: ADDI.N a4, a4, 1; L32I a5, a2, 0; J BASE, with a2 in region 0,
    // which is illegal.
    let j = |from: u32, to: u32| {
        let raw = 6 | (to.wrapping_sub(from + 4) & 0x3_FFFF) << 6;
        [raw as u8, (raw >> 8) as u8, (raw >> 16) as u8]
    };
    let mut code = vec![0x1B, 0x44, 0x52, 0x22, 0x00];
    code.extend_from_slice(&j(BASE + 5, BASE));

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(16, &code), machine(16, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.windowbase = 0;
        c.windowstart = 1;
        c.ps = 0;
        c.lcount = 0;
        c.interrupt = 0;
        c.next_timer_event = u32::MAX;
        c.ar[2] = 0x1000_0000;
        c.ar[5] = 0x5555;
        c.window_hazard_refresh();
        m.bus.dtlb[0] = crate::bus::REGION_ILLEGAL;
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);

    let vector = VECBASE + crate::cpu::vecofs::KERNEL_EXC;
    for round in 0..12 {
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
        let steps = if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
            1
        } else {
            k
        };
        for _ in 0..steps {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
        if jit_m.cpu.pc == vector {
            break;
        }
    }

    for m in [interp_m, jit_m] {
        let c = &m.cpu;
        assert_eq!(c.pc, vector);
        assert_eq!(c.exccause, crate::cpu::exccause::LOAD_PROHIBITED);
        assert_eq!((c.epc[0], c.excvaddr), (BASE + 2, 0x1000_0000));
        assert_eq!(c.ar[5], 0x5555, "destination untouched");
    }
}
