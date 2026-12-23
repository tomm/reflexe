//! Differential tests: code run as translated traces (chained once linked)
//! must leave the machine exactly as the same number of interpreter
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
        // ROTW, L32E and S32E off the data pointer, RUR, WUR.
        21 => {
            let user = [231, 232, 234, 236, 5][rng.below(5) as usize];
            let w = match rng.below(5) {
                0 => rrr(4, 0, 8, 0, t),
                1 => rrr(0, 9, r, mem_base, if t == mem_base { 2 } else { t }),
                2 => rrr(4, 9, r, mem_base, t),
                3 => rrr(14, 3, r, user >> 4, user & 15),
                _ => rrr(15, 3, user >> 4, user & 15, t),
            };
            (w, 3)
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
    match rng.below(7) {
        0 => return (0x00_0090, 3), // RETW
        1 => return (0xF01D, 2),    // RETW.N
        2 => return (0x00_3000, 3), // RFE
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
    for i in 0..64 {
        cpu.ar[i] = match rng.below(7) {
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
         hazard {} callsizes {:?} eps {:x?} ccompare {:x?} lbeg {:#x} lend {:#x}",
        State::of(c),
        c.ar.all(),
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
        c.window_hazard,
        c.ar.callsizes(),
        c.eps,
        c.ccompare,
        c.lbeg,
        c.lend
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
        "{ran} trace runs, {translated_insns} instructions, compiled in {:.2}s",
        jit.stats.compile_seconds
    );
    assert!(ran > 2_500, "only {ran} cases translated");
    assert!(
        translated_insns > 12_000,
        "only {translated_insns} instructions"
    );
}

/// A helper that moves LEND to its own end, or to a later instruction's in
/// the trace: the loop goes back from there, so the trace must end with the
/// helper.
#[test]
fn helper_setting_lend_ends_the_trace() {
    for lend in [BASE + 3, BASE + 6] {
        helper_setting_lend(lend);
    }
}

fn helper_setting_lend(lend: u32) {
    // XSR.LEND a2; ADDI a3, a3, 1; ADDI a3, a3, 1.
    let mut code = Vec::new();
    for w in [0x61_0120u32, 0x01_C332, 0x01_C332] {
        code.extend_from_slice(&w.to_le_bytes()[..3]);
    }

    // Recorded with LEND set elsewhere, the trace goes on past the XSR.
    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [(); 3].map(|_| machine(7, &code));
    for (i, m) in machines.iter_mut().enumerate() {
        let c = &mut m.cpu;
        c.real_window_vectors = false;
        c.window_hazard_refresh();
        c.interrupt = 0;
        c.next_timer_event = u32::MAX;
        c.set_a(2, if i == 0 { BASE + 0x200 } else { lend });
        c.lcount = 2;
        c.lbeg = BASE + 3;
        c.lend = BASE + 0x100;
    }
    let [warm, interp_m, jit_m] = &mut machines;

    jit.sync_all(&mut warm.bus);
    jit.run(&mut warm.cpu, &mut warm.bus, &mut NoHooks, 1000);
    jit.mark_code_in(&mut jit_m.bus);
    let runs = jit.stats.block_runs;
    let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
    assert_eq!(jit.stats.block_runs, runs + 1, "no trace ran");
    assert_eq!(k, 1, "the trace went on past the loop end");
    interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
    assert_eq!(full_state(interp_m), full_state(jit_m));
    assert_eq!(jit_m.cpu.pc, BASE + 3);
    assert_eq!(jit_m.cpu.lcount, if lend == BASE + 3 { 1 } else { 2 });
}

/// ADDI.N a2, a2, 1; RETW.N, returning to itself with call size 1:
/// WINDOWBASE walks down through 0 to the windows that wrap past the end of
/// the register file (15..13), chaining all the way, so each block must
/// find its registers where the window now lies.
#[test]
fn retw_chains_across_the_window_wrap() {
    let code = [0x1B, 0x22, 0x1D, 0xF0].to_vec();
    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [machine(11, &code), machine(11, &code)];
    for m in &mut machines {
        let c = &mut m.cpu;
        c.ar.set_all(&[(1 << 30) | (BASE & 0x3FFF_FFFF); 64]);
        c.windowbase = 3;
        c.windowstart = 0xFFFF;
        // Windows are checked, or the chain would leave each RETW to the
        // interpreter.
        c.real_window_vectors = true;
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
        let before = jit.stats.linked;
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 1000);
        let steps = if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
            1
        } else {
            chained += jit.stats.linked - before;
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
        cpu.ar.set_all(&[DRAM + 0x400; 64]);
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
    assert!(jit.stats.block_runs > 0, "no trace ran");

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
        // Window overflow vectors of just RFWO.
        for vector in [0x000, 0x080, 0x100] {
            m.bus
                .mem
                .load(VECBASE + vector, &[0x00, 0x34, 0x00])
                .unwrap();
        }
        let cpu = &mut m.cpu;
        cpu.pc = c;
        cpu.ar.set_all(&[DRAM + 0x400; 64]);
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
    // JIT. From round 7, window 1 goes live first: the trace through the
    // RETW hands it to the stub, whose dynamic exit misses the first time
    // and then chains.
    let mut chained = 0;
    for round in 0..16 {
        for m in [&mut *interp_m, &mut *jit_m] {
            for _ in 0..100 {
                if m.cpu.pc == f {
                    break;
                }
                interp::step_dispatch(&mut m.cpu, &mut m.bus, &mut NoHooks);
            }
            interp::step_dispatch(&mut m.cpu, &mut m.bus, &mut NoHooks);
            assert_eq!(m.cpu.windowbase, 2, "round {round}: ENTRY did not rotate");
            if round >= 7 {
                m.cpu.windowstart |= 1 << 1;
                m.cpu.window_hazard_refresh();
            }
        }
        if round == 7 {
            assert!(jit.stats.linked > 0, "the RETW never chained");
        }

        // From the RETW; and, until the RETW chains, from the return block
        // too, so that it is compiled for the RETW to link to.
        for from in [f + 3, c + 3] {
            if jit_m.cpu.pc != from {
                break;
            }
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
            let faulted = jit_m.cpu.pc == VECBASE + 0x100;
            chained += (from == f + 3 && k == 2 && faulted) as u32;
        }
    }
    assert!(chained >= 5, "{chained} faults chained to from the RETW");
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
        assert!(jit.stats.block_runs > 0, "no trace ran");
        if pending == 0 {
            assert!(
                jit_m.cpu.ar[3] > 32,
                "the loop stalled at {}",
                jit_m.cpu.ar[3]
            );
            assert_eq!(jit.stats.slow, 0, "the hook ran as one");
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
        cpu.ar.set_all(&[DRAM + 0x800; 64]);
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
        if interrupts && rng.below(16) == 0 && jit_m.cpu.ps & ps::EXCM == 0 {
            // Pending with no check asked for: the next RFWO or RFWU does.
            for m in [&mut *jit_m, &mut *interp_m] {
                m.cpu.interrupt |= 1 << 6;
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
    assert!(jit.stats.slow > 100, "{} trapped", jit.stats.slow);
}

/// A JX that alternates between two targets whose links share an entry in
/// the dynamic link table: each must chain to its own block, never to the
/// other's. (Each target's block runs on through its J into the JX, so
/// the JX sits at the end of both.)
#[test]
fn dynamic_links_are_for_their_own_target() {
    // BASE: XOR a3, a3, a6; JX a3. At p and q: ADDI.N a4 (or a5), 1; J BASE.
    let p = BASE + 0x10;
    let q = (BASE + 0x3000..BASE + 0x4F00)
        .step_by(2)
        .find(|&q| dyn_set(q) == dyn_set(p))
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
    let q = (BASE + 0x3000..BASE + 0x4F00)
        .step_by(2)
        .find(|&q| dyn_set(q) == dyn_set(p))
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
                stopped += (!(k as usize).is_multiple_of(21) && k < 21) as u32;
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
    assert!(jit.stats.block_runs > 0);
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

/// The programs of [`random_programs_match_the_interpreter`]: a main loop
/// calling functions that call each other, windows and all.
struct Program {
    rng: Rng,
    code: Vec<u8>,
}

/// Functions of a random program, each in a space of its own.
const FUNCTIONS: u32 = 13;
const SPACE: u32 = 0x200;
/// Literals before the code: function pointers, then data and a device.
const LITERALS: u32 = BASE - 256;
/// GPIO_OUT, which reads back what was written.
const DEVICE: u32 = 0x3FF4_4004;

fn function(i: u32) -> u32 {
    BASE + i * SPACE
}

impl Program {
    fn pc(&self) -> u32 {
        BASE + self.code.len() as u32
    }

    fn put(&mut self, w: u32, len: usize) {
        self.code.extend_from_slice(&w.to_le_bytes()[..len]);
    }

    /// A register to write: not the stack pointer or return address, and
    /// not often one in a window ahead.
    fn dest(&mut self) -> u32 {
        2 + self.rng.below(if self.rng.0 & 0x700 == 0 { 14 } else { 6 })
    }

    fn l32r(&mut self, t: u32, literal: u32) {
        let at = LITERALS + literal * 4;
        let offset = at.wrapping_sub((self.pc() + 3) & !3) >> 2;
        self.put((offset & 0xFFFF) << 8 | t << 4 | 1, 3);
    }

    fn call(&mut self, n: u32, target: u32) {
        let offset = (target.wrapping_sub((self.pc() & !3) + 4) >> 2) & 0x3FFFF;
        self.put(offset << 6 | n << 4 | 5, 3);
    }

    /// Something for function `me` (main: 0) to do.
    fn statement(&mut self, me: u32, depth: u32) {
        let (d, s, t) = (self.dest(), self.dest(), self.dest());
        let imm8 = self.rng.below(256);
        let small = self.rng.below(16) * 4;
        let load = |t: u32, s: u32, imm: u32, r: u32| imm << 16 | r << 12 | s << 8 | t << 4 | 2;
        let sr = |op2: u32, n: u32, t: u32| op2 << 20 | 3 << 16 | n << 8 | t << 4;
        match self.rng.below(26) {
            // ALU, ADDI, EXTUI.
            0..=2 => {
                let op2 = [1, 2, 3, 8, 9, 10, 11, 12, 15][self.rng.below(9) as usize];
                self.put(op2 << 20 | d << 12 | s << 8 | t << 4, 3);
            }
            3 => self.put(load(d, s, imm8, 0xC), 3),
            4 => self.put(5 << 20 | 4 << 16 | d << 12 | 3 << 8 | t << 4, 3),
            // SSR or SSL or SSA8L, then SLL, SRL, SRA or SRC.
            5 => {
                let op = self.rng.below(3);
                self.put(4 << 20 | op << 12 | s << 8, 3);
                let op2 = [8, 9, 10, 11][self.rng.below(4) as usize];
                self.put(op2 << 20 | 1 << 16 | d << 12 | s << 8 | t << 4, 3);
            }
            // The stack frame.
            6 => self.put(load(d, 1, small >> 2 & 3, 2), 3),
            7 => self.put(load(s, 1, small >> 2 & 3, 6), 3),
            // Data through a pointer: loads and stores of each size.
            8 | 9 => {
                self.l32r(d, FUNCTIONS + self.rng.0 as u32 % 3);
                for _ in 0..1 + self.rng.below(3) {
                    let r = [0, 1, 2, 4, 5, 6, 9][self.rng.below(7) as usize];
                    let t = if t == d { 2 + (d - 1) % 6 } else { t };
                    let imm = self.rng.below(32);
                    self.put(load(t, d, imm, r), 3);
                }
            }
            // A device.
            10 => {
                self.l32r(d, FUNCTIONS + 3);
                let t = if t == d { 2 + (d - 1) % 6 } else { t };
                let r = [2, 6][self.rng.below(2) as usize];
                self.put(load(t, d, 0, r), 3);
            }
            // A critical section.
            11 if depth < 2 => {
                let keep = 2 + self.rng.below(2);
                let level = self.rng.below(6);
                self.put(6 << 12 | level << 8 | keep << 4, 3);
                for _ in 0..self.rng.below(3) {
                    let r = 4 + self.rng.below(4);
                    self.put(load(r, r, imm8, 0xC), 3);
                }
                self.put(sr(1, 230, keep), 3);
            }
            // S32C1I, with SCOMPARE1 what may be there.
            12 => {
                self.l32r(d, FUNCTIONS + 1);
                let t = if t == d { 2 + (d - 1) % 6 } else { t };
                self.put(load(t, d, 1, 2), 3);
                if self.rng.below(2) == 0 {
                    self.put(sr(1, 12, t), 3);
                }
                self.put(load(t, d, 1, 0xE), 3);
            }
            // RSR of CCOUNT, PS, SAR, WINDOWBASE, WINDOWSTART or EPC1.
            13 => {
                let n = [234, 230, 3, 72, 73, 177][self.rng.below(6) as usize];
                self.put(sr(0, n, d), 3);
            }
            // An if.
            14 | 15 if depth < 3 => {
                let at = self.code.len();
                self.put(0, 3);
                for _ in 0..1 + self.rng.below(3) {
                    self.statement(me, depth + 1);
                }
                let over = (self.code.len() - at) as u32 - 4;
                let w = if self.rng.below(2) == 0 {
                    let r = [0, 1, 2, 3, 6, 7, 9, 10, 11, 14][self.rng.below(10) as usize];
                    (over & 0xFF) << 16 | r << 12 | s << 8 | t << 4 | 7
                } else {
                    over << 12 | s << 8 | self.rng.below(4) << 6 | 0x16
                };
                if over < 128 {
                    self.code[at..at + 3].copy_from_slice(&w.to_le_bytes()[..3]);
                } else {
                    // Too far for a branch: NOP.
                    self.code[at..at + 3].copy_from_slice(&[0xF0, 0x20, 0x00]);
                }
            }
            // A zero-overhead loop.
            16 if depth == 0 => {
                self.put(load(d, 0, 1 + self.rng.0 as u32 % 5, 0xA), 3);
                let at = self.code.len();
                self.put(0, 3);
                for _ in 0..1 + self.rng.below(4) {
                    let r = 2 + self.rng.below(6);
                    self.put(load(r, r, imm8, 0xC), 3);
                }
                let over = (self.code.len() - at) as u32 - 4;
                let w = over << 16 | 8 << 12 | d << 8 | 0x76;
                self.code[at..at + 3].copy_from_slice(&w.to_le_bytes()[..3]);
            }
            // One of any kind, perhaps skipped, with anything inside.
            20 if depth == 0 => {
                let kind = 8 + self.rng.below(3);
                let count = match self.rng.below(5) {
                    0 if kind != 8 => 0,
                    1 if kind == 10 => 0xFFF,
                    n => 1 + n,
                };
                self.put(
                    (count & 0xFF) << 16 | 0xA << 12 | (count >> 8) << 8 | d << 4 | 2,
                    3,
                );
                let at = self.code.len();
                self.put(0, 3);
                for _ in 0..1 + self.rng.below(3) {
                    self.statement(me, 1);
                }
                let over = (self.code.len() - at) as u32 - 4;
                let w = if over < 256 {
                    over << 16 | kind << 12 | d << 8 | 0x76
                } else {
                    0x00_20F0
                };
                self.code[at..at + 3].copy_from_slice(&w.to_le_bytes()[..3]);
            }
            // Registers an interrupt saves and restores, or takes changed.
            21 => {
                let n = [16, 17, 32, 35, 4, 224, 3, 0, 1, 2, 194, 244, 192, 209];
                let n = n[self.rng.below(14) as usize];
                self.put(sr(0, n, d), 3);
                if n > 2 && self.rng.below(2) == 0 {
                    self.put(load(d, d, imm8, 0xC), 3);
                }
                self.put(sr(1, n, d), 3);
                let user = [231, 232, 234, 236][self.rng.below(4) as usize];
                self.put(14 << 20 | 3 << 16 | s << 12 | user << 4, 3);
                self.put(15 << 20 | 3 << 16 | user << 8 | t << 4, 3);
            }
            // L32E and S32E.
            22 => {
                self.l32r(d, FUNCTIONS + 2);
                let t = if t == d { 2 + (d - 1) % 6 } else { t };
                let op2 = 4 * self.rng.below(2);
                let r = self.rng.below(16);
                self.put(op2 << 20 | 9 << 16 | r << 12 | d << 8 | t << 4, 3);
            }
            // Every other window spilled, as an interrupt has it.
            23 => {
                for turn in [3, 3, 3, 3, 4] {
                    self.put(0x10_CCC0, 3);
                    self.put(0x40_8000 | turn << 4, 3);
                }
            }
            // A look around from other windows.
            24 => {
                let turn = 1 + self.rng.below(7);
                self.put(0x40_8000 | turn << 4, 3);
                for _ in 0..1 + self.rng.below(3) {
                    let r = self.rng.below(16);
                    self.put(1 << 20 | r << 12 | r << 8 | r << 4, 3);
                }
                self.put(0x40_8000 | (16 - turn) << 4, 3);
            }
            // PS with EXCM or WOE the other way for a while.
            25 => {
                // No window in reach to spill, as none would be checked.
                self.put(0x10_CCC0, 3);
                self.put(sr(0, 230, 2), 3);
                if self.rng.below(2) == 0 {
                    self.put(load(3, 0, 16, 0xA), 3);
                } else {
                    // MOVI.N a3, 1; SLLI a3, a3, 18.
                    self.put(0x130C, 2);
                    self.put(1 << 16 | 3 << 12 | 3 << 8 | (32 - 18) << 4, 3);
                }
                self.put(3 << 20 | 3 << 12 | 3 << 8 | 2 << 4, 3);
                self.put(sr(1, 230, 3), 3);
                for _ in 0..self.rng.below(4) {
                    let r = 4 + self.rng.below(4);
                    self.put(load(r, r, imm8, 0xC), 3);
                }
                self.put(sr(1, 230, 2), 3);
            }
            // A call to a later function, by name or by pointer.
            _ if me + 1 < FUNCTIONS => {
                let n = [2, 2, 2, 1, 3][self.rng.below(5) as usize];
                let callee = me + 1 + self.rng.below((FUNCTIONS - me - 1).min(3));
                self.put(s << 8 | s << 4 | (n * 4 + 2) << 12 | 2 << 20, 3);
                if self.rng.below(4) == 0 {
                    self.l32r(n * 4 + 3, callee);
                    self.put(3 << 6 | n << 4 | (n * 4 + 3) << 8, 3);
                } else {
                    self.call(n, function(callee));
                }
            }
            _ => self.put(0xF03D, 2),
        }
    }

    fn new(seed: u64) -> Program {
        let mut p = Program {
            rng: Rng(seed),
            code: Vec::new(),
        };
        for me in 0..FUNCTIONS {
            p.code.resize((me * SPACE) as usize, 0);
            if me > 0 {
                // Room for the save area of a caller by CALL12.
                let frame = 6 + p.rng.below(4) * 2;
                p.put(frame << 12 | 1 << 8 | 0x36, 3);
            } else {
                // The main loop counts in a7, which its calls do not touch.
                p.put(0x01_C772, 3);
            }

            let start = p.pc();
            for _ in 0..2 + p.rng.below(8) {
                if p.pc() - start < SPACE - 0xA0 {
                    p.statement(me, 0);
                }
            }
            if me > 0 {
                p.put(0xF01D, 2);
            } else {
                let offset = BASE.wrapping_sub(p.pc() + 4) & 0x3FFFF;
                p.put(offset << 6 | 6, 3);
            }
            assert!(p.code.len() <= ((me + 1) * SPACE) as usize, "too long");
        }
        p
    }

    fn machine(&self, seed: u64) -> Machine {
        let mut m = machine(seed, &self.code);
        for (offset, vector) in interp::CANONICAL_VECTORS {
            m.bus.mem.load(VECBASE + offset, vector).unwrap();
        }
        // WSR.CCOMPARE0 a0; RFE.
        m.bus
            .mem
            .load(VECBASE + 0x300, &[0x00, 0xF0, 0x13, 0x00, 0x30, 0x00])
            .unwrap();
        let data = [DRAM + 0x100, DRAM + 0x1000 - 32, DRAM + 0x200, DEVICE];
        let literals = (0..FUNCTIONS).map(function).chain(data);
        for (i, v) in literals.enumerate() {
            m.bus.mem.ram_write32(LITERALS + i as u32 * 4, v);
        }
        // The stack, holding pointers into itself.
        for i in 0..0x400 {
            m.bus.mem.ram_write32(DRAM + 0x4000 + i * 4, DRAM + 0x4040);
        }

        let cpu = &mut m.cpu;
        cpu.ar.set_all(&[DRAM + 0x4C00; 64]);
        cpu.windowbase = 0;
        cpu.windowstart = 1;
        cpu.ps = ps::WOE;
        cpu.real_window_vectors = true;
        cpu.lcount = 0;
        cpu.interrupt = 0;
        cpu.intenable = 1 << 6;
        cpu.ccompare = [0; 3];
        cpu.next_timer_event = u32::MAX;
        cpu.window_hazard_refresh();
        m
    }
}

/// Programs of functions that call each other through every size of window,
/// overflowing and underflowing as they go, with branches, loops, critical
/// sections, devices and function pointers, a timer interrupt now and then,
/// and batches of every length: hot, so recorded, linked and run as chains.
#[test]
fn random_programs_match_the_interpreter() {
    use crate::stubs::RomStubs;

    let mut translated = 0;
    let mut slow = 0;
    let mut linked = 0;
    for case in 0..250u64 {
        let seed = 0x1234_5678_9ABC_DEF1 ^ (case * 0x1_0000_0001_0001);
        let program = Program::new(seed);
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 3;
        let mut machines = [program.machine(seed), program.machine(seed)];
        let mut stubs = RomStubs::new(&mut machines[0].bus);
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);

        let mut rng = Rng(seed ^ 0x5555);
        for round in 0..400 {
            if rng.below(6) == 0 && jit_m.cpu.ps & ps::EXCM == 0 {
                let at = jit_m.cpu.ccount.wrapping_add(1 + rng.below(300));
                for m in [&mut *jit_m, &mut *interp_m] {
                    m.cpu.ccompare[0] = at;
                    interp::recompute_next_timer(&mut m.cpu, &mut m.bus);
                }
            }
            let most = if rng.below(4) == 0 { 20 } else { 600 };
            let room = 1 + rng.below(most);

            let mut before = String::new();
            let mut ran = 0;
            while ran < room {
                before = full_state(jit_m);
                let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, room - ran);
                let steps = if k == 0 {
                    assert_eq!(full_state(jit_m), before, "declining changed state");
                    interp::step_dispatch_in(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, room - ran)
                        .max(1) as u32
                } else {
                    k
                };
                let end = ran + steps;
                while ran < end {
                    let r = interp::step_dispatch_in(
                        &mut interp_m.cpu,
                        &mut interp_m.bus,
                        &mut stubs,
                        room - ran,
                    );
                    ran += r.max(1) as u32;
                }
                assert_eq!(ran, end, "case {case} round {round}: dispatch counts");
                assert_eq!(
                    full_state(interp_m),
                    full_state(jit_m),
                    "case {case} round {round}: {steps} instructions from {before}"
                );
                for m in [&mut *interp_m, &mut *jit_m] {
                    m.cpu.core_handoff = false;
                }
            }
            assert!(!jit_m.cpu.exception, "case {case}: stopped, from {before}");
        }
        if let Some(diff) = memory_differs(interp_m, jit_m) {
            panic!("case {case}: {diff}");
        }
        translated += jit.stats.instructions;
        slow += jit.stats.slow;
        linked += jit.stats.linked;
    }

    eprintln!("{translated} instructions translated, {slow} not, {linked} links");
    assert!(translated > 10_000_000, "only {translated} translated");
    assert!(linked > 1_000, "only {linked} links");
}

/// Run both machines for some rounds, comparing them after each.
fn run_both(jit: &mut Jit, interp_m: &mut Machine, jit_m: &mut Machine, rounds: u32, room: u32) {
    for round in 0..rounds {
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, room);
        assert!(k <= room, "round {round}: {k} of {room}");
        if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks);
        }
        for _ in 0..k.max(1) {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
    }
    if let Some(diff) = memory_differs(interp_m, jit_m) {
        panic!("{diff}");
    }
}

/// A quiet machine in window 0, windows checked and vectored.
fn quiet(seed: u64, code: &[u8]) -> Machine {
    let mut m = machine(seed, code);
    let cpu = &mut m.cpu;
    cpu.ar.set_all(&[DRAM + 0x400; 64]);
    cpu.windowbase = 0;
    cpu.windowstart = 1;
    cpu.ps = ps::WOE;
    cpu.real_window_vectors = true;
    cpu.lcount = 0;
    cpu.interrupt = 0;
    cpu.next_timer_event = u32::MAX;
    cpu.window_hazard_refresh();
    m
}

/// ENTRY into a window that is live overflows. The CALL before it usually
/// has already, having written to that window; here nothing has.
#[test]
fn entry_into_a_live_window_overflows() {
    // ENTRY a1, 32; ADDI.N a2, a2, 1; ADDI.N a2, a2, 1; J to the ADDI.N.
    let mut code = vec![0x36, 0x41, 0x00, 0x1B, 0x22, 0x1B, 0x22];
    let j = 6 | (BASE.wrapping_add(3).wrapping_sub(BASE + 7 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    for live in 1..=4u32 {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [(); 3].map(|_| quiet(17, &code));
        for (i, m) in machines.iter_mut().enumerate() {
            m.cpu.ps |= 2 << ps::CALLINC_SHIFT;
            if i > 0 {
                m.cpu.windowstart |= 1 << live;
                m.cpu.window_hazard_refresh();
            }
        }
        let [warm, interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut warm.bus);
        jit.run(&mut warm.cpu, &mut warm.bus, &mut NoHooks, 1000);
        assert!(jit.by_key.contains_key(&BASE), "ENTRY has no trace");

        jit.mark_code_in(&mut jit_m.bus);
        for m in [&mut *interp_m, &mut *jit_m] {
            m.cpu.epc[0] = 0;
        }
        run_both(&mut jit, interp_m, jit_m, 1, 50);
        assert_eq!(jit_m.cpu.epc[0] == BASE, live <= 2, "window {live} live");
    }
}

/// A hot loop whose store comes to hit its own code, from a pointer to it or
/// from one in the page before: what runs next is the new code.
#[test]
fn stores_to_translated_code_take_effect() {
    // S32I a5, a2, 0; ADDI a4, a4, 1; J BASE.
    let code = [
        0x52, 0x62, 0x00, 0x42, 0xC4, 0x01, 0x86, 0xFD, 0xFF, 0, 0, 0,
    ];
    // At BASE + 4: the rest of ADDI a4, a4, 1 becomes ADDI a4, a4, 7.
    let patch = u32::from_le_bytes([0xC4, 0x07, 0x86, 0xFD]);
    for offset in [0, 0x3FC] {
        let mut code = code.to_vec();
        code[2] = (offset / 4) as u8;
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [quiet(18, &code), quiet(18, &code)];
        for m in &mut machines {
            m.cpu.ar[5] = patch;
        }
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);
        run_both(&mut jit, interp_m, jit_m, 8, 50);
        assert!(jit.stats.instructions > 0, "nothing translated");

        for m in [&mut *interp_m, &mut *jit_m] {
            m.cpu.ar[2] = BASE + 4 - offset;
            m.cpu.ar[4] = 0;
        }
        run_both(&mut jit, interp_m, jit_m, 8, 50);
        assert!(jit.stats.invalidations > 0, "no trace was dropped");
        assert_eq!(jit_m.bus.mem.ram_read32(BASE + 4), Some(patch));
    }
}

/// An access too far from the pointer it is computed from for the
/// pointer's page to say where it lies: past the end of the data SRAM, well
/// into the ROM.
#[test]
fn far_offsets_are_looked_up_afresh() {
    // L32I a3, a2, 0; ADDMI a6, a2, 0x3000; L32I a4, a6, 0; J BASE.
    let mut code = vec![0x32, 0x22, 0x00, 0x62, 0xD2, 0x30, 0x42, 0x26, 0x00];
    let j = 6 | (BASE.wrapping_sub(BASE + 9 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [quiet(19, &code), quiet(19, &code)];
    for m in &mut machines {
        m.cpu.ar[2] = 0x3FFF_E010;
        m.bus.mem.load(0x4000_1010, &[1, 2, 3, 4]).unwrap();
        // What follows the data SRAM in the backing store.
        m.bus.mem.load(0x4007_1010, &[5, 6, 7, 8]).unwrap();
    }
    let [interp_m, jit_m] = &mut machines;
    jit.sync_all(&mut jit_m.bus);
    run_both(&mut jit, interp_m, jit_m, 8, 50);
    assert!(jit.stats.instructions > 0, "nothing translated");
    assert_eq!(jit_m.cpu.ar[4], 0x0403_0201);
}

/// Two cores taking turns on one bus, each with a device timer and a compare
/// whose interrupts it counts and times: event passes foreseen to change
/// nothing are passed over in `run_accel`, and every other one comes where
/// single dispatches, which make them all, have it.
#[test]
fn skipped_event_passes_change_nothing() {
    skipped_event_passes(false);
}

/// The same, with a loop that comes round to where it began: an orbit moved
/// along must stop where an event pass comes late.
#[test]
fn orbits_stop_for_event_passes() {
    skipped_event_passes(true);
}

fn skipped_event_passes(orbit: bool) {
    use crate::stubs::RomStubs;

    // WSR.WINDOWSTART a0, for the next access past a3 to fault;
    // ADDI.N a2, a2, 1; ADD.N a3, a3, a2; S32I.N a3, a8, 0;
    // L32I.N a9, a8, 4; ADD.N a9, a9, a3; S32I.N a9, a8, 4;
    // EXTUI a7, a2, 0, 6; BNEZ a7, BASE; L32I a9, a13, 4; J BASE.
    let code = [
        0x00, 0x49, 0x13, 0x1B, 0x22, 0x2A, 0x33, 0x39, 0x08, 0x98, 0x18, 0x3A, 0x99, 0x99, 0x18,
        0x20, 0x70, 0x54, 0x56, 0xA7, 0xFE, 0x92, 0x2D, 0x01, 0x06, 0xF9, 0xFF,
    ];
    // MOVI.N a14, 7; CALL12 F; J BASE; then, aligned, F: ENTRY a1, 48;
    // BEQZ.N a2, 1f; ADDI.N a14, a2, -1; CALL12 F; 1: RETW.N.
    let round = [
        0x0C, 0x7E, 0xB5, 0x00, 0x00, 0xC6, 0xFD, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x36, 0x61, 0x00,
        0x8C, 0x32, 0x0B, 0xE2, 0xB5, 0xFF, 0xFF, 0x1D, 0xF0,
    ];
    let code: &[u8] = if orbit { &round } else { &code };
    // As the other, but with MISC2 for the period, counting in MISC3, and
    // a2 and a3 kept in MISC0 and MISC1: any window may be the one to use.
    // It sets both timers' alarms again and clears their interrupts, by
    // literals before the code.
    let literal = |at: u32, n: u32, t: u32| {
        let pc = VECBASE + crate::cpu::vecofs::KERNEL_EXC + at;
        let offset = (BASE - 64 + n * 4).wrapping_sub((pc + 3) & !3) >> 2;
        (offset & 0xFFFF) << 8 | t << 4 | 1
    };
    let sr = |write: u32, n: u32, t: u32| write << 20 | 3 << 16 | n << 8 | t << 4;
    let round_handler: Vec<u8> = [
        sr(1, 244, 2),
        sr(1, 245, 3),
        sr(0, 234, 2),
        sr(0, 246, 3),
        8 << 20 | 2 << 12 | 2 << 8 | 3 << 4,
        sr(1, 240, 2),
        sr(0, 247, 2),
        1 << 16 | 0xC << 12 | 2 << 8 | 2 << 4 | 2,
        sr(1, 247, 2),
        literal(27, 0, 2),
        literal(30, 1, 3),
        6 << 12 | 2 << 8 | 3 << 4 | 2,
        9 << 16 | 6 << 12 | 2 << 8 | 3 << 4 | 2,
        literal(39, 2, 3),
        0x29 << 16 | 6 << 12 | 2 << 8 | 3 << 4 | 2,
        sr(0, 244, 2),
        sr(0, 245, 3),
        0x00_3000,
    ]
    .iter()
    .flat_map(|w: &u32| w.to_le_bytes()[..3].to_vec())
    .collect();
    // RSR.CCOUNT a4; ADD.N a5, a5, a4; SLLI a5, a5, 1; ADDI.N a10, a10, 1;
    // S32I.N a12, a11, 0; S32I.N a14, a13, 0; ADD a6, a4, a15;
    // WSR.CCOMPARE0 a6; RFE.
    let handler = [
        0x40, 0xEA, 0x03, 0x4A, 0x55, 0xF0, 0x55, 0x11, 0x1B, 0xAA, 0xC9, 0x0B, 0xE9, 0x0D, 0xF0,
        0x64, 0x80, 0x60, 0xF0, 0x13, 0x00, 0x30, 0x00,
    ];
    const TIMG0: u32 = 0x3FF5_F000;
    const DPORT: u32 = 0x3FF0_0000;
    const TIMER_LINES: [u32; 2] = [2, 3];
    // Enabled, counting up, reloading, divided by 2, level interrupt, alarm.
    const TIMER_CONFIG: u32 = 0b111 << 29 | 2 << 13 | 1 << 11 | 1 << 10;

    let new = |seed: u64| {
        let mut rng = Rng(seed);
        let Machine { cpu, mut bus } = quiet(seed, code);
        bus.mem
            .load(
                VECBASE + crate::cpu::vecofs::KERNEL_EXC,
                if orbit { &round_handler } else { &handler },
            )
            .unwrap();
        if orbit {
            for (offset, vector) in interp::CANONICAL_VECTORS {
                bus.mem.load(VECBASE + offset, vector).unwrap();
            }
            bus.mem.ram_write32(BASE - 64, TIMG0);
            bus.mem.ram_write32(BASE - 60, TIMER_CONFIG);
            bus.mem.ram_write32(BASE - 56, 0b11);
            for at in (DRAM + 0x1000..DRAM + 0x5000).step_by(4) {
                bus.mem.ram_write32(at, at & !0xFFF | 0x800);
            }
        } else {
            // Window overflow vectors of just RFWO.
            for vector in [0x000, 0x080, 0x100] {
                bus.mem.load(VECBASE + vector, &[0x00, 0x34, 0x00]).unwrap();
            }
        }
        let start = rng.below(1 << 30);
        bus.periph.attach([start; 2]);

        let mut cpus = [0, 1].map(|core| {
            let mut c = cpu.clone();
            c.core_id = core;
            c.prid = [0xCDCD, 0xABAB][core as usize];
            c.ccount = start;
            c.intenable = 1 << 6 | 1 << TIMER_LINES[core as usize];
            c.ar[0] = 0b11;
            c.ar[8] = DRAM + 0x100 * (core + 1);
            c.ar[11] = TIMG0 + 0xA4;
            c.ar[12] = 1 << core;
            c.ar[13] = TIMG0 + 0x24 * core;
            c.ar[14] = TIMER_CONFIG;
            c.ar[15] = 500 + rng.below(20_000);
            if orbit {
                c.misc[2] = 20_000 + rng.below(20_000);
                c.ccompare[0] = start.wrapping_add(c.misc[2]);
                c.seed_entry_link = false;
                c.ar.set_all(&[DRAM + 0x1000 + 0x2000 * core + 0x1800; 64]);
            }
            c
        });

        // The timer group's clock, which starts off.
        let clock = crate::periph::dport::TIMG0_MODULE_BIT;
        assert!(bus.periph.write(&mut bus.mem, DPORT + 0xC0, clock, 4));
        for core in 0..2u32 {
            let map = DPORT + [0x104, 0x218][core as usize] + (14 + core) * 4;
            let timer = TIMG0 + 0x24 * core;
            let alarm = if orbit {
                50 + rng.below(500)
            } else {
                20 + rng.below(300)
            };
            for (addr, v) in [
                (map, TIMER_LINES[core as usize]),
                (TIMG0 + 0x98, 3),
                (timer + 0x10, alarm),
                (timer, TIMER_CONFIG),
            ] {
                assert!(bus.periph.write(&mut bus.mem, addr, v, 4));
            }
        }
        for c in &mut cpus {
            interp::recompute_next_timer(c, &mut bus);
            assert_ne!(c.next_timer_event, u32::MAX, "no device timer runs");
        }
        (cpus, bus)
    };

    let mut overdue = 0;
    let (mut moves, mut late) = (0, 0);
    for case in 0..40u64 {
        let seed = 0x9E37_79B9_7F4A_7C15 ^ (case * 0x1_0001);
        let mut rng = Rng(seed ^ 0x3333);
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 3;
        let mut single = new(seed);
        let mut plain = new(seed);
        let mut jitted = new(seed);
        jit.sync_all(&mut jitted.1);
        let mut hooks = RomStubs::new(&mut single.1);

        for round in 0..if orbit { 1500 } else { 600 } {
            let core = round & 1;
            let most = match rng.below(3) {
                0 => 50,
                1 if !orbit => 1000,
                _ => 20_000,
            };
            let mut room = 1 + rng.below(most) as i32;
            let (cpus, bus) = &mut single;

            // Often to where an event is due: a window fault there leaves
            // it overdue, as its dispatch does not look at the timers.
            let c = &cpus[core];
            let due = c.next_timer_event.wrapping_sub(c.ccount) as i32;
            if rng.below(2) == 0 && (1..50_000).contains(&due) {
                room = due;
            }
            let mut ran = 0;
            while ran < room {
                let left = (room - ran) as u32;
                let r = interp::step_dispatch_in(&mut cpus[core], bus, &mut hooks, left);
                assert!(r >= 0, "case {case} round {round}");
                ran += r.max(1);
            }
            let c = &cpus[core];
            overdue += (c.next_timer_event.wrapping_sub(c.ccount) as i32 <= 0) as u32;

            let (cpus, bus) = &mut plain;
            let ran = interp::run(&mut cpus[core], bus, &mut hooks, room);
            assert_eq!(ran, room, "case {case} round {round}");
            let (cpus, bus) = &mut jitted;
            let ran = interp::run_accel(&mut cpus[core], bus, &mut hooks, &mut jit, room);
            assert_eq!(ran, room, "case {case} round {round}, JIT");

            let state = |(cpus, bus): &([Cpu; 2], Bus)| {
                let c = &cpus[core];
                let p = &bus.periph;
                format!(
                    "ccount {:#x} pc {:#x} ps {:#x} ws {:#x} epc {:#x} intr {:#x} next {:#x} \
                     ar {:x?} lines {:x?} clocks {:?}",
                    c.ccount,
                    c.pc,
                    c.ps,
                    c.windowstart,
                    c.epc[0],
                    c.interrupt,
                    c.next_timer_event,
                    c.ar.all(),
                    p.cores.each_ref().map(|link| link.lines),
                    [&p.event_clock, &p.timg_clock].map(|c| c.peek(p.ccounts())),
                )
            };
            let want = state(&single);
            assert_eq!(want, state(&plain), "case {case} round {round}: {room}");
            assert_eq!(
                want,
                state(&jitted),
                "case {case} round {round}: {room}, JIT"
            );
        }
        for c in &single.0 {
            let interrupts = if orbit { c.misc[3] } else { c.ar[10] };
            let enough = if orbit { 10 } else { 100 };
            assert!(
                interrupts > enough,
                "case {case}: only {interrupts} interrupts"
            );
        }
        assert!(jit.stats.instructions > 0, "nothing translated");
        for stats in jit.orbit_stats() {
            moves += stats.moves;
            late += stats.late;
        }
    }
    if orbit {
        eprintln!("{moves} moves along orbits, {late} up to a late event pass");
        assert!(moves > 1000, "only {moves} moves along an orbit");
        assert!(late > 50, "only {late} of them to a late event pass");
    }
    assert!(
        overdue > 100,
        "only {overdue} batches left an event overdue"
    );
}

/// Warm `jit` up on one machine, then run what it compiled on another and
/// compare that with single dispatches on a third. Returns the instructions
/// the first run made.
fn run_warm(jit: &mut Jit, machines: &mut [Machine; 3], rounds: u32) -> u32 {
    let [warm, interp_m, jit_m] = machines;
    jit.sync_all(&mut warm.bus);
    for _ in 0..4 {
        if jit.run(&mut warm.cpu, &mut warm.bus, &mut NoHooks, 100) == 0 {
            interp::step_dispatch(&mut warm.cpu, &mut warm.bus, &mut NoHooks);
        }
    }

    jit.mark_code_in(&mut jit_m.bus);
    let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut NoHooks, 100);
    for _ in 0..k {
        interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut NoHooks);
    }
    assert_eq!(full_state(interp_m), full_state(jit_m), "after {k}");
    run_both(jit, interp_m, jit_m, rounds, 100);
    k
}

/// A device store that raises an interrupt line, in a trace recorded when it
/// did not: the interrupt comes right after it, unless PS masks it.
#[test]
fn stores_that_raise_interrupts_end_the_trace() {
    // S32I a12, a11, 0; ADDI a3, a3, 1 (six times); J BASE.
    let mut code = vec![0xC2, 0x6B, 0x00];
    for _ in 0..6 {
        code.extend_from_slice(&[0x32, 0xC3, 0x01]);
    }
    let j = 6 | (BASE.wrapping_sub(BASE + 21 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    const DPORT: u32 = 0x3FF0_0000;
    for masked in [false, true] {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [(); 3].map(|_| quiet(20, &code));
        for (i, m) in machines.iter_mut().enumerate() {
            // DPORT_CPU_INTR_FROM_CPU_0 to line 2; the handler is J to itself.
            let map = DPORT + 0x104 + 24 * 4;
            assert!(m.bus.periph.write(&mut m.bus.mem, map, 2, 4));
            let handler = VECBASE + crate::cpu::vecofs::KERNEL_EXC;
            m.bus.mem.load(handler, &[0x06, 0xFF, 0xFF]).unwrap();

            let c = &mut m.cpu;
            c.core_id = 0;
            c.prid = 0xCDCD;
            c.irq_check = false;
            c.intenable = 1 << 2;
            c.ps |= masked as u32;
            c.ar[11] = DPORT + 0xDC;
            c.ar[12] = (i > 0) as u32;
        }

        let k = run_warm(&mut jit, &mut machines, 4);
        assert_eq!(k == 1, !masked, "{k} instructions, masked: {masked}");
        let c = &machines[2].cpu;
        assert_ne!(c.interrupt & 1 << 2, 0, "no interrupt");
        assert_eq!(c.epc[0] == BASE + 3, !masked);
    }
}

/// A trace recorded round a loop, run where the active loop is another: one
/// that ends elsewhere, or begins elsewhere, or none.
#[test]
fn loop_ends_are_the_active_loops() {
    // ADDI a3, a3, 1 (four times), where the loop ends; ADDI a4, a4, 1;
    // J BASE.
    let mut code = [0x32, 0xC3, 0x01].repeat(4);
    code.extend_from_slice(&[0x42, 0xC4, 0x01]);
    let j = 6 | (BASE.wrapping_sub(BASE + 15 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    let end = BASE + 12;
    for (lbeg, lend, lcount) in [
        (BASE, end, 5),
        (BASE, BASE + 0x200, 5),
        (BASE + 3, end, 5),
        (BASE + 3, end, 1),
        (BASE, end, 0),
    ] {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [(); 3].map(|_| quiet(21, &code));
        for (i, m) in machines.iter_mut().enumerate() {
            let c = &mut m.cpu;
            (c.lbeg, c.lend, c.lcount) = if i == 0 {
                (BASE, end, 1000)
            } else {
                (lbeg, lend, lcount)
            };
        }
        let k = run_warm(&mut jit, &mut machines, 12);
        assert!(k >= 4, "{lbeg:#x} {lend:#x} {lcount}: only {k} ran");
    }
}

/// ROTW to a window that was live when the trace was recorded and need not
/// be now, then ENTRY or RETW from there.
#[test]
fn rotw_may_come_to_a_dead_window() {
    // ROTW 1; ADDI.N a3, a3, 1; then ENTRY a1, 32 or RETW.N.
    let rotw = [0x10, 0x80, 0x40, 0x1B, 0x33];
    for last in [&[0x36, 0x41, 0x00][..], &[0x1D, 0xF0]] {
        let code = [&rotw[..], last].concat();
        for live in 0..16 {
            let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
            jit.threshold = 1;
            let mut machines = [(); 3].map(|_| quiet(22, &code));
            for (i, m) in machines.iter_mut().enumerate() {
                let c = &mut m.cpu;
                c.ps |= 1 << ps::CALLINC_SHIFT;
                c.windowstart = if i == 0 { 0b11 } else { 1 | live << 1 };
                // The a0 that RETW.N finds: back to window 0, at BASE.
                c.ar[4] = 1 << 30 | BASE & 0x3FFF_FFFF;
                c.window_hazard_refresh();
            }
            let k = run_warm(&mut jit, &mut machines, 0);
            assert!(k > 0, "nothing ran, windows {live:#06b} live");
        }
    }
}

/// PS bits that mean nothing, which flexe keeps as written: there all along,
/// or from a WSR in a trace recorded when it did not set them. Traces store
/// single bytes of PS, which such bits are in.
#[test]
fn reserved_ps_bits_stay() {
    // F = BASE: ENTRY a1, 32; RETW.N.
    // C: WSR.PS a5; D: CALL8 F; ADDI.N a4, a4, 1; EXTUI a6, a4, 0, 5;
    // BNEZ a6, D; J C. D's turns are too many for a trace with the WSR.
    let c = BASE + 16;
    let call = 5 | 2 << 4 | ((BASE.wrapping_sub(c + 4) >> 2) & 0x3FFFF) << 6;
    let extui = 4 << 20 | 4 << 16 | 6 << 12 | 4 << 4;
    let bnez = 6 | 1 << 4 | 1 << 6 | 6 << 8 | ((c + 3).wrapping_sub(c + 11 + 4) & 0xFFF) << 12;
    let jump = 6 | (c.wrapping_sub(c + 14 + 4) & 0x3FFFF) << 6;
    let mut code = vec![0x36, 0x41, 0x00, 0x1D, 0xF0];
    code.resize(16, 0);
    code.extend_from_slice(&[0x50, 0xE6, 0x13]);
    code.extend_from_slice(&u32::to_le_bytes(call)[..3]);
    code.extend_from_slice(&[0x1B, 0x44]);
    for insn in [extui, bnez, jump] {
        code.extend_from_slice(&u32::to_le_bytes(insn)[..3]);
    }

    for bits in [0, 1 << 12, 1 << 15, 1 << 19, 1 << 23, 1 << 24, 0xFFF8_F000] {
        // From D with the bits set already, or from the J, whose trace has
        // the WSR and is linked to D's.
        for from in [c + 3, c + 14] {
            let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
            jit.threshold = 1;
            let mut machines = [(); 3].map(|_| quiet(23, &code));
            for (i, m) in machines.iter_mut().enumerate() {
                for (offset, vector) in interp::CANONICAL_VECTORS {
                    m.bus.mem.load(VECBASE + offset, vector).unwrap();
                }
                m.cpu.pc = from;
                m.cpu.ar[5] = ps::WOE | if i == 0 { 0 } else { bits };
                if from == c + 3 {
                    m.cpu.ps = m.cpu.ar[5];
                }
            }
            let warm = &mut machines[0];
            jit.sync_all(&mut warm.bus);
            for _ in 0..40 {
                if jit.run(&mut warm.cpu, &mut warm.bus, &mut NoHooks, 100) == 0 {
                    interp::step_dispatch(&mut warm.cpu, &mut warm.bus, &mut NoHooks);
                }
            }

            jit.mark_code_in(&mut machines[2].bus);
            let [_, interp_m, jit_m] = &mut machines;
            for room in 20..80 {
                run_both(&mut jit, interp_m, jit_m, 1, room);
            }
            assert!(jit.stats.instructions > 0, "nothing translated");
            assert_eq!(machines[2].cpu.ps & 0xFFF8_F000, bits);
        }
    }
}

/// A function's end, recorded returning from one size of call, returning
/// from each, to the same place and to another, with every set of windows
/// before it live.
#[test]
fn returns_from_other_call_sizes() {
    // ADDI.N a2, a2, 1; RETW.N. At RETURNS: ADDI.N a4, a4, 1; J to it.
    const RETURNS: [u32; 2] = [BASE + 0x40, BASE + 0x80];
    let mut code = vec![0u8; 0x88];
    code[..4].copy_from_slice(&[0x1B, 0x22, 0x1D, 0xF0]);
    for to in RETURNS {
        let at = (to - BASE) as usize;
        let jump = 6 | (to.wrapping_sub(to + 2 + 4) & 0x3FFFF) << 6;
        code[at..at + 2].copy_from_slice(&[0x1B, 0x44]);
        code[at + 2..at + 5].copy_from_slice(&u32::to_le_bytes(jump)[..3]);
    }

    for size in 1..=3 {
        for live in 0..8 {
            for to in RETURNS {
                let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
                jit.threshold = 1;
                let mut machines = [(); 3].map(|_| quiet(24, &code));
                for (i, m) in machines.iter_mut().enumerate() {
                    let (size, live, to) = match i {
                        0 => (2, 1 << 1, RETURNS[0]),
                        _ => (size, live, to),
                    };
                    let c = &mut m.cpu;
                    c.windowbase = 3;
                    c.windowstart = 1 << 3 | live;
                    c.ar[12] = size << 30 | to & 0x3FFF_FFFF;
                    c.window_hazard_refresh();
                }
                let k = run_warm(&mut jit, &mut machines, 0);
                if live == 1 << (3 - size) {
                    let c = &machines[2].cpu;
                    assert!(k > 1 && c.windowbase == 3 - size, "size {size}: {k} ran");
                }
            }
        }
    }
}

/// A device store that sets an alarm, in a trace recorded when that was far
/// off: the interrupt comes when it is due, in the trace or after it.
#[test]
fn stores_that_bring_events_near_stop_in_time() {
    // S32I a12, a11, 0; ADDI a3, a3, 1 (40 times); J BASE.
    let mut code = vec![0xC2, 0x6B, 0x00];
    code.extend([0x32, 0xC3, 0x01].repeat(40));
    let j = 6 | (BASE.wrapping_sub(BASE + 123 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    const DPORT: u32 = 0x3FF0_0000;
    const LACT: u32 = 0x3FF5_F070;
    let mut inside = 0;
    for ticks in 1..12 {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [(); 3].map(|_| quiet(25, &code));
        for (i, m) in machines.iter_mut().enumerate() {
            let c = &mut m.cpu;
            (c.core_id, c.prid) = (0, 0xCDCD);
            c.intenable = 1 << 2;
            c.ar[11] = LACT + 0x14;
            c.ar[12] = if i == 0 { 1 << 30 } else { ticks };

            // LACT's level interrupt to line 2; the handler is J to itself.
            let (p, mem) = (&mut m.bus.periph, &mut m.bus.mem);
            p.attach([c.ccount; 2]);
            assert!(p.write(mem, DPORT + 0xC0, u32::MAX, 4));
            p.write(mem, DPORT + 0x104 + 17 * 4, 2, 4);
            p.write(mem, LACT + 0x28, 1 << 3, 4);
            p.write(mem, LACT + 0x14, 1 << 30, 4);
            p.write(mem, LACT, 3 << 30 | 2 << 13 | 1 << 11 | 1 << 10, 4);
            let handler = VECBASE + crate::cpu::vecofs::KERNEL_EXC;
            mem.load(handler, &[0x06, 0xFF, 0xFF]).unwrap();
        }

        run_warm(&mut jit, &mut machines, 4);
        assert!(jit.stats.instructions > 0, "nothing translated");
        let epc = machines[2].cpu.epc[0];
        assert!((BASE..BASE + 126).contains(&epc), "no interrupt");
        inside += (epc > BASE + 3 && epc < BASE + 120) as u32;
    }
    assert!(inside > 4, "only {inside} came inside the trace");
}

/// The external RAM is taken to be where it starts out, until the guest has
/// the ROM remap it: before or after traces that use it are made.
#[test]
fn remapped_external_ram_is_where_it_is_mapped() {
    use crate::target::Backing;

    // L32I a4, a2, 0; ADDI a4, a4, 1; S32I a4, a2, 0; L32I a5, a2, 4; J BASE.
    let mut code = vec![
        0x42, 0x22, 0x00, 0x42, 0xC4, 0x01, 0x42, 0x62, 0x00, 0x52, 0x22, 0x01,
    ];
    let j = 6 | (BASE.wrapping_sub(BASE + 12 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    const PAGE: u32 = crate::target::DATA_PSRAM.start + 0x3000;
    for moved_first in [false, true] {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [quiet(28, &code), quiet(28, &code)];
        for m in &mut machines {
            m.cpu.ar[2] = PAGE + 0x800;
            for page in 0..16 {
                let at = crate::target::DATA_PSRAM.start + page * 0x1000 + 0x800;
                assert!(m.bus.mem.ram_write32(at, page * 1000));
                m.bus.mem.ram_write32(at + 4, page);
            }
        }

        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);
        for to in [3, 7, 11] {
            if to != 3 || moved_first {
                for m in [&mut *interp_m, &mut *jit_m] {
                    let (to, size) = ((to + 1) * 0x1000, 0x1000);
                    let mem = &mut m.bus.mem;
                    mem.map_backing_range(PAGE, Backing::Psram, to, size)
                        .unwrap();
                }
            }
            let before = jit.stats.instructions;
            run_both(&mut jit, interp_m, jit_m, 12, 50);
            assert!(jit.stats.instructions > before + 100, "traces did not run");
        }
    }
}

/// Branches on registers with values that the trace knows, at its end: each
/// kind goes the way the interpreter's does.
#[test]
fn branches_on_constants() {
    // MOVI a3, x; MOVI a4, y; ADDI a5, a5, 1; the branch, to BASE; J BASE.
    const BACK: u32 = -13i32 as u32;
    let mut branches = Vec::new();
    for r in 0..16 {
        branches.push(7 | 4 << 4 | 3 << 8 | r << 12 | (BACK & 0xFF) << 16);
    }
    for m in 0..4 {
        // BEQZ and its like; BEQI and its like, with 7; BLTUI and BGEUI.
        branches.push(6 | 1 << 4 | m << 6 | 3 << 8 | (BACK & 0xFFF) << 12);
        branches.push(6 | 2 << 4 | m << 6 | 3 << 8 | 7 << 12 | (BACK & 0xFF) << 16);
        if m >= 2 {
            branches.push(6 | 3 << 4 | m << 6 | 3 << 8 | 7 << 12 | (BACK & 0xFF) << 16);
        }
    }

    let values = [
        (0, 0),
        (7, 7),
        (-1, 7),
        (7, -1),
        (0x0F, 0xFF),
        (0xFF, 0x0F),
        (0xF0, 0x0F),
        (0x10, 4),
    ];
    let mut taken = 0;
    for branch in branches {
        for (x, y) in values {
            let movi = |t: u32, v: i32| {
                let v = v as u32;
                2 | t << 4 | (v >> 8 & 15) << 8 | 0xA << 12 | (v & 0xFF) << 16
            };
            let j = 6 | (BASE.wrapping_sub(BASE + 12 + 4) & 0x3FFFF) << 6;
            let code: Vec<u8> = [movi(3, x), movi(4, y), 0x01_C552, branch, j]
                .iter()
                .flat_map(|w| w.to_le_bytes()[..3].to_vec())
                .collect();

            let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
            jit.threshold = 1;
            let mut machines = [quiet(27, &code), quiet(27, &code)];
            let [interp_m, jit_m] = &mut machines;
            jit.sync_all(&mut jit_m.bus);
            run_both(&mut jit, interp_m, jit_m, 6, 9);
            assert!(
                jit.stats.instructions > 0,
                "{branch:#x}: nothing translated"
            );
            taken += (jit.traces[0].len == 4) as u32;
        }
    }
    assert!(taken > 60, "{taken} branches ended their trace");
}

/// A chain that stopped inside a trace goes on there, unless something has
/// changed that the trace cannot heed: a loop now ends in it, an interrupt
/// check is due, or a jump came to where it stopped, and to a hook there.
#[test]
fn stopped_chains_go_on_only_as_they_were() {
    const COUNT: u32 = 40;
    const INT: u32 = 1 << 7;
    const RFI: u32 = 0x3310;

    /// Counts in a9 at any of these PCs that control comes to by a jump.
    struct Counter([u32; 6]);
    impl PcHook for Counter {
        fn may_hook(&self, pc: u32) -> bool {
            self.0.contains(&pc)
        }

        fn call(&mut self, cpu: &mut Cpu, _bus: &mut Bus, _pc: u32) -> i32 {
            cpu.set_a(9, cpu.a(9).wrapping_add(1));
            cpu.pc = cpu.pc.wrapping_add(3);
            cpu.pc_written = true;
            1
        }
    }

    let wsr = |n: u32, t: u32| 0x13 << 16 | n << 8 | t << 4;
    let mut rng = Rng(29);
    let (mut stops, mut loops, mut dues, mut jumps) = (0, 0, 0, 0);
    for case in 0..12 {
        // ADDI a2, a2, 1, mostly; RSIL a7; WSR.PS a6; WSR.INTENABLE a5;
        // WSR.INTSET a5; WSR.INTCLEAR a5; RFI 3, after which only a check
        // already due is made; at the end J BASE.
        let mut code = Vec::new();
        for _ in 0..COUNT {
            let insn = match rng.below(16) {
                0 | 1 => 6 << 12 | rng.below(2) << 8 | 7 << 4,
                2 => wsr(230, 6),
                3 => wsr(228, 5),
                4 => wsr(226, 5),
                5 => wsr(227, 5),
                6 => RFI,
                _ => 0x01_C222,
            };
            code.extend_from_slice(&insn.to_le_bytes()[..3]);
        }
        let j = 6 | (BASE.wrapping_sub(BASE + COUNT * 3 + 4) & 0x3FFFF) << 6;
        code.extend_from_slice(&j.to_le_bytes()[..3]);

        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [quiet(29, &code), quiet(29, &code)];
        for m in &mut machines {
            // WSR.INTCLEAR a5; RFE.
            let handler = VECBASE + crate::cpu::vecofs::KERNEL_EXC;
            let bytes = [0x50, 0xE3, 0x13, 0x00, 0x30, 0x00];
            m.bus.mem.load(handler, &bytes).unwrap();
            (m.cpu.ar[5], m.cpu.ar[6]) = (INT, ps::WOE);
            m.cpu.intenable = INT;
            m.cpu.eps[2] = ps::WOE;
        }
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);
        let mut hooks = Counter([(); 6].map(|_| BASE + 3 + 3 * rng.below(COUNT - 2)));

        for round in 0..5_000 {
            let what = rng.below(12);
            let (at, times, on) = (rng.below(COUNT), 1 + rng.below(3), rng.below(2) == 0);
            let back = BASE + 3 * rng.below(COUNT);
            for m in [&mut *interp_m, &mut *jit_m] {
                let c = &mut m.cpu;
                c.epc[2] = back;
                match what {
                    0 => (c.lbeg, c.lend, c.lcount) = (BASE, BASE + at * 3, times),
                    4..=6 => c.lcount = 0,
                    1 => c.irq_check = true,
                    2 => (c.interrupt, c.irq_check) = (c.interrupt | INT, true),
                    3 | 7 | 8 => (c.prev_pc, c.pc_written) = (BASE + at * 3, on),
                    _ => {}
                }
            }

            // What would go on, had nothing changed.
            let c = &jit_m.cpu;
            let site = jit.stopped[c.core_id as usize];
            // SAFETY: sites live until a flush, and there is none.
            if let Some(site) = unsafe { site.as_ref() }
                && site.pc == c.pc
            {
                let insn = jit_m.bus.mem.ram_read32(c.pc).unwrap() & 0xFF_FFFF;
                stops += 1;
                loops += (c.lcount > 0) as u32;
                dues += (insn == RFI && c.irq_check && c.interrupt & c.intenable != 0) as u32;
                jumps += (hooks.may_hook(c.pc) && c.pc_written && !site.written) as u32;
            }

            let room = 1 + rng.below(12);
            let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut hooks, room);
            assert!(k <= room, "case {case}, round {round}: {k} of {room}");
            if k == 0 {
                interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut hooks);
            }
            for _ in 0..k.max(1) {
                interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut hooks);
            }
            assert_eq!(
                full_state(interp_m),
                full_state(jit_m),
                "case {case}, round {round}"
            );
        }
    }
    let seen = format!("{stops} stops, {loops} in loops, {dues} with checks due, {jumps} jumps");
    eprintln!("{seen}");
    assert!(
        stops > 5_000 && loops > 500 && dues > 20 && jumps > 20,
        "{seen}"
    );
}

/// A WSR.CCOMPARE0 inside a trace, recorded when it set a time far off: the
/// timer's interrupt comes when it is due.
#[test]
fn timers_set_near_stop_in_time() {
    // RSR.CCOUNT a4; ADD a4, a4, a12; WSR.CCOMPARE0 a4;
    // ADDI a3, a3, 1 (30 times); J BASE.
    let mut code = vec![0x40, 0xEA, 0x03, 0xC0, 0x44, 0x80, 0x40, 0xF0, 0x13];
    code.extend([0x32, 0xC3, 0x01].repeat(30));
    let j = 6 | (BASE.wrapping_sub(BASE + 99 + 4) & 0x3FFFF) << 6;
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    let mut inside = 0;
    for ticks in 3..33 {
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 1;
        let mut machines = [(); 3].map(|_| quiet(30, &code));
        for (i, m) in machines.iter_mut().enumerate() {
            // The handler is J to itself.
            let handler = VECBASE + crate::cpu::vecofs::KERNEL_EXC;
            m.bus.mem.load(handler, &[0x06, 0xFF, 0xFF]).unwrap();
            m.cpu.intenable = 1 << 6;
            m.cpu.ar[12] = if i == 0 { 1 << 20 } else { ticks };
        }

        run_warm(&mut jit, &mut machines, 4);
        assert!(jit.stats.instructions > 0, "nothing translated");
        let c = &machines[2].cpu;
        assert!((BASE..BASE + 102).contains(&c.epc[0]), "no interrupt");
        inside += (c.epc[0] > BASE + 9) as u32;
    }
    assert!(
        inside > 25,
        "only {inside} came after the WSR's trace began"
    );
}

/// Hooks run in the chain. One that rewrites the code it returns to, now and
/// then: that must run as it is then.
#[test]
fn hooks_that_rewrite_code_end_the_chain() {
    const HOOK: u32 = BASE + 0x100;

    /// At HOOK: some calls change the ADDI it returns to.
    struct Rewriter(u32);
    impl PcHook for Rewriter {
        fn may_hook(&self, pc: u32) -> bool {
            pc == HOOK
        }

        fn call(&mut self, cpu: &mut Cpu, bus: &mut Bus, _pc: u32) -> i32 {
            self.0 += 1;
            if self.0.is_multiple_of(29) {
                bus.mem.ram_write8(BASE + 5, self.0 as u8 & 63);
            }
            cpu.pc = cpu.a(0);
            cpu.pc_written = true;
            1
        }
    }

    // CALL0 HOOK; ADDI a4, a4, 1; J BASE.
    let call = 5 | (HOOK - (BASE + 4)) >> 2 << 6;
    let j = 6 | (BASE.wrapping_sub(BASE + 6 + 4) & 0x3FFFF) << 6;
    let mut code = call.to_le_bytes()[..3].to_vec();
    code.extend_from_slice(&[0x42, 0xC4, 0x01]);
    code.extend_from_slice(&j.to_le_bytes()[..3]);

    let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
    jit.threshold = 1;
    let mut machines = [quiet(26, &code), quiet(26, &code)];
    let [interp_m, jit_m] = &mut machines;
    let mut hooks = [Rewriter(0), Rewriter(0)];
    jit.sync_all(&mut jit_m.bus);
    let mut rng = Rng(26);
    let mut longest = 0;
    for round in 0..2_000 {
        // An event pass may be due anywhere, or the batch end.
        if rng.below(4) == 0 {
            let at = jit_m.cpu.ccount.wrapping_add(1 + rng.below(40));
            interp_m.cpu.next_timer_event = at;
            jit_m.cpu.next_timer_event = at;
        }
        let room = 1 + rng.below(40);
        let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut hooks[1], room);
        assert!(k <= room, "round {round}: {k} of {room}");
        if k == 0 {
            interp::step_dispatch(&mut jit_m.cpu, &mut jit_m.bus, &mut hooks[1]);
        }
        for _ in 0..k.max(1) {
            interp::step_dispatch(&mut interp_m.cpu, &mut interp_m.bus, &mut hooks[0]);
        }
        assert_eq!(full_state(interp_m), full_state(jit_m), "round {round}");
        longest = longest.max(k);
    }
    assert!(jit.stats.invalidations > 5, "the code was not in use");
    assert!(longest > 30, "no chain went on after a hook: {longest}");
}

/// A main loop that polls: functions that call each other, each leaving
/// everything as the last turn did while the words they look at stay the
/// same. `movis`: where in the code are MOVIs to change.
struct Poller {
    program: Program,
    movis: Vec<u32>,
}

/// Words that a [`Poller`] looks at, from DRAM + 0x100: flags, a count, a
/// pointer, and a lock. It stores from SCRATCH on.
const FLAGS: u32 = 4;
const COUNT: u32 = 4;
const POINTER: u32 = 5;
const LOCK: u32 = 6;
const SCRATCH: u32 = 8;

impl Poller {
    fn new(seed: u64) -> Poller {
        let program = Program {
            rng: Rng(seed),
            code: Vec::new(),
        };
        let mut p = Poller {
            program,
            movis: Vec::new(),
        };
        for me in 0..FUNCTIONS {
            p.program.code.resize((me * SPACE) as usize, 0);
            if me > 0 {
                let frame = 6 + p.program.rng.below(4) * 2;
                p.program.put(frame << 12 | 1 << 8 | 0x36, 3);
            }
            let start = p.program.pc();
            for _ in 0..2 + p.program.rng.below(5) {
                if p.program.pc() - start < SPACE - 0xA0 {
                    p.statement(0);
                }
            }

            // Calls deep enough for the windows to run out.
            if me + 1 < FUNCTIONS {
                let n = 1 + p.program.rng.below(3);
                p.program
                    .put(1 << 8 | 1 << 4 | (n * 4 + 2) << 12 | 2 << 20, 3);
                p.program.call(n, function(me + 1));
            }
            if me > 0 {
                // Now and then the last loses its call size from a0: SLLI
                // a0, a0, 2; SRLI a0, a0, 2.
                if me == FUNCTIONS - 1 && p.program.rng.below(8) == 0 {
                    p.program.put(1 << 20 | 1 << 16 | 14 << 4, 3);
                    p.program.put(4 << 20 | 1 << 16 | 2 << 8, 3);
                }
                p.program.put(0xF01D, 2);
            } else {
                let offset = BASE.wrapping_sub(p.program.pc() + 4) & 0x3FFFF;
                p.program.put(offset << 6 | 6, 3);
            }
            assert!(
                p.program.code.len() <= ((me + 1) * SPACE) as usize,
                "too long"
            );
        }
        p
    }

    fn movi(&mut self, d: u32) {
        let imm = self.program.rng.below(128);
        self.movis.push(self.program.pc());
        self.program.put(imm << 16 | 0xA << 12 | d << 4 | 2, 3);
    }

    /// Something for a function to do, with a2 to a7.
    fn statement(&mut self, depth: u32) {
        let load = |t: u32, s: u32, imm: u32, r: u32| imm << 16 | r << 12 | s << 8 | t << 4 | 2;
        let sr = |op2: u32, n: u32, t: u32| op2 << 20 | 3 << 16 | n << 8 | t << 4;
        let rrr = |op2: u32, op1: u32, d: u32, s: u32, t: u32| {
            op2 << 20 | op1 << 16 | d << 12 | s << 8 | t << 4
        };
        let (d, s, t) = {
            let at = self.program.rng.below(6);
            (2 + at, 2 + (at + 1) % 6, 2 + (at + 2) % 6)
        };
        let flag = self.program.rng.below(FLAGS);
        let scratch = SCRATCH + self.program.rng.below(16);
        let kind = self.program.rng.below(16);
        let p = &mut self.program;
        match kind {
            // A word that may change, and sums of it, stored: s has the
            // base from here on.
            0 | 1 => {
                p.l32r(s, FUNCTIONS);
                p.put(load(d, s, COUNT, 2), 3);
                for _ in 0..1 + p.rng.below(3) {
                    let imm = p.rng.below(256);
                    let shift = 1 + p.rng.below(15);
                    let w = match p.rng.below(9) {
                        0 => load(d, d, imm, 0xC),
                        1 => load(d, d, imm, 0xD),
                        2 => rrr(8 + p.rng.below(8), 0, d, d, d),
                        3 => rrr(1 + p.rng.below(3), 0, d, d, s),
                        // EXTUI, SRLI, SRAI, SLLI.
                        4 => rrr(imm & 15, 4, d, shift, d),
                        5 => rrr(4, 1, d, shift, d),
                        6 => rrr(2 + (imm & 1), 1, d, shift, d),
                        7 => rrr(imm & 1, 1, d, d, 16 - shift),
                        // MOVEQZ, MOVNEZ, MOVLTZ, MOVGEZ.
                        _ => rrr(8 + (imm & 3), 3, d, s, d),
                    };
                    p.put(w, 3);
                }
                let r = 4 + p.rng.below(3);
                let imm = [scratch * 4 + p.rng.below(4), scratch * 2, scratch][r as usize - 4];
                p.put(load(d, s, imm, r), 3);
            }
            // Part of such a word, signed or not.
            2 => {
                p.l32r(s, FUNCTIONS);
                let r = [0, 1, 9][p.rng.below(3) as usize];
                let imm = if r == 0 { COUNT * 4 } else { COUNT * 2 };
                p.put(load(d, s, imm, r), 3);
                p.put(load(d, s, scratch, 6), 3);
            }
            // Something done only while a flag, or the count, is so.
            3..=5 if depth < 2 => {
                p.l32r(s, FUNCTIONS);
                let word = if kind == 5 { COUNT } else { flag };
                p.put(load(d, s, word, 2), 3);
                self.movi(t);
                let at = self.program.code.len();
                self.program.put(0, 3);
                for _ in 0..1 + self.program.rng.below(2) {
                    self.statement(depth + 1);
                }
                let p = &mut self.program;
                let over = (p.code.len() - at) as u32 - 4;
                let bits = p.rng.below(16);
                let w = match p.rng.below(4) {
                    // BEQZ and the rest; BEQI; BLTUI.
                    0 => over << 12 | d << 8 | (bits & 3) << 6 | 0x16,
                    1 => over << 16 | bits << 12 | d << 8 | (bits & 3) << 6 | 0x26,
                    2 => over << 16 | bits << 12 | d << 8 | (2 | bits & 1) << 6 | 0x36,
                    _ => over << 16 | bits << 12 | d << 8 | t << 4 | 7,
                };
                assert!(over < 128, "too far");
                p.code[at..at + 3].copy_from_slice(&w.to_le_bytes()[..3]);
            }
            // Through a pointer that may change.
            6 => {
                p.l32r(s, FUNCTIONS);
                p.put(load(d, s, POINTER, 2), 3);
                p.put(load(t, d, flag, 2), 3);
                p.put(load(t, s, scratch, 6), 3);
            }
            // Bits set or cleared in a byte of the frame that nobody set.
            7 => {
                let at = p.rng.below(12);
                p.put(load(d, 1, at, 0), 3);
                self.movi(t);
                let p = &mut self.program;
                let op2 = 1 + p.rng.below(2);
                p.put(rrr(op2, 0, d, d, t), 3);
                p.put(load(d, 1, at, 4), 3);
            }
            // A register that nobody set, in the frame or elsewhere.
            8 => {
                p.put(load(d, 1, flag, 6), 3);
                p.put(load(s, 1, flag, 2), 3);
                p.put(rrr(2, 0, t, s, s), 3);
            }
            9 => {
                p.put(sr(0, 209, d), 3);
                if flag & 1 == 0 {
                    p.put(load(d, 1, flag, 6), 3);
                }
                p.put(sr(1, 209 + 35 * (flag >> 1), d), 3);
            }
            // A critical section.
            10 | 11 if depth == 0 => {
                p.put(6 << 12 | (p.rng.0 as u32 % 6) << 8 | d << 4, 3);
                self.statement(2);
                // Reload what the statement may have changed: PS.WOE.
                let p = &mut self.program;
                // Rarely, that goes wrong, and windows spill without vectors.
                let level = if p.rng.below(24) == 0 { 0 } else { 1 };
                p.put(level << 12 | d << 8 | 0xC, 2);
                p.put(1 << 16 | d << 12 | d << 8 | (32 - 18) << 4, 3);
                p.put(sr(1, 230, d), 3);
            }
            // A lock taken and given back.
            12 => {
                p.l32r(s, FUNCTIONS);
                p.put(0xA << 12 | 7 << 16 | d << 4 | 2, 3);
                p.put(sr(1, 12, d), 3);
                p.put(0xA << 12 | 9 << 16 | t << 4 | 2, 3);
                p.put(load(t, s, LOCK, 0xE), 3);
                p.put(load(t, s, scratch, 6), 3);
                p.put(load(d, s, LOCK, 6), 3);
            }
            // A zero-overhead loop.
            13 if depth == 0 => {
                p.put((2 + flag) << 16 | 0xA << 12 | d << 4 | 2, 3);
                p.put(3 << 16 | 8 << 12 | d << 8 | 0x76, 3);
                p.put(load(s, 0, flag, 0xA), 3);
                p.put(0x20F0, 3);
            }
            // SAR and a funnel shift.
            14 => {
                self.movi(d);
                self.movi(s);
                let p = &mut self.program;
                p.put(4 << 20 | flag << 12 | s << 8, 3);
                let op2 = 8 + p.rng.below(4);
                p.put(rrr(op2, 1, t, d, s), 3);
            }
            _ => self.movi(d),
        }
    }
}

/// Polling loops, moved along as orbits while other things change now and
/// then: the words they look at, registers and words they only carry about,
/// their code, and what a timer interrupt does.
#[test]
fn orbits_match_the_interpreter() {
    use crate::stubs::RomStubs;

    let mut stats = orbit::OrbitStats::default();
    let mut going = 0;
    for case in 0..CASES {
        let seed = 0x0F1E_2D3C_4B5A_6978 ^ (case * 0x1_0000_0001_0001);
        let poller = Poller::new(seed);
        let mut jit = Jit::new(&JitConfig::in_line()).unwrap();
        jit.threshold = 3;
        let words = DRAM + 0x100;
        let mut machines = [0, 1].map(|_| {
            let mut m = poller.program.machine(seed);
            for i in 0..FLAGS {
                m.bus.mem.ram_write32(words + i * 4, i & 1);
            }
            m.bus.mem.ram_write32(words + COUNT * 4, 100);
            m.bus.mem.ram_write32(words + POINTER * 4, words);
            m.bus.mem.ram_write32(words + LOCK * 4, 7);
            m
        });
        let mut stubs = RomStubs::new(&mut machines[0].bus);
        let [interp_m, jit_m] = &mut machines;
        jit.sync_all(&mut jit_m.bus);

        let mut rng = Rng(seed ^ 0x5555);
        for round in 0..ROUNDS {
            let room = 1 + rng.below(if rng.0 & 0x300 == 0 { 300 } else { 30_000 });
            let (kind, at, value) = (rng.below(24), rng.below(256), rng.next() as u32);
            for m in [&mut *jit_m, &mut *interp_m] {
                let cpu = &mut m.cpu;
                match kind {
                    0..=3 => {
                        let count = m.bus.mem.ram_read32(words + COUNT * 4).unwrap();
                        m.bus.write32(words + COUNT * 4, count.wrapping_add(1));
                    }
                    4 => m.bus.write32(words + COUNT * 4, value),
                    5 => m.bus.write32(words + (at % FLAGS) * 4, value & 1),
                    6 => m.bus.write32(words + POINTER * 4, words + (at & 12)),
                    // The stack, now and then where it is in use.
                    7 if value & 15 == 0 => {
                        let below = cpu.a(1).wrapping_sub(16 + at * 4) & !3;
                        m.bus.write32(below, value);
                    }
                    9 => cpu.excsave[0] = value,
                    10 => cpu.misc[0] = value,
                    11 | 12 => {
                        // A register of a window that is not live.
                        let window = (at / 4) & 15;
                        let near = |w: u32| cpu.windowstart & 1 << (w & 15) == 0;
                        if (0..4).all(|i| near(window.wrapping_sub(i))) {
                            cpu.ar[(at & 63) as usize] = value;
                        }
                    }
                    13 => {
                        let window = (at & 15) as usize;
                        cpu.ar.set_callsize(window as u32, 1 + (value % 3) as u8);
                    }
                    14..=17 if cpu.ps & ps::EXCM == 0 => {
                        cpu.ccompare[0] = cpu.ccount.wrapping_add(1 + value % 20_000);
                        interp::recompute_next_timer(cpu, &mut m.bus);
                    }
                    18 if value & 0x100 == 0 && !poller.movis.is_empty() => {
                        let movi = poller.movis[at as usize % poller.movis.len()];
                        m.bus.write8(movi + 2, value as u8 & 127);
                    }
                    _ => {}
                }
            }

            let mut ran = 0;
            while ran < room {
                let k = jit.run(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, room - ran);
                let steps = if k == 0 {
                    interp::step_dispatch_in(&mut jit_m.cpu, &mut jit_m.bus, &mut stubs, room - ran)
                        .max(1) as u32
                } else {
                    k
                };
                let end = ran + steps;
                while ran < end {
                    let r = interp::step_dispatch_in(
                        &mut interp_m.cpu,
                        &mut interp_m.bus,
                        &mut stubs,
                        room - ran,
                    );
                    ran += r.max(1) as u32;
                }
                assert_eq!(ran, end, "case {case} round {round}: dispatch counts");
                if steps > 100 || ran >= room {
                    let what = format!("case {case} round {round}, {steps} instructions");
                    assert_eq!(full_state(interp_m), full_state(jit_m), "{what}");
                    assert_eq!(interp_m.cpu.excsave, jit_m.cpu.excsave, "{what}");
                    assert_eq!(interp_m.cpu.misc, jit_m.cpu.misc, "{what}");
                }
                for m in [&mut *interp_m, &mut *jit_m] {
                    m.cpu.core_handoff = false;
                }
            }
            for at in (DRAM..DRAM + 0x5000).step_by(4) {
                let [a, b] = [&interp_m, &jit_m].map(|m| m.bus.mem.ram_read32(at));
                assert_eq!(a, b, "case {case} round {round}: {at:#x}");
            }
            if jit_m.cpu.exception {
                break;
            }
        }
        if let Some(diff) = memory_differs(interp_m, jit_m) {
            panic!("case {case}: {diff}");
        }
        let s = jit.orbit_stats()[jit_m.cpu.core_id as usize];
        going += (s.moves > 0) as u64;
        stats.cycles += s.cycles;
        stats.moves += s.moves;
        stats.recorded += s.recorded;
        stats.tries += s.tries;
        stats.adapted += s.adapted;
    }

    eprintln!("{going} of {CASES} programs in orbits: {stats:?}");
    assert!(going > CASES / 2, "only {going} programs came to orbits");
    assert!(stats.moves > 1000, "only {stats:?}");
    assert!(stats.adapted > 200, "only {stats:?}");
}

const CASES: u64 = 80;
const ROUNDS: u32 = 300;
