//! Recording a trace: the interpreter runs on from a hot PC, and the path
//! it takes is what gets compiled.
//!
//! The dispatches are the interpreter's own, so recording changes nothing
//! about the run.

use super::decode::{Insn, Op, insn_at};
use super::dispatch_on;
use crate::bus::Bus;
use crate::cpu::{Cpu, ps, vecofs};
use crate::interp::PcHook;
use crate::mem::Reach;

/// The most instructions in a trace.
pub const MAX_TRACE: usize = 64;

/// How long a window vector may take before the recording gives up on it.
const VECTOR_DISPATCHES: usize = 64;

pub struct Recording {
    pub insns: Vec<Insn>,
    /// Instructions the interpreter ran.
    pub ran: u32,
    /// It stopped for something that will not always happen there: an
    /// interrupt, or the end of the batch.
    pub cut: bool,
}

/// Where an instruction about to run must go, if not on to the next: None if
/// it cannot be told.
fn target(cpu: &Cpu, insn: &Insn) -> Option<u32> {
    match insn.op {
        Op::Branch(_, target) | Op::Jump(target) | Op::Call(_, target) => Some(target),
        Op::JumpReg(s) | Op::CallReg(_, s) => Some(cpu.a(s as u32)),
        Op::Retw if insn.size > 0 => Some((cpu.a(0) & 0x3FFF_FFFF) | (insn.fall() & 0xC000_0000)),
        Op::Native(_) => Some((cpu.a(insn.size as u32 * 4) & 0x3FFF_FFFF) | 0x4000_0000),
        _ => None,
    }
}

/// Whether the CPU has just faulted into a window vector at `pc`.
fn in_window_vector(cpu: &Cpu, pc: u32) -> bool {
    let vector = cpu.pc.wrapping_sub(cpu.vecbase);
    cpu.pc_written
        && ps::excm(cpu.ps)
        && cpu.epc[0] == pc
        && vector <= vecofs::WINDOW_UNDERFLOW12
        && vector.is_multiple_of(0x40)
}

/// Run on from the CPU's PC for at most `room` instructions, recording. The
/// trace never goes over a breakpoint, or a hook that must be called.
pub fn record<H: PcHook>(
    cpu: &mut Cpu,
    bus: &mut Bus,
    hooks: &mut H,
    room: u32,
    breakpoints: &[u32],
) -> Recording {
    let mut r = Recording {
        insns: Vec::new(),
        ran: 0,
        cut: false,
    };
    let head = cpu.pc;
    let mut on = true;

    while r.insns.len() < MAX_TRACE {
        if !on {
            r.cut = true;
            break;
        }
        let pc = cpu.pc;
        if breakpoints.contains(&pc) {
            break;
        }
        let hook = cpu.pc_written && hooks.may_hook(pc);
        let insn = match hooks.native(pc) {
            Some(stub) if hook => Some(Insn {
                pc,
                raw: 0,
                len: 3,
                op: Op::Native(stub),
                need: 0,
                into: None,
                reach: Reach::Near,
                size: ps::callinc(cpu.ps) as u8,
            }),
            _ if hook => None,
            _ => insn_at(cpu, bus),
        };
        let Some(mut insn) = insn else {
            break;
        };

        // An instruction that faults into a window vector runs again after
        // it. The trace has only the second try.
        let target = target(cpu, &insn);
        let faults = !ps::excm(cpu.ps);
        on = dispatch_on(cpu, bus, hooks, room, &mut r.ran);
        if faults && in_window_vector(cpu, pc) {
            for _ in 0..VECTOR_DISPATCHES {
                if !on || cpu.pc == pc {
                    break;
                }
                on = dispatch_on(cpu, bus, hooks, room, &mut r.ran);
            }
            if cpu.pc != pc {
                r.cut = true;
                break;
            }
            continue;
        }

        let fell = cpu.pc == insn.fall() && !cpu.pc_written;
        let went = cpu.pc_written && Some(cpu.pc) == target;
        if went {
            insn.into = Some(cpu.pc);
        }
        r.insns.push(insn);
        if !fell && !went {
            // An interrupt, an exception, a loop's end or a helper that
            // jumps.
            r.cut = cpu.pc_written && ps::excm(cpu.ps) && !matches!(insn.op, Op::Helper(_));
            break;
        }
        if matches!(insn.op, Op::Helper(true)) {
            break;
        }

        // Back round a loop: that is where the trace ends, and where the
        // next one begins.
        let looped = matches!(insn.op, Op::Branch(..) | Op::Jump(_)) && went;
        if cpu.pc == head || looped && r.insns.iter().any(|i| i.pc == cpu.pc) {
            break;
        }
    }

    if let Some(last) = r.insns.last_mut() {
        last.into = None;
    }
    r
}
