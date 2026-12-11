//! Decode guest code into the operations the translator emits.
//!
//! Each case mirrors `interp::exec`. What has no native translation becomes an
//! [`Op::Helper`], which runs the interpreter's own code for that instruction,
//! so anything rare or awkward stays exact. The block carries on after a
//! helper when the machine is still in a state it can run in.

use crate::bus::Bus;
use crate::cpu::Cpu;
use crate::interp;
use crate::target;

/// The most instructions in a block (as in flexe).
pub const MAX_BLOCK: usize = 64;

/// Window need that depends on PS.CALLINC (ENTRY), so is found at run time.
pub const NEED_DYNAMIC: u8 = 0xFF;

const B4CONST: [i32; 16] = [-1, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256];
const B4CONSTU: [u32; 16] = [
    32768, 65536, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bin {
    Add,
    AddX(u8),
    Sub,
    SubX(u8),
    And,
    Or,
    Xor,
    Mull,
    Muluh,
    Mulsh,
    Mul16u,
    Mul16s,
    Min,
    Max,
    Minu,
    Maxu,
    Salt,
    Saltu,
    /// SRC: (a:b) >> SAR.
    Src,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Un {
    Neg,
    Abs,
    Nsa,
    Nsau,
    /// SEXT from this many bits.
    Sext(u8),
    /// CLAMPS to this many bits plus sign.
    Clamps(u8),
    /// SLL: a << (32 - SAR), via (a:0) >> SAR.
    Sll,
    /// SRL by SAR.
    Srl,
    /// SRA by SAR.
    Sra,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Div {
    Quou,
    Quos,
    Remu,
    Rems,
}

/// SAR setters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sar {
    Ssr,
    Ssl,
    Ssa8l,
    Ssa8b,
}

/// A condition on a register, for conditional moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Test {
    Eqz,
    Nez,
    Ltz,
    Gez,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cond {
    /// Register against zero.
    Zero(u8, Test),
    /// Signed compare with a constant: eq, ne, lt, ge.
    Imm(u8, u8, i32),
    /// Unsigned compare with a constant: below (true) or not.
    ImmU(u8, bool, u32),
    /// Two registers: the B group's `r` field.
    Regs(u8, u8, u8),
    /// Bit `bit` of a register clear (false) or set (true).
    Bit(u8, u8, bool),
    /// Boolean register `b` false (false) or true (true).
    Bool(u8, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Nop,
    Bin(Bin, u8, u8, u8),
    Un(Un, u8, u8),
    Div(Div, u8, u8, u8),
    AddImm(u8, u8, u32),
    Const(u8, u32),
    Slli(u8, u8, u8),
    Srli(u8, u8, u8),
    Srai(u8, u8, u8),
    /// d = (a >> shift) & mask.
    Extui(u8, u8, u8, u32),
    SetSar(Sar, u8),
    SetSarImm(u32),
    /// d = a if test(t).
    MovIf(u8, u8, u8, Test),
    /// d = a if boolean register b is `set`.
    MovIfBool(u8, u8, u8, bool),
    /// d = mem[base + off], size 1, 2 or 4, sign-extended if `signed`.
    Load(u8, u8, u32, u8, bool),
    /// d = mem32[addr] (L32R).
    LoadLit(u8, u32),
    /// mem[base + off] = v.
    Store(u8, u8, u32, u8),
    /// t = special register (at a CPU offset, or CCOUNT).
    Rsr(u8, SrSource),
    /// t = PS; PS.INTLEVEL = level.
    Rsil(u8, u8),
    /// Special register = t.
    Wsr(u8, SrTarget),
    /// S32C1I t, s, off.
    S32c1i(u8, u8, u32),

    /// J to a target the block carries on at: it only retires.
    Goto(u32),

    // ----- Terminators -----
    Branch(Cond, u32),
    Jump(u32),
    JumpReg(u8),
    /// CALL0/4/8/12 to a target.
    Call(u8, u32),
    /// CALLX0/4/8/12 through a register.
    CallReg(u8, u8),
    /// RETW, RETW.N.
    Retw,
    /// The interpreter executes it. `true`: it always transfers control,
    /// so nothing follows it in a block.
    Helper(bool),
    /// ENTRY as, frame size in bytes: only a block's first instruction.
    Entry(u8, u32),
    /// A hook run as one dispatch, then a return to the caller: a block of
    /// its own, at the hook's PC.
    Native(crate::interp::NativeStub),
}

/// Where RSR reads a special register from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrSource {
    /// A `u32` at this offset in the CPU.
    Field(u32),
    /// CCOUNT, which a block counts itself.
    Ccount,
}

/// Where WSR writes a special register to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrTarget {
    /// A `u32` at this offset in the CPU, which nothing else follows.
    Field(u32),
    /// PS, which may unmask an interrupt or change the window checks.
    Ps,
}

/// The special registers WSR writes natively: PS, and plain fields whose
/// write in `interp::sr_write` is only a store.
fn sr_target(n: u32) -> Option<SrTarget> {
    use crate::cpu::sr;
    use std::mem::offset_of;

    let field = |off: usize| Some(SrTarget::Field(off as u32));
    match n {
        sr::PS => Some(SrTarget::Ps),
        sr::SCOMPARE1 => field(offset_of!(Cpu, scompare1)),
        sr::EXCCAUSE => field(offset_of!(Cpu, exccause)),
        sr::EXCVADDR => field(offset_of!(Cpu, excvaddr)),
        sr::DEPC => field(offset_of!(Cpu, depc)),
        177..=183 => field(offset_of!(Cpu, epc) + 4 * (n - sr::EPC1) as usize),
        209..=215 => field(offset_of!(Cpu, excsave) + 4 * (n - sr::EXCSAVE1) as usize),
        244..=247 => field(offset_of!(Cpu, misc) + 4 * (n - sr::MISC0) as usize),
        _ => None,
    }
}

/// The special registers RSR reads natively: plain fields of the CPU.
fn sr_source(n: u32) -> Option<SrSource> {
    use crate::cpu::sr;
    use std::mem::offset_of;

    let field = |off: usize| Some(SrSource::Field(off as u32));
    match n {
        sr::CCOUNT => Some(SrSource::Ccount),
        sr::PRID => field(offset_of!(Cpu, prid)),
        sr::PS => field(offset_of!(Cpu, ps)),
        sr::INTENABLE => field(offset_of!(Cpu, intenable)),
        sr::INTSET => field(offset_of!(Cpu, interrupt)),
        sr::SCOMPARE1 => field(offset_of!(Cpu, scompare1)),
        sr::LBEG => field(offset_of!(Cpu, lbeg)),
        sr::LEND => field(offset_of!(Cpu, lend)),
        sr::LCOUNT => field(offset_of!(Cpu, lcount)),
        sr::SAR => field(offset_of!(Cpu, sar)),
        sr::BR => field(offset_of!(Cpu, br)),
        sr::LITBASE => field(offset_of!(Cpu, litbase)),
        sr::WINDOWBASE => field(offset_of!(Cpu, windowbase)),
        sr::WINDOWSTART => field(offset_of!(Cpu, windowstart)),
        sr::VECBASE => field(offset_of!(Cpu, vecbase)),
        sr::EXCCAUSE => field(offset_of!(Cpu, exccause)),
        sr::EXCVADDR => field(offset_of!(Cpu, excvaddr)),
        177..=183 => field(offset_of!(Cpu, epc) + 4 * (n - sr::EPC1) as usize),
        209..=215 => field(offset_of!(Cpu, excsave) + 4 * (n - sr::EXCSAVE1) as usize),
        240..=242 => field(offset_of!(Cpu, ccompare) + 4 * (n - sr::CCOMPARE0) as usize),
        _ => None,
    }
}

impl Op {
    /// An unconditional transfer or helper: nothing follows it in a block.
    /// A conditional branch leaves by a side exit when taken, and the block
    /// carries on along the fall-through path.
    pub fn ends_block(&self) -> bool {
        matches!(
            self,
            Op::Jump(_)
                | Op::JumpReg(_)
                | Op::Call(..)
                | Op::CallReg(..)
                | Op::Retw
                | Op::Helper(true)
                | Op::Native(_)
        )
    }

    /// Registers read, as a bit mask of a0..a15.
    pub fn reads(&self) -> u16 {
        let r = |x: u8| 1u16 << x;
        match *self {
            Op::Bin(_, _, a, b) | Op::Div(_, _, a, b) => r(a) | r(b),
            Op::Un(_, _, a)
            | Op::AddImm(_, a, _)
            | Op::Slli(_, a, _)
            | Op::Srli(_, a, _)
            | Op::Srai(_, a, _)
            | Op::Extui(_, a, _, _)
            | Op::SetSar(_, a)
            | Op::Load(_, a, _, _, _) => r(a),
            Op::MovIf(d, a, t, _) => r(d) | r(a) | r(t),
            Op::MovIfBool(d, a, _, _) => r(d) | r(a),
            Op::Store(v, base, _, _) | Op::S32c1i(v, base, _) => r(v) | r(base),
            Op::Branch(c, _) => match c {
                Cond::Zero(a, _)
                | Cond::Imm(a, _, _)
                | Cond::ImmU(a, _, _)
                | Cond::Bit(a, _, _) => r(a),
                Cond::Regs(_, a, b) => r(a) | r(b),
                Cond::Bool(..) => 0,
            },
            Op::JumpReg(s) | Op::CallReg(_, s) | Op::Wsr(s, _) => r(s),
            Op::Retw => r(0),
            _ => 0,
        }
    }
}

/// One decoded guest instruction.
#[derive(Clone, Copy, Debug)]
pub struct Insn {
    pub pc: u32,
    pub raw: u32,
    pub len: u32,
    pub op: Op,
    /// The highest logical window its operands touch, or [`NEED_DYNAMIC`].
    pub need: u8,
}

impl Insn {
    /// The PC after it: a [`Op::Goto`]'s target, else the fall-through.
    pub fn next(&self) -> u32 {
        match self.op {
            Op::Goto(target) => target,
            _ => self.pc.wrapping_add(self.len),
        }
    }

    /// Whether it transfers control within the block, writing the PC.
    pub fn jumps_inside(&self) -> bool {
        matches!(self.op, Op::Goto(_))
    }

    /// The PC after it, if a zero-overhead loop ending there would loop
    /// back: not after a jump, which writes the PC.
    pub fn loop_end(&self) -> Option<u32> {
        if self.jumps_inside() {
            return None;
        }
        Some(self.pc.wrapping_add(self.len))
    }
}

fn sign_extend(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Decode a block from `pc`: up to [`MAX_BLOCK`] instructions, ending after
/// an unconditional transfer, or before anything that must not run here. An
/// ENTRY only starts a block, where its window check is made on entry.
/// The block at `pc`, of at most `limit` instructions. It carries on
/// through a J to a target that is not already in it and where `hooked` is
/// false (a hook runs when control arrives).
pub fn decode_block(
    cpu: &Cpu,
    bus: &Bus,
    pc: u32,
    limit: usize,
    hooked: &dyn Fn(u32) -> bool,
) -> Vec<Insn> {
    let mut insns: Vec<Insn> = Vec::new();
    let mut at = pc;
    while insns.len() < limit.min(MAX_BLOCK) {
        if !target::is_executable(at) {
            break;
        }
        let Some((raw, len)) = interp::fetch(bus, at) else {
            break;
        };
        let Some(mut op) = decode(raw, len, at) else {
            break;
        };

        // A side exit before the first instruction would stand for no
        // dispatch at all, so a divide there runs as a helper.
        if insns.is_empty() && matches!(op, Op::Div(..)) {
            op = Op::Helper(false);
        }
        if !insns.is_empty() && is_entry(raw, len) {
            break;
        }
        let need = if is_entry(raw, len) {
            op = Op::Entry(((raw >> 8) & 0xF) as u8, ((raw >> 12) & 0xFFF) << 3);
            NEED_DYNAMIC
        } else {
            interp::operand_need(cpu, raw, len) as u8
        };

        if let Op::Jump(target) = op
            && insns.len() + 1 < limit.min(MAX_BLOCK)
            && target != at
            && !insns.iter().any(|i| i.pc == target)
            && !hooked(target)
        {
            op = Op::Goto(target);
        }
        let insn = Insn {
            pc: at,
            raw,
            len,
            op,
            need,
        };
        insns.push(insn);
        if op.ends_block() {
            break;
        }
        at = insn.next();
    }
    end_on_exit(&mut insns);
    insns
}

/// A block that stops just after a [`Op::Goto`] leaves by it instead.
pub fn end_on_exit(insns: &mut [Insn]) {
    if let Some(last) = insns.last_mut()
        && let Op::Goto(target) = last.op
    {
        last.op = Op::Jump(target);
    }
}

fn is_entry(raw: u32, len: u32) -> bool {
    len == 3 && raw & 0xF == 6 && (raw >> 4) & 3 == 3 && (raw >> 6) & 3 == 0
}

/// Decode one instruction, or None for one that stops the CPU (BREAK) and
/// so must stay with the interpreter's dispatch.
pub fn decode(insn: u32, len: u32, pc: u32) -> Option<Op> {
    let op = decode_op(insn, len, pc)?;
    Some(match op {
        Op::Helper(_) => Op::Helper(transfers(insn, len)),
        op => op,
    })
}

/// Whether a helper instruction always leaves the fall-through path: a
/// return, an exception return, SYSCALL, WAITI or an illegal instruction.
/// (Any other that does is caught after it runs.)
fn transfers(insn: u32, len: u32) -> bool {
    let t = (insn >> 4) & 0xF;
    let r = (insn >> 12) & 0xF;
    if len == 2 {
        // RETW.N, ILL.N.
        return insn & 0xF == 0xD && r == 15 && matches!(t, 1 | 6);
    }
    let st0 = insn & 0xF == 0 && (insn >> 16) & 0xFF == 0;
    // RST0 ST0: r 0 holds ILL, RET(W) and the jumps; 3 the exception
    // returns; 5 SYSCALL; 7 WAITI.
    st0 && matches!(r, 0 | 3 | 5 | 7)
}

fn decode_op(insn: u32, len: u32, pc: u32) -> Option<Op> {
    let op0 = insn & 0xF;
    let t = ((insn >> 4) & 0xF) as u8;
    let s = ((insn >> 8) & 0xF) as u8;
    let r = ((insn >> 12) & 0xF) as u8;
    let op1 = (insn >> 16) & 0xF;
    let op2 = (insn >> 20) & 0xF;
    let next = pc.wrapping_add(len);

    if len == 2 {
        return Some(match op0 {
            0x8 => Op::Load(t, s, (r as u32) << 2, 4, false),
            0x9 => Op::Store(t, s, (r as u32) << 2, 4),
            0xA => Op::Bin(Bin::Add, r, s, t),
            0xB => Op::AddImm(r, s, if t == 0 { u32::MAX } else { t as u32 }),
            0xC => {
                if (t >> 2) & 3 < 2 {
                    let imm7 = (((t & 7) as u32) << 4) | r as u32;
                    let v = if imm7 >= 96 {
                        imm7 as i32 - 128
                    } else {
                        imm7 as i32
                    };
                    Op::Const(s, v as u32)
                } else {
                    let imm6 = (((t & 3) as u32) << 4) | r as u32;
                    let test = if (t >> 2) & 3 == 2 {
                        Test::Eqz
                    } else {
                        Test::Nez
                    };
                    Op::Branch(Cond::Zero(s, test), next.wrapping_add(imm6 + 2))
                }
            }
            0xD => match r {
                0 => Op::Bin(Bin::Or, t, s, s),
                15 => match t {
                    0 => Op::JumpReg(0),
                    1 => Op::Retw,
                    2 => return None,
                    3 => Op::Nop,
                    _ => Op::Helper(false),
                },
                _ => Op::Helper(false),
            },
            _ => Op::Helper(false),
        });
    }

    let imm8 = (insn >> 16) & 0xFF;
    let m = (insn >> 6) & 3;
    let n = ((insn >> 4) & 3) as u8;
    Some(match op0 {
        0 => match op1 {
            0 => match op2 {
                0 => match r {
                    0 => {
                        if s == 0 && t == 0 {
                            Op::Helper(false)
                        } else if m == 2 && n == 0 {
                            Op::JumpReg(0)
                        } else if m == 2 && n == 1 {
                            Op::Retw
                        } else if m == 2 && n == 2 {
                            Op::JumpReg(s)
                        } else if m == 3 {
                            Op::CallReg(n, s)
                        } else {
                            Op::Helper(false)
                        }
                    }
                    // SYNC group: valid barriers do nothing here.
                    2 if s == 0 && matches!(t, 0 | 1 | 2 | 3 | 8 | 12 | 13 | 15) => Op::Nop,
                    4 => return None,
                    6 => Op::Rsil(t, s),
                    _ => Op::Helper(false),
                },
                1 => Op::Bin(Bin::And, r, s, t),
                2 => Op::Bin(Bin::Or, r, s, t),
                3 => Op::Bin(Bin::Xor, r, s, t),
                4 => match r {
                    0 => Op::SetSar(Sar::Ssr, s),
                    1 => Op::SetSar(Sar::Ssl, s),
                    2 => Op::SetSar(Sar::Ssa8l, s),
                    3 => Op::SetSar(Sar::Ssa8b, s),
                    4 => Op::SetSarImm((s | ((t & 1) << 4)) as u32),
                    14 => Op::Un(Un::Nsa, t, s),
                    15 => Op::Un(Un::Nsau, t, s),
                    _ => Op::Helper(false),
                },
                6 => match s {
                    0 => Op::Un(Un::Neg, r, t),
                    1 => Op::Un(Un::Abs, r, t),
                    _ => Op::Helper(false),
                },
                8 => Op::Bin(Bin::Add, r, s, t),
                9 => Op::Bin(Bin::AddX(1), r, s, t),
                10 => Op::Bin(Bin::AddX(2), r, s, t),
                11 => Op::Bin(Bin::AddX(3), r, s, t),
                12 => Op::Bin(Bin::Sub, r, s, t),
                13 => Op::Bin(Bin::SubX(1), r, s, t),
                14 => Op::Bin(Bin::SubX(2), r, s, t),
                15 => Op::Bin(Bin::SubX(3), r, s, t),
                _ => Op::Helper(false),
            },
            1 => match op2 {
                0 | 1 => {
                    let sa = 32 - ((((op2 & 1) as u8) << 4) | t) as u32;
                    if sa >= 32 {
                        Op::Const(r, 0)
                    } else {
                        Op::Slli(r, s, sa as u8)
                    }
                }
                2 | 3 => Op::Srai(r, t, (((op2 & 1) as u8) << 4) | s),
                4 => Op::Srli(r, t, s),
                8 => Op::Bin(Bin::Src, r, s, t),
                9 => Op::Un(Un::Srl, r, t),
                10 => Op::Un(Un::Sll, r, s),
                11 => Op::Un(Un::Sra, r, t),
                12 => Op::Bin(Bin::Mul16u, r, s, t),
                13 => Op::Bin(Bin::Mul16s, r, s, t),
                _ => Op::Helper(false),
            },
            2 => match op2 {
                6 => Op::Bin(Bin::Salt, r, s, t),
                7 => Op::Bin(Bin::Saltu, r, s, t),
                8 => Op::Bin(Bin::Mull, r, s, t),
                10 => Op::Bin(Bin::Muluh, r, s, t),
                11 => Op::Bin(Bin::Mulsh, r, s, t),
                12 => Op::Div(Div::Quou, r, s, t),
                13 => Op::Div(Div::Quos, r, s, t),
                14 => Op::Div(Div::Remu, r, s, t),
                15 => Op::Div(Div::Rems, r, s, t),
                _ => Op::Helper(false),
            },
            3 => match op2 {
                0 => match sr_source((insn >> 8) & 0xFF) {
                    Some(src) => Op::Rsr(t, src),
                    None => Op::Helper(false),
                },
                1 => match sr_target((insn >> 8) & 0xFF) {
                    Some(dst) => Op::Wsr(t, dst),
                    None => Op::Helper(false),
                },
                2 => Op::Un(Un::Sext(t + 8), r, s),
                3 => Op::Un(Un::Clamps(t + 7), r, s),
                4 => Op::Bin(Bin::Min, r, s, t),
                5 => Op::Bin(Bin::Max, r, s, t),
                6 => Op::Bin(Bin::Minu, r, s, t),
                7 => Op::Bin(Bin::Maxu, r, s, t),
                8 => Op::MovIf(r, s, t, Test::Eqz),
                9 => Op::MovIf(r, s, t, Test::Nez),
                10 => Op::MovIf(r, s, t, Test::Ltz),
                11 => Op::MovIf(r, s, t, Test::Gez),
                12 => Op::MovIfBool(r, s, t, false),
                13 => Op::MovIfBool(r, s, t, true),
                _ => Op::Helper(false),
            },
            4 | 5 => {
                let shift = s | (((op1 & 1) as u8) << 4);
                Op::Extui(r, t, shift, (1u32 << (op2 + 1)) - 1)
            }
            _ => Op::Helper(false),
        },
        1 => {
            let imm16 = (insn >> 8) & 0xFFFF;
            Op::LoadLit(t, (next & !3).wrapping_add(0xFFFC_0000 | (imm16 << 2)))
        }
        2 => match r {
            0x0 => Op::Load(t, s, imm8, 1, false),
            0x1 => Op::Load(t, s, imm8 << 1, 2, false),
            0x2 | 0xB => Op::Load(t, s, imm8 << 2, 4, false),
            0x4 => Op::Store(t, s, imm8, 1),
            0x5 => Op::Store(t, s, imm8 << 1, 2),
            0x6 | 0xF => Op::Store(t, s, imm8 << 2, 4),
            0x9 => Op::Load(t, s, imm8 << 1, 2, true),
            0xE => Op::S32c1i(t, s, imm8 << 2),
            0xA => Op::Const(t, sign_extend(((s as u32) << 8) | imm8, 12) as u32),
            0xC => Op::AddImm(t, s, sign_extend(imm8, 8) as u32),
            0xD => Op::AddImm(t, s, (sign_extend(imm8, 8) * 256) as u32),
            0x7 => Op::Nop,
            _ => Op::Helper(false),
        },
        5 => {
            let offset = sign_extend((insn >> 6) & 0x3FFFF, 18) as u32;
            let target = ((pc >> 2).wrapping_add(offset).wrapping_add(1)) << 2;
            Op::Call(n, target)
        }
        6 => {
            let target8 = next
                .wrapping_add(sign_extend(imm8, 8) as u32)
                .wrapping_add(1);
            match n {
                0 => {
                    let offset = sign_extend((insn >> 6) & 0x3FFFF, 18) as u32;
                    Op::Jump(next.wrapping_add(offset).wrapping_add(1))
                }
                1 => {
                    let imm12 = sign_extend((insn >> 12) & 0xFFF, 12) as u32;
                    let test = [Test::Eqz, Test::Nez, Test::Ltz, Test::Gez][m as usize];
                    Op::Branch(
                        Cond::Zero(s, test),
                        next.wrapping_add(imm12).wrapping_add(1),
                    )
                }
                2 => Op::Branch(Cond::Imm(s, m as u8, B4CONST[r as usize]), target8),
                _ => match m {
                    1 if r <= 1 => Op::Branch(Cond::Bool(s, r == 1), target8),
                    2 | 3 => Op::Branch(Cond::ImmU(s, m == 2, B4CONSTU[r as usize]), target8),
                    _ => Op::Helper(false),
                },
            }
        }
        7 => {
            let target = next
                .wrapping_add(sign_extend(imm8, 8) as u32)
                .wrapping_add(1);
            let cond = match r {
                6 | 7 => Cond::Bit(s, t | ((r & 1) << 4), false),
                14 | 15 => Cond::Bit(s, t | ((r & 1) << 4), true),
                _ => Cond::Regs(r, s, t),
            };
            Op::Branch(cond, target)
        }
        _ => Op::Helper(false),
    })
}

/// An exit with a target known when the block is compiled, which may be
/// linked straight to the block there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkExit {
    /// The instruction it leaves from.
    pub insn: usize,
    /// A taken branch, jump or call (PC written); else the fall-through.
    pub taken: bool,
    /// The target, if fixed.
    pub target: u32,
    /// For CALL(X)4/8/12, the PS.CALLINC it sets, which the target's ENTRY
    /// reads.
    pub callinc: Option<u8>,
    /// The target is in a register (RET, JX, CALLX, RETW): the slot caches
    /// the last one.
    pub dynamic: bool,
}

/// A block's linkable exits, in a fixed order: the emitter and the JIT
/// number link slots by it.
pub fn link_exits(insns: &[Insn]) -> Vec<LinkExit> {
    let mut exits = Vec::new();
    let last = insns.len() - 1;
    for (i, insn) in insns.iter().enumerate() {
        let exit = |taken, target, callinc, dynamic| LinkExit {
            insn: i,
            taken,
            target,
            callinc,
            dynamic,
        };
        match insn.op {
            Op::Branch(_, target) | Op::Jump(target) => exits.push(exit(true, target, None, false)),
            Op::Call(n, target) => exits.push(exit(true, target, (n > 0).then_some(n), false)),
            Op::CallReg(n, _) => exits.push(exit(true, 0, (n > 0).then_some(n), true)),
            Op::JumpReg(_) | Op::Retw | Op::Native(_) => exits.push(exit(true, 0, None, true)),
            _ => {}
        }
        let falls = match insn.op {
            Op::Branch(..) => true,
            op => !op.ends_block() && !matches!(op, Op::Helper(_)),
        };
        if i == last && falls {
            exits.push(exit(false, insn.next(), None, false));
        }
    }
    exits
}
