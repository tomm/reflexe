//! Orbits: loops whose every turn leaves the machine as it found it.
//!
//! The firmware's main loop polls queues and flags, thousands of
//! instructions a turn, and while nothing happens each turn ends in exactly
//! the state it began in: registers, and every word of memory it wrote. The
//! machine then goes round an orbit, and where it will be after any number
//! of cycles is known without running them.
//!
//! [`record`] has the interpreter run a turn and logs what each step does.
//! [`build`] makes an [`Orbit`] of the log: the state at every step, as
//! snapshots and what changes between them. [`Orbit::follow`] looks whether
//! the machine is at one of those states, in every register and word the
//! turn reads or writes, and moves it along to the last one before something
//! may happen: an event, or the end of the batch. Nothing else runs in
//! between, so the turn could not have gone differently.
//!
//! A turn that reads the time or a device is no orbit. Some words that a turn
//! leaves alone do change now and then, like FreeRTOS's tick count, or a
//! register whose old value a call saves and restores but nothing uses. Such
//! a word is an input: what comes of it is kept as a formula ([`Node`]) and
//! worked out again when it has changed, with the branches it decided looked
//! at again too.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::offset_of;

use super::decode::{Bin, Cond, Insn, Op, SrSource, SrTarget, Test, insn_at};
use super::dispatch_on;
use super::record::{in_window_vector, target};
use crate::bus::{Bus, Observed};
use crate::cpu::{Cpu, ps, vecofs};
use crate::hash::FastMap;
use crate::interp::{NativeStub, PcHook};
use crate::mem::{CODE_LINE_SHIFT, Memory, Reach};

/// The most cycles in a turn.
const MAX_TURN: u32 = 4096;
/// The room a batch must have left for one to be recorded.
pub const RECORD_ROOM: u32 = MAX_TURN + 512;
/// The most words of memory a turn may touch.
const MAX_WORDS: usize = 4096;
/// Steps between snapshots.
const SNAPSHOT: usize = 32;
/// The fewest cycles worth moving along.
const WORTHWHILE: u32 = 200;

// ===== The CPU as words =====

/// Every register an orbit's instructions may read or write, but for the
/// time. The rest of the CPU stays as it is.
pub const CPU_WORDS: usize = 64 + FIELDS.len() + 17;

/// The `u32` fields after the address registers, by offset.
const FIELDS: [usize; 27] = [
    offset_of!(Cpu, pc),
    offset_of!(Cpu, ps),
    offset_of!(Cpu, windowbase),
    offset_of!(Cpu, sar),
    offset_of!(Cpu, br),
    offset_of!(Cpu, prev_pc),
    offset_of!(Cpu, windowstart),
    offset_of!(Cpu, lbeg),
    offset_of!(Cpu, lend),
    offset_of!(Cpu, lcount),
    offset_of!(Cpu, scompare1),
    offset_of!(Cpu, epc),
    offset_of!(Cpu, exccause),
    offset_of!(Cpu, excvaddr),
    offset_of!(Cpu, acclo),
    offset_of!(Cpu, acchi),
    offset_of!(Cpu, intenable),
    offset_of!(Cpu, vecbase),
    offset_of!(Cpu, prid),
    offset_of!(Cpu, core_id),
    offset_of!(Cpu, threadptr),
    offset_of!(Cpu, cpenable),
    offset_of!(Cpu, excsave),
    offset_of!(Cpu, misc),
    offset_of!(Cpu, misc) + 4,
    offset_of!(Cpu, misc) + 8,
    offset_of!(Cpu, misc) + 12,
];
const PC: usize = 64;
const PS: usize = 65;
const WINDOWBASE: usize = 66;
const SAR: usize = 67;
const BR: usize = 68;
/// PC_WRITTEN, then the call size of each window.
const PC_WRITTEN: usize = 64 + FIELDS.len();
const CALLSIZES: usize = PC_WRITTEN + 1;

type CpuWords = [u32; CPU_WORDS];

/// Whether a lane of the CPU is one that instructions depend on only as an
/// operand, so that it may be an input. RETW does depend on a window's call
/// size, but not in an orbit ([`Walk::flow`]).
fn may_vary(lane: usize) -> bool {
    const LAST: usize = offset_of!(Cpu, misc) + 12;
    !(64..CALLSIZES).contains(&lane)
        || lane < PC_WRITTEN
            && matches!(
                FIELDS[lane - 64],
                offset if offset == offset_of!(Cpu, exccause)
                    || offset == offset_of!(Cpu, excvaddr)
                    || offset == offset_of!(Cpu, excsave)
                    || (offset_of!(Cpu, misc)..=LAST).contains(&offset)
            )
}

/// The lane of a CPU field.
fn field_lane(off: u32) -> Option<usize> {
    FIELDS
        .iter()
        .position(|&f| f == off as usize)
        .map(|i| 64 + i)
}

fn words(cpu: &Cpu) -> CpuWords {
    let mut w = [0; CPU_WORDS];
    w[..64].copy_from_slice(&cpu.ar.all());
    let base = (cpu as *const Cpu).cast::<u8>();
    for (w, off) in w[64..].iter_mut().zip(FIELDS) {
        // SAFETY: each offset is that of a u32 in the CPU.
        *w = unsafe { base.add(off).cast::<u32>().read() };
    }
    w[PC_WRITTEN] = cpu.pc_written as u32;
    for (w, &size) in w[CALLSIZES..].iter_mut().zip(&cpu.ar.callsizes()) {
        *w = size as u32;
    }
    w
}

fn set_words(cpu: &mut Cpu, w: &[u32]) {
    cpu.ar.set_all(w[..64].try_into().unwrap());
    let base = (cpu as *mut Cpu).cast::<u8>();
    for (&w, off) in w[64..].iter().zip(FIELDS) {
        // SAFETY: each offset is that of a u32 in the CPU.
        unsafe { base.add(off).cast::<u32>().write(w) };
    }
    cpu.pc_written = w[PC_WRITTEN] != 0;
    for (i, &size) in (0..16).zip(&w[CALLSIZES..]) {
        cpu.ar.set_callsize(i, size as u8);
    }
    cpu.window_hazard_refresh();
}

/// Whether the CPU is in no state that [`words`] leaves out and a turn
/// depends on, with no interrupt waiting that some step would take.
fn ready(cpu: &Cpu) -> bool {
    (0x4007_0000..0x4040_0000).contains(&cpu.vecbase)
        && cpu.real_window_vectors
        && cpu.running
        && !cpu.halted
        && !cpu.exception
        && !cpu.debug_break
        && !cpu.core_handoff
        && cpu.breakpoints.is_empty()
        && cpu.interrupt & cpu.intenable == 0
}

// ===== Recording =====

#[derive(Clone, Copy, Debug)]
enum Kind {
    Insn(Op),
    /// An instruction that faulted into a window vector. `checked`: its
    /// dispatch looked at the timers.
    Fault {
        checked: bool,
    },
    /// A window vector run as one operation, for this many registers.
    Vector {
        count: usize,
        underflow: bool,
    },
}

/// A word of memory a step read or wrote, by arena offset.
#[derive(Clone, Copy, Debug)]
struct Access {
    at: u32,
    /// The bytes of it, by the first and how many.
    byte: u32,
    size: u32,
    store: bool,
    old: u32,
    new: u32,
}

#[derive(Debug)]
struct Step {
    kind: Kind,
    /// The call size, as in [`Insn::size`].
    size: u8,
    pc: u32,
    len: u32,
    cost: u32,
    /// The registers it changed, and what to.
    changes: Vec<(usize, u32)>,
    accesses: Vec<Access>,
}

/// A turn, as it ran.
pub struct Log {
    start: Box<CpuWords>,
    steps: Vec<Step>,
}

fn access(mem: &Memory, addr: u32, size: u32, store: bool) -> Option<Access> {
    if !addr.is_multiple_of(size) {
        return None;
    }
    let word = addr & !3;
    let at = if store {
        mem.plain_words(word, 1)? as u32
    } else {
        mem.host_offset(word)?
    };
    let old = mem.word_at(at)?;
    Some(Access {
        at,
        byte: addr & 3,
        size,
        store,
        old,
        new: old,
    })
}

/// What an instruction about to run will read and write, or None if it may
/// not be in an orbit.
fn accesses(cpu: &Cpu, bus: &Bus, insn: &Insn) -> Option<Vec<Access>> {
    let known = |off: u32| field_lane(off).is_some();
    let at = |base: u8, off: u32| cpu.a(base as u32).wrapping_add(off);
    let mem = &bus.mem;
    Some(match insn.op {
        Op::Load(_, base, off, size, _) => vec![access(mem, at(base, off), size as u32, false)?],
        Op::LoadLit(_, addr) => vec![access(mem, addr, 4, false)?],
        Op::Store(_, base, off, size) => vec![access(mem, at(base, off), size as u32, true)?],
        Op::S32c1i(_, base, off) => vec![access(mem, at(base, off), 4, true)?],
        // Without vectors, these spill and fill windows themselves.
        Op::Entry(..) if cpu.seed_entry_link => return None,
        Op::Entry(..) | Op::Retw if !ps::woe(cpu.ps) || ps::excm(cpu.ps) => return None,
        Op::Rsr(_, SrSource::Ccount) | Op::Helper(_) | Op::Rfe => return None,
        Op::Rsr(_, SrSource::Field(off)) | Op::Wsr(_, SrTarget::Field(off, _)) if !known(off) => {
            return None;
        }
        _ => Vec::new(),
    })
}

/// What the window vector for `count` registers, about to run, will read
/// and write.
fn vector_accesses(cpu: &Cpu, bus: &Bus, count: usize, underflow: bool) -> Option<Vec<Access>> {
    let mem = &bus.mem;
    let store = !underflow;
    let core_at = cpu.a(count as u32 + 1).checked_sub(16)?;
    let mut all = Vec::new();
    for i in 0..4 {
        all.push(access(mem, core_at + i * 4, 4, store)?);
    }
    if count > 4 {
        let sp = if underflow { all[1].old } else { cpu.a(1) };
        let link = access(mem, sp.checked_sub(12)?, 4, false)?;
        all.push(link);
        let below = if count == 8 { 32 } else { 48 };
        let extra_at = link.old.checked_sub(below)?;
        for i in 0..count as u32 - 4 {
            all.push(access(mem, extra_at + i * 4, 4, store)?);
        }
    }
    Some(all)
}

/// Run the interpreter's dispatches from here until the CPU is as it is now,
/// if that is soon, logging them. Returns the log, if they may be an orbit,
/// and the instructions they ran.
#[cold]
pub fn record<H: PcHook>(
    cpu: &mut Cpu,
    bus: &mut Bus,
    hooks: &mut H,
    room: u32,
) -> (Option<Log>, u32) {
    let mut ran = 0;
    if !ready(cpu) || room < RECORD_ROOM {
        return (None, 0);
    }
    let start = Box::new(words(cpu));
    let mut steps = Vec::new();
    let mut before = *start;
    while ran < MAX_TURN {
        let Some(step) = record_step(cpu, bus, hooks, room, &before, &mut ran) else {
            return (None, ran);
        };
        for &(i, v) in &step.changes {
            before[i] = v;
        }
        steps.push(step);
        if before == *start {
            return (Some(Log { start, steps }), ran);
        }
    }
    (None, ran)
}

/// Run and log one dispatch, from the state `before`.
fn record_step<H: PcHook>(
    cpu: &mut Cpu,
    bus: &mut Bus,
    hooks: &mut H,
    room: u32,
    before: &CpuWords,
    ran: &mut u32,
) -> Option<Step> {
    let pc = cpu.pc;
    let hook = cpu.pc_written && hooks.may_hook(pc);
    let vector = pc.wrapping_sub(cpu.vecbase);
    let mut insn = None;
    let (mut kind, mut accesses) = if hook && hooks.window_vector(pc) {
        if vector > vecofs::WINDOW_UNDERFLOW12 {
            return None;
        }
        let count = 4 * (vector as usize / 0x80 + 1);
        let underflow = vector & 0x40 != 0;
        let accesses = vector_accesses(cpu, bus, count, underflow)?;
        (Kind::Vector { count, underflow }, accesses)
    } else if hook {
        let stub = hooks.native(pc)?;
        insn = Some(Insn {
            pc,
            raw: 0,
            len: 3,
            op: Op::Native(stub),
            need: 0,
            into: None,
            reach: Reach::Near,
            size: ps::callinc(cpu.ps) as u8,
            lbeg: None,
        });
        // Arguments in registers only.
        if ps::callinc(cpu.ps) > 2 {
            return None;
        }
        (Kind::Insn(Op::Native(stub)), Vec::new())
    } else {
        let i = insn_at(cpu, bus)?;
        insn = Some(i);
        (Kind::Insn(i.op), self::accesses(cpu, bus, &i)?)
    };

    let to = insn.as_ref().and_then(|i| target(cpu, i));
    let back = (cpu.lcount > 0).then_some(cpu.lbeg);
    let excm = ps::excm(cpu.ps);
    let (ccount, ran_before) = (cpu.ccount, *ran);
    let on = dispatch_on(cpu, bus, hooks, room, ran);
    let cost = *ran - ran_before;
    if !on || !ready(cpu) || cpu.ccount.wrapping_sub(ccount) != cost {
        return None;
    }

    // Where it went must be where it was meant to.
    if let Some(i) = &insn {
        if !excm && in_window_vector(cpu, pc) {
            let checked = matches!(i.op, Op::Entry(..) | Op::Retw);
            kind = Kind::Fault { checked };
            accesses.clear();
        } else if cpu.pc != i.fall() && Some(cpu.pc) != to && Some(cpu.pc) != back {
            return None;
        }
    } else if ps::excm(cpu.ps) || cpu.pc != cpu.epc[0] {
        return None;
    }

    for a in &mut accesses {
        a.new = bus.mem.word_at(a.at)?;
    }
    let after = words(cpu);
    let changes = (0..CPU_WORDS)
        .filter(|&i| after[i] != before[i])
        .map(|i| (i, after[i]))
        .collect();
    Some(Step {
        kind,
        size: insn.map_or(0, |i| i.size),
        pc,
        len: insn.map_or(0, |i| i.len),
        cost,
        changes,
        accesses,
    })
}

// ===== Formulas =====

/// How a value comes from words that may change: operands are other nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Node {
    /// The value at the start in this place, and those that go with it.
    Input(Place),
    Const(u32),
    Add(u32, u32),
    Sub(u32, u32),
    And(u32, u32),
    Or(u32, u32),
    Xor(u32, u32),
    Shl(u32, u8),
    Shr(u32, u8),
    Sar(u32, u8),
}

/// A branch or conditional move that goes this way only while `cond` of two
/// nodes is `holds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Guard {
    cond: Cond,
    x: u32,
    y: u32,
    holds: bool,
}

#[derive(Default)]
struct Nodes {
    /// Operands come before what uses them.
    list: Vec<Node>,
    vals: Vec<u32>,
    ids: FastMap<Node, u32>,
    guards: Vec<Guard>,
}

impl Nodes {
    fn eval(node: Node, vals: &[u32]) -> u32 {
        let v = |i: u32| vals[i as usize];
        match node {
            Node::Input(_) => unreachable!("inputs are read, not worked out"),
            Node::Const(k) => k,
            Node::Add(x, y) => v(x).wrapping_add(v(y)),
            Node::Sub(x, y) => v(x).wrapping_sub(v(y)),
            Node::And(x, y) => v(x) & v(y),
            Node::Or(x, y) => v(x) | v(y),
            Node::Xor(x, y) => v(x) ^ v(y),
            Node::Shl(x, n) => v(x) << n,
            Node::Shr(x, n) => v(x) >> n,
            Node::Sar(x, n) => ((v(x) as i32) >> n) as u32,
        }
    }

    fn add(&mut self, node: Node) -> u32 {
        self.add_as(node, None)
    }

    fn add_as(&mut self, node: Node, val: Option<u32>) -> u32 {
        if let Some(&id) = self.ids.get(&node) {
            return id;
        }
        let id = self.list.len() as u32;
        let val = val.unwrap_or_else(|| Self::eval(node, &self.vals));
        self.list.push(node);
        self.vals.push(val);
        self.ids.insert(node, id);
        id
    }

    fn guard(&mut self, guard: Guard) {
        if !self.guards.contains(&guard) {
            self.guards.push(guard);
        }
    }
}

/// Whether a condition on up to two registers' values holds.
fn holds(cond: Cond, x: u32, y: u32) -> bool {
    match cond {
        Cond::Zero(_, test) => tests(test, x),
        Cond::Imm(_, m, c) => match m {
            0 => x as i32 == c,
            1 => x as i32 != c,
            2 => (x as i32) < c,
            _ => x as i32 >= c,
        },
        Cond::ImmU(_, below, c) => (x < c) == below,
        Cond::Regs(r, ..) => match r {
            0 => x & y == 0,
            1 => x == y,
            2 => (x as i32) < y as i32,
            3 => x < y,
            4 => !x & y == 0,
            5 => x & 1 << (y & 31) == 0,
            8 => x & y != 0,
            9 => x != y,
            10 => x as i32 >= y as i32,
            11 => x >= y,
            12 => !x & y != 0,
            13 => x & 1 << (y & 31) != 0,
            _ => unreachable!("a branch on a bit is Cond::Bit"),
        },
        Cond::Bit(_, bit, set) => (x >> bit & 1 != 0) == set,
        Cond::Bool(..) => unreachable!("no formula reaches BR"),
    }
}

fn tests(test: Test, x: u32) -> bool {
    match test {
        Test::Eqz => x == 0,
        Test::Nez => x != 0,
        Test::Ltz => (x as i32) < 0,
        Test::Gez => x as i32 >= 0,
    }
}

// ===== Building =====

/// A lane's place, whatever the orbit: a CPU lane, or the arena offset of a
/// word of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Place {
    Cpu(u32),
    Mem(u32),
}

/// Places whose values at the start may change, and the input each is. More
/// than one may be the same, where a turn moves a value on from each to the
/// next.
type Inputs = BTreeMap<Place, Place>;

/// Walks a log, step by step: the value of every register and word, and the
/// node of each that depends on an input.
struct Walk<'a> {
    log: &'a Log,
    /// What may change, as which input.
    inputs: &'a Inputs,
    /// The inputs that got in the way, having reached something that no
    /// formula can.
    culprits: Vec<Place>,
    mem: Vec<u32>,
    index: FastMap<u32, usize>,
    /// Each lane's value at the start: the CPU's words, then memory's.
    first: Vec<u32>,
    vals: Vec<u32>,
    from: Vec<Option<u32>>,
    stored: Vec<bool>,
    nodes: Nodes,
}

/// What a step leaves in a lane.
type Entry = (usize, u32, Option<u32>);

impl Walk<'_> {
    /// The lane of the word at an arena offset, `old` before the turn's
    /// first access. None if there are too many, or if something else has
    /// written to it since the last.
    fn lane(&mut self, at: u32, old: u32) -> Option<usize> {
        if let Some(&lane) = self.index.get(&at) {
            return (self.vals[lane] == old).then_some(lane);
        }
        if self.mem.len() == MAX_WORDS {
            return None;
        }
        let lane = CPU_WORDS + self.mem.len();
        let from = self.input(Place::Mem(at), old);
        self.mem.push(at);
        self.index.insert(at, lane);
        self.first.push(old);
        self.vals.push(old);
        self.from.push(from);
        self.stored.push(false);
        Some(lane)
    }

    /// The node of a place at the start, holding `val`, if it is an input.
    fn input(&mut self, place: Place, val: u32) -> Option<u32> {
        let input = Node::Input(*self.inputs.get(&place)?);
        let id = self.nodes.add_as(input, Some(val));
        (self.nodes.vals[id as usize] == val).then_some(id)
    }

    fn reg(&self, r: usize) -> usize {
        (self.vals[WINDOWBASE] as usize * 4 + r) & 63
    }

    /// The node of a register, if it has one.
    fn node(&self, r: u8) -> Option<u32> {
        self.from[self.reg(r as usize)]
    }

    /// The node of a lane, made a constant if it has none.
    fn operand(&mut self, lane: usize) -> u32 {
        match self.from[lane] {
            Some(n) => n,
            None => self.nodes.add(Node::Const(self.vals[lane])),
        }
    }

    /// The place of a lane.
    fn place(&self, lane: usize) -> Place {
        match lane.checked_sub(CPU_WORDS) {
            Some(i) => Place::Mem(self.mem[i]),
            None => Place::Cpu(lane as u32),
        }
    }

    /// Have a lane depend on no input: one it does is a culprit.
    fn plain_lane(&mut self, lane: usize) {
        let Some(node) = self.from[lane].take() else {
            return;
        };
        let mut todo = vec![node];
        while let Some(n) = todo.pop() {
            match self.nodes.list[n as usize] {
                Node::Input(input) => self.culprits.push(input),
                Node::Const(_) => {}
                Node::Add(x, y)
                | Node::Sub(x, y)
                | Node::And(x, y)
                | Node::Or(x, y)
                | Node::Xor(x, y) => todo.extend([x, y]),
                Node::Shl(x, _) | Node::Shr(x, _) | Node::Sar(x, _) => todo.push(x),
            }
        }
    }

    /// [`Self::plain_lane`] for registers.
    fn plain(&mut self, regs: &[u8]) {
        for &r in regs {
            self.plain_lane(self.reg(r as usize));
        }
    }

    /// The node for an operation on two registers.
    fn bin(&mut self, op: Bin, x: u8, y: u8) -> Option<u32> {
        if self.node(x).is_none() && self.node(y).is_none() {
            return None;
        }
        let mut a = self.operand(self.reg(x as usize));
        let b = self.operand(self.reg(y as usize));
        if let Bin::AddX(n) | Bin::SubX(n) = op {
            a = self.nodes.add(Node::Shl(a, n));
        }
        Some(match op {
            Bin::Add | Bin::AddX(_) => self.nodes.add(Node::Add(a, b)),
            Bin::Sub | Bin::SubX(_) => self.nodes.add(Node::Sub(a, b)),
            Bin::And => self.nodes.add(Node::And(a, b)),
            Bin::Or if a == b => a,
            Bin::Or => self.nodes.add(Node::Or(a, b)),
            Bin::Xor => self.nodes.add(Node::Xor(a, b)),
            _ => {
                self.plain(&[x, y]);
                return None;
            }
        })
    }

    /// The node for bits of another.
    fn bits(&mut self, x: u32, shift: u32, mask: u32) -> u32 {
        let x = self.nodes.add(Node::Shr(x, shift as u8));
        let mask = self.nodes.add(Node::Const(mask));
        self.nodes.add(Node::And(x, mask))
    }

    /// Have the turn depend on a condition coming out as it did, if that
    /// depends on an input. Returns whether it held.
    fn decide(&mut self, cond: Cond) -> Option<bool> {
        let (x, y) = match cond {
            Cond::Zero(x, _) | Cond::Imm(x, ..) | Cond::ImmU(x, ..) | Cond::Bit(x, ..) => (x, x),
            Cond::Regs(_, x, y) => (x, y),
            Cond::Bool(b, set) => return Some((self.vals[BR] >> b & 1 != 0) == set),
        };
        let (lx, ly) = (self.reg(x as usize), self.reg(y as usize));
        let holds = holds(cond, self.vals[lx], self.vals[ly]);
        if self.from[lx].is_some() || self.from[ly].is_some() {
            let (x, y) = (self.operand(lx), self.operand(ly));
            self.nodes.guard(Guard { cond, x, y, holds });
        }
        Some(holds)
    }

    /// Follow what depends on inputs through an instruction: the registers
    /// and the word it writes, each with its node. None if that cannot be
    /// told, or if where the instruction goes, or which word it reaches,
    /// depends on one.
    fn flow(&mut self, step: &Step, op: Op) -> Option<Vec<(usize, Option<u32>)>> {
        let reg = |e: &Self, r: u8| e.reg(r as usize);
        let one = |lane, node| Some(vec![(lane, node)]);
        match op {
            Op::Nop | Op::SetSarImm(_) | Op::Rotw(_) | Op::Jump(_) => Some(Vec::new()),
            Op::Bin(op, d, x, y) => {
                let node = self.bin(op, x, y);
                one(reg(self, d), node)
            }
            Op::Un(_, d, x) => {
                self.plain(&[x]);
                one(reg(self, d), None)
            }
            Op::Div(_, d, x, y) => {
                self.plain(&[x, y]);
                one(reg(self, d), None)
            }
            Op::AddImm(d, x, imm) => {
                let node = self.node(x).map(|x| {
                    let k = self.nodes.add(Node::Const(imm));
                    self.nodes.add(Node::Add(x, k))
                });
                one(reg(self, d), node)
            }
            Op::Rsr(d, SrSource::Field(off)) => {
                let node = self.from[field_lane(off)?];
                one(reg(self, d), node)
            }
            Op::Const(d, _) | Op::Rsr(d, _) | Op::Rsil(d, _) => one(reg(self, d), None),
            Op::Slli(d, x, n) => {
                let node = self.node(x).map(|x| self.nodes.add(Node::Shl(x, n)));
                one(reg(self, d), node)
            }
            Op::Srli(d, x, n) => {
                let node = self.node(x).map(|x| self.nodes.add(Node::Shr(x, n)));
                one(reg(self, d), node)
            }
            Op::Srai(d, x, n) => {
                let node = self.node(x).map(|x| self.nodes.add(Node::Sar(x, n)));
                one(reg(self, d), node)
            }
            Op::Extui(d, x, shift, mask) => {
                let node = self.node(x).map(|x| self.bits(x, shift as u32, mask));
                one(reg(self, d), node)
            }
            Op::Wsr(x, SrTarget::Field(off, mask)) => {
                let lane = field_lane(off)?;
                if !may_vary(lane) || mask != u32::MAX {
                    self.plain(&[x]);
                }
                let node = self.node(x);
                one(lane, node)
            }
            Op::SetSar(_, x) | Op::Wsr(x, _) | Op::JumpReg(x) | Op::Loop(x, ..) => {
                self.plain(&[x]);
                Some(Vec::new())
            }
            Op::MovIf(d, x, t, test) => {
                let moves = self.decide(Cond::Zero(t, test))?;
                let node = self.node(if moves { x } else { d });
                one(reg(self, d), node)
            }
            Op::MovIfBool(d, x, bit, set) => {
                let moves = self.decide(Cond::Bool(bit, set))?;
                let node = self.node(if moves { x } else { d });
                one(reg(self, d), node)
            }
            Op::Load(_, base, ..) => {
                self.plain(&[base]);
                self.flow_load(step, op)
            }
            Op::LoadLit(..) => self.flow_load(step, op),
            Op::Store(v, base, ..) => {
                self.plain(&[base]);
                let a = step.accesses[0];
                let lane = self.lane(a.at, a.old)?;
                let v = reg(self, v);
                if self.from[v].is_none() && self.from[lane].is_none() {
                    return one(lane, None);
                }
                if a.size == 4 {
                    return one(lane, self.from[v]);
                }
                let mask = (1 << (a.size * 8)) - 1;
                let (old, new) = (self.operand(lane), self.operand(v));

                // Often it puts back what is there, as long as it is so: the
                // word is still the input it was.
                let there = self.bits(old, a.byte * 8, mask);
                if there == new {
                    return one(lane, self.from[lane]);
                }
                if a.old == a.new
                    && let Node::Input(_) = self.nodes.list[old as usize]
                {
                    let guard = Guard {
                        cond: Cond::Regs(1, 0, 0),
                        x: there,
                        y: self.bits(new, 0, mask),
                        holds: true,
                    };
                    self.nodes.guard(guard);
                    return one(lane, self.from[lane]);
                }
                let low = self.bits(new, 0, mask);
                let put = self.nodes.add(Node::Shl(low, a.byte as u8 * 8));
                let rest = self.bits(old, 0, !(mask << (a.byte * 8)));
                let node = self.nodes.add(Node::Or(rest, put));
                one(lane, Some(node))
            }
            Op::S32c1i(v, base, _) => {
                self.plain(&[v, base]);
                let a = step.accesses[0];
                let lane = self.lane(a.at, a.old)?;
                self.plain_lane(lane);
                Some(vec![(lane, None), (reg(self, v), None)])
            }
            Op::Branch(cond, _) => {
                self.decide(cond)?;
                Some(Vec::new())
            }
            Op::Call(n, _) => one(reg(self, n * 4), None),
            Op::CallReg(n, s) => {
                self.plain(&[s]);
                one(reg(self, n * 4), None)
            }
            // Without a call size in a0, it would take the window's.
            Op::Retw if step.size == 0 => None,
            Op::Retw => {
                self.plain(&[0]);
                Some(Vec::new())
            }
            Op::Entry(s, _) => {
                self.plain(&[s]);
                // The callee's register, seen from the caller's window.
                let to = self.reg(step.size as usize * 4 + (s & 3) as usize);
                let window = (self.vals[WINDOWBASE] as usize + step.size as usize) & 15;
                Some(vec![(to, None), (CALLSIZES + window, None)])
            }
            Op::Native(NativeStub::SetIntlevel) => {
                let first = step.size * 4;
                self.plain(&[first, first + 2]);
                one(reg(self, first + 2), None)
            }
            Op::Rfe | Op::Helper(_) => None,
        }
    }

    fn flow_load(&mut self, step: &Step, op: Op) -> Option<Vec<(usize, Option<u32>)>> {
        let (d, signed) = match op {
            Op::Load(d, _, _, _, signed) => (d, signed),
            Op::LoadLit(d, _) => (d, false),
            _ => return None,
        };
        let a = step.accesses[0];
        let lane = self.lane(a.at, a.old)?;
        let node = match self.from[lane] {
            Some(_) if signed => {
                self.plain_lane(lane);
                None
            }
            Some(n) if a.size < 4 => Some(self.bits(n, a.byte * 8, (1 << (a.size * 8)) - 1)),
            n => n,
        };
        Some(vec![(self.reg(d as usize), node)])
    }

    /// [`Self::flow`] through a window vector, which copies registers to
    /// memory or back.
    fn flow_vector(
        &mut self,
        step: &Step,
        count: usize,
        underflow: bool,
    ) -> Option<Vec<(usize, Option<u32>)>> {
        self.plain(&[count as u8 + 1]);
        let mut lanes = Vec::new();
        for a in &step.accesses {
            lanes.push(self.lane(a.at, a.old)?);
        }

        // The words that say where the rest are.
        if count > 4 {
            let sp = if underflow { lanes[1] } else { self.reg(1) };
            self.plain_lane(sp);
            self.plain_lane(lanes[4]);
        }

        let mut out = Vec::new();
        for r in 0..count {
            let reg = self.reg(r);
            let word = lanes[if r < 4 { r } else { r + 1 }];
            if underflow {
                out.push((reg, self.from[word]));
            } else {
                out.push((word, self.from[reg]));
            }
        }
        if !underflow && count > 4 {
            out.push((self.reg(0), None));
        }
        Some(out)
    }

    /// Take a step. Returns what it leaves where, but for what stays as it
    /// was whatever the inputs are.
    fn step(&mut self, step: &Step) -> Option<Vec<Entry>> {
        let flows = match step.kind {
            Kind::Insn(op) => self.flow(step, op)?,
            // RETW's depends on a0; the others' only on what is live.
            Kind::Fault { .. } => {
                self.plain(&[0]);
                Vec::new()
            }
            Kind::Vector { count, underflow } => self.flow_vector(step, count, underflow)?,
        };

        let mut lanes: Vec<usize> = step.changes.iter().map(|&(lane, _)| lane).collect();
        let mut old: Vec<(usize, u32)> = lanes.iter().map(|&l| (l, self.vals[l])).collect();
        for &(lane, v) in &step.changes {
            self.vals[lane] = v;
        }
        for a in step.accesses.iter().filter(|a| a.store) {
            let lane = self.index[&a.at];
            old.push((lane, self.vals[lane]));
            self.vals[lane] = a.new;
            self.stored[lane] = true;
            lanes.push(lane);
        }

        // Only what is accounted for may lose or keep a node.
        let mut out = Vec::new();
        for (lane, node) in flows {
            let was = std::mem::replace(&mut self.from[lane], node);
            if let Some(n) = node
                && self.nodes.vals[n as usize] != self.vals[lane]
            {
                return None;
            }
            let changed = old.iter().any(|&(l, v)| l == lane && v != self.vals[lane]);
            if changed || was.is_some() || node.is_some() {
                out.push((lane, self.vals[lane], node));
            }
            lanes.retain(|&l| l != lane);
        }
        for lane in lanes {
            if self.from[lane].is_some() {
                return None;
            }
            out.push((lane, self.vals[lane], None));
        }
        Some(out)
    }
}

/// Make an orbit of a log, where the words in `volatile`, and the registers,
/// may change between turns, as far as they may: what is an input depends on where the turn
/// begins. None if the log is not an orbit.
fn build(log: &Log, volatile: &BTreeSet<u32>) -> Option<Orbit> {
    let cpu = (0..CPU_WORDS)
        .filter(|&lane| may_vary(lane))
        .map(|lane| Place::Cpu(lane as u32));
    let mut inputs = cpu
        .chain(volatile.iter().map(|&at| Place::Mem(at)))
        .map(|place| (place, place))
        .collect();
    for _ in 0..REBUILDS {
        if let Some(orbit) = build_with(log, &mut inputs)? {
            return Some(orbit);
        }
    }
    None
}

/// The most turns to go round until the formulas stay the same.
const SETTLE: u32 = 20;

/// How often to try again to make an orbit with other inputs.
const REBUILDS: u32 = 32;

/// Make an orbit of a log with these inputs. If it is not one, but may be
/// with others, change them and return Some(None).
fn build_with(log: &Log, inputs: &mut Inputs) -> Option<Option<Orbit>> {
    let start = log.start.to_vec();
    let mut w = Walk {
        log,
        inputs,
        culprits: Vec::new(),
        mem: Vec::new(),
        index: FastMap::default(),
        first: start.clone(),
        vals: start,
        from: vec![None; CPU_WORDS],
        stored: vec![false; CPU_WORDS],
        nodes: Nodes::default(),
    };
    for lane in 0..CPU_WORDS {
        w.from[lane] = w.input(Place::Cpu(lane as u32), w.vals[lane]);
    }

    // Once round to see what the turn touches, and what it leaves that
    // depends on an input.
    for step in &log.steps {
        w.step(step)?;
    }
    if w.vals != w.first {
        return None;
    }
    if w.culprits.is_empty() {
        // A place must be left with the input it began with. If with
        // another, they are the same; otherwise it is none.
        let mut moved = Vec::new();
        for (lane, from) in w.from.iter().enumerate() {
            let place = w.place(lane);
            let Some(&input) = w.inputs.get(&place) else {
                continue;
            };
            match from.map(|n| w.nodes.list[n as usize]) {
                Some(Node::Input(other)) if other == input => {}
                Some(Node::Input(other)) => moved.push((place, input, Some(other))),
                _ => moved.push((place, input, None)),
            }
        }
        if moved.is_empty() {
            // Until each turn leaves what it found.
            let mut from = Vec::new();
            for _ in 0..SETTLE {
                if w.from == from {
                    w.nodes.guards.clear();
                    return walk_round(&mut w).map(Some);
                }
                from = w.from.clone();
                for step in &log.steps {
                    w.step(step)?;
                }
                if !w.culprits.is_empty() {
                    break;
                }
            }
            let culprits = std::mem::take(&mut w.culprits);
            if culprits.is_empty() {
                return None;
            }
            inputs.retain(|_, input| !culprits.contains(input));
            return Some(None);
        }
        for (place, input, other) in moved {
            match other.filter(|_| inputs.get(&place) == Some(&input)) {
                Some(other) => {
                    let into = inputs.get(&other).copied().unwrap_or(other);
                    for to in inputs.values_mut().filter(|to| **to == input) {
                        *to = into;
                    }
                }
                None if other.is_none() => {
                    inputs.remove(&place);
                }
                None => {}
            }
        }
        return Some(None);
    }

    let culprits = std::mem::take(&mut w.culprits);
    if culprits.is_empty() {
        return None;
    }
    inputs.retain(|_, input| !culprits.contains(input));
    Some(None)
}

/// Go round once more, making the orbit: it must leave the same again.
fn walk_round(w: &mut Walk) -> Option<Orbit> {
    let log = w.log;
    let from = w.from.clone();
    let width = w.vals.len();

    let steps = log.steps.len();
    let mut o = Orbit {
        width,
        turn: 0,
        cycles: Vec::with_capacity(steps),
        pcs: log.steps.iter().map(|s| s.pc).collect(),
        entries: Vec::new(),
        entries_at: Vec::with_capacity(steps + 1),
        snapshots: Vec::with_capacity((steps / SNAPSHOT + 1) * width),
        snapshot_nodes: Vec::with_capacity((steps / SNAPSHOT + 1) * width),
        by_key: FastMap::default(),
        unchecked: Vec::new(),
        nodes: Nodes::default(),
        code_lines: Vec::new(),
        stored_lines: Vec::new(),
        mem: Vec::new(),
        image: vec![0; width],
        image_nodes: vec![NO_NODE; width],
        last: (0, 0),
        adapted: 0,
        late: false,
    };
    for (i, step) in log.steps.iter().enumerate() {
        if i % SNAPSHOT == 0 {
            o.snapshot_nodes
                .extend(w.from.iter().map(|n| n.unwrap_or(NO_NODE)));
            o.snapshots.extend_from_slice(&w.vals);
        }
        w.plain(&[1]);
        let key = key(w.vals[PC], w.vals[WINDOWBASE], w.vals[w.reg(1)]);
        o.by_key.entry(key).or_default().push(i as u32);
        o.cycles.push(o.turn);
        o.entries_at.push(o.entries.len() as u32);

        o.turn += step.cost;
        if matches!(step.kind, Kind::Fault { checked: false }) {
            o.unchecked.push(o.turn);
        }
        for (lane, v, node) in w.step(step)? {
            o.entries.push(Change {
                lane: lane as u32,
                val: v,
                node: node.unwrap_or(NO_NODE),
            });
        }
    }
    o.entries_at.push(o.entries.len() as u32);
    if !w.culprits.is_empty() || w.from != from || w.vals != w.first || w.vals.len() != width {
        return None;
    }

    for (i, &at) in w.mem.iter().enumerate() {
        if w.stored[CPU_WORDS + i] {
            o.stored_lines.push(at >> CODE_LINE_SHIFT);
        }
    }
    o.stored_lines.sort_unstable();
    o.stored_lines.dedup();
    o.nodes = std::mem::take(&mut w.nodes);
    o.mem = std::mem::take(&mut w.mem);
    Some(o)
}

fn key(pc: u32, windowbase: u32, sp: u32) -> u64 {
    pc as u64 ^ (sp as u64) << 28 ^ (windowbase as u64) << 60
}

// ===== Following =====

/// The lack of a node: the value is the same every turn.
const NO_NODE: u32 = u32::MAX;

/// What a step leaves in a lane.
#[derive(Clone, Copy)]
struct Change {
    lane: u32,
    val: u32,
    node: u32,
}

pub struct Orbit {
    /// Lanes: the CPU's words, then the words of memory at `mem`.
    width: usize,
    mem: Vec<u32>,
    /// Cycles in a turn, and before each step of it.
    turn: u32,
    cycles: Vec<u32>,
    /// The PC of each step.
    pcs: Vec<u32>,
    /// What each step leaves in which lanes: step `i`'s are from
    /// `entries_at[i]` to the next.
    entries: Vec<Change>,
    entries_at: Vec<u32>,
    /// Every lane before each [`SNAPSHOT`]th step, and its node.
    snapshots: Vec<u32>,
    snapshot_nodes: Vec<u32>,
    /// Steps by [`key`].
    by_key: FastMap<u64, Vec<u32>>,
    /// Cycles after each step whose dispatch did not look at the timers.
    unchecked: Vec<u32>,
    nodes: Nodes,
    /// Arena lines its code came from, and lines it stores to.
    code_lines: Vec<u32>,
    stored_lines: Vec<u32>,
    /// A state, and the nodes in it.
    image: Vec<u32>,
    image_nodes: Vec<u32>,
    /// A step the CPU was at, and its CCOUNT then.
    last: (u32, u32),
    /// How often its inputs were found to have changed.
    adapted: u64,
    /// The last move stopped where an event pass comes late.
    late: bool,
}

impl Orbit {
    /// Mark the code the turn ran, which it is good for no longer than.
    /// False if it stores to that itself.
    pub fn mark_code(&mut self, log: &Log, bus: &mut Bus) -> bool {
        let vecbase = log.start[64 + VECBASE_FIELD];
        let vectors = (0..=vecofs::WINDOW_UNDERFLOW12 / 0x40)
            .map(|i| vecbase.wrapping_add(i * 0x40))
            .flat_map(|at| [at, at + 0x3F]);
        let mut code: Vec<u32> = log
            .steps
            .iter()
            .flat_map(|s| [s.pc, s.pc.wrapping_add(s.len.max(1) - 1)])
            .chain(vectors)
            .map(|addr| addr & !3)
            .collect();
        code.sort_unstable();
        code.dedup();
        let lines: BTreeSet<u32> = code
            .into_iter()
            .filter_map(|addr| bus.mem.host_offset(addr))
            .map(|h| h >> CODE_LINE_SHIFT)
            .collect();
        if self.stored_lines.iter().any(|line| lines.contains(line)) {
            return false;
        }
        for &line in &lines {
            bus.mem.mark_code(line << CODE_LINE_SHIFT);
        }
        self.code_lines = lines.into_iter().collect();
        true
    }

    /// Whether its code came from an arena line.
    pub fn runs(&self, line: u32) -> bool {
        self.code_lines.binary_search(&line).is_ok()
    }

    /// Whether it stores to an arena line.
    pub fn stores(&self, line: u32) -> bool {
        self.stored_lines.binary_search(&line).is_ok()
    }

    /// The snapshot before a step, and the changes since.
    fn since(&self, step: usize) -> (std::ops::Range<usize>, &[Change]) {
        let from = step / SNAPSHOT;
        let changes = self.entries_at[from * SNAPSHOT]..self.entries_at[step];
        (
            from * self.width..(from + 1) * self.width,
            &self.entries[changes.start as usize..changes.end as usize],
        )
    }

    /// Set `image` to the state before a step.
    fn draw(&mut self, step: usize) {
        let mut image = std::mem::take(&mut self.image);
        let (from, changes) = self.since(step);
        image.copy_from_slice(&self.snapshots[from]);
        for c in changes {
            image[c.lane as usize] = c.val;
        }
        self.image = image;
    }

    /// Set `image_nodes` to the nodes in the state before a step.
    fn draw_nodes(&mut self, step: usize) {
        let mut nodes = std::mem::take(&mut self.image_nodes);
        let (from, changes) = self.since(step);
        nodes.copy_from_slice(&self.snapshot_nodes[from]);
        for c in changes {
            nodes[c.lane as usize] = c.node;
        }
        self.image_nodes = nodes;
    }

    /// Whether the machine is as in `image`.
    fn matches(&self, now: &CpuWords, mem: &Memory) -> bool {
        let (regs, words) = self.image.split_at(CPU_WORDS);
        regs == now && mem.words_are(&self.mem, words)
    }

    /// The lanes in which the machine is not as in `image`, and what they
    /// hold.
    fn differences(&self, now: &CpuWords, mem: &Memory) -> Vec<(usize, u32)> {
        let words = self.mem.iter().map(|&at| mem.word_at(at).unwrap_or(0));
        now.iter()
            .copied()
            .chain(words)
            .enumerate()
            .filter(|&(lane, v)| self.image[lane] != v)
            .collect()
    }

    /// Whether the machine is before `step`, with `image` drawn for it, if
    /// inputs have changed. If so, take them.
    fn adapt(&mut self, step: usize, now: &CpuWords, mem: &Memory) -> bool {
        if self.nodes.list.is_empty() {
            return false;
        }
        let differ = self.differences(now, mem);
        self.draw_nodes(step);
        let mut inputs = Vec::new();
        for (lane, v) in differ {
            match self.image_nodes[lane] {
                NO_NODE => return false,
                n if matches!(self.nodes.list[n as usize], Node::Input(_)) => inputs.push((n, v)),
                _ => {}
            }
        }
        let mut vals = self.nodes.vals.clone();
        for (n, v) in inputs {
            vals[n as usize] = v;
        }
        for (i, &node) in self.nodes.list.iter().enumerate() {
            if !matches!(node, Node::Input(_)) {
                vals[i] = Nodes::eval(node, &vals);
            }
        }

        // It must be so in every lane, and the turn must go the same way.
        let words = self.mem.iter().map(|&at| mem.word_at(at).unwrap_or(0));
        let mut lanes = now.iter().copied().chain(words).zip(&self.image_nodes);
        let same = |g: &Guard| holds(g.cond, vals[g.x as usize], vals[g.y as usize]) == g.holds;
        if !lanes.all(|(v, &n)| n == NO_NODE || vals[n as usize] == v)
            || !self.nodes.guards.iter().all(same)
        {
            return false;
        }

        for (val, &n) in self.snapshots.iter_mut().zip(&self.snapshot_nodes) {
            if n != NO_NODE {
                *val = vals[n as usize];
            }
        }
        for c in &mut self.entries {
            if c.node != NO_NODE {
                c.val = vals[c.node as usize];
            }
        }
        self.nodes.vals = vals;
        self.adapted += 1;
        true
    }

    /// The step the machine is at, if it is on the orbit.
    fn locate(&mut self, cpu: &Cpu, mem: &Memory) -> Option<usize> {
        let steps = self.by_key.get(&key(cpu.pc, cpu.windowbase, cpu.a(1)))?;
        let mut steps: Vec<u32> = steps.clone();

        // Most likely it went on from where it last was.
        let since = cpu.ccount.wrapping_sub(self.last.1) as u64;
        let phase = ((self.cycles[self.last.0 as usize] as u64 + since) % self.turn as u64) as u32;
        if let Some(i) = steps.iter().position(|&s| self.cycles[s as usize] == phase) {
            steps.swap(0, i);
        }
        let now = words(cpu);
        for &step in &steps {
            self.draw(step as usize);
            if self.matches(&now, mem) || self.adapt(step as usize, &now, mem) {
                return Some(step as usize);
            }
        }
        None
    }

    /// If a turn was just like this, but for values: the words of memory that
    /// were off the orbit when it began, now that it has gone round.
    fn departures(&mut self, log: &Log, mem: &Memory) -> Option<Vec<u32>> {
        let (steps, start) = (self.pcs.len(), &*log.start);
        let sp = start[(start[WINDOWBASE] as usize * 4 + 1) & 63];
        let like = |step: usize| {
            let theirs = log.steps.iter().map(|s| s.pc);
            let (before, after) = self.pcs.split_at(step);
            log.steps.len() == steps && after.iter().chain(before).copied().eq(theirs)
        };
        let step = self
            .by_key
            .get(&key(start[PC], start[WINDOWBASE], sp))
            .and_then(|s| s.iter().map(|&s| s as usize).find(|&s| like(s)))?;
        self.draw(step);
        let words = self
            .differences(start, mem)
            .into_iter()
            .filter_map(|(lane, _)| Some(self.mem[lane.checked_sub(CPU_WORDS)?]))
            .collect();
        Some(words)
    }

    /// The last step, and turns before it, at most `cycles` after a step.
    fn after(&self, step: usize, cycles: u32) -> (u32, usize) {
        let at = self.cycles[step] + cycles;
        let (turns, rest) = (at / self.turn, at % self.turn);
        (turns, self.cycles.partition_point(|&c| c <= rest) - 1)
    }

    /// If the machine is on the orbit, move it on, at most `limit` cycles,
    /// before which nothing is due. Returns the cycles it moved.
    pub fn follow(&mut self, cpu: &mut Cpu, bus: &mut Bus, limit: u32) -> u32 {
        if limit < WORTHWHILE || !ready(cpu) {
            return 0;
        }
        let Some(from) = self.locate(cpu, &bus.mem) else {
            return 0;
        };

        // An idle event pass that comes right after a dispatch that does not
        // look at the timers comes late (`interp::count_unchecked`), so go
        // no further than that dispatch. Where someone has flexe's
        // dispatches to compare, stop for every pass, as its hooks do.
        self.late = false;
        let mut limit = limit;
        if cpu.skip_step != 0 {
            let mut pass = cpu.flexe_event().wrapping_sub(cpu.ccount);
            while pass <= limit {
                let at = (self.cycles[from] + pass) % self.turn;
                let at = if at == 0 { self.turn } else { at };
                if bus.dispatch_observer.is_some() || self.unchecked.binary_search(&at).is_ok() {
                    limit = pass.saturating_sub(1);
                    self.late = true;
                    break;
                }
                pass += cpu.skip_step;
            }
        }
        let (turns, to) = self.after(from, limit);
        let moved = turns * self.turn + self.cycles[to] - self.cycles[from];
        if moved < WORTHWHILE {
            return 0;
        }

        if let Some(observe) = &mut bus.dispatch_observer {
            observe(Observed::Dispatch(cpu));
            let steps = turns * self.cycles.len() as u32 + to as u32 - from as u32;
            observe(Observed::Unseen(steps - 1));
        }
        self.draw(to);
        let (regs, words) = self.image.split_at(CPU_WORDS);
        set_words(cpu, regs);
        bus.mem.set_words(&self.mem, words);
        cpu.irq_check = false;
        cpu.ccount = cpu.ccount.wrapping_add(moved);
        cpu.cycle_count += moved as u64;
        bus.periph.cores[cpu.core_id as usize & 1].ccount = cpu.ccount;
        self.last = (to as u32, cpu.ccount);
        moved
    }
}

/// VECBASE in [`FIELDS`].
const VECBASE_FIELD: usize = 17;
const _: () = assert!(FIELDS[VECBASE_FIELD] == offset_of!(Cpu, vecbase));
const _: () = assert!(FIELDS[PC - 64] == offset_of!(Cpu, pc));
const _: () = assert!(FIELDS[PS - 64] == offset_of!(Cpu, ps));
const _: () = assert!(FIELDS[WINDOWBASE - 64] == offset_of!(Cpu, windowbase));
const _: () = assert!(FIELDS[SAR - 64] == offset_of!(Cpu, sar));
const _: () = assert!(FIELDS[BR - 64] == offset_of!(Cpu, br));

// ===== Finding them =====

/// The most orbits kept for a core. Each window that a task may come back in
/// after another has run makes one of its own.
const KEPT: usize = 24;
/// Cycles between looks at whether the core is on an orbit: at first, and at
/// most, doubling each time it is not.
const FIRST_LOOK: u32 = 256;
const LAST_LOOK: u32 = 1 << 15;
/// Cycles between tries to record one, likewise.
const FIRST_TRY: u32 = 1 << 15;
const LAST_TRY: u32 = 1 << 27;

/// A wait, in cycles.
#[derive(Clone, Copy)]
struct Wait {
    from: u32,
    cycles: u32,
    /// How long the next will be.
    next: u32,
}

impl Wait {
    fn new(first: u32) -> Wait {
        Wait {
            from: 0,
            cycles: 0,
            next: first,
        }
    }

    #[inline(always)]
    fn over(&self, cpu: &Cpu) -> bool {
        cpu.ccount.wrapping_sub(self.from) >= self.cycles
    }

    fn start(&mut self, cpu: &Cpu, cycles: u32) {
        self.from = cpu.ccount;
        self.cycles = cycles;
    }

    /// Wait twice as long as before, but at most `longest`.
    fn longer(&mut self, cpu: &Cpu, longest: u32) {
        self.start(cpu, self.next);
        self.next = (self.next * 2).min(longest);
    }
}

/// A core's orbits.
pub struct Orbits {
    known: Vec<Orbit>,
    /// Words seen to change, by arena offset.
    volatile: BTreeSet<u32>,
    /// Until looking again, and until recording again.
    look: Wait,
    record: Wait,
    pub stats: OrbitStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct OrbitStats {
    /// Cycles moved, in how many moves, and looks that found no orbit.
    pub cycles: u64,
    pub moves: u64,
    pub misses: u64,
    /// Looks that found one with other inputs.
    pub adapted: u64,
    /// Moves that stopped where an event pass comes late (or at any, where
    /// flexe's dispatches are observed).
    pub late: u64,
    /// Turns recorded, and tries.
    pub recorded: u64,
    pub tries: u64,
}

impl Default for Orbits {
    fn default() -> Orbits {
        Orbits {
            known: Vec::new(),
            volatile: BTreeSet::new(),
            look: Wait::new(FIRST_LOOK),
            record: Wait::new(FIRST_TRY),
            stats: OrbitStats::default(),
        }
    }
}

impl Orbits {
    pub fn clear(&mut self) {
        let stats = self.stats;
        *self = Orbits {
            stats,
            ..Default::default()
        };
    }

    /// Drop those whose code was written.
    pub fn written(&mut self, lines: &[u32]) {
        self.known.retain(|o| !lines.iter().any(|&l| o.runs(l)));
    }

    /// Drop those that store to a line now translated from.
    pub fn translated(&mut self, line: u32) {
        self.known.retain(|o| !o.stores(line));
    }

    /// Whether to look for an orbit now.
    #[inline(always)]
    pub fn due(&self, cpu: &Cpu) -> bool {
        self.look.over(cpu)
    }

    /// Move the core along an orbit it is on, to just before the next event
    /// or the end of the batch, or see whether it is on one not yet known.
    /// Returns the instructions that ran, and how many are left before the
    /// event or the end.
    #[inline(never)]
    pub fn go_round<H: PcHook>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        hooks: &mut H,
        room: u32,
    ) -> (u32, u32) {
        let to_event = cpu.next_timer_event.saturating_sub(cpu.ccount);
        let limit = to_event.min(room).saturating_sub(1);
        if !self.known.is_empty() {
            if limit < WORTHWHILE {
                self.look.start(cpu, limit + 1);
                return (0, 0);
            }
            for i in 0..self.known.len() {
                let moved = self.known[i].follow(cpu, bus, limit);
                self.stats.adapted += std::mem::take(&mut self.known[i].adapted);
                if moved > 0 {
                    self.known.swap(0, i);
                    self.look.start(cpu, limit - moved + 1);
                    self.look.next = FIRST_LOOK;
                    self.record.start(cpu, FIRST_TRY);
                    self.record.next = FIRST_TRY;
                    self.stats.cycles += moved as u64;
                    self.stats.moves += 1;
                    self.stats.late += self.known[0].late as u64;
                    return (moved, (limit + 1 - moved).min(room - moved));
                }
            }
            self.stats.misses += 1;
        }

        self.look.longer(cpu, LAST_LOOK);
        if self.record.over(cpu) && room >= RECORD_ROOM {
            return (self.seek(cpu, bus, hooks, room), 0);
        }
        (0, 0)
    }

    /// Record a turn from here, if it is one. Returns the instructions that
    /// ran.
    #[cold]
    fn seek<H: PcHook>(&mut self, cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, room: u32) -> u32 {
        self.stats.tries += 1;
        let (log, ran) = record(cpu, bus, hooks, room);
        self.record.longer(cpu, LAST_TRY);
        let Some(log) = log else {
            return ran;
        };

        // One known already, but for what has changed: that will again.
        self.known
            .retain_mut(|o| match o.departures(&log, &bus.mem) {
                Some(words) => {
                    self.volatile.extend(words);
                    false
                }
                None => true,
            });
        let Some(mut orbit) = build(&log, &self.volatile) else {
            return ran;
        };
        if !orbit.mark_code(&log, bus) {
            return ran;
        }
        orbit.last = (0, cpu.ccount);
        self.known.insert(0, orbit);
        self.known.truncate(KEPT);
        self.stats.recorded += 1;
        self.record.start(cpu, FIRST_TRY);
        self.record.next = FIRST_TRY;
        self.look.start(cpu, 0);
        self.look.next = FIRST_LOOK;
        ran
    }
}
