//! The Cranelift JIT: translates hot guest blocks to host code.
//!
//! It must leave the machine exactly as the interpreter would, so a block
//! runs only where nothing could tell the difference: no hook at its entry,
//! no device event or interrupt check due before its last instruction, no
//! register-window fault, no zero-overhead loop end inside it, and room for
//! it in the batch. Its last instruction is retired by the interpreter's own
//! code. Guest writes to translated code (by any path) invalidate it before
//! it can run again, so the JIT is as coherent as the interpreter's fetch.
//!
//! Blocks chain: an exit to a fixed target, once linked, goes straight on to
//! the block there whenever the wrapper would have run it next (see
//! [`emit`]).

mod decode;
mod emit;
pub use emit::ChainEnd;
mod helpers;
mod memory;
mod worker;

#[cfg(test)]
mod tests;

use crate::bus::{Bus, Observed};
use crate::cpu::{Cpu, ps};
use crate::hash::FastMap;
use crate::interp::{self, Accel, NativeStub, PcHook};
use decode::{Insn, MAX_BLOCK, NEED_DYNAMIC, Op};
use emit::{BlockFn, Ctx, DYN_LINKS, DYN_WAYS, Enter, Link};
use worker::Translator;

/// Executions of a PC before it is translated.
const DEFAULT_THRESHOLD: u32 = 300;

/// How the JIT compiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitConfig {
    /// Runs of a block's address before it is compiled.
    pub threshold: u32,
    /// Compiler threads; 0 compiles on the emulation thread, as blocks get
    /// hot.
    pub workers: usize,
    pub opt_level: OptLevel,
    pub regalloc: Regalloc,
    /// Count the addresses left to the interpreter ([`Jit::top_declines`]),
    /// and why ([`JitStats::declines`]).
    pub profile: bool,
    /// Print the IR of the block at this address.
    pub dump: Option<u32>,
}

/// Cranelift's optimiser: off by default, as it cost more to compile than
/// it saved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptLevel {
    #[default]
    None,
    Speed,
    SpeedAndSize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Regalloc {
    #[default]
    Backtracking,
    SinglePass,
}

impl OptLevel {
    fn cranelift_name(self) -> &'static str {
        match self {
            OptLevel::None => "none",
            OptLevel::Speed => "speed",
            OptLevel::SpeedAndSize => "speed_and_size",
        }
    }
}

impl Regalloc {
    fn cranelift_name(self) -> &'static str {
        match self {
            Regalloc::Backtracking => "backtracking",
            Regalloc::SinglePass => "single_pass",
        }
    }
}

impl Default for JitConfig {
    /// Up to two compiler threads, leaving the emulation thread a core.
    fn default() -> JitConfig {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        JitConfig {
            threshold: DEFAULT_THRESHOLD,
            workers: cores.saturating_sub(1).clamp(1, 2),
            opt_level: OptLevel::None,
            regalloc: Regalloc::Backtracking,
            profile: false,
            dump: None,
        }
    }
}

impl JitConfig {
    /// The default, compiling on the emulation thread.
    pub fn in_line() -> JitConfig {
        JitConfig {
            workers: 0,
            ..JitConfig::default()
        }
    }

    /// The default with the `REFLEXE_JIT_*` tuning knobs applied, for front
    /// ends (the library itself reads no environment):
    /// `REFLEXE_JIT_THRESHOLD`, `REFLEXE_JIT_WORKERS`, `REFLEXE_JIT_SYNC`
    /// (no workers), `REFLEXE_JIT_OPT` (none, speed, speed_and_size),
    /// `REFLEXE_JIT_REGALLOC` (backtracking, single_pass),
    /// `REFLEXE_JIT_PROFILE` and `REFLEXE_JIT_DUMP` (a hex address).
    pub fn from_env() -> JitConfig {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        let mut c = JitConfig::default();
        if let Some(t) = var("REFLEXE_JIT_THRESHOLD").and_then(|v| v.parse().ok()) {
            c.threshold = t;
        }
        if let Some(w) = var("REFLEXE_JIT_WORKERS").and_then(|v| v.parse().ok()) {
            c.workers = w;
        }
        if var("REFLEXE_JIT_SYNC").is_some() {
            c.workers = 0;
        }
        match var("REFLEXE_JIT_OPT").as_deref() {
            Some("speed") => c.opt_level = OptLevel::Speed,
            Some("speed_and_size") => c.opt_level = OptLevel::SpeedAndSize,
            _ => {}
        }
        if var("REFLEXE_JIT_REGALLOC").as_deref() == Some("single_pass") {
            c.regalloc = Regalloc::SinglePass;
        }
        c.profile = var("REFLEXE_JIT_PROFILE").is_some();
        c.dump = var("REFLEXE_JIT_DUMP")
            .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
        c
    }
}

/// Entries in the direct-mapped lookup table.
const TABLE_SIZE: usize = 1 << 14;

/// Link slots per chunk of the slot arena, which never moves.
const LINK_CHUNK: usize = 4096;

/// No block at this PC (a negative entry).
const NO_BLOCK: u32 = u32::MAX;

/// Not translated yet: the entry counts executions.
const PENDING: u32 = u32::MAX - 1;

/// An unused direct-mapped entry: no instruction lives at this PC.
const EMPTY: Entry = Entry {
    pc: u32::MAX,
    idx: NO_BLOCK,
    heat: 0,
};

/// A direct-mapped lookup entry: a block, a negative entry, or a PC still
/// warming up.
#[derive(Clone, Copy)]
struct Entry {
    pc: u32,
    idx: u32,
    heat: u32,
}

struct Block {
    /// None until compiled.
    f: Option<BlockFn>,
    pc: u32,
    len: usize,
    /// The PC after each instruction where a zero-overhead loop ending there
    /// would loop back ([`Insn::loop_end`]; `NO_END` after a jump).
    ends: Vec<u32>,
    /// The lowest and highest of `ends` for the instructions but the last:
    /// a loop ending outside them cannot cut the block. Empty if lo > hi.
    lend_lo: u32,
    lend_hi: u32,
    /// For each window hazard (WINDOWSTART bits for WB+1..WB+3), how many
    /// leading instructions run without a window-overflow fault, counting
    /// a first ENTRY (whose need varies) as safe.
    safe: [u8; 8],
    /// The first instruction, if it is an ENTRY (only a first can be), for
    /// its need at run time.
    entry: Option<(u32, u32)>,
    /// That ENTRY's need for each PS.CALLINC.
    entry_need: [u8; 4],
    /// Link slots that lead here, to unlink when the block goes.
    incoming: Vec<usize>,
    /// It starts with a RETW.
    retw_head: bool,
}

impl Block {
    fn new(insns: &[Insn]) -> Block {
        let safe = std::array::from_fn(|hazard| {
            insns
                .iter()
                .position(|i| {
                    i.need != NEED_DYNAMIC
                        && i.need != 0
                        && hazard as u32 & ((1 << i.need) - 1) != 0
                })
                .unwrap_or(insns.len()) as u8
        });
        let first = insns.first().expect("blocks are never empty");
        let entry = (first.need == NEED_DYNAMIC).then_some((first.raw, first.len));
        let entry_need = std::array::from_fn(|callinc| {
            entry.map_or(0, |(raw, len)| {
                let mut cpu = Cpu::new();
                cpu.ps = (callinc as u32) << ps::CALLINC_SHIFT;
                interp::operand_need(&cpu, raw, len) as u8
            })
        });
        Block {
            f: None,
            pc: first.pc,
            len: insns.len(),
            ends: insns
                .iter()
                .map(|i| i.loop_end().unwrap_or(NO_END))
                .collect(),
            lend_lo: inner_ends(insns).min().unwrap_or(1),
            lend_hi: inner_ends(insns).max().unwrap_or(0),
            safe,
            entry,
            entry_need,
            incoming: Vec::new(),
            retw_head: first.op == Op::Retw,
        }
    }

    /// The window hazards at which the whole block runs without a fault,
    /// entered with PS.CALLINC `callinc` (None: any).
    fn safe_mask(&self, callinc: Option<u8>) -> u8 {
        let mut mask = 0;
        for hazard in 0..8u32 {
            let mut ok = self.safe[hazard as usize] as usize == self.len;
            if self.entry.is_some() {
                let needs = match callinc {
                    Some(c) => &self.entry_need[c as usize..=c as usize],
                    None => &self.entry_need[..],
                };
                ok &= needs
                    .iter()
                    .all(|&need| need == 0 || hazard & ((1 << need) - 1) == 0);
            }
            mask |= (ok as u8) << hazard;
        }
        mask
    }

    /// How many leading instructions run without a window-overflow fault.
    #[inline(always)]
    fn safe_len(&self, cpu: &Cpu) -> usize {
        let hazard = cpu.window_hazard as u32 & 7;
        if let Some((raw, len)) = self.entry {
            let need = interp::operand_need(cpu, raw, len);
            if need != 0 && hazard & ((1 << need) - 1) != 0 {
                return 0;
            }
        }
        self.safe[hazard as usize] as usize
    }

    /// Instructions up to and including the one ending at a zero-overhead
    /// loop's LEND, if that is before the block's last.
    #[inline(always)]
    fn loop_cut(&self, lend: u32, n: usize) -> Option<usize> {
        if lend < self.lend_lo || lend > self.lend_hi {
            return None;
        }
        let inner = &self.ends[..n.saturating_sub(1)];
        inner.iter().position(|&e| e == lend).map(|i| i + 1)
    }
}

/// A window trap's dispatches, as the wrapper would make them with `room`
/// instructions left: the interpreter's at the PC (the access that faults,
/// or the RETW), then, if that went to a window vector with a hook, the
/// hook's. Returns the instructions they ran.
fn trap_dispatches<H: PcHook>(cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, room: u32) -> u32 {
    let mut ran = 0;
    for vector in [false, true] {
        if vector && !(cpu.pc_written && hooks.window_vector(cpu.pc)) {
            break;
        }
        if !dispatch_on(cpu, bus, hooks, room, &mut ran) {
            break;
        }
    }
    ran
}

/// One of a run of the interpreter's dispatches that the JIT makes for the
/// wrapper, `ran` instructions into a batch with `room`: a hook spans no
/// further than the room left. Whether the run may go on, as the wrapper's
/// loop would: no stop, and room left.
fn dispatch_on<H: PcHook>(
    cpu: &mut Cpu,
    bus: &mut Bus,
    hooks: &mut H,
    room: u32,
    ran: &mut u32,
) -> bool {
    let r = interp::step_dispatch_in(cpu, bus, hooks, room - *ran);
    *ran += r.max(1) as u32;
    !(r < 0 || !cpu.running || cpu.halted || cpu.core_handoff || cpu.exception || *ran >= room)
}

/// Whether a RETW leaves the block for the interpreter (see
/// `Emitter::retw`): a0 has no call size, or the caller's window was
/// spilled.
fn retw_slow(cpu: &Cpu) -> bool {
    let n = cpu.a(0) >> 30;
    let ret_wb = cpu.windowbase.wrapping_sub(n) & 0xF;
    n == 0 || cpu.windowstart & (1 << ret_wb) == 0
}

/// No loop end: after a jump, which writes the PC.
const NO_END: u32 = u32::MAX;

/// The loop ends of a block's instructions but the last.
fn inner_ends(insns: &[Insn]) -> impl Iterator<Item = u32> + '_ {
    insns[..insns.len().saturating_sub(1)]
        .iter()
        .filter_map(Insn::loop_end)
}

/// What linking a slot needs: where its exit goes, and how.
#[derive(Clone, Copy)]
struct LinkMeta {
    target: u32,
    /// The exit writes the PC (a hook at the target would then run).
    taken: bool,
    callinc: Option<u8>,
}

/// Why a dispatch went to the interpreter rather than a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Decline {
    /// The PC has not run often enough to be translated.
    Cold,
    /// Nothing translatable starts there (a stub, or a lone helper).
    NoBlock,
    /// The block's code has not arrived from the compiler.
    Compiling,
    /// The core is halted, or an interrupt check is due.
    Interrupt,
    /// The device link has changes to apply.
    Devices,
    /// A hook may run at the PC.
    Hook,
    /// A new breakpoint flushed the code.
    Breakpoint,
    /// A window hazard or a loop end cut the block to nothing.
    Cut,
    /// Not enough room left in the batch.
    Room,
    /// A timer event falls inside the block.
    Deadline,
    /// The block left before its first instruction (an MMIO access).
    Empty,
}

impl Decline {
    pub const ALL: [Decline; 11] = [
        Decline::Cold,
        Decline::NoBlock,
        Decline::Compiling,
        Decline::Interrupt,
        Decline::Devices,
        Decline::Hook,
        Decline::Breakpoint,
        Decline::Cut,
        Decline::Room,
        Decline::Deadline,
        Decline::Empty,
    ];
}

#[derive(Clone, Debug, Default)]
pub struct JitStats {
    /// Dispatches left to the interpreter, by [`Decline`] (counted only
    /// when profiling).
    pub declines: [u64; Decline::ALL.len()],
    /// Why chains returned to the wrapper, by [`emit::ChainEnd`] (counted
    /// only when profiling).
    pub chain_ends: [u64; emit::ChainEnd::ALL.len()],
    pub blocks_compiled: u64,
    /// Window faults and their vectors run for the interpreter.
    pub window_traps: u64,
    /// Of those, the ones run inside a chain (`helpers::trap`).
    pub chain_traps: u64,
    /// Wrapper calls that ran blocks, and those that chained on.
    pub block_runs: u64,
    pub chained: u64,
    pub instructions: u64,
    pub invalidations: u64,
    pub flushes: u64,
    pub compile_seconds: f64,
}

pub struct Jit {
    translator: Translator,
    enter: Enter,
    /// Link slots, in chunks that never move (generated code holds their
    /// addresses), the next free one, and what each is for.
    links: Vec<Box<[Link]>>,
    links_free: usize,
    link_meta: FastMap<usize, LinkMeta>,
    /// Links for exits to a PC from a register, by target PC: one part of
    /// [`DYN_LINKS`] for each PS.CALLINC 0..3 the exit sets. Generated code
    /// holds its address.
    dyn_links: Box<[Link]>,
    /// Slots whose exits found no compiled block yet, by target: linked
    /// when it arrives.
    waiting: FastMap<u32, Vec<usize>>,
    blocks: Vec<Block>,
    /// Blocks by PC.
    by_pc: FastMap<u32, u32>,
    /// Blocks cut short of the full block at a PC, by instruction count.
    variants: FastMap<(u32, usize), u32>,
    /// Blocks that run a hook natively, by its PC: for calls there. The
    /// block in `by_pc` is for code that runs on into the PC.
    stub_blocks: FastMap<u32, u32>,
    fast: Vec<Entry>,
    /// The heat of PCs warming up that lost their `fast` entry to another.
    evicted_heat: FastMap<u32, u32>,
    /// Blocks translated from each arena code line.
    lines: FastMap<u32, Vec<u32>>,
    map_generation: u64,
    threshold: u32,
    pub stats: JitStats,
    /// Dispatches the JIT left to the interpreter, by PC
    /// (`REFLEXE_JIT_PROFILE`).
    declines: Option<FastMap<(u32, Decline), u64>>,
    /// When profiling: chain ends by the PC of the exit's last
    /// instruction, the PC it left for, and why.
    chain_end_sites: FastMap<(u32, u32, emit::ChainEnd), u64>,
    /// The way of a full dynamic set that the next new target replaces.
    dyn_evict: usize,
    /// Why the last dispatch was declined (kept only when profiling).
    last_decline: Decline,
    /// Every breakpoint either core has had since the code was last
    /// flushed: no block starts at one or runs over one.
    breakpoints: Vec<u32>,
    /// The interpreter is running cold code: until control leaves the
    /// straight line, there is no block head to look up.
    cold: bool,
}

#[inline(always)]
fn slot(pc: u32) -> usize {
    (pc ^ (pc >> 14)) as usize & (TABLE_SIZE - 1)
}

impl Jit {
    pub fn new(config: &JitConfig) -> Result<Jit, crate::Error> {
        Ok(Jit {
            translator: Translator::new(config).map_err(crate::Error::new)?,
            enter: Enter::new().map_err(crate::Error::new)?,
            links: Vec::new(),
            links_free: 0,
            link_meta: FastMap::default(),
            dyn_links: vec![Link::default(); 4 * DYN_LINKS].into_boxed_slice(),
            waiting: FastMap::default(),
            blocks: Vec::new(),
            by_pc: FastMap::default(),
            variants: FastMap::default(),
            stub_blocks: FastMap::default(),
            fast: vec![EMPTY; TABLE_SIZE],
            evicted_heat: FastMap::default(),
            lines: FastMap::default(),
            map_generation: u64::MAX,
            threshold: config.threshold.max(1),
            stats: JitStats::default(),
            declines: config.profile.then(FastMap::default),
            last_decline: Decline::Cold,
            chain_end_sites: FastMap::default(),
            dyn_evict: 0,
            breakpoints: Vec::new(),
            cold: false,
        })
    }

    /// Drop translations whose code changed under them.
    #[cold]
    fn sync(&mut self, bus: &mut Bus) {
        let written = bus.mem.take_code_writes();
        if bus.mem.map_generation() != self.map_generation {
            // A remap moves code under guest PCs: start again.
            if !self.by_pc.is_empty() {
                self.stats.flushes += 1;
            }
            self.flush(bus);
            return;
        }

        let mut dead = Vec::new();
        for line in written {
            if let Some(list) = self.lines.remove(&line) {
                dead.extend(list);
            }
        }
        if dead.is_empty() {
            return;
        }
        self.stats.invalidations += 1;
        for &idx in &dead {
            for slot in std::mem::take(&mut self.blocks[idx as usize].incoming) {
                // SAFETY: slots live in the arena as long as the JIT.
                unsafe { *(slot as *mut Link) = Link::default() };
            }
        }
        dead.sort_unstable();
        let live = |i: &u32| dead.binary_search(i).is_err();
        self.by_pc.retain(|_, i| *i == NO_BLOCK || live(i));
        self.variants.retain(|_, i| *i == NO_BLOCK || live(i));
        for list in self.lines.values_mut() {
            list.retain(live);
        }
        // Only the dead blocks' entries go: PCs warming up keep their heat.
        for e in &mut self.fast {
            if e.idx != NO_BLOCK && e.idx != PENDING && !live(&e.idx) {
                *e = EMPTY;
            }
        }
    }

    /// Drop every translation, as after a reset reloads the code.
    pub fn flush_all(&mut self, bus: &mut Bus) {
        if !self.by_pc.is_empty() {
            self.stats.flushes += 1;
        }
        self.flush(bus);
    }

    /// Drop every translation. Their link slots go too: no block that
    /// holds one can run again.
    fn flush(&mut self, bus: &mut Bus) {
        self.links.clear();
        self.links_free = 0;
        self.dyn_links.fill(Link::default());
        self.link_meta.clear();
        self.waiting.clear();
        for block in &mut self.blocks {
            block.incoming.clear();
        }
        self.map_generation = bus.mem.map_generation();
        bus.mem.clear_code_marks();
        self.by_pc.clear();
        self.variants.clear();
        self.stub_blocks.clear();
        self.lines.clear();
        self.fast.fill(EMPTY);
        self.evicted_heat.clear();
    }

    #[cfg(test)]
    fn sync_all(&mut self, bus: &mut Bus) {
        self.flush(bus);
    }

    /// Mark the lines translated code came from in another bus holding the
    /// same code, so the JIT can run on it.
    #[cfg(test)]
    fn mark_code_in(&self, bus: &mut Bus) {
        for &line in self.lines.keys() {
            bus.mem.mark_code(line << crate::mem::CODE_LINE_SHIFT);
        }
    }

    /// Translate the block at `pc`, of at most `limit` instructions.
    fn compile(
        &mut self,
        cpu: &Cpu,
        bus: &mut Bus,
        pc: u32,
        limit: usize,
        hooked: &dyn Fn(u32) -> bool,
    ) -> u32 {
        let mut insns = decode::decode_block(cpu, bus, pc, limit, hooked);
        if let Some(i) = insns.iter().position(|i| self.breakpoints.contains(&i.pc)) {
            insns.truncate(i);
            decode::end_on_exit(&mut insns);
        }
        // A lone helper is cheaper left to the interpreter.
        let lone_helper = insns.len() == 1 && matches!(insns[0].op, Op::Helper(_));
        if insns.is_empty() || lone_helper || (limit < MAX_BLOCK && insns.len() != limit) {
            return NO_BLOCK;
        }

        // A literal becomes a constant. Its bytes are watched like code, so
        // a write to them drops the block.
        let mut literals = Vec::new();
        for insn in &mut insns {
            if let decode::Op::LoadLit(d, addr) = insn.op
                && let (Some(h), Some(v)) = (bus.mem.host_offset(addr), bus.mem.ram_read32(addr))
            {
                insn.op = decode::Op::Const(d, v);
                literals.extend([h, h + 3]);
            }
        }

        let idx = self.blocks.len() as u32;
        self.note_lines(bus, &insns, &literals, idx);
        self.blocks.push(Block::new(&insns));
        let links = self.alloc_links(&insns);
        if let Some(done) = self.translator.submit(idx, insns, links) {
            self.install(done);
        }
        idx
    }

    /// The block that runs the hook at `pc` natively, translated on first
    /// use. It is not guest code, so no write drops it.
    fn stub_block(&mut self, pc: u32, stub: NativeStub) -> u32 {
        if let Some(&idx) = self.stub_blocks.get(&pc) {
            return idx;
        }
        let insns = vec![Insn {
            pc,
            raw: 0,
            len: 3,
            op: Op::Native(stub),
            need: 0,
        }];
        let idx = self.blocks.len() as u32;
        self.blocks.push(Block::new(&insns));
        let links = self.alloc_links(&insns);
        self.stub_blocks.insert(pc, idx);
        if let Some(done) = self.translator.submit(idx, insns, links) {
            self.install(done);
        }
        idx
    }

    /// Unlinked slots for a block's linkable exits; their address.
    fn alloc_links(&mut self, insns: &[Insn]) -> usize {
        let exits = decode::link_exits(insns);
        if self.links.is_empty() || self.links_free + exits.len() > LINK_CHUNK {
            self.links
                .push(vec![Link::default(); LINK_CHUNK].into_boxed_slice());
            self.links_free = 0;
        }
        let chunk = self.links.last_mut().expect("a chunk was just made");
        let base = chunk[self.links_free..].as_mut_ptr() as usize;
        self.links_free += exits.len();
        // A dynamic exit's slot goes unused: it links through the table.
        for (i, exit) in exits.iter().enumerate().filter(|(_, e)| !e.dynamic) {
            self.link_meta.insert(
                base + i * std::mem::size_of::<Link>(),
                LinkMeta {
                    target: exit.target,
                    taken: exit.taken,
                    callinc: exit.callinc,
                },
            );
        }
        base
    }

    /// Link a slot an exit found empty, to the full, compiled block at its
    /// target, unless a hook may run there. A dynamic exit's target is where
    /// the CPU went.
    #[cold]
    fn link<H: PcHook>(&mut self, slot: usize, hooks: &H, cpu: &Cpu) {
        let table = self.dyn_links.as_ptr() as usize;
        let part = DYN_LINKS * std::mem::size_of::<Link>();
        if (table..table + 4 * part).contains(&slot) {
            self.link_dynamic(slot, ((slot - table) / part) as u8, hooks, cpu);
            return;
        }

        // SAFETY: the slot is in the arena, which lives as long as the JIT.
        let link = unsafe { &mut *(slot as *mut Link) };
        if link.never || link.queued {
            return;
        }
        let Some(meta) = self.link_meta.get(&slot).copied() else {
            return;
        };
        if meta.taken && hooks.may_hook(meta.target) {
            match hooks.native(meta.target) {
                // Linked once compiled; a miss until then.
                Some(stub) => {
                    let idx = self.stub_block(meta.target, stub);
                    self.fill_link(slot, meta, idx);
                }
                None => link.never = true,
            }
            return;
        }
        let key = meta.target;
        match self.by_pc.get(&key) {
            Some(&NO_BLOCK) => link.never = true,
            Some(&idx) if self.blocks[idx as usize].f.is_some() => self.fill_link(slot, meta, idx),
            _ => {
                // Not translated, or not compiled yet: link when it is.
                self.waiting.entry(key).or_default().push(slot);
                link.queued = true;
            }
        }
    }

    /// Link the dynamic table's entry for the PC the CPU went to, by an exit
    /// that set PS.CALLINC `callinc` (or none, 0), in the set at `set`: the
    /// entry already for the PC, else an empty one, else each in turn. A
    /// hook there makes it an entry that leaves; no compiled block, one
    /// that misses until there is.
    #[cold]
    fn link_dynamic<H: PcHook>(&mut self, set: usize, callinc: u8, hooks: &H, cpu: &Cpu) {
        let target = cpu.pc;
        let size = std::mem::size_of::<Link>();
        let ways = (0..DYN_WAYS).map(|w| set + w * size);
        // SAFETY: the set is in the table, which lives as long as the JIT.
        let pc_at = |slot: usize| unsafe { (*(slot as *const Link)).pc };
        let slot = match ways.clone().find(|&w| pc_at(w) == target) {
            Some(w) => w,
            None => match ways.clone().find(|&w| pc_at(w) == 0) {
                Some(w) => w,
                None => {
                    self.dyn_evict = (self.dyn_evict + 1) % DYN_WAYS;
                    set + self.dyn_evict * size
                }
            },
        };
        let meta = LinkMeta {
            target,
            taken: true,
            callinc: (callinc > 0).then_some(callinc),
        };
        // SAFETY: the slot is in the table, which lives as long as the JIT.
        let link = unsafe { &mut *(slot as *mut Link) };
        if hooks.may_hook(target) {
            match hooks.native(target) {
                Some(stub) => {
                    let idx = self.stub_block(target, stub);
                    *link = Link {
                        pc: target,
                        ..Link::default()
                    };
                    self.fill_link(slot, meta, idx);
                }
                None => {
                    *link = Link {
                        never: true,
                        pc: target,
                        ..Link::default()
                    }
                }
            }
            return;
        }
        match self.by_pc.get(&target) {
            Some(&idx) if idx != NO_BLOCK && self.blocks[idx as usize].f.is_some() => {
                self.fill_link(slot, meta, idx);
            }
            _ => {
                *link = Link {
                    pc: target,
                    ..Link::default()
                }
            }
        }
    }

    /// Point a slot at compiled block `idx`.
    fn fill_link(&mut self, slot: usize, meta: LinkMeta, idx: u32) {
        let block = &self.blocks[idx as usize];
        let Some(f) = block.f else {
            return;
        };
        let filled = Link {
            code: f as usize,
            len: block.len as u32,
            lend_lo: block.lend_lo,
            lend_hi: block.lend_hi,
            safe: block.safe_mask(meta.callinc),
            never: false,
            queued: false,
            pc: block.pc,
        };
        // SAFETY: the slot is in the arena, which lives as long as the JIT.
        unsafe { *(slot as *mut Link) = filled };
        self.blocks[idx as usize].incoming.push(slot);
    }

    /// Code for a block arrived. A block dropped meanwhile keeps it unused.
    fn install(&mut self, done: worker::Compiled) {
        self.blocks[done.idx as usize].f = Some(done.code);
        self.stats.compile_seconds += done.seconds;
        self.stats.blocks_compiled += 1;
        self.link_waiting(done.idx);
    }

    /// Link the slots waiting for block `idx`, once it is the compiled full
    /// block at its PC.
    fn link_waiting(&mut self, idx: u32) {
        let block = &self.blocks[idx as usize];
        let key = block.pc;
        if block.f.is_none() || self.by_pc.get(&key) != Some(&idx) {
            return;
        }
        for slot in self.waiting.remove(&key).unwrap_or_default() {
            if let Some(&meta) = self.link_meta.get(&slot) {
                self.fill_link(slot, meta, idx);
            }
        }
    }

    /// Mark the arena lines a block was translated from: its instructions'
    /// bytes and the literals (arena offsets) it folded in.
    fn note_lines(&mut self, bus: &mut Bus, insns: &[Insn], literals: &[u32], idx: u32) {
        let code = insns
            .iter()
            .flat_map(|insn| (0..insn.len).map(move |i| insn.pc.wrapping_add(i)))
            .filter_map(|addr| bus.mem.host_offset(addr))
            .collect::<Vec<_>>();
        let mut seen: Vec<u32> = Vec::new();
        for h in code.into_iter().chain(literals.iter().copied()) {
            let line = h >> crate::mem::CODE_LINE_SHIFT;
            if !seen.contains(&line) {
                seen.push(line);
                bus.mem.mark_code(h);
                self.lines.entry(line).or_default().push(idx);
            }
        }
    }

    /// The full block at `pc`, translating it once it is hot.
    #[inline(always)]
    fn lookup(&mut self, cpu: &Cpu, bus: &mut Bus, pc: u32, hooked: &dyn Fn(u32) -> bool) -> u32 {
        let h = slot(pc);
        let e = &mut self.fast[h];
        if e.pc == pc {
            if e.idx != PENDING {
                return e.idx;
            }
            e.heat += 1;
            if e.heat < self.threshold {
                return NO_BLOCK;
            }
        } else {
            // A PC warming up that loses its entry keeps its heat, or two
            // PCs that share an entry and alternate would never get hot.
            if e.idx == PENDING {
                self.evicted_heat.insert(e.pc, e.heat);
            }
            if let Some(&idx) = self.by_pc.get(&pc) {
                *e = Entry { pc, idx, heat: 0 };
                return idx;
            }
            let heat = self.evicted_heat.remove(&pc).unwrap_or(0) + 1;
            *e = Entry {
                pc,
                idx: PENDING,
                heat,
            };
            if heat < self.threshold {
                return NO_BLOCK;
            }
        }
        self.translate(cpu, bus, pc, h, hooked)
    }

    #[cold]
    fn translate(
        &mut self,
        cpu: &Cpu,
        bus: &mut Bus,
        pc: u32,
        h: usize,
        hooked: &dyn Fn(u32) -> bool,
    ) -> u32 {
        let idx = self.compile(cpu, bus, pc, MAX_BLOCK, hooked);
        self.by_pc.insert(pc, idx);
        self.fast[h].idx = idx;
        if idx != NO_BLOCK {
            self.link_waiting(idx);
        }
        idx
    }

    /// The first `n` instructions of the block at `pc`.
    /// Whether the code must wait for `cpu`'s breakpoints: if any is new,
    /// drop the code, so none of it runs over one.
    #[inline(always)]
    fn adopt_breakpoints(&mut self, cpu: &Cpu, bus: &mut Bus) -> bool {
        if cpu.breakpoints.iter().all(|b| self.breakpoints.contains(b)) {
            return false;
        }
        self.new_breakpoints(cpu, bus);
        true
    }

    #[cold]
    fn new_breakpoints(&mut self, cpu: &Cpu, bus: &mut Bus) {
        for &b in &cpu.breakpoints {
            if !self.breakpoints.contains(&b) {
                self.breakpoints.push(b);
            }
        }
        self.flush(bus);
    }

    fn variant(
        &mut self,
        cpu: &Cpu,
        bus: &mut Bus,
        pc: u32,
        n: usize,
        hooked: &dyn Fn(u32) -> bool,
    ) -> u32 {
        if n < 2 {
            return NO_BLOCK;
        }
        let key = (pc, n);
        if let Some(&idx) = self.variants.get(&key) {
            return idx;
        }
        let idx = self.compile(cpu, bus, pc, n, hooked);
        self.variants.insert(key, idx);
        idx
    }
}

impl Accel for Jit {
    #[inline]
    fn run<H: PcHook>(&mut self, cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, room: u32) -> u32 {
        let pc = cpu.pc;
        let k = self.run_block(cpu, bus, hooks, room);
        if k == 0
            && let Some(declines) = &mut self.declines
        {
            *declines.entry((pc, self.last_decline)).or_default() += 1;
        }
        k
    }
}

impl Jit {
    /// Start counting afresh: the stats and the profile, for a window of a
    /// run that begins after warm-up.
    pub fn reset_stats(&mut self) {
        self.stats = JitStats::default();
        if let Some(declines) = &mut self.declines {
            declines.clear();
        }
        self.chain_end_sites.clear();
    }

    /// The exits (by their last instruction's PC, and the PC they left
    /// for) where chains returned to the wrapper most often, and why, with
    /// counts, if profiling.
    pub fn top_chain_ends(&self, n: usize) -> Vec<(u32, u32, emit::ChainEnd, u64)> {
        let mut v: Vec<(u32, u32, emit::ChainEnd, u64)> = self
            .chain_end_sites
            .iter()
            .map(|(&(pc, to, why), &c)| (pc, to, why, c))
            .collect();
        v.sort_unstable_by(|a, b| b.3.cmp(&a.3).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    }

    /// The PCs the interpreter ran most often, and why, with counts, if
    /// profiling.
    pub fn top_declines(&self, n: usize) -> Option<Vec<(u32, Decline, u64)>> {
        let declines = self.declines.as_ref()?;
        let mut v: Vec<(u32, Decline, u64)> = declines
            .iter()
            .map(|(&(pc, why), &c)| (pc, why, c))
            .collect();
        v.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
        v.truncate(n);
        Some(v)
    }

    /// A window trap at the PC (an access that faults into an overflow
    /// vector, or a RETW the block leaves to the interpreter, as on an
    /// underflow): the interpreter's dispatch for it, and the window
    /// vector's hook after, as the interpreter would make them.
    #[cold]
    fn window_trap<H: PcHook>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        hooks: &mut H,
        room: u32,
    ) -> u32 {
        // A breakpoint's stop would end the batch, which a run cannot.
        if !cpu.breakpoints.is_empty() {
            return self.decline(Decline::Cut);
        }

        let ran = trap_dispatches(cpu, bus, hooks, room);
        self.stats.window_traps += 1;
        ran
    }

    /// The interpreter's dispatches up to a timer event or the end of the
    /// batch, `fit` instructions away, when no block fits before it: the
    /// wrapper would decline each PC in turn and make the same dispatches
    /// (or run blocks that do what they do). Returns the instructions they
    /// ran.
    #[cold]
    fn run_to_event<H: PcHook>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        hooks: &mut H,
        fit: u32,
        room: u32,
        why: Decline,
    ) -> u32 {
        // A breakpoint's stop would end the batch, which a run cannot.
        if !cpu.breakpoints.is_empty() {
            return self.decline(why);
        }

        let mut ran = 0;
        while ran < fit && dispatch_on(cpu, bus, hooks, room, &mut ran) {}
        if self.declines.is_some() {
            self.stats.declines[why as usize] += ran as u64;
            self.last_decline = why;
        }
        ran
    }

    /// Decline a dispatch, counting why when profiling.
    #[inline(always)]
    fn decline(&mut self, why: Decline) -> u32 {
        if self.declines.is_some() {
            self.stats.declines[why as usize] += 1;
            self.last_decline = why;
        }
        0
    }

    #[inline(always)]
    fn run_block<H: PcHook>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        hooks: &mut H,
        room: u32,
    ) -> u32 {
        // Blocks start where control arrives: the straight line on from a
        // cold PC is the rest of its block, cold too.
        if self.cold {
            if matches!(cpu.pc.wrapping_sub(cpu.prev_pc), 2 | 3) && !cpu.pc_written {
                return self.decline(Decline::Cold);
            }
            self.cold = false;
        }
        if bus.mem.code_written() || bus.mem.map_generation() != self.map_generation {
            self.sync(bus);
        }
        if self.translator.ready() {
            for done in self.translator.poll() {
                self.install(done);
            }
        }

        // Most declines are PCs with no block: find that out first. A call
        // to a hook runs the hook, natively or in the interpreter.
        let pc = cpu.pc;
        let hooked = |at: u32| hooks.may_hook(at);
        let mut idx = if cpu.pc_written && hooks.may_hook(pc) {
            match hooks.native(pc) {
                Some(stub) => self.stub_block(pc, stub),
                None => return self.decline(Decline::Hook),
            }
        } else {
            self.lookup(cpu, bus, pc, &hooked)
        };
        let core = cpu.core_id as usize & 1;
        if idx == NO_BLOCK {
            // Still warming up, or known to have no block.
            let cold = self.fast[slot(pc)].idx == PENDING;
            self.cold = cold;
            return self.decline(if cold {
                Decline::Cold
            } else {
                Decline::NoBlock
            });
        }
        if cpu.halted || cpu.irq_check {
            return self.decline(Decline::Interrupt);
        }
        if !cpu.breakpoints.is_empty() && self.adopt_breakpoints(cpu, bus) {
            return self.decline(Decline::Breakpoint);
        }
        if bus.periph.cores[core].dirty {
            return self.decline(Decline::Devices);
        }
        // How much of the block runs as the interpreter would run it.
        let block = &self.blocks[idx as usize];
        let full = block.len;
        let mut n = full;
        if cpu.window_hazard != 0 && ps::woe(cpu.ps) && !ps::excm(cpu.ps) {
            n = block.safe_len(cpu);
        }
        if cpu.lcount > 0
            && let Some(cut) = block.loop_cut(cpu.lend, n)
        {
            n = cut;
        }
        if n == 0 {
            // The first instruction faults into an overflow vector.
            return self.window_trap(cpu, bus, hooks, room);
        }
        // Instructions that fit before the batch ends and before the next
        // timer event (which the last may reach). A block that does not
        // fit stops at the last checkpoint that does.
        let to_event = (cpu.next_timer_event as u64).saturating_sub(cpu.ccount as u64);
        let fit = to_event.max(1).min(room as u64) as usize;
        let mut stop = 0;
        if n > fit {
            stop = (fit / emit::CHECKPOINT * emit::CHECKPOINT) as u32;
            if stop == 0 {
                let why = if fit == room as usize {
                    Decline::Room
                } else {
                    Decline::Deadline
                };
                return self.run_to_event(cpu, bus, hooks, fit as u32, room, why);
            }
        }
        if n < full {
            idx = self.variant(cpu, bus, pc, n, &hooked);
            if idx == NO_BLOCK {
                return self.decline(Decline::Cut);
            }
        }
        if self.blocks[idx as usize].retw_head && retw_slow(cpu) {
            return self.window_trap(cpu, bus, hooks, room);
        }
        let Some(f) = self.blocks[idx as usize].f else {
            // The straight line on is the rest of this block: no head.
            self.cold = true;
            return self.decline(Decline::Compiling);
        };

        // The observer sees the state before the block, once it is known to
        // have run.
        let mut before = bus.dispatch_observer.is_some().then(|| cpu.clone());

        let (host_table, code_lines) = bus.mem.raw_views();
        let mut ctx = Ctx {
            host_table,
            code_lines,
            link_dirty: &bus.periph.cores[core].dirty,
            bus: bus as *mut Bus,
            miss: std::ptr::null_mut(),
            dyn_links: self.dyn_links.as_mut_ptr(),
            done: 0,
            room,
            ccount_base: cpu.ccount,
            budget: 0,
            guard: 0,
            vectors: interp::window_overflow_vectors_ready(cpu, bus) as u8,
            stop,
            why: emit::ChainEnd::Other as u8,
            hooks: hooks as *mut H as *mut u8,
            trap: helpers::trap::<H> as *const () as usize,
            before: &mut before,
            seen: 0,
            dispatched: 0,
            traps: 0,
        };
        ctx.refresh(cpu);
        let pc_written = cpu.pc_written;
        cpu.pc_written = false;
        // SAFETY: the block was compiled for this CPU layout, and the views
        // and bus outlive the call.
        let k = unsafe { (self.enter.f)(f, cpu as *mut Cpu, &mut ctx) };
        let done = ctx.done;
        if self.declines.is_some() {
            self.stats.chain_ends[ctx.why as usize] += 1;
            let why = emit::ChainEnd::ALL[ctx.why as usize];
            *self
                .chain_end_sites
                .entry((cpu.prev_pc, cpu.pc, why))
                .or_default() += 1;
        }
        if !ctx.miss.is_null() {
            self.link(ctx.miss as usize, &*hooks, cpu);
        }
        if k == 0 && done == 0 {
            cpu.pc_written = pc_written;
            return self.decline(Decline::Empty);
        }

        // Blocks the chain left are fully retired. A last block that ran
        // nothing leaves nothing more to retire. Window traps' dispatches
        // counted their own cycles.
        let ran = done + k;
        let counted = done - ctx.dispatched;
        if k == 0 {
            cpu.cycle_count += counted as u64;
        } else {
            cpu.cycle_count += counted as u64 + k as u64 - 1;
            interp::finish_dispatch(cpu, bus);
        }
        self.stats.window_traps += ctx.traps as u64;
        self.stats.chain_traps += ctx.traps as u64;
        bus.periph.cores[core].ccount = cpu.ccount;
        // The interpreter's dispatch clears it.
        if !cpu.breakpoints.is_empty() {
            cpu.breakpoint_hit = false;
        }

        // Those after the last window trap, which reported the rest.
        let unseen = ran - ctx.seen;
        if let (Some(observe), Some(before)) = (&mut bus.dispatch_observer, &before)
            && unseen > 0
        {
            observe(Observed::Dispatch(before));
            if unseen > 1 {
                observe(Observed::Unseen(unseen - 1));
            }
        }
        self.stats.block_runs += 1;
        self.stats.chained += (done != 0) as u64;
        self.stats.instructions += ran as u64;
        ran
    }
}
