//! The Cranelift JIT: translates hot guest code to host code.
//!
//! It must leave the machine exactly as the interpreter would. Code is
//! translated in traces: when a PC gets hot, the interpreter runs on from
//! it and the path it takes is recorded ([`record`]), then compiled as
//! straight-line code with exits where a later run may leave it ([`emit`]).
//! A trace runs only where nothing could tell the difference: no hook at
//! its entry, no device event or interrupt check due, no zero-overhead loop
//! end inside it. It checks for itself that there is time left before the
//! next timer event and the end of the batch, and that no window it reaches
//! is live. Its last instruction is retired by the interpreter's own code.
//! Guest writes to translated code (by any path) invalidate it before it can
//! run again, so the JIT is as coherent as the interpreter's fetch.
//!
//! Traces chain: an exit, once linked, goes straight on to the trace there,
//! and hooks and window faults run from within the chain. The registers of
//! the current window are at a pointer that passes from trace to trace: the
//! register file is a ring that turns only to spill or fill ([`window`],
//! [`crate::regfile`]).
//!
//! An event stops a chain wherever it is. A trace that events stop often gets
//! a second version, which looks at the time before every instruction: it runs
//! up to the event, and a chain goes on in it from where the last one stopped
//! ([`emit::Compiler::compile_steps`]).

mod decode;
mod emit;
mod helpers;
mod memory;
mod orbit;
mod record;
mod window;
mod worker;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::bus::{Bus, Observed};
use crate::cpu::{Cpu, ps};
use crate::hash::FastMap;
use crate::interp::{self, Accel, PcHook};
use decode::{Insn, Op, Trace};
pub(crate) use emit::Ctx;
use emit::{
    CHECKPOINT, DYN_ENTRIES, DYN_WAYS, DynEntry, Enter, LEAVE_HELPER, LEAVE_MASK, LEAVE_SLOW, Link,
    Site, TraceFn, UNCHECKED, dyn_set, set_limits,
};
use memory::Low;
use worker::Translator;

/// Executions of a PC before it is translated.
const DEFAULT_THRESHOLD: u32 = 150;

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
    /// Up to three compiler threads, leaving the emulation thread a core.
    fn default() -> JitConfig {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        JitConfig {
            threshold: DEFAULT_THRESHOLD,
            workers: cores.saturating_sub(1).clamp(1, 3),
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

/// Links per chunk of the link arena, which never moves.
const LINK_CHUNK: usize = 4096;

/// Set in the key of a trace that begins with a hook run natively. The trace
/// at the plain PC is for code that runs on into it.
const NATIVE: u32 = 1 << 31;

/// No trace at this PC (a negative entry).
const NO_TRACE: u32 = u32::MAX;

/// Not translated yet: the entry counts executions.
const PENDING: u32 = u32::MAX - 1;

/// Hot, so to be recorded ([`Jit::lookup`]'s answer, never an entry).
const HOT: u32 = u32::MAX - 2;

/// How often a recording cut short by an interrupt or the end of the batch
/// is dropped, to try again.
const RETRIES: u32 = 4;

/// An unused direct-mapped entry: no instruction lives at this PC.
const EMPTY: Entry = Entry {
    key: u32::MAX,
    idx: NO_TRACE,
    heat: 0,
};

/// A direct-mapped lookup entry: a trace, a negative entry, or a PC still
/// warming up.
#[derive(Clone, Copy)]
struct Entry {
    key: u32,
    idx: u32,
    heat: u32,
}

/// A trace as the wrapper knows it.
struct Compiled {
    /// None until compiled.
    f: Option<TraceFn>,
    key: u32,
    len: usize,
    /// Its first instruction is no helper's.
    native_start: bool,
    /// Its second checkpoint, where a trace may start too ([`Jit::resume`]);
    /// NO_PC if it has none.
    checkpoint: u32,
    /// The instructions there must be time for ([`emit::first_check`]).
    first_check: usize,
    /// The PC after each instruction but the last where a zero-overhead loop
    /// ending there would loop back ([`Insn::loop_end`]; `NO_END` after a
    /// transfer).
    ends: Vec<u32>,
    /// The lowest and highest of them: a loop ending outside cannot cut the
    /// trace. Empty if lo > hi.
    lend_lo: u32,
    lend_hi: u32,
    /// Links that lead here, to unlink when the trace goes.
    incoming: Vec<*mut Link>,
    /// What it was compiled from, and with.
    trace: Arc<Trace>,
    links: *mut Link,
    /// Where it is before each of its instructions.
    sites: *mut Site,
    /// Its stepping version ([`emit::Compiler::compile_steps`]).
    steps: Option<TraceFn>,
    /// How often an event stopped it, until its stepping version is asked
    /// for.
    stops: u32,
}

/// A trace that events stopped this often gets a stepping version.
const STOPS: u32 = 32;

/// No instruction is there.
const NO_PC: u32 = u32::MAX;

/// No loop end: after a transfer, which writes the PC.
const NO_END: u32 = u32::MAX;

impl Compiled {
    fn new(key: u32, trace: Trace, links: *mut Link, sites: *mut Site) -> Compiled {
        let insns = &trace.insns[..];
        let inner = &insns[..insns.len() - 1];
        let ends = inner.iter().filter_map(Insn::loop_end);
        Compiled {
            f: None,
            key,
            len: insns.len(),
            native_start: !insns[0].calls_out(),
            checkpoint: insns.get(CHECKPOINT).map_or(NO_PC, |i| i.pc),
            first_check: emit::first_check(&trace),
            lend_lo: ends.clone().min().unwrap_or(1),
            lend_hi: ends.max().unwrap_or(0),
            ends: inner
                .iter()
                .map(|i| i.loop_end().unwrap_or(NO_END))
                .collect(),
            incoming: Vec::new(),
            links,
            sites,
            steps: None,
            stops: 0,
            trace: Arc::new(trace),
        }
    }

    /// Instructions from the one at `at` up to and including the one ending
    /// at a zero-overhead loop's LEND, if that is before the trace's last.
    #[inline(always)]
    fn loop_cut(&self, at: usize, lend: u32) -> Option<usize> {
        if lend < self.lend_lo || lend > self.lend_hi {
            return None;
        }
        let rest = self.ends.get(at..)?;
        rest.iter().position(|&e| e == lend).map(|i| i + 1)
    }
}

/// The distance to the next live window, as traces check their accesses
/// against it, or [`UNCHECKED`]. None where they cannot run: some rare state
/// that only the interpreter gets right.
fn window_distance(cpu: &Cpu, bus: &Bus) -> Option<i32> {
    if !cpu.real_window_vectors || !ps::woe(cpu.ps) || ps::excm(cpu.ps) {
        return Some(UNCHECKED);
    }
    match interp::window_vectors_ready(cpu, bus) {
        // An access then does not fault.
        Some(false) => return Some(UNCHECKED),
        Some(true) => {}
        None => return None,
    }

    // Traces take these bits to be zero where they store the bytes with them.
    if cpu.ps & ps::RESERVED != 0 {
        return None;
    }
    let wb = cpu.windowbase & 15;
    let around = (cpu.windowstart | cpu.windowstart << 16) >> wb;
    if cpu.seed_entry_link || around & 1 == 0 {
        return None;
    }
    Some((around >> 1).trailing_zeros() as i32 + 1)
}

/// Count the instructions a chain has retired up to `ccount`.
fn count_to(cpu: &mut Cpu, ccount: u32) {
    let n = ccount.wrapping_sub(cpu.chain.counted);
    cpu.chain.counted = ccount;
    cpu.chain.ran += n;
    cpu.cycle_count += n as u64;
}

/// Where the interpreter must run an instruction that a trace cannot: its
/// dispatches as the wrapper would make them with `room` instructions left,
/// that instruction's, then, if that went to a window vector with a hook,
/// the hook's. Returns the instructions they ran.
fn slow_dispatches<H: PcHook>(cpu: &mut Cpu, bus: &mut Bus, hooks: &mut H, room: u32) -> u32 {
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
    r >= 0 && may_go_on(cpu) && *ran < room
}

/// Whether the wrapper's loop would go on to another dispatch.
fn may_go_on(cpu: &Cpu) -> bool {
    cpu.running && !cpu.halted && !cpu.core_handoff && !cpu.exception && !cpu.debug_break
}

/// Why a dispatch went to the interpreter rather than a trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Decline {
    /// The PC has not run often enough to be translated.
    Cold,
    /// It has: the interpreter ran on, to record a trace.
    Recorded,
    /// Nothing translatable starts there (a stub, or a lone helper).
    NoTrace,
    /// The trace's code has not arrived from the compiler.
    Compiling,
    /// The core is halted, or an interrupt check is due.
    Interrupt,
    /// A hook may run at the PC.
    Hook,
    /// A new breakpoint flushed the code.
    Breakpoint,
    /// A zero-overhead loop's end falls inside the trace, or the windows are
    /// in a state only the interpreter gets right.
    Cut,
    /// Not enough room left in the batch.
    Room,
    /// A timer event is too close.
    Deadline,
    /// The trace left before its first instruction (an MMIO access).
    Empty,
}

impl Decline {
    pub const ALL: [Decline; 11] = [
        Decline::Cold,
        Decline::Recorded,
        Decline::NoTrace,
        Decline::Compiling,
        Decline::Interrupt,
        Decline::Hook,
        Decline::Breakpoint,
        Decline::Cut,
        Decline::Room,
        Decline::Deadline,
        Decline::Empty,
    ];
}

/// Why a chain returned to the wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChainEnd {
    /// Time ran out (or a zero-overhead loop is active, or an interrupt is
    /// due).
    Limit,
    /// An exit whose link is empty.
    Unlinked,
    /// An exit to a PC from a register that the table has no trace for.
    DynMiss,
    /// An instruction only the interpreter can run.
    Slow,
    /// A helper after which the trace could not go on.
    Helper,
}

impl ChainEnd {
    pub const ALL: [ChainEnd; 5] = [
        ChainEnd::Limit,
        ChainEnd::Unlinked,
        ChainEnd::DynMiss,
        ChainEnd::Slow,
        ChainEnd::Helper,
    ];
}

#[derive(Clone, Debug, Default)]
pub struct JitStats {
    /// Dispatches left to the interpreter, by [`Decline`] (counted only
    /// when profiling).
    pub declines: [u64; Decline::ALL.len()],
    /// Why chains returned to the wrapper, by [`ChainEnd`] (counted only
    /// when profiling).
    pub chain_ends: [u64; ChainEnd::ALL.len()],
    pub blocks_compiled: u64,
    /// Window faults whose vectors ran in a chain.
    pub faults: u64,
    /// Instructions run for a trace that could not.
    pub slow: u64,
    /// Wrapper calls that ran traces, and links made between traces.
    pub block_runs: u64,
    pub linked: u64,
    pub instructions: u64,
    pub invalidations: u64,
    pub flushes: u64,
    pub compile_seconds: f64,
}

/// A chunk of the arena of links and sites. Generated code points into it.
type LinkChunk = Low<Link>;

pub struct Jit {
    translator: Translator,
    enter: Enter,
    /// Links and sites, in chunks that never move (generated code holds their
    /// addresses), and the next free one in the last.
    links: Vec<LinkChunk>,
    links_free: usize,
    /// Links for exits to a PC from a register, by target PC. Generated
    /// code reads it.
    dyn_links: Box<[DynEntry]>,
    /// The way of a full set that the next new target replaces.
    dyn_evict: usize,
    /// Links whose exits found no compiled trace yet, by target key: filled
    /// when it arrives.
    waiting: FastMap<u32, Vec<*mut Link>>,
    traces: Vec<Compiled>,
    /// Traces by key: the PC they start at, and [`NATIVE`].
    by_key: FastMap<u32, u32>,
    fast: Vec<Entry>,
    /// The heat of PCs warming up that lost their `fast` entry to another.
    evicted_heat: FastMap<u32, u32>,
    /// Recordings dropped, by key.
    retries: FastMap<u32, u32>,
    /// Traces translated from each arena code line.
    lines: FastMap<u32, Vec<u32>>,
    map_generation: u64,
    threshold: u32,
    pub stats: JitStats,
    /// Dispatches the JIT left to the interpreter, by PC
    /// (`REFLEXE_JIT_PROFILE`).
    declines: Option<FastMap<(u32, Decline), u64>>,
    /// When profiling: chain ends by the PC of the last instruction, the PC
    /// after it, and why.
    chain_end_sites: FastMap<(u32, u32, ChainEnd), u64>,
    /// Why the last dispatch was declined (kept only when profiling).
    last_decline: Decline,
    /// Every breakpoint either core has had since the code was last
    /// flushed: no trace runs over one.
    breakpoints: Vec<u32>,
    /// A VECBASE, and whether hooks run the window vectors there.
    vectors: (u32, bool),
    /// The interpreter is running cold code: until control leaves the
    /// straight line, there is no trace head to look up.
    cold: bool,
    /// Each core's loops that leave everything as it was.
    orbits: [orbit::Orbits; 2],
    /// But for this PC: the next checkpoint of the last trace that an event
    /// was too near for. What follows the event soon runs as a trace again,
    /// as events stop traces at their checkpoints, so some start there.
    resume: u32,
    /// Where each core's last chain stopped, in a trace whose stepping
    /// version can go on from there. Null if nowhere such.
    stopped: [*const Site; 2],
}

// SAFETY: the raw pointers lead into the JIT's own link arena.
unsafe impl Send for Jit {}

#[inline(always)]
fn slot(key: u32) -> usize {
    (key ^ (key >> 14)) as usize & (TABLE_SIZE - 1)
}

impl Jit {
    pub fn new(config: &JitConfig) -> Result<Jit, crate::Error> {
        let enter = Enter::new().map_err(crate::Error::new)?;
        let none = DynEntry {
            code: enter.stubs.unlinked,
            pc: 0,
        };
        Ok(Jit {
            translator: Translator::new(config, enter.stubs).map_err(crate::Error::new)?,
            enter,
            links: Vec::new(),
            links_free: 0,
            dyn_links: vec![none; DYN_ENTRIES].into_boxed_slice(),
            dyn_evict: 0,
            waiting: FastMap::default(),
            traces: Vec::new(),
            by_key: FastMap::default(),
            fast: vec![EMPTY; TABLE_SIZE],
            evicted_heat: FastMap::default(),
            retries: FastMap::default(),
            lines: FastMap::default(),
            map_generation: u64::MAX,
            threshold: config.threshold.max(1),
            stats: JitStats::default(),
            declines: config.profile.then(FastMap::default),
            chain_end_sites: FastMap::default(),
            last_decline: Decline::Cold,
            breakpoints: Vec::new(),
            vectors: (0, false),
            cold: false,
            orbits: Default::default(),
            resume: NO_PC,
            stopped: [std::ptr::null(); 2],
        })
    }

    // ===== Dropping traces =====

    /// Drop translations whose code changed under them.
    #[cold]
    fn sync(&mut self, bus: &mut Bus) {
        let written = bus.mem.take_code_writes();
        if bus.mem.map_generation() != self.map_generation {
            // A remap moves code under guest PCs: start again.
            self.flush_all(bus);
            return;
        }

        for orbits in &mut self.orbits {
            orbits.written(&written);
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
        self.stopped = [std::ptr::null(); 2];
        for &idx in &dead {
            let trace = &mut self.traces[idx as usize];
            let key = trace.key;
            for link in std::mem::take(&mut trace.incoming) {
                // SAFETY: links live in the arena as long as the JIT.
                let link = unsafe { &mut *link };
                link.code = self.enter.stubs.unlinked;
                link.queued = false;
            }
            self.unlink_dynamic(key & !NATIVE);
        }
        dead.sort_unstable();
        let live = |i: &u32| dead.binary_search(i).is_err();
        self.by_key.retain(|_, i| *i == NO_TRACE || live(i));
        for list in self.lines.values_mut() {
            list.retain(live);
        }
        // Only the dead traces' entries go: PCs warming up keep their heat.
        for e in &mut self.fast {
            if e.idx != NO_TRACE && e.idx != PENDING && !live(&e.idx) {
                *e = EMPTY;
            }
        }
    }

    /// Drop every translation, as after a reset reloads the code.
    pub fn flush_all(&mut self, bus: &mut Bus) {
        if !self.by_key.is_empty() {
            self.stats.flushes += 1;
        }
        self.flush(bus);
    }

    /// Drop every translation. Their links go too: no trace that holds one
    /// can run again.
    fn flush(&mut self, bus: &mut Bus) {
        self.links.clear();
        self.links_free = 0;
        self.stopped = [std::ptr::null(); 2];
        self.dyn_links.fill(DynEntry {
            code: self.enter.stubs.unlinked,
            pc: 0,
        });
        self.waiting.clear();
        for trace in &mut self.traces {
            trace.incoming.clear();
        }
        self.map_generation = bus.mem.map_generation();
        self.vectors = (0, false);
        bus.mem.clear_code_marks();
        self.by_key.clear();
        self.lines.clear();
        self.fast.fill(EMPTY);
        self.evicted_heat.clear();
        self.retries.clear();
        for orbits in &mut self.orbits {
            orbits.clear();
        }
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

    // ===== Making traces =====

    /// Record a trace from the CPU's PC, where it is hot, and have it
    /// compiled. Returns the instructions the interpreter ran for it: 0 if
    /// no trace can start there.
    #[cold]
    fn record<H: PcHook>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        hooks: &mut H,
        room: u32,
        key: u32,
    ) -> u32 {
        let checked = window_distance(cpu, bus).is_some_and(|d| d <= window::FARTHEST);
        let r = record::record(cpu, bus, hooks, room, &self.breakpoints, |pc| {
            self.by_key.get(&pc).is_some_and(|&idx| idx != NO_TRACE)
        });
        let mut trace = Trace {
            insns: r.insns,
            loops: !hooks.may_hook(key & !NATIVE),
            checked,
        };

        // Cut short: the path goes on, so try again rather than settle for
        // a piece of it.
        if r.cut {
            let tries = self.retries.entry(key).or_default();
            if *tries < RETRIES {
                *tries += 1;
                let e = &mut self.fast[slot(key)];
                if e.key == key {
                    e.heat = self.threshold - 1;
                }
                return r.ran;
            }
        }

        // The run itself may have written to its code. And a lone helper is
        // cheaper left to the interpreter.
        let stale = trace.insns.iter().any(|i| {
            !matches!(i.op, Op::Native(_)) && interp::fetch(bus, i.pc) != Some((i.raw, i.len))
        });
        if stale {
            return r.ran;
        }
        let lone_helper = trace.insns.len() == 1 && matches!(trace.insns[0].op, Op::Helper(_));
        if trace.insns.is_empty() || lone_helper {
            self.enlist(key, NO_TRACE);
            return r.ran;
        }

        // A literal becomes a constant. Its bytes are watched like code, so
        // a write to them drops the trace. (Traces store to the data SRAM
        // without looking for code, so nothing there may be watched.)
        let mut literals = Vec::new();
        for insn in &mut trace.insns {
            if let Op::LoadLit(d, addr) = insn.op
                && !crate::target::DATA_SRAM.contains(&addr)
                && let (Some(h), Some(v)) = (bus.mem.host_offset(addr), bus.mem.ram_read32(addr))
            {
                insn.op = Op::Const(d, v);
                literals.extend([h, h + 3]);
            }
        }

        let idx = self.traces.len() as u32;
        self.note_lines(bus, &trace.insns, &literals, idx);
        let links = self.exit_links(&trace.insns);
        let sites = self.alloc_links(&emit::sites(&trace.insns, idx));
        self.traces.push(Compiled::new(key, trace, links, sites));
        self.enlist(key, idx);
        self.compile(idx, false);
        r.ran
    }

    /// Have trace `idx` compiled, or its stepping version.
    fn compile(&mut self, idx: u32, steps: bool) {
        let trace = &self.traces[idx as usize];
        let request = worker::Request {
            idx,
            trace: trace.trace.clone(),
            links: trace.links as usize,
            sites: trace.sites as usize,
            steps,
        };
        if let Some(done) = self.translator.submit(request) {
            self.install(done);
        }
    }

    /// An event stopped trace `idx`: if that goes on happening, have its
    /// stepping version made.
    #[cold]
    fn note_stop(&mut self, idx: u32) {
        let trace = &mut self.traces[idx as usize];
        trace.stops += 1;
        if trace.stops == STOPS && trace.trace.steps() {
            self.compile(idx, true);
        }
    }

    /// Make `idx` the trace for `key`, or [`NO_TRACE`].
    fn enlist(&mut self, key: u32, idx: u32) {
        self.by_key.insert(key, idx);
        let e = &mut self.fast[slot(key)];
        if e.key == key {
            e.idx = idx;
        }
    }

    /// Mark the arena lines a trace was translated from: its instructions'
    /// bytes and the literals (arena offsets) it folded in.
    fn note_lines(&mut self, bus: &mut Bus, insns: &[Insn], literals: &[u32], idx: u32) {
        let code = insns
            .iter()
            .filter(|insn| !matches!(insn.op, Op::Native(_)))
            .flat_map(|insn| (0..insn.len).map(move |i| insn.pc.wrapping_add(i)))
            .filter_map(|addr| bus.mem.host_offset(addr))
            .collect::<Vec<_>>();
        let mut seen: Vec<u32> = Vec::new();
        for h in code.into_iter().chain(literals.iter().copied()) {
            let line = h >> crate::mem::CODE_LINE_SHIFT;
            if !seen.contains(&line) {
                seen.push(line);
                bus.mem.mark_code(h);
                for orbits in &mut self.orbits {
                    orbits.translated(line);
                }
                self.lines.entry(line).or_default().push(idx);
            }
        }
    }

    /// Code for a trace arrived. A trace dropped meanwhile keeps it unused.
    fn install(&mut self, done: worker::Compiled) {
        self.stats.compile_seconds += done.seconds;
        self.stats.blocks_compiled += 1;
        let trace = &mut self.traces[done.idx as usize];
        let key = trace.key;
        if self.by_key.get(&key) != Some(&done.idx) {
            return;
        }
        if done.steps {
            trace.steps = Some(done.code);
            for at in 0..trace.len {
                // SAFETY: a trace has a site for each instruction, and one
                // after, which live as long as it does. No chain is running.
                unsafe { (*trace.sites.add(at)).code = done.code as usize };
            }
            return;
        }
        trace.f = Some(done.code);
        for link in self.waiting.remove(&key).unwrap_or_default() {
            self.fill_link(link, done.idx, done.code);
        }
    }

    // ===== Links =====

    /// Empty links for a trace's exits to fixed targets.
    fn exit_links(&mut self, insns: &[Insn]) -> *mut Link {
        let links: Vec<Link> = decode::link_exits(insns)
            .iter()
            .map(|exit| Link {
                code: self.enter.stubs.unlinked,
                pc: exit.target,
                prev_pc: insns[exit.insn].pc,
                written: exit.taken,
                never: false,
                queued: false,
                at: 0,
                trace: 0,
            })
            .collect();
        self.alloc_links(&links)
    }

    /// Put links in the arena, together.
    fn alloc_links(&mut self, links: &[Link]) -> *mut Link {
        if self.links.is_empty() || self.links_free + links.len() > LINK_CHUNK {
            let none = Link::default();
            self.links.push(Low::new(none, LINK_CHUNK));
            self.links_free = 0;
        }
        let chunk = self.links.last().expect("a chunk was just made");
        // SAFETY: checked above to be in the chunk, and free.
        let at = unsafe {
            let at = chunk.as_mut_ptr().add(self.links_free);
            at.copy_from_nonoverlapping(links.as_ptr(), links.len());
            at
        };
        self.links_free += links.len();
        at
    }

    /// The key of the trace that would run on arriving at `pc`, or None if a
    /// hook would that only the interpreter can.
    #[inline(always)]
    fn key_at<H: PcHook>(hooks: &H, pc: u32, written: bool) -> Option<u32> {
        if written && hooks.may_hook(pc) {
            hooks.native(pc).map(|_| pc | NATIVE)
        } else {
            Some(pc)
        }
    }

    /// Fill a link an exit found empty, with the compiled trace at its
    /// target, or once there is one.
    #[cold]
    fn link<H: PcHook>(&mut self, at: *mut Link, hooks: &H) {
        // SAFETY: the link is in the arena, which lives as long as the JIT.
        let link = unsafe { &mut *at };
        if link.never || link.queued {
            return;
        }
        let Some(key) = Self::key_at(hooks, link.pc, link.written) else {
            link.code = self.enter.stubs.hook;
            return;
        };
        match self.by_key.get(&key) {
            Some(&NO_TRACE) => link.never = true,
            Some(&idx) if let Some(f) = self.traces[idx as usize].f => self.fill_link(at, idx, f),
            _ => {
                self.waiting.entry(key).or_default().push(at);
                link.queued = true;
            }
        }
    }

    fn fill_link(&mut self, at: *mut Link, idx: u32, f: TraceFn) {
        // SAFETY: the link is in the arena, which lives as long as the JIT.
        let link = unsafe { &mut *at };
        link.code = f as usize;
        link.queued = false;
        self.traces[idx as usize].incoming.push(at);
        self.stats.linked += 1;
    }

    /// Give the dynamic link table an entry for `pc`, where an exit went and
    /// found none, if there is a compiled trace there: the entry already for
    /// it, else an empty one, else each in turn.
    #[cold]
    fn link_dynamic<H: PcHook>(&mut self, pc: u32, hooks: &H) {
        let code = match Self::key_at(hooks, pc, true) {
            None => Some(self.enter.stubs.hook),
            Some(key) => self
                .by_key
                .get(&key)
                .and_then(|&idx| self.traces.get(idx as usize)?.f)
                .map(|f| f as usize),
        };
        let Some(code) = code else {
            return;
        };
        let set = dyn_set(pc);
        let ways = &mut self.dyn_links[set..set + DYN_WAYS];
        let way = ways
            .iter()
            .position(|e| e.pc == pc)
            .or_else(|| ways.iter().position(|e| e.pc == 0))
            .unwrap_or_else(|| {
                self.dyn_evict = (self.dyn_evict + 1) % DYN_WAYS;
                self.dyn_evict
            });
        ways[way] = DynEntry { code, pc };
        self.stats.linked += 1;
    }

    fn unlink_dynamic(&mut self, pc: u32) {
        let set = dyn_set(pc);
        for e in &mut self.dyn_links[set..set + DYN_WAYS] {
            if e.pc == pc {
                *e = DynEntry {
                    code: self.enter.stubs.unlinked,
                    pc: 0,
                };
            }
        }
    }

    /// The trace for `key`: [`NO_TRACE`] if there is none, or [`HOT`] if it
    /// is time to record one.
    #[inline(always)]
    fn lookup(&mut self, key: u32) -> u32 {
        let e = &mut self.fast[slot(key)];
        if e.key == key {
            if e.idx != PENDING {
                return e.idx;
            }
            e.heat += 1;
            return if e.heat < self.threshold {
                NO_TRACE
            } else {
                HOT
            };
        }

        // A PC warming up that loses its entry keeps its heat, or two PCs
        // that share an entry and alternate would never get hot.
        if e.idx == PENDING {
            self.evicted_heat.insert(e.key, e.heat);
        }
        if let Some(&idx) = self.by_key.get(&key) {
            *e = Entry { key, idx, heat: 0 };
            return idx;
        }
        let heat = self.evicted_heat.remove(&key).unwrap_or(0) + 1;
        *e = Entry {
            key,
            idx: PENDING,
            heat,
        };
        if heat < self.threshold { NO_TRACE } else { HOT }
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
    /// What each core's orbits did.
    pub fn orbit_stats(&self) -> [orbit::OrbitStats; 2] {
        self.orbits.each_ref().map(|o| o.stats)
    }

    /// Start counting afresh: the stats and the profile, for a window of a
    /// run that begins after warm-up.
    pub fn reset_stats(&mut self) {
        self.stats = JitStats::default();
        for orbits in &mut self.orbits {
            orbits.stats = Default::default();
        }
        if let Some(declines) = &mut self.declines {
            declines.clear();
        }
        self.chain_end_sites.clear();
    }

    /// The exits (by their last instruction's PC, and the PC they left
    /// for) where chains returned to the wrapper most often, and why, with
    /// counts, if profiling.
    pub fn top_chain_ends(&self, n: usize) -> Vec<(u32, u32, ChainEnd, u64)> {
        let mut v: Vec<(u32, u32, ChainEnd, u64)> = self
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

    /// The interpreter's dispatches up to a timer event or the end of the
    /// batch, `fit` instructions away, when no trace fits before it: the
    /// wrapper would decline each PC in turn and make the same dispatches
    /// (or run traces that do what they do). Returns the instructions they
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

    /// Whether the PC follows the last instruction in line, where no trace
    /// starts unless a chain stopped there.
    #[inline(always)]
    fn straight_on(&self, cpu: &Cpu) -> bool {
        matches!(cpu.pc.wrapping_sub(cpu.prev_pc), 2 | 3)
            && !cpu.pc_written
            && cpu.pc != self.resume
    }

    /// The interpreter's dispatches from a cold PC straight on, which is cold
    /// too. Returns the instructions they ran.
    #[inline(never)]
    fn run_cold<H: PcHook>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        hooks: &mut H,
        room: u32,
    ) -> u32 {
        // A breakpoint's stop would end the batch, which a run cannot.
        if !cpu.breakpoints.is_empty() {
            return self.decline(Decline::Cold);
        }

        let mut ran = 0;
        while dispatch_on(cpu, bus, hooks, room, &mut ran) && self.straight_on(cpu) {}
        if self.declines.is_some() {
            self.stats.declines[Decline::Cold as usize] += ran as u64;
            self.last_decline = Decline::Cold;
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
        if bus.mem.code_written() || bus.mem.map_generation() != self.map_generation {
            self.sync(bus);
        }
        let orbits = &mut self.orbits[cpu.core_id as usize & 1];
        if orbits.due(cpu) {
            let (mut ran, left) = orbits.go_round(cpu, bus, hooks, room);
            if ran > 0 {
                // What is left before the event is no place to begin a trace.
                let end = ran + left;
                while ran < end && dispatch_on(cpu, bus, hooks, room, &mut ran) {}
                self.cold = false;
                self.resume = NO_PC;
                return ran;
            }
        }

        // A trace that an event stopped goes on.
        let resumed = self.resumed(cpu);

        // Traces start where control arrives: the straight line on from a
        // cold PC is cold too.
        if self.cold && resumed.is_none() {
            if self.straight_on(cpu) {
                return self.run_cold(cpu, bus, hooks, room);
            }
            self.cold = false;
        }
        if self.translator.ready() {
            for done in self.translator.poll() {
                self.install(done);
            }
        }

        // Most declines are PCs with no trace: find that out first.
        let pc = cpu.pc;
        let key = match resumed {
            Some(_) => pc,
            None => match Self::key_at(hooks, pc, cpu.pc_written) {
                Some(key) => key,
                None => return self.decline(Decline::Hook),
            },
        };
        if !cpu.breakpoints.is_empty() && self.adopt_breakpoints(cpu, bus) {
            return self.decline(Decline::Breakpoint);
        }
        let (idx, at, steps) = match resumed {
            Some(site) => (site.trace, site.at as usize, site.code),
            None => (self.lookup(key), 0, 0),
        };
        if idx == NO_TRACE {
            // Still warming up, or known to have no trace.
            let cold = self.fast[slot(key)].idx == PENDING;
            self.cold = cold;
            if cold {
                return self.run_cold(cpu, bus, hooks, room);
            }
            return self.decline(Decline::NoTrace);
        }

        // As a dispatch begins.
        let core = cpu.core_id as usize & 1;
        interp::link_sync(cpu, bus);
        if cpu.halted || cpu.irq_check && (idx == HOT || cpu.irq_is_deliverable(cpu.ps)) {
            return self.decline(Decline::Interrupt);
        }
        if idx == HOT {
            let ran = self.record(cpu, bus, hooks, room, key);
            if ran > 0 && self.declines.is_some() {
                self.stats.declines[Decline::Recorded as usize] += ran as u64;
            }
            return if ran > 0 {
                ran
            } else {
                self.decline(Decline::NoTrace)
            };
        }

        // Instructions before the batch ends and before the next timer
        // event (which the last may reach).
        let to_event = (cpu.next_timer_event as u64).saturating_sub(cpu.ccount as u64);
        let fit = to_event.max(1).min(room as u64) as u32;
        let time = to_event.min(room as u64) as usize;
        let check = cpu.irq_check;
        let f = if steps != 0 && time > 0 && cpu.lcount == 0 && !check {
            // The site says it all, and what the JIT knows of the trace is
            // seldom in the cache.
            steps as TraceFn
        } else {
            let trace = &self.traces[idx as usize];
            let Some(mut f) = (if at > 0 { trace.steps } else { trace.f }) else {
                // The straight line on is the rest of this trace: no head.
                self.cold = true;
                return self.decline(Decline::Compiling);
            };
            if at > 0 && time == 0 || at == 0 && time < trace.first_check {
                if time > 0
                    && let Some(steps) = trace.steps
                {
                    f = steps;
                } else {
                    let why = if fit == room {
                        Decline::Room
                    } else {
                        Decline::Deadline
                    };
                    self.resume = trace.checkpoint;
                    if trace.stops < STOPS {
                        self.note_stop(idx);
                    }
                    return self.run_to_event(cpu, bus, hooks, fit, room, why);
                }
            }
            let trace = &self.traces[idx as usize];
            if cpu.lcount > 0
                && let Some(cut) = trace.loop_cut(at, cpu.lend)
            {
                let fit = fit.min(cut as u32);
                return self.run_to_event(cpu, bus, hooks, fit, room, Decline::Cut);
            }

            // The interrupt check due after the first instruction would find
            // nothing. If that one changes PS natively, it checks for itself.
            let native = || match at {
                0 => trace.native_start,
                _ => !trace.trace.insns[at].calls_out(),
            };
            if check && !native() {
                return self.decline(Decline::Interrupt);
            }
            f
        };
        let Some(dist) = window_distance(cpu, bus) else {
            return self.decline(Decline::Cut);
        };

        // The observer sees the state before the chain, once it is known to
        // have run.
        let before = bus.dispatch_observer.is_some().then(|| cpu.clone());

        cpu.irq_check = false;
        cpu.chain = Ctx::new(bus, hooks, &self.dyn_links, room);
        if self.vectors.0 != cpu.vecbase {
            self.vectors = (cpu.vecbase, hooks.window_vector(cpu.vecbase));
        }
        cpu.chain.native_vectors = self.vectors.1 && cpu.breakpoints.is_empty();
        cpu.chain.counted = cpu.ccount;
        cpu.chain.at = at as u32;
        set_limits(cpu);
        cpu.ar.recentre();
        let window = cpu.ar.row_of(cpu.windowbase);
        let settled = window::settle(cpu, window, dist);
        debug_assert!(settled, "there is room after recentring");
        let regs = cpu.ar.address(window);
        // SAFETY: the trace was compiled for this CPU layout, and the
        // pointers in `chain` outlive the call.
        let r = unsafe {
            let ccount = cpu.ccount;
            (self.enter.f)(f, cpu as *mut Cpu, ccount, regs, dist)
        };

        // Where it stopped.
        cpu.window_hazard_refresh();
        let link = (r & !LEAVE_MASK) as *const Link;
        if !link.is_null() {
            // SAFETY: the chain returns links and sites that never move.
            let link = unsafe { &*link };
            cpu.pc = link.pc;
            cpu.prev_pc = link.prev_pc;
            cpu.pc_written = link.written;
            if link.at > 0 && r & LEAVE_MASK == 0 {
                if link.code != 0 {
                    self.stopped[core] = link;
                } else if self.traces[link.trace as usize].stops < STOPS {
                    self.note_stop(link.trace);
                }
            }
        }
        if self.declines.is_some() {
            self.note_chain_end(cpu, r);
        }
        if !cpu.chain.miss.is_null() {
            self.link(cpu.chain.miss, &*hooks);
        }
        if cpu.chain.dyn_miss != 0 {
            self.link_dynamic(cpu.pc, &*hooks);
        }

        // All it ran is retired but the last instruction, which a helper
        // left uncounted. After a hook that is retired too.
        let retired = cpu.chain.ran > 0 && r & LEAVE_HELPER == 0 && cpu.ccount == cpu.chain.counted;
        let mut ran = if r & LEAVE_HELPER != 0 {
            cpu.chain.ran + 1
        } else {
            cpu.chain.ran + cpu.ccount.wrapping_sub(cpu.chain.counted)
        };
        if ran > 0 {
            if !retired {
                if r & LEAVE_HELPER == 0 {
                    let last = cpu.ccount.wrapping_sub(1);
                    count_to(cpu, last);
                    cpu.ccount = last;
                }
                interp::finish_dispatch(cpu, bus);
            }
            bus.periph.cores[core].ccount = cpu.ccount;
            // The interpreter's dispatch clears it.
            if !cpu.breakpoints.is_empty() {
                cpu.breakpoint_hit = false;
            }
            if let (Some(observe), Some(before)) = (&mut bus.dispatch_observer, &before) {
                observe(Observed::Dispatch(before));
                if ran - cpu.chain.folded > 1 {
                    observe(Observed::Unseen(ran - cpu.chain.folded - 1));
                }
            }
            self.stats.block_runs += 1;
            self.stats.faults += cpu.chain.faults as u64;
            self.stats.instructions += ran as u64;
        } else {
            cpu.irq_check = check;
        }

        // The instruction it stopped before is the interpreter's: run it
        // here, if the wrapper would go straight on to it. (A breakpoint's
        // stop would end the batch, which a run cannot.)
        if r & LEAVE_SLOW != 0 && cpu.breakpoints.is_empty() && may_go_on(cpu) && ran < room {
            let slow = slow_dispatches(cpu, bus, hooks, room - ran);
            self.stats.slow += slow as u64;
            ran += slow;
        }
        if ran == 0 {
            return self.decline(Decline::Empty);
        }
        ran
    }

    /// Where in a trace this core's last chain stopped, if the core is still
    /// there.
    #[inline(always)]
    fn resumed(&mut self, cpu: &Cpu) -> Option<Site> {
        let stopped = &mut self.stopped[cpu.core_id as usize & 1];
        let site = std::mem::replace(stopped, std::ptr::null());
        if site.is_null() {
            return None;
        }
        // SAFETY: sites live until a flush, which clears `stopped`.
        let site = unsafe { *site };
        let there =
            cpu.pc == site.pc && cpu.prev_pc == site.prev_pc && cpu.pc_written == site.written;
        there.then_some(site)
    }

    /// Count a chain's end, when profiling.
    #[cold]
    fn note_chain_end(&mut self, cpu: &Cpu, r: u64) {
        let why = if r & LEAVE_SLOW != 0 {
            ChainEnd::Slow
        } else if r & LEAVE_HELPER != 0 {
            ChainEnd::Helper
        } else if !cpu.chain.miss.is_null() {
            ChainEnd::Unlinked
        } else if cpu.chain.dyn_miss != 0 {
            ChainEnd::DynMiss
        } else {
            ChainEnd::Limit
        };
        self.stats.chain_ends[why as usize] += 1;
        *self
            .chain_end_sites
            .entry((cpu.prev_pc, cpu.pc, why))
            .or_default() += 1;
    }
}
