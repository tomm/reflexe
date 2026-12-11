//! Lockstep replay of a flexe full-state trace.
//!
//! reflexe executes every dispatch the trace records and compares the core's
//! visible state with flexe's before each one. Its device models, ROM stubs,
//! ULP and PS/2 devices run alongside, and what they do is checked against
//! the trace: MMIO reads and writes, interrupt lines, the ULP's and PS/2
//! devices' effects. MMIO reads still return the recorded values (the
//! models' must match them).
//!
//! In trace-driven mode ([`Replay::use_trace_driven`]) interrupt lines and
//! the ULP's and PS/2 devices' effects are applied from the trace instead.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::rc::Rc;

use crate::agon::{Board, BoardEvent};
use crate::bus::{Bus, MmioOverride};
use crate::cpu::Cpu;
use crate::interp::{self, PcHook, STEP_STOP};
use crate::periph::intr::INTERNAL_LINES;
use crate::stubs::{RomStubs, Stub};
use crate::trace::{HookState, Record, STATE_NAMES, STATE_WORDS, State, TraceReader};
use crate::{Error, Session};

const CONTEXT: usize = 16;

/// MMIO a dispatch is expected to make, shared with the bus override.
#[derive(Default)]
struct MmioScript {
    core: u8,
    expected: VecDeque<Record>,
    /// Accesses that matched no record, kept for the divergence report.
    unmatched: Vec<String>,
    /// A write that differed from the record.
    error: Option<String>,
}

struct ScriptedMmio(Rc<RefCell<MmioScript>>);

impl MmioOverride for ScriptedMmio {
    fn read(&mut self, addr: u32) -> Option<u32> {
        let mut script = self.0.borrow_mut();
        let core = script.core;
        if let Some(&Record::MmioRead {
            who,
            addr: a,
            value,
        }) = script.expected.front()
            && who == core
            && a == addr
        {
            script.expected.pop_front();
            return Some(value);
        }

        script.unmatched.push(format!("read {addr:#010x}"));
        None
    }

    fn check_read(&mut self, addr: u32, ours: u32, recorded: Option<u32>) {
        let mut script = self.0.borrow_mut();
        if let Some(v) = recorded
            && v != ours
            && script.error.is_none()
        {
            script.error = Some(format!(
                "MMIO read {addr:#010x}: reflexe's model gave {ours:#x}, flexe {v:#x}"
            ));
        }
    }

    fn write(&mut self, addr: u32, value: u32, size: u32) {
        let mut script = self.0.borrow_mut();
        let core = script.core;
        if let Some(&Record::MmioWrite {
            who,
            addr: a,
            value: v,
            mask,
        }) = script.expected.front()
            && who == core
        {
            script.expected.pop_front();
            if !write_matches(a, v, mask, addr, value, size) && script.error.is_none() {
                script.error = Some(format!(
                    "MMIO write {addr:#010x} = {value:#x} ({size} bytes); flexe wrote {a:#010x} = {v:#x} mask {mask:#x}"
                ));
            }
            return;
        }

        script
            .unmatched
            .push(format!("write {addr:#010x} = {value:#x} ({size} bytes)"));
    }
}

/// Whether reflexe's write of `size` bytes matches flexe's record, which is
/// either a plain write (mask 0) or a lane-masked write to the word.
fn write_matches(
    rec_addr: u32,
    rec_value: u32,
    rec_mask: u32,
    addr: u32,
    value: u32,
    size: u32,
) -> bool {
    if rec_mask == 0 {
        return rec_addr == addr && rec_value == value;
    }

    let shift = (addr & 3) * 8;
    let lanes = match size {
        1 => 0xFFu32,
        2 => 0xFFFF,
        _ => u32::MAX,
    } << shift;
    rec_addr == addr & !3 && rec_mask == lanes && rec_value & lanes == (value << shift) & lanes
}

/// The hook flexe called in one dispatch. Stubs reflexe has ported run
/// natively and are checked against flexe's result; the rest take it from
/// the trace.
struct ScriptedHook<'a> {
    stubs: &'a mut RomStubs,
    mmio: Rc<RefCell<MmioScript>>,
    expected: Option<(u32, i32)>,
    /// MMIO records the stub itself made, at the front of the script.
    stub_mmio: usize,
    ram_writes: Vec<(u32, u32)>,
    /// The core as the stub left it.
    state: Option<Box<HookState>>,
    called: bool,
    native: bool,
    /// A stub ran from the trace without its state: reflexe takes the
    /// core's registers from the next record.
    adopt: bool,
    error: Option<String>,
}

/// Whether reflexe can run `stub` itself.
fn is_native(stub: Stub) -> bool {
    !matches!(stub, Stub::Unported)
}

impl PcHook for ScriptedHook<'_> {
    fn may_hook(&self, pc: u32) -> bool {
        self.expected.is_some_and(|(at, _)| at == pc)
    }

    fn call(&mut self, cpu: &mut Cpu, bus: &mut Bus, pc: u32) -> i32 {
        self.called = true;
        let result = self.expected.map_or(0, |(_, r)| r);

        if let Some(hook) = self.stubs.hook_at(pc)
            && is_native(hook.stub)
        {
            self.native = true;
            let ours = self.stubs.run(hook.stub, cpu, bus);
            // flexe's devices write a core's interrupt state directly; the
            // stub's line changes reach this core through its link.
            interp::link_sync(cpu, bus);
            if ours != result {
                self.error = Some(format!(
                    "stub {} at {pc:#010x}: reflexe {ours}, flexe {result}",
                    hook.name
                ));
            } else if result != 0 {
                self.verify(cpu, bus, hook.name);
            }
            return ours;
        }

        // From the trace: the stub's own MMIO is not replayed.
        self.mmio.borrow_mut().expected.drain(..self.stub_mmio);
        if result == 0 {
            return 0;
        }

        for &(addr, value) in &self.ram_writes {
            bus.write32(addr, value);
        }
        if let Some(state) = &self.state {
            state.apply(cpu);
            return result;
        }
        if result > 1 {
            cpu.ccount = cpu.ccount.wrapping_add(result as u32 - 1);
            cpu.cycle_count += result as u64 - 1;
        }
        self.adopt = true;
        result
    }
}

impl ScriptedHook<'_> {
    /// Compare a native stub's effect with flexe's record.
    fn verify(&mut self, cpu: &Cpu, bus: &Bus, name: &str) {
        if let Some(state) = &self.state
            && let Some(diff) = state.diff(cpu)
        {
            self.error = Some(format!("stub {name} left a different state: {diff}"));
            return;
        }

        for &(addr, value) in &self.ram_writes {
            let ours = bus.mem.ram_read32(addr);
            if ours != Some(value) {
                self.error = Some(format!(
                    "stub {name} wrote {addr:#010x} = {ours:x?}, flexe {value:#010x}"
                ));
                return;
            }
        }
    }
}

/// Where and how reflexe first differed from flexe.
#[derive(Debug)]
pub struct Divergence {
    pub index: u64,
    pub report: String,
}

#[derive(Debug, Default)]
pub struct Summary {
    pub dispatches: u64,
    pub per_core: [u64; 2],
    pub hooks: u64,
    /// Hooks whose state the trace recorded, applied from it.
    pub stub_states: u64,
    /// Hooks reflexe ran itself, checked against the trace.
    pub native_stubs: u64,
    pub adopted: u64,
    pub interrupts_forced: u64,
    /// The first few forced deliveries: (dispatch, core, pc, interrupt & intenable).
    pub forced_examples: Vec<(u64, u8, u32, u32)>,
}

pub struct Replay {
    pub session: Session,
    reader: TraceReader,
    next: Option<Record>,
    mmio: Rc<RefCell<MmioScript>>,
    last_irq: [u32; 2],
    /// Interrupt lines, and the ULP's and PS/2 devices' effects, come from
    /// the trace instead of the models (a debugging aid).
    trace_driven: bool,
    /// The PS/2 devices, with the ULP in the peripherals; none until the
    /// replay starts, or in trace-driven mode.
    board: Option<Board>,
    /// What the board did that the trace has yet to show.
    board_expected: VecDeque<BoardEvent>,
    /// The PRO CPU's cycle count the board is to run to, once the scripted
    /// input that precedes its run has been applied.
    board_due: Option<u64>,
    /// Interrupt lines flexe noted, to check once the replay catches up.
    pending_irqs: Vec<(u8, u32)>,
    /// Set by a batch boundary: flexe may have synced the core's clock.
    adopt: [bool; 2],
    context: VecDeque<String>,
    /// A device model disagreed with flexe's at a batch boundary.
    batch_error: Option<String>,
    pub summary: Summary,
    /// The PS/2 lines' rise time, as the trace was recorded with.
    pub ps2_rise_us: u64,
}

impl Replay {
    pub fn new(mut session: Session, reader: TraceReader) -> Result<Replay, Error> {
        if !reader.full {
            return Err(Error::new("replay needs a full-state trace (--trace-full)"));
        }

        // A replay follows flexe's scheduling and memory.
        session.finish_handlers = false;
        session.bus.region_protection = false;

        let mmio = Rc::new(RefCell::new(MmioScript::default()));
        session.bus.mmio_override = Some(Box::new(ScriptedMmio(mmio.clone())));
        Ok(Replay {
            session,
            reader,
            next: None,
            mmio,
            last_irq: [0; 2],
            trace_driven: false,
            board: None,
            board_expected: VecDeque::new(),
            board_due: None,
            pending_irqs: Vec::new(),
            adopt: [false; 2],
            context: VecDeque::with_capacity(CONTEXT),
            batch_error: None,
            summary: Summary::default(),
            ps2_rise_us: crate::agon::ps2::RISE_US,
        })
    }

    /// Take interrupt lines and the ULP's and PS/2 devices' effects from
    /// the trace rather than from the models.
    /// The PS/2 devices, once the replay runs them.
    pub fn board(&self) -> Option<&Board> {
        self.board.as_ref()
    }

    pub fn use_trace_driven(&mut self) {
        self.trace_driven = true;
        self.session.bus.periph.deliver_irqs = false;
    }

    fn read(&mut self) -> Result<Option<Record>, Error> {
        match self.next.take() {
            Some(r) => Ok(Some(r)),
            None => self.reader.next_record(),
        }
    }

    /// Records up to (not including) the next instruction record.
    fn tail(&mut self) -> Result<Vec<Record>, Error> {
        let mut tail = Vec::new();
        while let Some(r) = self.reader.next_record()? {
            if matches!(r, Record::Insn(_)) {
                self.next = Some(r);
                break;
            }
            tail.push(r);
        }
        Ok(tail)
    }

    /// Replay up to `limit` dispatches. Ok at the end of the trace.
    pub fn run(&mut self, limit: u64) -> Result<Result<(), Divergence>, Error> {
        // Records before the first instruction belong to no dispatch.
        let mut tail = Vec::new();
        let first = loop {
            match self.read()? {
                None => return Ok(Ok(())),
                Some(Record::Insn(s)) => break s,
                Some(r) => tail.push(r),
            }
        };

        // flexe-trace connects the PS/2 ports once the trace is open.
        if !self.trace_driven && self.board.is_none() {
            let mouse = tail.iter().any(|r| matches!(r, Record::MouseOn));
            let mut board = Board::new(&mut self.session.bus, true, mouse);
            board.set_rise_us(self.ps2_rise_us);
            self.take_board_log(&mut board);
            self.board = Some(board);
        }
        self.apply_outside(&tail, None);
        let mut state = first;

        while self.summary.dispatches < limit {
            let index = self.summary.dispatches;
            if let Err(report) = self.prepare(&state) {
                return Ok(Err(self.divergence(index, &state, report)));
            }

            let tail = self.tail()?;
            if let Err(report) = self.dispatch(&state, &tail) {
                return Ok(Err(self.divergence(index, &state, report)));
            }
            if let Some(mut report) = self.batch_error.take() {
                report += "\nrecords after the dispatch:";
                for r in tail.iter().take(24) {
                    let _ = write!(report, "\n  {}", describe(r));
                }
                return Ok(Err(self.divergence(index, &state, report)));
            }

            self.summary.dispatches += 1;
            self.summary.per_core[state.core as usize & 1] += 1;
            match self.read()? {
                Some(Record::Insn(s)) => state = s,
                _ => break,
            }
        }
        Ok(Ok(()))
    }

    /// Bring the core to the point flexe recorded and compare.
    fn prepare(&mut self, state: &State) -> Result<(), String> {
        let c = state.core as usize & 1;
        let cpu = &mut self.session.cpus[c];

        if !cpu.running {
            // flexe's post-batch hook starts the APP CPU at its boot address.
            cpu.pc = state.pc();
            cpu.running = true;
            cpu.pc_written = true;
        }

        if self.adopt[c] {
            self.adopt[c] = false;
            adopt(cpu, state);
            if cpu.ccount >= cpu.next_timer_event {
                interp::fire_timers(cpu, &mut self.session.bus);
            }
            return self.take_irq_error();
        }

        if cpu.halted {
            // flexe woke the core at this dispatch's CCOUNT.
            let idle = state.ccount().wrapping_sub(cpu.ccount);
            if self.trace_driven {
                interp::idle_halted(cpu, &mut self.session.bus, idle);
                cpu.halted = false;
                interp::check_interrupts(cpu, &mut self.session.bus);
            } else {
                let idled = interp::idle_halted_wake(cpu, &mut self.session.bus, idle);
                if cpu.halted {
                    return Err(format!(
                        "flexe woke core {c} from WAITI at ccount {:#010x}; reflexe has nothing \
                         pending (interrupt {:#010x}, intenable {:#010x})",
                        state.ccount(),
                        cpu.interrupt,
                        cpu.intenable
                    ));
                }
                if idled < idle {
                    return Err(format!(
                        "reflexe woke core {c} from WAITI at ccount {:#010x}, flexe at {:#010x} \
                         (interrupt {:#010x}, intenable {:#010x})",
                        cpu.ccount,
                        state.ccount(),
                        cpu.interrupt,
                        cpu.intenable
                    ));
                }
            }
        }

        self.take_irq_error()?;

        let cpu = &mut self.session.cpus[c];
        if State::of(cpu) == *state {
            return Ok(());
        }

        // An interrupt flexe delivered on an irq_check reflexe had no cause
        // to make (a peripheral reasserting a line already set).
        if cpu.interrupt & cpu.intenable != 0 {
            let saved = cpu.clone();
            interp::check_interrupts(cpu, &mut self.session.bus);
            if State::of(cpu) == *state {
                self.summary.interrupts_forced += 1;
                if self.summary.forced_examples.len() < 8 {
                    let pending = saved.interrupt & saved.intenable;
                    self.summary.forced_examples.push((
                        self.summary.dispatches,
                        state.core,
                        saved.pc,
                        pending,
                    ));
                }
                return Ok(());
            }
            *cpu = saved;
        }
        Err(state_diff(cpu, state))
    }

    fn dispatch(&mut self, state: &State, tail: &[Record]) -> Result<(), String> {
        let c = state.core;
        let Session {
            cpus, bus, stubs, ..
        } = &mut self.session;
        let mut hook = ScriptedHook {
            stubs,
            mmio: self.mmio.clone(),
            expected: None,
            stub_mmio: 0,
            ram_writes: Vec::new(),
            state: None,
            called: false,
            native: false,
            adopt: false,
            error: None,
        };
        let mut span_room = 0;

        {
            let mut script = self.mmio.borrow_mut();
            script.core = c;
            script.expected.clear();
            script.unmatched.clear();
            script.error = None;
        }

        // The dispatch's own records, up to anything the harness did after it.
        let mut after_hook = false;
        let mut outside = Vec::new();
        for r in tail {
            match *r {
                Record::MmioRead { who, .. } | Record::MmioWrite { who, .. } if who == c => {
                    self.mmio.borrow_mut().expected.push_back(r.clone());
                }
                Record::Hook {
                    core,
                    pc,
                    result,
                    span_room: room,
                } if core == c && hook.expected.is_none() => {
                    // MMIO before the HOOK record was the stub's own.
                    hook.stub_mmio = self.mmio.borrow().expected.len();
                    hook.expected = Some((pc, result));
                    span_room = room;
                    after_hook = true;
                }
                Record::RamWrite { addr, value } if after_hook => {
                    hook.ram_writes.push((addr, value))
                }
                Record::HookState(ref state) if after_hook && state.core == c => {
                    hook.state = Some(state.clone())
                }
                Record::Irq { .. } => outside.push(r.clone()),
                _ => {
                    after_hook = false;
                    outside.push(r.clone());
                }
            }
        }

        let cpu = &mut cpus[c as usize];
        cpu.window_hazard_refresh();
        let pc = cpu.pc;
        let r = interp::step_dispatch_in(cpu, bus, &mut hook, span_room);
        let ScriptedHook {
            expected,
            called,
            native,
            adopt,
            error,
            state: stub_state,
            ..
        } = hook;

        self.push_context(format!(
            "core {c} {pc:#010x}{}",
            match expected {
                Some((_, r)) if called =>
                    format!("  hook -> {r}{}", if native { " (native)" } else { "" }),
                _ => String::new(),
            }
        ));

        if let Some(e) = error {
            return Err(e);
        }
        if expected.is_some() && !called {
            return Err(format!(
                "flexe called the hook at {pc:#010x}; reflexe did not"
            ));
        }
        if called {
            self.summary.hooks += 1;
            if native {
                self.summary.native_stubs += 1;
            } else if stub_state.is_some() {
                self.summary.stub_states += 1;
            }
        }
        if adopt {
            self.adopt[c as usize] = true;
            self.summary.adopted += 1;
        }

        {
            let mut script = self.mmio.borrow_mut();
            if let Some(e) = script.error.take() {
                return Err(e);
            }
            let stub_ran = !native && (adopt || stub_state.is_some());
            if !stub_ran && let Some(left) = script.expected.front() {
                let unmatched = script.unmatched.join(", ");
                return Err(format!(
                    "flexe made MMIO access {left:?} that reflexe did not (reflexe: [{unmatched}])"
                ));
            }
        }

        let cpu = &self.session.cpus[c as usize];
        if r == STEP_STOP && !cpu.halted {
            return Err(format!(
                "reflexe stopped: exception {} debug_break {} exccause {}",
                cpu.exception, cpu.debug_break, cpu.exccause
            ));
        }

        self.apply_outside(&outside, Some(c));
        Ok(())
    }

    /// Apply what happened outside the cores: interrupt lines, RAM written
    /// by the ULP, batch boundaries. Interrupts raised during core
    /// `dispatching`'s instruction, before anything the harness did after it,
    /// are taken at its end as flexe's retire takes them; the rest wait for
    /// the core's next instruction.
    fn apply_outside(&mut self, records: &[Record], dispatching: Option<u8>) {
        let mut retired = dispatching.is_none();
        for r in records {
            // flexe-trace applies scripted input, then runs the board.
            if !matches!(r, Record::Key { .. } | Record::Mouse { .. }) {
                self.run_board_due();
            }

            // Lines flexe noted are checked once the replay has caught up
            // with everything that could have changed them first.
            if !matches!(r, Record::Irq { .. } | Record::Batch { .. }) {
                self.check_pending_irqs();
            }

            let after_dispatch = match *r {
                Record::Batch { .. }
                | Record::Inject { .. }
                | Record::GpioInput { .. }
                | Record::UlpWake
                | Record::Key { .. }
                | Record::Mouse { .. }
                | Record::MouseOn => true,
                Record::MmioRead { who, .. } | Record::MmioWrite { who, .. } => {
                    Some(who) != dispatching
                }
                _ => false,
            };
            if after_dispatch && !retired {
                retired = true;
                self.retire_irq(dispatching);
            }

            match *r {
                // The models drive the lines: check them against flexe's,
                // once the replay has caught up (see `check_pending_irqs`).
                Record::Irq { core, interrupt } if !self.trace_driven => {
                    self.pending_irqs.push((core, interrupt));
                }
                Record::Irq { core, interrupt } => {
                    let k = core as usize & 1;
                    let set = interrupt & !self.last_irq[k];
                    let clear = self.last_irq[k] & !interrupt;
                    self.last_irq[k] = interrupt;

                    let cpu = &mut self.session.cpus[k];
                    cpu.interrupt = (cpu.interrupt | set) & !clear;
                    if set != 0 {
                        cpu.request_irq_check();
                    }
                }
                // The board's own effects: check them against ours.
                Record::RamWrite { addr, value } if !self.trace_driven => {
                    self.expect_board(BoardEvent::RamWrite { addr, value })
                }
                Record::GpioInput { pin, level } if !self.trace_driven => {
                    self.expect_board(BoardEvent::GpioInput { pin, level })
                }
                Record::UlpWake if !self.trace_driven => self.expect_board(BoardEvent::UlpWake),
                Record::MmioRead {
                    who: 2,
                    addr,
                    value,
                } if !self.trace_driven => self.expect_board(BoardEvent::MmioRead { addr, value }),
                Record::MmioWrite {
                    who: 2,
                    addr,
                    value,
                    mask: 0,
                } if !self.trace_driven => self.expect_board(BoardEvent::MmioWrite { addr, value }),

                Record::RamWrite { addr, value } => self.session.bus.write32(addr, value),
                Record::Batch {
                    kind,
                    cycles,
                    ccount,
                    lact,
                } => {
                    self.sync_clocks(ccount);
                    let bus = &self.session.bus;
                    for (group, &expected) in lact.iter().enumerate() {
                        let ours = bus.periph.lact_counter_at(&bus.mem, 0, group, 0);
                        if ours != Some(expected) && self.batch_error.is_none() {
                            self.batch_error = Some(format!(
                                "TIMG{group} LACT at a batch boundary: reflexe {ours:x?}, flexe {expected:#x}"
                            ));
                        }
                    }

                    // After the post-batch work flexe-trace runs the ULP and
                    // the PS/2 devices to the PRO CPU's time.
                    if let Some(left) = self.board_expected.front()
                        && self.batch_error.is_none()
                    {
                        self.batch_error =
                            Some(format!("reflexe's ULP/PS2 did {left:?}; flexe's did not"));
                    }
                    if kind == 2 && self.board.is_some() {
                        self.board_due = Some(cycles[0]);
                    }
                    self.check_pending_irqs();
                }
                Record::GpioInput { pin, level } => {
                    self.session.bus.periph.gpio_set_input(pin as usize, level)
                }
                Record::UlpWake => self.session.bus.periph.rtc_ulp_wake(),
                // The ULP/PS2 model (2) and the harness (3) also use device
                // registers.
                Record::MmioRead {
                    who: 2..,
                    addr,
                    value,
                } => {
                    let bus = &mut self.session.bus;
                    if bus.periph.is_ported(addr) {
                        let ours = bus.periph.read(&mut bus.mem, addr);
                        if ours != Some(value) && self.batch_error.is_none() {
                            self.batch_error = Some(format!(
                                "ULP/harness MMIO read {addr:#010x}: reflexe's model gave {ours:x?}, flexe {value:#x}"
                            ));
                        }
                    }
                }
                Record::MmioWrite {
                    who: 2..,
                    addr,
                    value,
                    mask,
                } => {
                    let bus = &mut self.session.bus;
                    if bus.periph.is_ported(addr) {
                        let value = if mask == 0 {
                            value
                        } else {
                            let old = bus.periph.read(&mut bus.mem, addr).unwrap_or(0);
                            (old & !mask) | (value & mask)
                        };
                        bus.periph.write(&mut bus.mem, addr, value, 4);
                    }
                }
                Record::Key { code, down } => {
                    if let Some(board) = &mut self.board {
                        let us = Board::now_us(&self.session.bus);
                        board.keyboard.key_event(code, down, us);
                    }
                }
                Record::Mouse {
                    dx,
                    dy,
                    dz,
                    buttons,
                } => {
                    if let Some(board) = &mut self.board {
                        board.mouse.mouse_event(dx, dy, dz, buttons as u32);
                    }
                }
                Record::Inject { uart, ref bytes } => {
                    let bus = &mut self.session.bus;
                    let got = bus.periph.uart_rx_inject(&bus.mem, uart as usize, bytes);
                    if got != bytes.len() && self.batch_error.is_none() {
                        self.batch_error = Some(format!(
                            "UART{uart} took {got} of {} injected bytes",
                            bytes.len()
                        ));
                    }
                }
                _ => {}
            }
        }
        self.run_board_due();
        if !retired {
            self.retire_irq(dispatching);
        }
    }

    /// Check the interrupt lines flexe noted against the models'. flexe
    /// notes them before the next dispatch or batch boundary, but a core that
    /// idled in WAITI to that point may have changed them first: the replay
    /// idles it only on reaching that dispatch or boundary, so the check waits
    /// until then. A halted core's own lines are checked by its wake. The
    /// core-local lines (CCOMPARE, software, profiling) follow the core's own
    /// clock, so only device lines are compared.
    fn check_pending_irqs(&mut self) {
        for (core, interrupt) in std::mem::take(&mut self.pending_irqs) {
            let cpu = &mut self.session.cpus[core as usize & 1];
            if cpu.halted {
                continue;
            }
            interp::link_sync(cpu, &mut self.session.bus);
            let device = !INTERNAL_LINES;
            let differ = (cpu.interrupt ^ interrupt) & device;
            if differ != 0 && self.batch_error.is_none() {
                let sources = self
                    .session
                    .bus
                    .periph
                    .intr
                    .sources_on(core as usize, differ);
                self.batch_error = Some(format!(
                    "core {core} device interrupt lines: reflexe {:#010x}, flexe {:#010x} \
                     (sources there, with reflexe's levels: {sources:?})",
                    cpu.interrupt & device,
                    interrupt & device
                ));
            }
        }
    }

    /// Check pending interrupt lines before a dispatch, reporting a
    /// difference at once.
    fn take_irq_error(&mut self) -> Result<(), String> {
        self.check_pending_irqs();
        match self.batch_error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Run the board to the time a post-batch boundary set.
    fn run_board_due(&mut self) {
        let Some(cycles) = self.board_due.take() else {
            return;
        };
        let Some(mut board) = self.board.take() else {
            return;
        };
        if let Err(e) = board.run_to(&mut self.session.bus, cycles)
            && self.batch_error.is_none()
        {
            self.batch_error = Some(e);
        }
        self.take_board_log(&mut board);
        self.board = Some(board);
    }

    fn take_board_log(&mut self, board: &mut Board) {
        if let Some(log) = &mut board.log {
            self.board_expected.extend(log.drain(..));
        }
    }

    /// The trace shows the board doing `theirs`: it must be the next thing
    /// reflexe's board did.
    fn expect_board(&mut self, theirs: BoardEvent) {
        let ours = self.board_expected.pop_front();
        if ours != Some(theirs) && self.batch_error.is_none() {
            self.batch_error = Some(format!(
                "ULP/PS2: flexe's did {theirs:?}, reflexe's {}",
                match ours {
                    Some(e) => format!("{e:?}"),
                    None => "nothing more".into(),
                }
            ));
        }
    }

    /// At a batch boundary flexe's cores are at `ccount`: a core that idled
    /// in WAITI, or skipped time in a stub, moved without dispatching.
    fn sync_clocks(&mut self, ccount: [u32; 2]) {
        for (c, &target) in ccount.iter().enumerate() {
            let cpu = &mut self.session.cpus[c];
            let skip = target.wrapping_sub(cpu.ccount);
            if skip == 0 || (skip as i32) < 0 {
                continue;
            }
            if cpu.halted && self.trace_driven {
                interp::idle_halted(cpu, &mut self.session.bus, skip);
            } else if cpu.halted {
                // flexe's core stayed in WAITI to the boundary.
                let idled = interp::idle_halted_wake(cpu, &mut self.session.bus, skip);
                if idled < skip && self.batch_error.is_none() {
                    self.batch_error = Some(format!(
                        "reflexe woke core {c} from WAITI at ccount {:#010x}; flexe idled to \
                         {target:#010x} (interrupt {:#010x}, intenable {:#010x})",
                        cpu.ccount, cpu.interrupt, cpu.intenable
                    ));
                }
            } else {
                interp::advance_idle_cycles(cpu, &mut self.session.bus, skip as u64);
                cpu.cycle_count += skip as u64;
            }
            interp::link_sync(cpu, &mut self.session.bus);
        }
    }

    /// The interrupt check that ends a dispatch.
    fn retire_irq(&mut self, core: Option<u8>) {
        let Some(c) = core else {
            return;
        };

        let cpu = &mut self.session.cpus[c as usize & 1];
        if cpu.irq_check && !cpu.halted {
            cpu.irq_check = false;
            if cpu.interrupt & cpu.intenable != 0 {
                interp::check_interrupts(cpu, &mut self.session.bus);
            }
        }
    }

    fn push_context(&mut self, line: String) {
        if self.context.len() == CONTEXT {
            self.context.pop_front();
        }
        self.context.push_back(line);
    }

    fn divergence(&self, index: u64, state: &State, report: String) -> Divergence {
        let mut text = format!(
            "divergence at dispatch {index} (core {}, pc {:#010x}): {report}\n",
            state.core,
            state.pc()
        );
        let _ = writeln!(text, "recent dispatches:");
        for line in &self.context {
            let _ = writeln!(text, "  {line}");
        }

        let cpu = &self.session.cpus[state.core as usize & 1];
        let _ = writeln!(
            text,
            "reflexe core {}: interrupt {:#010x} intenable {:#010x} halted {} epc1 {:#010x} exccause {}",
            state.core, cpu.interrupt, cpu.intenable, cpu.halted, cpu.epc[0], cpu.exccause
        );
        Divergence {
            index,
            report: text,
        }
    }
}

/// Take the visible state flexe recorded (after a ROM stub).
fn adopt(cpu: &mut Cpu, state: &State) {
    let w = &state.words;
    cpu.pc = w[0];
    cpu.ccount = w[1];
    cpu.ps = w[2];
    cpu.sar = w[3];
    cpu.windowbase = w[4];
    cpu.windowstart = w[5];
    cpu.lbeg = w[6];
    cpu.lend = w[7];
    cpu.lcount = w[8];
    for i in 0..16 {
        cpu.set_a(i, w[9 + i as usize]);
    }
    cpu.window_hazard_refresh();
}

fn state_diff(cpu: &Cpu, state: &State) -> String {
    let ours = State::of(cpu);
    let mut text = String::from("state differs:");
    for i in 0..STATE_WORDS {
        if ours.words[i] != state.words[i] {
            let _ = write!(
                text,
                " {}: reflexe {:#010x} flexe {:#010x};",
                STATE_NAMES[i], ours.words[i], state.words[i]
            );
        }
    }
    text
}

/// A one-line description of a trace record, for divergence reports.
fn describe(r: &Record) -> String {
    match r {
        Record::Insn(s) => format!("INSN core {} {:#010x}", s.core, s.pc()),
        Record::HookState(h) => format!("HOOKST core {}", h.core),
        Record::Batch {
            kind,
            cycles,
            ccount,
            ..
        } => format!("BATCH kind {kind} cycles {cycles:?} ccount {ccount:x?}"),
        other => format!("{other:x?}"),
    }
}
