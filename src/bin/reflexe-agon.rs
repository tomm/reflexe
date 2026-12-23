//! Headless Agon VDP: runs the VDP firmware on reflexe and writes the
//! adapter's artifacts.
//!
//! Options are flexe-trace's; each falls back to the adapter's environment
//! variable (in brackets):
//!   --firmware FILE.bin   [AGON_FLEXE_FIRMWARE]
//!   --out DIR             [AGON_FLEXE_ARTIFACTS]  where artifacts go
//!   --seconds S           [AGON_FLEXE_SECONDS]    stop after S emulated seconds
//!   --done B:S            [AGON_FLEXE_DONE]       stop S seconds after the VDP
//!                                                 answers general poll byte B
//!   --keys FILE           [AGON_FLEXE_KEYS]       <ms> <set-2 hex code> d|u
//!   --mouse FILE|connected [AGON_FLEXE_MOUSE]     <ms> <dx> <dy> <dz> <buttons>
//!   --uart2-in FILE       [AGON_FLEXE_UART2_IN]   the bytes MOS sends
//!   --engine jit|interp   [AGON_FLEXE_ENGINE]     default jit
//!   --elf FILE            [AGON_FLEXE_ELF]        stop at a panic handler
//!   --ps2-rise-us US      [AGON_FLEXE_PS2_RISE_US] PS/2 line rise time
//!   --serial-console      [AGON_FLEXE_SERIAL_CONSOLE] a hack, as flexe's
//!                         adapter does: send the VDP a command packet
//!                         (VDU 23,0,&FE,1) enabling 'console mode' before
//!                         MOS's bytes, so VDU output is echoed to UART0.
//!                         MOS never sends it, so it is off on hardware
//!   --flexe-batches       end every batch where flexe does, even inside an
//!                         interrupt handler, as flexe's cores take turns.
//!                         Off, a core first finishes its handler, as on
//!                         hardware (ESP-IDF's UART driver deadlocks without)
//!   --flexe-regions       ignore the firmware's region protection, as flexe
//!                         does: a null pointer reads 0 and writes nothing.
//!                         Off, it faults into the firmware's panic handler,
//!                         as on hardware
//!   --cycles N            stop when the PRO CPU reaches N cycles
//!   --frames N            stop after N complete VGA frames
//!   --check-trace FILE    compare every dispatch and batch boundary with a
//!                         flexe-trace full-state trace of the same run, and
//!                         stop at the first difference (implies
//!                         --serial-console, which flexe-trace always does,
//!                         --flexe-batches and --flexe-regions)
//!   --from S              start the measured window at S emulated seconds:
//!                         the JIT's counts and the MIPS cover only the window
//!   --perf-ctl CTL,ACK    at --from, write `enable` to perf's control FIFO
//!                         CTL and wait for its `ack` on ACK (perf record -D -1
//!                         --control), so perf counts only the window
//!
//! Artifacts: vdp-to-mos.bin, mos-to-vdp.bin, esp32-uart0.log, audio.raw,
//! final.ppm and stats.json.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use reflexe::agon::vdp::{self, Options, Vdp};
use reflexe::jit::JitConfig;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use reflexe::Session;
use reflexe::bus::Observed;
use reflexe::cpu::Cpu;
use reflexe::trace::{Record, STATE_NAMES, State, TraceReader};
use reflexe::{Config, Error};

const USAGE: &str = "usage: reflexe-agon --firmware FILE.bin [--out DIR] [--seconds S] \
[--done B:S] [--keys FILE] [--mouse FILE|connected] [--uart2-in FILE] [--engine jit|interp] \
[--elf FILE] [--serial-console] [--flexe-batches] [--flexe-regions] [--cycles N] [--frames N] [--check-trace FILE] [--from S [--perf-ctl CTL,ACK]]";

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("reflexe-agon: {e}");
            ExitCode::from(2)
        }
    }
}

/// The command line's value for `flag`, else the environment's for `env`.
fn option(args: &[String], flag: &str, env: Option<&str>) -> Option<String> {
    let given = args
        .windows(2)
        .rev()
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone());
    given.or_else(|| {
        env.and_then(|e| std::env::var(e).ok())
            .filter(|v| !v.is_empty())
    })
}

fn read(path: &str) -> Result<Vec<u8>, Error> {
    std::fs::read(path).map_err(|e| Error::new(format!("{path}: {e}")))
}

fn read_text(path: &str) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(|e| Error::new(format!("{path}: {e}")))
}

fn seconds(text: &str, what: &str) -> Result<u64, Error> {
    vdp::seconds(text).ok_or_else(|| Error::new(format!("invalid {what}")))
}

fn parse_done(text: &str) -> Result<(u8, u64), Error> {
    vdp::parse_done(text).ok_or_else(|| Error::new("invalid done (want <byte>:<seconds>)"))
}

fn run() -> Result<ExitCode, Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }

    let firmware = option(&args, "--firmware", Some("AGON_FLEXE_FIRMWARE"))
        .ok_or_else(|| Error::new(USAGE))?;
    let out_dir = option(&args, "--out", Some("AGON_FLEXE_ARTIFACTS")).map(PathBuf::from);

    let mut options = Options::default();
    if let Some(s) = option(&args, "--seconds", Some("AGON_FLEXE_SECONDS")) {
        options.stop_cycles = seconds(&s, "seconds")?;
        if options.stop_cycles == 0 {
            return Err(Error::new("invalid seconds"));
        }
    }
    if let Some(n) = option(&args, "--cycles", None) {
        options.stop_cycles = n.parse().map_err(|_| Error::new("invalid --cycles"))?;
    }
    if let Some(n) = option(&args, "--frames", None) {
        options.stop_frames = n.parse().map_err(|_| Error::new("invalid --frames"))?;
    }
    if let Some(d) = option(&args, "--done", Some("AGON_FLEXE_DONE")) {
        options.done = Some(parse_done(&d)?);
    }
    if let Some(path) = option(&args, "--keys", Some("AGON_FLEXE_KEYS")) {
        options.keys = vdp::parse_keys(&read_text(&path)?)?;
    }
    if let Some(m) = option(&args, "--mouse", Some("AGON_FLEXE_MOUSE")) {
        options.mouse = Some(if m == "connected" {
            Vec::new()
        } else {
            vdp::parse_mouse(&read_text(&m)?)?
        });
    }
    if let Some(rise) = option(&args, "--ps2-rise-us", Some("AGON_FLEXE_PS2_RISE_US")) {
        options.ps2_rise_us = Some(reflexe::agon::ps2::parse_rise_us(&rise));
    }
    if let Some(path) = option(&args, "--uart2-in", Some("AGON_FLEXE_UART2_IN")) {
        options.uart2_in = read(&path)?;
    }
    let check_trace = option(&args, "--check-trace", None);
    options.serial_console = check_trace.is_some()
        || args.iter().any(|a| a == "--serial-console")
        || std::env::var("AGON_FLEXE_SERIAL_CONSOLE").is_ok_and(|v| !v.is_empty() && v != "0");
    options.flexe_batches = check_trace.is_some() || args.iter().any(|a| a == "--flexe-batches");
    options.flexe_regions = check_trace.is_some() || args.iter().any(|a| a == "--flexe-regions");
    if options.stop_cycles == 0 && options.stop_frames == 0 && options.done.is_none() {
        return Err(Error::new(
            "no stop condition: give --seconds, --cycles, --frames or --done",
        ));
    }

    let mut vdp = Vdp::new(&Config::from_file(&firmware)?, options)?;
    match option(&args, "--engine", Some("AGON_FLEXE_ENGINE")).as_deref() {
        None | Some("jit") => vdp.session.enable_jit(&JitConfig::from_env())?,
        Some("interp") => {}
        Some(_) => return Err(Error::new("invalid --engine (want jit or interp)")),
    }
    if let Some(path) = option(&args, "--elf", Some("AGON_FLEXE_ELF")) {
        vdp.break_on_panic(&read(&path)?)?;
    }
    if let Some(path) = &check_trace {
        check_against_trace(&mut vdp, path)?;
    }
    let from = option(&args, "--from", None)
        .map(|s| seconds(&s, "--from"))
        .transpose()?;
    let perf_ctl = option(&args, "--perf-ctl", None);
    if perf_ctl.is_some() && from.is_none() {
        return Err(Error::new("--perf-ctl needs --from"));
    }

    let mut start = Instant::now();
    let mut window: Option<(u64, u64)> = None;
    let (stopped, failure) = loop {
        match vdp.run_batch() {
            Ok(Some(reason)) => break (reason, None),
            Ok(None) => {}
            Err(e) => break ("fault", Some(e)),
        }
        if let Some(from) = from
            && window.is_none()
            && vdp.cycles() >= from
        {
            let [c0, c1] = &vdp.session.cpus;
            window = Some((c0.cycle_count, c0.insn_count + c1.insn_count));
            if let Some(jit) = &mut vdp.session.jit {
                jit.reset_stats();
            }
            if let Some(ctl) = &perf_ctl {
                perf_enable(ctl)?;
            }
            start = Instant::now();
        }
    };
    let wall = start.elapsed().as_secs_f64();

    if let Some(dir) = &out_dir {
        vdp.write_artifacts(dir, stopped, failure.is_some())?;
    }

    let [c0, c1] = &vdp.session.cpus;
    let (from_cycle, from_insns) = window.unwrap_or((0, 0));
    let retired = c0.insn_count + c1.insn_count - from_insns;
    eprintln!(
        "reflexe-agon: stopped ({stopped}) at cycle {}, {} frames, {wall:.2}s wall, {:.1} MIPS",
        c0.cycle_count,
        vdp.frames(),
        retired as f64 / wall / 1e6
    );
    if window.is_some() {
        eprintln!(
            "reflexe-agon: window from cycle {from_cycle}: {} cycles; the rest of this report covers it",
            c0.cycle_count - from_cycle
        );
    }
    if let Some(jit) = &vdp.session.jit {
        let s = &jit.stats;
        eprintln!(
            "reflexe-agon: JIT {} blocks compiled in {:.2}s, {} block runs, {:.1}% of instructions, \
             {} invalidations, {} flushes",
            s.blocks_compiled,
            s.compile_seconds,
            s.block_runs,
            100.0 * s.instructions as f64 / retired.max(1) as f64,
            s.invalidations,
            s.flushes
        );
        if let Some(top) = jit.top_declines(40) {
            eprintln!("reflexe-agon: orbits of each core: {:?}", jit.orbit_stats());
            eprintln!(
                "reflexe-agon: JIT made {} links; {} instructions run for traces that could not",
                s.linked, s.slow
            );
            eprintln!("reflexe-agon: chain ends by reason (REFLEXE_JIT_PROFILE):");
            for why in reflexe::jit::ChainEnd::ALL {
                eprintln!(
                    "  {:<10} {}",
                    format!("{why:?}"),
                    s.chain_ends[why as usize]
                );
            }
            eprintln!("reflexe-agon: exits that ended chains most (REFLEXE_JIT_PROFILE):");
            for (pc, to, why, n) in jit.top_chain_ends(30) {
                eprintln!("  {pc:#010x} -> {to:#010x} {:<10} {n}", format!("{why:?}"));
            }
            eprintln!("reflexe-agon: interpreter dispatches by reason (REFLEXE_JIT_PROFILE):");
            for why in reflexe::jit::Decline::ALL {
                eprintln!("  {:<10} {}", format!("{why:?}"), s.declines[why as usize]);
            }
            eprintln!("reflexe-agon: PCs left to the interpreter most (REFLEXE_JIT_PROFILE):");
            for (pc, why, n) in top {
                eprintln!("  {pc:#010x} {:<10} {n}", format!("{why:?}"));
            }
        }
    }
    if let Some(e) = failure {
        eprintln!("reflexe-agon: {e}");
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

/// Tell perf (started with `-D -1 --control`) to start counting, and wait
/// until it has.
fn perf_enable(ctl_ack: &str) -> Result<(), Error> {
    use std::io::{BufRead, Write};

    let (ctl, ack) = ctl_ack
        .split_once(',')
        .ok_or_else(|| Error::new("invalid --perf-ctl (want CTL,ACK)"))?;
    let io = |e: std::io::Error| Error::new(format!("--perf-ctl: {e}"));
    std::fs::OpenOptions::new()
        .write(true)
        .open(ctl)
        .and_then(|mut f| f.write_all(b"enable\n"))
        .map_err(io)?;

    let mut line = String::new();
    std::io::BufReader::new(std::fs::File::open(ack).map_err(io)?)
        .read_line(&mut line)
        .map_err(io)?;
    if !line.starts_with("ack") {
        return Err(Error::new("--perf-ctl: perf did not ack"));
    }
    Ok(())
}

/// Checks a free run against a flexe-trace full-state trace of the same
/// run: every dispatch's state, and every batch boundary.
struct TraceChecker {
    reader: TraceReader,
    dispatches: u64,
    recent: VecDeque<String>,
    error: Option<String>,
}

impl TraceChecker {
    fn fail(&mut self, report: String) {
        if self.error.is_none() {
            let recent: Vec<String> = self.recent.iter().cloned().collect();
            self.error = Some(format!(
                "after {} dispatches: {report}\nrecent flexe dispatches:\n  {}",
                self.dispatches,
                recent.join("\n  ")
            ));
        }
    }

    /// Pass over `n` dispatches translated code ran unseen.
    fn skip(&mut self, n: u32) {
        let mut left = n;
        while left > 0 && self.error.is_none() {
            match self.reader.next_record() {
                Ok(Some(Record::Insn(_))) => {
                    self.dispatches += 1;
                    left -= 1;
                }
                Ok(Some(Record::Batch { kind, .. })) => {
                    return self.fail(format!(
                        "flexe reached batch point (kind {kind}) inside a translated block"
                    ));
                }
                Ok(Some(_)) => continue,
                Ok(None) => return,
                Err(e) => return self.fail(e.to_string()),
            }
        }
    }

    fn dispatch(&mut self, cpu: &Cpu) {
        if self.error.is_some() {
            return;
        }
        let state = loop {
            match self.reader.next_record() {
                Ok(Some(Record::Insn(s))) => break s,
                Ok(Some(Record::Batch { kind, .. })) => {
                    return self.fail(format!(
                        "flexe reached batch point (kind {kind}); reflexe dispatched core {} at {:#010x}",
                        cpu.core_id, cpu.pc
                    ));
                }
                Ok(Some(_)) => continue,
                Ok(None) => return,
                Err(e) => return self.fail(e.to_string()),
            }
        };

        if self.recent.len() == 16 {
            self.recent.pop_front();
        }
        self.recent.push_back(format!(
            "core {} {:#010x} ccount {:#010x}",
            state.core,
            state.pc(),
            state.ccount()
        ));
        if state.core as u32 != cpu.core_id || State::of(cpu) != state {
            let ours = State::of(cpu);
            let mut diff = format!("core {}: reflexe core {}", state.core, cpu.core_id);
            for (i, name) in STATE_NAMES.iter().enumerate() {
                if ours.words[i] != state.words[i] {
                    diff += &format!(
                        "; {name} reflexe {:#010x} flexe {:#010x}",
                        ours.words[i], state.words[i]
                    );
                }
            }
            return self.fail(diff);
        }
        self.dispatches += 1;
    }

    fn batch(&mut self, kind: u8, session: &Session) -> Result<(), Error> {
        if self.error.is_none() {
            let expected = loop {
                match self.reader.next_record()? {
                    Some(Record::Batch {
                        kind,
                        cycles,
                        ccount,
                        lact,
                    }) => break Some((kind, cycles, ccount, lact)),
                    Some(Record::Insn(s)) => {
                        self.fail(format!(
                            "reflexe reached batch point (kind {kind}); flexe dispatched core {} at {:#010x}",
                            s.core,
                            s.pc()
                        ));
                        break None;
                    }
                    Some(_) => continue,
                    None => break None,
                }
            };

            let [c0, c1] = &session.cpus;
            let bus = &session.bus;
            let lact = [0, 1].map(|g| bus.periph.lact_counter_at(&bus.mem, 0, g, 0).unwrap_or(0));
            let ours = (
                kind,
                [c0.cycle_count, c1.cycle_count],
                [c0.ccount, c1.ccount],
                lact,
            );
            if let Some(expected) = expected
                && ours != expected
            {
                self.fail(format!(
                    "batch point: reflexe (kind, cycles, ccount, lact) {ours:x?}, flexe {expected:x?}"
                ));
            }
        }
        match &self.error {
            Some(e) => Err(Error::new(e.clone())),
            None => Ok(()),
        }
    }
}

fn check_against_trace(vdp: &mut Vdp, path: &str) -> Result<(), Error> {
    let checker = Rc::new(RefCell::new(TraceChecker {
        reader: TraceReader::open(Path::new(path))?,
        dispatches: 0,
        recent: VecDeque::new(),
        error: None,
    }));
    if !checker.borrow().reader.full {
        return Err(Error::new("--check-trace needs a full-state trace"));
    }

    let c = checker.clone();
    vdp.session.bus.dispatch_observer = Some(Box::new(move |seen| match seen {
        Observed::Dispatch(cpu) => c.borrow_mut().dispatch(cpu),
        Observed::Unseen(n) => c.borrow_mut().skip(n),
    }));
    vdp.on_batch = Some(Box::new(move |kind, session| {
        checker.borrow_mut().batch(kind, session)
    }));
    Ok(())
}
