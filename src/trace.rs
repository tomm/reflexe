//! Reader for flexe-trace's binary traces (format version 6; see
//! `tools/flexe-trace/flexe_trace.c`).

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

use crate::Error;

pub const STATE_WORDS: usize = 25;

/// A core's visible state before one dispatch: pc, ccount, ps, sar,
/// windowbase, windowstart, lbeg, lend, lcount, a0..a15.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub core: u8,
    pub words: [u32; STATE_WORDS],
}

pub const STATE_NAMES: [&str; STATE_WORDS] = [
    "pc", "ccount", "ps", "sar", "wb", "ws", "lbeg", "lend", "lcount", "a0", "a1", "a2", "a3",
    "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15",
];

impl State {
    pub fn pc(&self) -> u32 {
        self.words[0]
    }

    pub fn ccount(&self) -> u32 {
        self.words[1]
    }

    /// The state of `cpu`, in the same form.
    pub fn of(cpu: &crate::cpu::Cpu) -> State {
        let mut words = [0; STATE_WORDS];
        words[..9].copy_from_slice(&[
            cpu.pc,
            cpu.ccount,
            cpu.ps,
            cpu.sar,
            cpu.windowbase,
            cpu.windowstart,
            cpu.lbeg,
            cpu.lend,
            cpu.lcount,
        ]);
        for i in 0..16 {
            words[9 + i] = cpu.a(i as u32);
        }
        State {
            core: cpu.core_id as u8,
            words,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Record {
    /// Full state before a dispatch.
    Insn(State),
    /// Hash-mode instruction record (no state).
    InsnHash {
        core: u8,
        pc: u32,
        ccount: u32,
        hash: Option<u64>,
    },
    MmioRead {
        who: u8,
        addr: u32,
        value: u32,
    },
    /// `mask` is zero for a plain write.
    MmioWrite {
        who: u8,
        addr: u32,
        value: u32,
        mask: u32,
    },
    /// `span_room`: the batch room flexe offered the hook (0: unbounded).
    Hook {
        core: u8,
        pc: u32,
        result: i32,
        span_room: u32,
    },
    Batch {
        kind: u8,
        cycles: [u64; 2],
        ccount: [u32; 2],
        lact: [u64; 2],
    },
    Inject {
        uart: u8,
        bytes: Vec<u8>,
    },
    Irq {
        core: u8,
        interrupt: u32,
    },
    RamWrite {
        addr: u32,
        value: u32,
    },
    /// A core's state after a hook (see [`HookState`]).
    HookState(Box<HookState>),
    /// The PS/2 model set a pad's input level.
    GpioInput {
        pin: u8,
        level: bool,
    },
    /// The ULP executed WAKE.
    UlpWake,
    /// A scripted key reached the PS/2 keyboard.
    Key {
        code: u16,
        down: bool,
    },
    /// A scripted mouse event.
    Mouse {
        dx: i32,
        dy: i32,
        dz: i32,
        buttons: u8,
    },
    /// A mouse is connected (before the PS/2 devices start).
    MouseOn,
}

pub const HOOK_STATE_WORDS: usize = 136;

/// A core's state after a ROM-stub hook, in flexe-trace's `hook_state`
/// order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HookState {
    pub core: u8,
    pub words: [u32; HOOK_STATE_WORDS],
}

/// Names of the [`HookState`] words, in order.
pub fn hook_state_names() -> Vec<String> {
    let mut names: Vec<String> = (0..64).map(|i| format!("ar[{i}]")).collect();
    for n in [
        "pc",
        "ccount",
        "windowbase",
        "windowstart",
        "ps",
        "sar",
        "lbeg",
        "lend",
        "lcount",
        "intenable",
        "br",
        "vecbase",
        "exccause",
        "excvaddr",
    ] {
        names.push(n.into());
    }
    for group in ["epc", "eps", "excsave"] {
        names.extend((1..=7).map(|i| format!("{group}{i}")));
    }
    names.push("depc".into());
    names.extend((0..3).map(|i| format!("ccompare{i}")));
    names.push("scompare1".into());
    names.extend((0..4).map(|i| format!("misc{i}")));
    for n in ["cpenable", "acclo", "acchi"] {
        names.push(n.into());
    }
    names.extend((0..4).map(|i| format!("m{i}")));
    for n in ["threadptr", "fcr", "fsr"] {
        names.push(n.into());
    }
    names.extend((0..16).map(|i| format!("f{i}")));
    names.push("halted".into());
    names.push("irq_check".into());
    names
}

impl HookState {
    /// The state of `cpu`, in the same form.
    pub fn of(cpu: &crate::cpu::Cpu) -> HookState {
        let mut w = Vec::with_capacity(HOOK_STATE_WORDS);
        w.extend_from_slice(&cpu.ar);
        w.extend_from_slice(&[
            cpu.pc,
            cpu.ccount,
            cpu.windowbase,
            cpu.windowstart,
            cpu.ps,
            cpu.sar,
            cpu.lbeg,
            cpu.lend,
            cpu.lcount,
            cpu.intenable,
            cpu.br,
            cpu.vecbase,
            cpu.exccause,
            cpu.excvaddr,
        ]);
        w.extend_from_slice(&cpu.epc);
        w.extend_from_slice(&cpu.eps);
        w.extend_from_slice(&cpu.excsave);
        w.push(cpu.depc);
        w.extend_from_slice(&cpu.ccompare);
        w.push(cpu.scompare1);
        w.extend_from_slice(&cpu.misc);
        w.extend_from_slice(&[cpu.cpenable, cpu.acclo, cpu.acchi]);
        w.extend_from_slice(&cpu.mr);
        w.extend_from_slice(&[cpu.threadptr, cpu.fcr, cpu.fsr]);
        w.extend_from_slice(&cpu.fr);
        w.push(cpu.halted as u32);
        w.push(cpu.irq_check as u32);

        HookState {
            core: cpu.core_id as u8,
            words: w.try_into().unwrap(),
        }
    }

    /// The words where `cpu` differs from this state, as text.
    pub fn diff(&self, cpu: &crate::cpu::Cpu) -> Option<String> {
        let ours = HookState::of(cpu);
        let names = hook_state_names();
        let differences: Vec<String> = (0..HOOK_STATE_WORDS)
            .filter(|&i| ours.words[i] != self.words[i])
            .map(|i| {
                format!(
                    "{}: reflexe {:#010x} flexe {:#010x}",
                    names[i], ours.words[i], self.words[i]
                )
            })
            .collect();
        (!differences.is_empty()).then(|| differences.join("; "))
    }

    /// Load the state into `cpu`.
    pub fn apply(&self, cpu: &mut crate::cpu::Cpu) {
        let mut w = self.words.iter().copied();
        let mut next = || w.next().unwrap();

        for r in &mut cpu.ar {
            *r = next();
        }
        cpu.pc = next();
        cpu.ccount = next();
        cpu.windowbase = next();
        cpu.windowstart = next();
        cpu.ps = next();
        cpu.sar = next();
        cpu.lbeg = next();
        cpu.lend = next();
        cpu.lcount = next();
        cpu.intenable = next();
        cpu.br = next();
        cpu.vecbase = next();
        cpu.exccause = next();
        cpu.excvaddr = next();
        for r in &mut cpu.epc {
            *r = next();
        }
        for r in &mut cpu.eps {
            *r = next();
        }
        for r in &mut cpu.excsave {
            *r = next();
        }
        cpu.depc = next();
        for r in &mut cpu.ccompare {
            *r = next();
        }
        cpu.scompare1 = next();
        for r in &mut cpu.misc {
            *r = next();
        }
        cpu.cpenable = next();
        cpu.acclo = next();
        cpu.acchi = next();
        for r in &mut cpu.mr {
            *r = next();
        }
        cpu.threadptr = next();
        cpu.fcr = next();
        cpu.fsr = next();
        for r in &mut cpu.fr {
            *r = next();
        }
        cpu.halted = next() != 0;
        cpu.irq_check = next() != 0;
    }
}

pub struct TraceReader {
    input: BufReader<Box<dyn Read>>,
    child: Option<Child>,
    pub full: bool,
}

impl TraceReader {
    /// Open a trace; `.zst` files are decompressed with the `zstd` tool.
    pub fn open(path: &Path) -> Result<TraceReader, Error> {
        let (input, child): (Box<dyn Read>, Option<Child>) =
            if path.extension().is_some_and(|e| e == "zst") {
                let mut child = Command::new("zstd")
                    .arg("-dc")
                    .arg("--")
                    .arg(path)
                    .stdout(Stdio::piped())
                    .spawn()
                    .map_err(|e| Error::new(format!("zstd: {e}")))?;
                let stdout: ChildStdout = child.stdout.take().unwrap();
                (Box::new(stdout), Some(child))
            } else {
                let file =
                    File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
                (Box::new(file), None)
            };

        let mut reader = TraceReader {
            input: BufReader::with_capacity(1 << 20, input),
            child,
            full: false,
        };
        let mut magic = [0; 8];
        reader
            .input
            .read_exact(&mut magic)
            .map_err(|e| Error::new(format!("trace header: {e}")))?;
        if &magic != b"RFXTRACE" {
            return Err(Error::new("not a flexe-trace file"));
        }

        let version = reader.u32().map_err(|e| Error::new(e.to_string()))?;
        let flags = reader.u32().map_err(|e| Error::new(e.to_string()))?;
        if version != 6 {
            return Err(Error::new(format!(
                "trace version {version}; this reader needs version 6"
            )));
        }
        reader.full = flags & 1 != 0;
        Ok(reader)
    }

    fn u8(&mut self) -> io::Result<u8> {
        let mut b = [0; 1];
        self.input.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0; 4];
        self.input.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0; 8];
        self.input.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// The next record, or None at the end of the trace (a truncated final
    /// record also ends it).
    pub fn next_record(&mut self) -> Result<Option<Record>, Error> {
        let tag = match self.u8() {
            Ok(tag) => tag,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(Error::new(e.to_string())),
        };

        match self.record(tag) {
            Ok(record) => Ok(Some(record)),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(Error::new(e.to_string())),
        }
    }

    fn record(&mut self, tag: u8) -> io::Result<Record> {
        Ok(match tag {
            0x01 | 0x07 => {
                let core = self.u8()?;
                let pc = self.u32()?;
                let ccount = self.u32()?;
                let hash = if tag == 0x01 { Some(self.u64()?) } else { None };
                Record::InsnHash {
                    core,
                    pc,
                    ccount,
                    hash,
                }
            }
            0x11 => {
                let core = self.u8()?;
                let mut words = [0; STATE_WORDS];
                for w in &mut words {
                    *w = self.u32()?;
                }
                Record::Insn(State { core, words })
            }
            0x02 => Record::MmioRead {
                who: self.u8()?,
                addr: self.u32()?,
                value: self.u32()?,
            },
            0x03 => Record::MmioWrite {
                who: self.u8()?,
                addr: self.u32()?,
                value: self.u32()?,
                mask: self.u32()?,
            },
            0x04 => Record::Hook {
                core: self.u8()?,
                pc: self.u32()?,
                result: self.u32()? as i32,
                span_room: self.u32()?,
            },
            0x05 => Record::Batch {
                kind: self.u8()?,
                cycles: [self.u64()?, self.u64()?],
                ccount: [self.u32()?, self.u32()?],
                lact: [self.u64()?, self.u64()?],
            },
            0x06 => {
                let uart = self.u8()?;
                let len = self.u8()? as usize;
                let mut bytes = vec![0; len];
                self.input.read_exact(&mut bytes)?;
                Record::Inject { uart, bytes }
            }
            0x08 => Record::Irq {
                core: self.u8()?,
                interrupt: self.u32()?,
            },
            0x09 => Record::RamWrite {
                addr: self.u32()?,
                value: self.u32()?,
            },
            0x0A => {
                let core = self.u8()?;
                let mut words = [0; HOOK_STATE_WORDS];
                for w in &mut words {
                    *w = self.u32()?;
                }
                Record::HookState(Box::new(HookState { core, words }))
            }
            0x0B => Record::GpioInput {
                pin: self.u8()?,
                level: self.u8()? != 0,
            },
            0x0C => Record::UlpWake,
            0x0D => Record::Key {
                code: self.u8()? as u16 | (self.u8()? as u16) << 8,
                down: self.u8()? != 0,
            },
            0x0E => Record::Mouse {
                dx: self.u32()? as i32,
                dy: self.u32()? as i32,
                dz: self.u32()? as i32,
                buttons: self.u8()?,
            },
            0x0F => Record::MouseOn,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown trace tag {tag:#04x}"),
                ));
            }
        })
    }
}

impl Drop for TraceReader {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
