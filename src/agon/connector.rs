//! The Rust API for a host emulator: [`start`] runs the VDP firmware on its
//! own thread and returns a [`Reflexe`] handle and a [`ReflexeConnector`],
//! what the VDP's hardware is wired to. The connector follows rusty-vdp's
//! `HostHALConnector` where the hardware allows:
//!
//! - VDPSerial is a pair of channels, with [`ReflexeConnector::cts`] for
//!   the flow control the real link has.
//! - Video is a stream of complete RGB888 [`Frame`]s, decoded from the
//!   firmware's own VGA signal.
//! - The keyboard and mouse are emulated PS/2 devices: they take
//!   [`KeyEvent`]s and [`MouseReport`]s and report what the firmware asks
//!   of them ([`KeyboardState`], [`MouseCommand`]).
//! - Audio is the firmware's I2S output, read a buffer at a time
//!   ([`ReflexeAudio`]).
//! - DBGSerial is the ESP32's UART0.
//!
//! Where it differs from rusty-vdp:
//! - The ESP32 runs no faster than real time (unless
//!   [`ReflexeConfig::realtime`] is off), so it can fall behind MOS: an
//!   eZ80 emulator that models flow control waits while
//!   [`ReflexeConnector::cts`] is false. One that does not may send at
//!   will; bytes queue, none are lost.
//! - The emulated keyboard repeats held keys itself, at the rate the
//!   firmware set: send one down and one up per key press. Repeated downs
//!   are ignored. [`ReflexeConnector::keyboard_rx`] reports that rate and
//!   the LEDs for information.
//! - Audio is produced in emulated time, not when read: reading drives
//!   nothing, and samples not read in time are dropped, oldest first.

use crossbeam_channel::{Receiver, SendError, Sender, TrySendError};
use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::ps2::{self, Notice};
use super::vdp::{self, Options, TimedKey, TimedMouse, Vdp};
use crate::jit::JitConfig;
use crate::{Config, Error};

/// UART2's receive FIFO: MOS may send while it and the queue hold less.
const UART_FIFO: usize = 128;
/// Audio not yet read: the adapter's ring, 4 s at 16384 Hz.
const AUDIO_CAPACITY: usize = 65536;
/// Unsigned 8-bit audio's middle: silence.
pub const SILENCE: u8 = 127;
/// The firmware's sample rate until it reports one.
pub const DEFAULT_SAMPLE_RATE: u32 = 16384;
/// Complete frames waiting unreceived before new ones are dropped.
const FRAMES_WAITING: usize = 2;

// ===== Events, as rusty-vdp's =====

/// A key going down or up: a PS/2 set 2 make code, `0xE0xx` for extended
/// keys. Pause, which has no make code, is [`KeyEvent::PAUSE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyEvent {
    pub scancode: u16,
    pub down: bool,
}

impl KeyEvent {
    /// Pause (as fab-agon-emulator).
    pub const PAUSE: u16 = 0x62;

    pub const fn down(scancode: u16) -> Self {
        Self {
            scancode,
            down: true,
        }
    }

    pub const fn up(scancode: u16) -> Self {
        Self {
            scancode,
            down: false,
        }
    }
}

/// Keyboard lock LEDs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Leds {
    pub num: bool,
    pub caps: bool,
    pub scroll: bool,
}

impl Leds {
    /// As MOS packs them (`VDU 23, 0, &88` and its reply): bit 0 scroll,
    /// bit 1 caps, bit 2 num lock.
    pub fn from_agon_bits(b: u8) -> Self {
        Self {
            scroll: b & 1 != 0,
            caps: b & 2 != 0,
            num: b & 4 != 0,
        }
    }

    pub fn agon_bits(self) -> u8 {
        u8::from(self.scroll) | u8::from(self.caps) << 1 | u8::from(self.num) << 2
    }

    /// The argument of the PS/2 "set LEDs" command (`ED`): bit 0 scroll,
    /// bit 1 num, bit 2 caps lock.
    pub fn from_ps2_bits(b: u8) -> Self {
        Self {
            scroll: b & 1 != 0,
            num: b & 2 != 0,
            caps: b & 4 != 0,
        }
    }

    pub fn ps2_bits(self) -> u8 {
        u8::from(self.scroll) | u8::from(self.num) << 1 | u8::from(self.caps) << 2
    }
}

/// What the keyboard itself is doing, as the firmware set it: typematic
/// repeat and LEDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyboardState {
    /// Delay before a held key repeats, in ms.
    pub delay_ms: u16,
    /// Time between repeats, in ms.
    pub rate_ms: u16,
    pub leds: Leds,
}

impl Default for KeyboardState {
    /// A PS/2 keyboard's power-on defaults (as agon-vdp's).
    fn default() -> Self {
        Self {
            delay_ms: 500,
            rate_ms: 100,
            leds: Leds::default(),
        }
    }
}

/// Movement since the last report, as the mouse counts it (Y up, as PS/2),
/// the wheel, and the buttons: bit 0 left, 1 right, 2 middle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseReport {
    pub dx: i16,
    pub dy: i16,
    pub dz: i8,
    pub buttons: u8,
}

/// What the firmware asked of the mouse (all of which it does).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseCommand {
    /// Start reporting movement.
    Enable,
    /// Stop reporting movement.
    Disable,
    /// Reset, as at power on: reporting is off until enabled.
    Reset,
    /// Samples a second.
    SampleRate(u8),
    /// 0-3: 1, 2, 4 or 8 counts per mm.
    Resolution(u8),
    /// 1 for 1:1, 2 for 2:1.
    Scaling(u8),
}

/// A complete frame as scanned out: `width` x `height` pixels, row-major,
/// 3 bytes (R, G, B) per pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub width: u16,
    pub height: u16,
    /// The mode's refresh period, from its modeline and the firmware's
    /// pixel clock, in microseconds (about 16683 for 640x480@60Hz).
    pub frame_period_us: f64,
    pub rgb888: Vec<u8>,
}

impl Frame {
    /// The `[r, g, b]` of pixel `(x, y)`.
    pub fn pixel(&self, x: u16, y: u16) -> [u8; 3] {
        let i = (usize::from(y) * usize::from(self.width) + usize::from(x)) * 3;
        [self.rgb888[i], self.rgb888[i + 1], self.rgb888[i + 2]]
    }
}

// ===== Audio =====

/// The connector's end of the firmware's audio output (I2S0).
///
/// Samples are unsigned 8-bit mono, [`SILENCE`] = 127, at
/// [`ReflexeAudio::sample_rate`]. The firmware produces them in emulated
/// time; whoever plays them reads them as it needs them, getting silence
/// when none are waiting. Unread samples beyond about 4 s are dropped,
/// oldest first.
#[derive(Clone, Debug)]
pub struct ReflexeAudio {
    samples: Arc<Mutex<VecDeque<u8>>>,
    rate: Arc<AtomicU32>,
}

impl Default for ReflexeAudio {
    fn default() -> Self {
        Self {
            samples: Arc::default(),
            rate: Arc::new(AtomicU32::new(DEFAULT_SAMPLE_RATE)),
        }
    }
}

impl ReflexeAudio {
    /// Fill `buf` with the next `buf.len()` samples, silence where there
    /// are none.
    pub fn read_into(&self, buf: &mut [u8]) {
        let mut samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        for b in buf {
            *b = samples.pop_front().unwrap_or(SILENCE);
        }
    }

    /// The next `len` samples.
    pub fn read(&self, len: usize) -> Vec<u8> {
        let mut buf = vec![SILENCE; len];
        self.read_into(&mut buf);
        buf
    }

    /// The rate of the samples, in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.rate.load(Ordering::Relaxed)
    }

    /// Samples waiting to be read.
    pub fn available(&self) -> usize {
        self.samples.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn push(&self, rate: u32, high_bytes: impl Iterator<Item = u8>) {
        self.rate.store(rate, Ordering::Relaxed);
        let mut samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        for s in high_bytes {
            if samples.len() == AUDIO_CAPACITY {
                samples.pop_front();
            }
            samples.push_back(s);
        }
    }
}

// ===== Configuration =====

/// How the ESP32's code runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Engine {
    Jit(JitConfig),
    Interpreter,
}

impl Default for Engine {
    fn default() -> Self {
        Engine::Jit(JitConfig::default())
    }
}

/// Where the ESP32's debug console (DBGSerial, UART0) output goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DbgSerialOut {
    #[default]
    Stdout,
    Stderr,
    /// To [`ReflexeConnector::dbg_serial_rx`].
    Connector,
    Discard,
}

/// Input and stop conditions timed by the emulated clock, so runs repeat
/// exactly: for tests and scripted runs. Empty by default.
#[derive(Clone, Debug, Default)]
pub struct Script {
    /// Keys, by emulated ms.
    pub keys: Vec<TimedKey>,
    /// Mouse events, by emulated ms (with [`ReflexeConfig::mouse`]).
    pub mouse: Vec<TimedMouse>,
    /// Bytes for VDPSerial, admitted as MOS's would be, alongside the
    /// connector's.
    pub vdp_serial: Vec<u8>,
    /// Stop after this much emulated time.
    pub stop_after: Option<Duration>,
    /// Stop after this many complete frames.
    pub stop_frames: Option<u64>,
    /// Stop this much emulated time after the firmware answers a general
    /// poll (`VDU 23, 0, &80, byte`) with this byte.
    pub done: Option<(u8, Duration)>,
}

/// What [`start`] runs.
#[derive(Clone, Debug)]
pub struct ReflexeConfig {
    /// The VDP firmware image (`firmware.bin`).
    pub firmware: PathBuf,
    pub engine: Engine,
    /// Hold the ESP32 to real time, as the hardware runs; off, it runs as
    /// fast as it can.
    pub realtime: bool,
    /// A mouse on the mouse port.
    pub mouse: bool,
    /// The screen mode to select once MOS's bytes are admitted.
    pub startup_mode: Option<u8>,
    pub dbg_serial_out: DbgSerialOut,
    /// The firmware's ELF: stop with an error on reaching a panic handler.
    pub elf: Option<PathBuf>,
    /// How long a released PS/2 line takes to read high.
    pub ps2_rise_us: u64,
    /// A hack, as in flexe's adapter: send the VDP a command packet
    /// (VDU 23,0,&FE,1) enabling its 'console mode' before MOS's bytes, so
    /// the firmware echoes all VDU output to DBGSerial. MOS never sends it,
    /// so leave this off to behave as hardware does
    /// ([`crate::agon::vdp::Options::serial_console`]).
    pub serial_console: bool,
    /// CTS as flexe's adapter has it: false only once UART2's FIFO would be
    /// full. Off, CTS follows the RTS threshold the firmware set, as the
    /// VDP's RTS pin does on hardware (64 bytes for the Platform VDP), or
    /// the full FIFO if it set none.
    pub flexe_cts: bool,
    pub script: Script,
    /// Write the adapter's artifacts here when the run ends (`stats.json`,
    /// `final.ppm`, ...). The output is kept in memory until then.
    pub artifacts: Option<PathBuf>,
}

impl ReflexeConfig {
    /// The defaults for `firmware`: the JIT, real time, a mouse.
    pub fn new(firmware: impl Into<PathBuf>) -> Self {
        Self::new_with_engine(firmware, Engine::default())
    }
    /// The defaults for `firmware`: the JIT, real time, a mouse.
    pub fn new_with_engine(firmware: impl Into<PathBuf>, engine: Engine) -> Self {
        Self {
            firmware: firmware.into(),
            engine,
            realtime: true,
            mouse: true,
            startup_mode: None,
            dbg_serial_out: DbgSerialOut::default(),
            elf: None,
            ps2_rise_us: ps2::RISE_US,
            serial_console: false,
            flexe_cts: false,
            script: Script::default(),
            artifacts: None,
        }
    }
}

// ===== The handle =====

/// Why a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// [`Reflexe::stop`], or the handle was dropped.
    Stopped,
    /// [`Script::stop_after`].
    Time,
    /// [`Script::stop_frames`].
    Frames,
    /// [`Script::done`].
    Done,
}

impl StopReason {
    /// As the adapter's `stats.json` names it.
    pub fn name(self) -> &'static str {
        match self {
            StopReason::Stopped => "signal",
            StopReason::Time => "seconds",
            StopReason::Frames => "frames",
            StopReason::Done => "done",
        }
    }
}

/// Counters from the running VDP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Status {
    /// The PRO CPU's cycles (240 MHz).
    pub cycles: u64,
    /// Instructions both cores have retired.
    pub retired: u64,
    /// Complete frames.
    pub frames: u64,
    /// The run ended in an error.
    pub failed: bool,
    pub finished: bool,
}

/// State the VDP thread shares with the connector and the handle.
#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    /// The host asked for a hard reset ([`ReflexeConnector::reset`]).
    reset: AtomicBool,
    /// MOS's bytes are being admitted.
    ready: AtomicBool,
    /// VDPSerial bytes sent and not yet taken by the VDP.
    serial_queued: AtomicUsize,
    /// UART2's receive FIFO, as the VDP last saw it.
    uart_pending: AtomicUsize,
    /// CTS holds while the FIFO and the queue hold fewer bytes than this.
    cts_limit: AtomicUsize,
    cycles: AtomicU64,
    retired: AtomicU64,
    frames: AtomicU64,
    failed: AtomicBool,
    finished: AtomicBool,
}

impl Shared {
    fn cts(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
            && !self.failed.load(Ordering::Relaxed)
            && self.serial_queued.load(Ordering::Relaxed)
                + self.uart_pending.load(Ordering::Relaxed)
                < self.cts_limit.load(Ordering::Relaxed)
    }
}

/// A running VDP. Dropping it stops the VDP and waits for its thread.
pub struct Reflexe {
    thread: Option<JoinHandle<Result<StopReason, Error>>>,
    shared: Arc<Shared>,
}

impl Reflexe {
    /// Ask the VDP to stop; [`Reflexe::join`] waits for it.
    pub fn stop(&self) {
        self.shared.stop.store(true, Ordering::Relaxed);
    }

    /// Whether the VDP's thread has ended.
    pub fn is_finished(&self) -> bool {
        self.shared.finished.load(Ordering::Acquire)
    }

    pub fn status(&self) -> Status {
        let s = &self.shared;
        Status {
            cycles: s.cycles.load(Ordering::Relaxed),
            retired: s.retired.load(Ordering::Relaxed),
            frames: s.frames.load(Ordering::Relaxed),
            failed: s.failed.load(Ordering::Relaxed),
            finished: s.finished.load(Ordering::Acquire),
        }
    }

    /// Wait for the run to end (it ends by itself only on a [`Script`]
    /// stop condition or an error).
    pub fn join(mut self) -> Result<StopReason, Error> {
        self.wait()
    }

    fn wait(&mut self) -> Result<StopReason, Error> {
        match self.thread.take() {
            Some(t) => t
                .join()
                .unwrap_or_else(|_| Err(Error::new("the VDP thread panicked"))),
            None => Err(Error::new("already joined")),
        }
    }
}

impl Drop for Reflexe {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.stop();
            let _ = self.wait();
        }
    }
}

// ===== The connector =====

/// VDPSerial's MOS → VDP end: a `Sender<u8>` that counts what is queued,
/// with the CTS line ([`SerialSender::cts`]).
#[derive(Clone)]
pub struct SerialSender {
    tx: Sender<u8>,
    shared: Arc<Shared>,
}

impl SerialSender {
    /// Queue a byte for the VDP. Fails only once the VDP has stopped.
    pub fn send(&self, byte: u8) -> Result<(), SendError<u8>> {
        self.shared.serial_queued.fetch_add(1, Ordering::Relaxed);
        self.tx.send(byte).inspect_err(|_| {
            self.shared.serial_queued.fetch_sub(1, Ordering::Relaxed);
        })
    }

    /// Clear to send, as [`ReflexeConnector::cts`]: for an eZ80 emulator
    /// that holds only this end of VDPSerial.
    pub fn cts(&self) -> bool {
        self.shared.cts()
    }
}

/// The host side of a running VDP: what its hardware is wired to.
///
/// Channels are named from the perspective of MOS (the eZ80 side). When
/// the VDP stops, its ends close: receivers report disconnection.
#[non_exhaustive]
pub struct ReflexeConnector {
    /// VDPSerial, MOS → VDP: bytes MOS sends to the VDP.
    pub vdp_serial_tx: SerialSender,
    /// VDPSerial, VDP → MOS: bytes the VDP sends to MOS.
    pub vdp_serial_rx: Receiver<u8>,
    /// Video output: one complete frame per refresh. Frames are dropped
    /// while two are waiting unreceived.
    pub frame_rx: Receiver<Frame>,
    /// Keyboard → VDP: keys going down and up, once each per press.
    pub key_tx: Sender<KeyEvent>,
    /// The typematic repeat and LEDs the firmware set on the keyboard.
    pub keyboard_rx: Receiver<KeyboardState>,
    /// Mouse → VDP: movement and buttons. Like a real PS/2 mouse, it only
    /// reports while the firmware has it enabled; reports are dropped
    /// meanwhile, and all of them without [`ReflexeConfig::mouse`].
    pub mouse_tx: Sender<MouseReport>,
    /// What the firmware asked of the mouse.
    pub mouse_rx: Receiver<MouseCommand>,
    /// Audio output.
    pub audio: ReflexeAudio,
    /// DBGSerial → VDP: bytes for the ESP32's UART0.
    pub dbg_serial_tx: Sender<u8>,
    /// DBGSerial's output, with [`DbgSerialOut::Connector`].
    pub dbg_serial_rx: Receiver<u8>,
    shared: Arc<Shared>,
}

impl ReflexeConnector {
    /// Clear to send: whether MOS may send another byte, as the VDP's CTS
    /// line says. False until the firmware is ready for MOS (about 1.26 s
    /// of emulated time after start, and again after a software reset),
    /// then while UART2's receive FIFO and
    /// the bytes queued for it hold more than the RTS threshold the
    /// firmware set (64 for the Platform VDP), or would hold 128 or more if
    /// it set none or with [`ReflexeConfig::flexe_cts`].
    pub fn cts(&self) -> bool {
        self.shared.cts()
    }

    /// Reset the ESP32, as its EN pin would: the firmware boots again from
    /// power-on, with RAM cleared. The emulated clock runs on, and the
    /// keyboard and mouse keep their state. It happens on the VDP thread
    /// between batches, soon after: CTS goes false until the firmware is
    /// ready for MOS again, and what MOS sent that the VDP had not yet
    /// taken is lost.
    pub fn reset(&self) {
        self.shared.reset.store(true, Ordering::Relaxed);
    }
}

/// The VDP's end of the connector, on the VDP thread.
pub struct Link {
    shared: Arc<Shared>,
    serial_in: Receiver<u8>,
    serial_out: Sender<u8>,
    frames: Sender<Frame>,
    keys: Receiver<KeyEvent>,
    keyboard: Sender<KeyboardState>,
    mouse_in: Receiver<MouseReport>,
    mouse_out: Sender<MouseCommand>,
    audio: ReflexeAudio,
    dbg_in: Receiver<u8>,
    dbg_out: DbgSerialOut,
    dbg_tx: Sender<u8>,
    startup_mode: Option<u8>,
    flexe_cts: bool,
}

impl Link {
    /// Once MOS's bytes are admitted: the screen mode to select first,
    /// once.
    pub(super) fn admit(&self) -> Option<u8> {
        let first = !self.shared.ready.swap(true, Ordering::Relaxed);
        if first { self.startup_mode } else { None }
    }

    /// The VDP has reset: until it admits MOS's bytes again, CTS is false
    /// (and the startup mode comes again).
    pub(super) fn unready(&self) {
        self.shared.ready.store(false, Ordering::Relaxed);
        self.shared.uart_pending.store(0, Ordering::Relaxed);
        self.shared.cts_limit.store(UART_FIFO, Ordering::Relaxed);
    }

    /// Drop what MOS and DBGSerial sent that the VDP has not taken.
    pub(super) fn discard_input(&self) {
        let lost = self.serial_in.try_iter().count();
        self.shared.serial_queued.fetch_sub(lost, Ordering::Relaxed);
        self.dbg_in.try_iter().for_each(drop);
    }

    /// Up to `max` of MOS's bytes, and up to `max_dbg` for UART0.
    pub(super) fn take_input(&self, max: usize, max_dbg: usize) -> (Vec<u8>, Vec<u8>) {
        let serial: Vec<u8> = self.serial_in.try_iter().take(max).collect();
        self.shared
            .serial_queued
            .fetch_sub(serial.len(), Ordering::Relaxed);
        (serial, self.dbg_in.try_iter().take(max_dbg).collect())
    }

    /// UART2's receive FIFO now holds `pending` bytes, and the firmware set
    /// its RTS threshold to `rts` (see
    /// [`crate::periph::Peripherals::uart_rx_flow_threshold`]).
    pub(super) fn set_uart(&self, pending: usize, rts: Option<usize>) {
        let limit = match rts {
            Some(threshold) if !self.flexe_cts => (threshold + 1).min(UART_FIFO),
            _ => UART_FIFO,
        };
        self.shared.cts_limit.store(limit, Ordering::Relaxed);
        self.shared.uart_pending.store(pending, Ordering::Relaxed);
    }

    pub(super) fn take_events(&self) -> (Vec<KeyEvent>, Vec<MouseReport>) {
        (
            self.keys.try_iter().collect(),
            self.mouse_in.try_iter().collect(),
        )
    }

    pub(super) fn notices(&self, notices: &mut Vec<Notice>) {
        for n in notices.drain(..) {
            // Nobody listening is no fault.
            let _ = match n {
                Notice::Keyboard(k) => self.keyboard.send(k).map_err(|_| ()),
                Notice::Mouse(m) => self.mouse_out.send(m).map_err(|_| ()),
            };
        }
    }

    pub(super) fn serial_byte(&self, byte: u8) {
        let _ = self.serial_out.send(byte);
    }

    pub(super) fn dbg_byte(&self, byte: u8) {
        match self.dbg_out {
            DbgSerialOut::Stdout => {
                let _ = std::io::stdout().write_all(&[byte]);
            }
            DbgSerialOut::Stderr => {
                let _ = std::io::stderr().write_all(&[byte]);
            }
            DbgSerialOut::Connector => {
                let _ = self.dbg_tx.send(byte);
            }
            DbgSerialOut::Discard => {}
        }
    }

    pub(super) fn frame(&self, frame: Frame) {
        self.shared.frames.fetch_add(1, Ordering::Relaxed);
        match self.frames.try_send(frame) {
            Ok(()) | Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {}
        }
    }

    pub(super) fn audio(&self, rate: u32, high_bytes: impl Iterator<Item = u8>) {
        self.audio.push(rate, high_bytes);
    }

    pub(super) fn progress(&self, cycles: u64, retired: u64) {
        self.shared.cycles.store(cycles, Ordering::Relaxed);
        self.shared.retired.store(retired, Ordering::Relaxed);
    }
}

/// Both ends, and the state they share.
fn wire(config: &ReflexeConfig) -> (Link, ReflexeConnector, Arc<Shared>) {
    let shared = Arc::new(Shared {
        cts_limit: AtomicUsize::new(UART_FIFO),
        ..Shared::default()
    });
    let (serial_tx, serial_in) = crossbeam_channel::unbounded();
    let (serial_out, serial_rx) = crossbeam_channel::unbounded();
    let (frames, frame_rx) = crossbeam_channel::bounded(FRAMES_WAITING);
    let (key_tx, keys) = crossbeam_channel::unbounded();
    let (keyboard, keyboard_rx) = crossbeam_channel::unbounded();
    let (mouse_tx, mouse_in) = crossbeam_channel::unbounded();
    let (mouse_out, mouse_rx) = crossbeam_channel::unbounded();
    let (dbg_serial_tx, dbg_in) = crossbeam_channel::unbounded();
    let (dbg_tx, dbg_serial_rx) = crossbeam_channel::unbounded();
    let audio = ReflexeAudio::default();

    let link = Link {
        shared: shared.clone(),
        serial_in,
        serial_out,
        frames,
        keys,
        keyboard,
        mouse_in,
        mouse_out,
        audio: audio.clone(),
        dbg_in,
        dbg_out: config.dbg_serial_out,
        dbg_tx,
        startup_mode: config.startup_mode,
        flexe_cts: config.flexe_cts,
    };
    let connector = ReflexeConnector {
        vdp_serial_tx: SerialSender {
            tx: serial_tx,
            shared: shared.clone(),
        },
        vdp_serial_rx: serial_rx,
        frame_rx,
        key_tx,
        keyboard_rx,
        mouse_tx,
        mouse_rx,
        audio,
        dbg_serial_tx,
        dbg_serial_rx,
        shared: shared.clone(),
    };
    (link, connector, shared)
}

fn cycles(d: Duration) -> u64 {
    (d.as_secs_f64() * vdp::CPU_HZ as f64) as u64
}

/// Load the firmware and set the VDP up, on its thread.
fn build(config: &ReflexeConfig, link: Link) -> Result<Vdp, Error> {
    let firmware = config
        .firmware
        .to_str()
        .ok_or_else(|| Error::new("firmware path is not UTF-8"))?;
    let s = &config.script;
    let options = Options {
        stop_cycles: s.stop_after.map_or(0, cycles),
        stop_frames: s.stop_frames.unwrap_or(0),
        done: s.done.map(|(b, d)| (b, cycles(d))),
        uart2_in: s.vdp_serial.clone(),
        keys: s.keys.clone(),
        mouse: config.mouse.then(|| s.mouse.clone()),
        link: Some(link),
        discard_output: config.artifacts.is_none(),
        ps2_rise_us: Some(config.ps2_rise_us),
        serial_console: config.serial_console,
        flexe_batches: false,
        flexe_regions: false,
    };
    let mut vdp = Vdp::new(&Config::from_file(firmware)?, options)?;
    if let Engine::Jit(jit) = &config.engine {
        vdp.session.enable_jit(jit)?;
    }
    if let Some(elf) = &config.elf {
        let bytes =
            std::fs::read(elf).map_err(|e| Error::new(format!("{}: {e}", elf.display())))?;
        vdp.break_on_panic(&bytes)?;
    }
    Ok(vdp)
}

/// Run until stopped, never ahead of real time if `realtime`.
fn run(vdp: &mut Vdp, shared: &Shared, realtime: bool) -> Result<StopReason, Error> {
    let start = Instant::now();
    while !shared.stop.load(Ordering::Relaxed) {
        if shared.reset.swap(false, Ordering::Relaxed) {
            vdp.hard_reset()?;
        }

        if let Some(reason) = vdp.run_batch()? {
            return Ok(match reason {
                "cycles" => StopReason::Time,
                "frames" => StopReason::Frames,
                _ => StopReason::Done,
            });
        }

        // ESP32 time: 240 MHz cycles as whole ns.
        let target = Duration::from_nanos(vdp.cycles() * 25 / 6);
        if realtime && target > start.elapsed() + Duration::from_millis(1) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(StopReason::Stopped)
}

/// Start the VDP firmware on its own thread. Returns once the firmware is
/// loaded, with the handle and the connector.
pub fn start(config: ReflexeConfig) -> Result<(Reflexe, ReflexeConnector), Error> {
    let (link, connector, shared) = wire(&config);
    let (ready_tx, ready_rx) = crossbeam_channel::bounded(1);
    let thread_shared = shared.clone();

    let thread = std::thread::Builder::new()
        .name("reflexe-vdp".into())
        .spawn(move || {
            let shared = thread_shared;
            let finish = |result: Result<StopReason, Error>| {
                if result.is_err() {
                    shared.failed.store(true, Ordering::Relaxed);
                }
                shared.ready.store(false, Ordering::Relaxed);
                shared.finished.store(true, Ordering::Release);
                result
            };
            let mut vdp = match build(&config, link) {
                Ok(vdp) => {
                    let _ = ready_tx.send(Ok(()));
                    vdp
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e.clone()));
                    return finish(Err(e));
                }
            };

            let mut result = run(&mut vdp, &shared, config.realtime);
            if let Some(dir) = &config.artifacts {
                let (stopped, failed) = match &result {
                    Ok(reason) => (reason.name(), false),
                    Err(_) => ("fault", true),
                };
                if let Err(e) = vdp.write_artifacts(dir, stopped, failed)
                    && result.is_ok()
                {
                    result = Err(e);
                }
            }
            finish(result)
        })
        .map_err(|e| Error::new(format!("cannot start the VDP thread: {e}")))?;

    let mut handle = Reflexe {
        thread: Some(thread),
        shared,
    };
    match ready_rx.recv() {
        Ok(Ok(())) => Ok((handle, connector)),
        Ok(Err(e)) => {
            let _ = handle.wait();
            Err(e)
        }
        Err(_) => Err(handle
            .wait()
            .err()
            .unwrap_or_else(|| Error::new("the VDP thread ended"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_reads_silence_when_empty_and_drops_the_oldest_when_full() {
        let audio = ReflexeAudio::default();
        assert_eq!(audio.sample_rate(), DEFAULT_SAMPLE_RATE);
        audio.push(8000, (0..AUDIO_CAPACITY + 2).map(|i| i as u8));
        assert_eq!(audio.sample_rate(), 8000);
        assert_eq!(audio.read(3), [2, 3, 4]);

        let audio = ReflexeAudio::default();
        audio.push(8000, [9].into_iter());
        assert_eq!(audio.read(3), [9, SILENCE, SILENCE]);
    }

    #[test]
    fn mos_may_send_while_the_fifo_and_queue_have_room() {
        let (link, conn, _) = wire(&ReflexeConfig::new("x.bin"));
        for b in 0..100 {
            conn.vdp_serial_tx.send(b).unwrap();
        }
        assert!(!conn.cts(), "clear to send before admission");
        assert_eq!(link.admit(), None);
        link.set_uart(27, None);
        assert!(conn.cts());
        link.set_uart(28, None);
        assert!(!conn.cts());

        let (serial, dbg) = link.take_input(60, 10);
        assert_eq!(serial, (0..60).collect::<Vec<u8>>());
        assert!(dbg.is_empty());
        link.set_uart(88, None);
        assert!(!conn.cts());
        link.set_uart(87, None);
        assert!(conn.cts());
    }

    #[test]
    fn cts_follows_the_firmware_rts_threshold() {
        let (link, conn, _) = wire(&ReflexeConfig::new("x.bin"));
        link.admit();
        for b in 0..10 {
            conn.vdp_serial_tx.send(b).unwrap();
        }

        // RTS goes high once the FIFO holds more than the threshold.
        link.set_uart(54, Some(64));
        assert!(conn.cts());
        link.set_uart(55, Some(64));
        assert!(!conn.cts());
        link.set_uart(55, None);
        assert!(conn.cts(), "the full FIFO without flow control");
        link.set_uart(120, Some(127));
        assert!(!conn.cts(), "never past the FIFO");

        let mut config = ReflexeConfig::new("x.bin");
        config.flexe_cts = true;
        let (link, conn, _) = wire(&config);
        link.admit();
        link.set_uart(100, Some(64));
        assert!(conn.cts(), "flexe's CTS ignores RTS");
    }

    #[test]
    fn the_startup_mode_comes_once() {
        let mut config = ReflexeConfig::new("x.bin");
        config.startup_mode = Some(3);
        let (link, _conn, _) = wire(&config);
        assert_eq!(link.admit(), Some(3));
        assert_eq!(link.admit(), None);
    }

    #[test]
    fn leds_convert_between_agon_and_ps2_bits() {
        for b in 0..8 {
            let leds = Leds::from_ps2_bits(b);
            assert_eq!(leds.ps2_bits(), b);
            assert_eq!(Leds::from_agon_bits(leds.agon_bits()), leds);
        }
        let caps = Leds {
            caps: true,
            ..Leds::default()
        };
        assert_eq!((caps.ps2_bits(), caps.agon_bits()), (4, 2));
    }
}
