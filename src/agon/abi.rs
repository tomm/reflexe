//! Fab's native VDP ABI, as `flexe-vdp.so` exports it, so the reflexe
//! library can stand in for it in the host emulator (flexe-agon-emulator).
//! A client of the Rust API ([`super::connector`]) that keeps the
//! adapter's (`adapter/flexe_vdp.c`) behaviour and configuration, its
//! environment variables:
//!   AGON_FLEXE_FIRMWARE    the firmware image (an absolute .bin path)
//!   AGON_FLEXE_ELF         its ELF: stop on reaching a panic handler
//!   AGON_FLEXE_ENGINE      jit (default) or interp; REFLEXE_JIT_* tune
//!                          the JIT
//!   AGON_FLEXE_ARTIFACTS   where to write the artifacts at the end
//!   AGON_FLEXE_SECONDS     shut down after this much emulated time
//!   AGON_FLEXE_DONE        <byte>:<seconds>: shut down that long after the
//!                          VDP answers general poll <byte>
//!   AGON_FLEXE_KEYS        a key script
//!   AGON_FLEXE_MOUSE       a mouse script, or "connected"
//!   AGON_FLEXE_PS2_RISE_US the PS/2 lines' rise time
//!
//! The host calls `vdp_setup` and then `vdp_loop` on its VDP thread; the
//! rest come from any thread.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use super::connector::{
    self, DbgSerialOut, Engine, Frame, KeyEvent, MouseReport, Reflexe, ReflexeConfig,
    ReflexeConnector, Status, StopReason,
};
use super::{ps2, vdp};
use crate::jit::JitConfig;

/// The running VDP and its connector, between `vdp_setup` and the end of
/// `vdp_loop`.
struct Running {
    vdp: Reflexe,
    conn: ReflexeConnector,
    /// The last frame, for `copyVgaFramebuffer`.
    frame: Option<Frame>,
}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);
/// The status when the run ended.
static LAST: Mutex<Status> = Mutex::new(Status {
    cycles: 0,
    retired: 0,
    frames: 0,
    failed: false,
    finished: false,
});
static FAILED: AtomicBool = AtomicBool::new(false);
static STOPPING: AtomicBool = AtomicBool::new(false);
static DEBUG: AtomicBool = AtomicBool::new(false);
static MOUSE: AtomicBool = AtomicBool::new(false);
static MODE: AtomicU32 = AtomicU32::new(u32::MAX);

/// The largest frame `copyVgaFramebuffer` writes: 1024x768 RGB.
const MAX_FRAME: usize = 1024 * 768 * 3;

#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn getpid() -> i32;
}

/// The host's shutdown, as on SIGTERM: its handler then calls
/// `vdp_shutdown`.
fn shut_down_host() {
    #[cfg(unix)]
    // SAFETY: plain libc calls on this process.
    unsafe {
        kill(getpid(), SIGTERM);
    }
}

fn fail(message: &str) {
    eprintln!("[reflexe-vdp] {message}");
    FAILED.store(true, Ordering::Relaxed);
    STOPPING.store(true, Ordering::Relaxed);
}

fn with<T>(f: impl FnOnce(&mut Running) -> T) -> Option<T> {
    RUNNING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .map(f)
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn usage_error(message: &str) -> ! {
    eprintln!("[reflexe-vdp] {message}");
    std::process::exit(2);
}

fn read_text(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| usage_error(&format!("{path}: {e}")))
}

fn emulated(cycles: u64) -> Duration {
    Duration::from_secs_f64(cycles as f64 / vdp::CPU_HZ as f64)
}

/// The adapter's environment as a [`ReflexeConfig`].
fn config() -> ReflexeConfig {
    let image = env("AGON_FLEXE_FIRMWARE").filter(|p| Path::new(p).is_absolute());
    let Some(image) = image else {
        usage_error("AGON_FLEXE_FIRMWARE must name an absolute .bin path");
    };
    let mut c = ReflexeConfig::new(image);
    c.engine = match env("AGON_FLEXE_ENGINE").as_deref() {
        None | Some("jit") => Engine::Jit(JitConfig::from_env()),
        Some("interp") => Engine::Interpreter,
        Some(_) => usage_error("invalid AGON_FLEXE_ENGINE"),
    };
    c.dbg_serial_out = if DEBUG.load(Ordering::Relaxed) {
        DbgSerialOut::Stderr
    } else {
        DbgSerialOut::Discard
    };
    let mode = MODE.load(Ordering::Relaxed);
    c.startup_mode = (mode != u32::MAX).then_some(mode as u8);
    c.elf = env("AGON_FLEXE_ELF").map(PathBuf::from);
    c.artifacts = env("AGON_FLEXE_ARTIFACTS").map(PathBuf::from);
    if let Some(rise) = env("AGON_FLEXE_PS2_RISE_US") {
        c.ps2_rise_us = ps2::parse_rise_us(&rise);
    }
    // The console-mode hack (ReflexeConfig::serial_console): opt in only.
    c.serial_console = env("AGON_FLEXE_SERIAL_CONSOLE").is_some_and(|v| v != "0");

    let s = &mut c.script;
    if let Some(t) = env("AGON_FLEXE_SECONDS") {
        let cycles = vdp::seconds(&t)
            .filter(|&c| c > 0)
            .unwrap_or_else(|| usage_error("invalid AGON_FLEXE_SECONDS"));
        s.stop_after = Some(emulated(cycles));
    }
    if let Some(d) = env("AGON_FLEXE_DONE") {
        let (byte, settle) = vdp::parse_done(&d)
            .unwrap_or_else(|| usage_error("invalid AGON_FLEXE_DONE (want <byte>:<seconds>)"));
        s.done = Some((byte, emulated(settle)));
    }
    if let Some(path) = env("AGON_FLEXE_KEYS") {
        s.keys = vdp::parse_keys(&read_text(&path)).unwrap_or_else(|e| usage_error(&e.to_string()));
    }
    c.mouse = false;
    if let Some(m) = env("AGON_FLEXE_MOUSE") {
        c.mouse = true;
        if m != "connected" {
            s.mouse =
                vdp::parse_mouse(&read_text(&m)).unwrap_or_else(|e| usage_error(&e.to_string()));
        }
    }
    MOUSE.store(c.mouse, Ordering::Relaxed);
    c
}

#[unsafe(no_mangle)]
pub extern "C" fn vdp_setup() {
    let config = config();
    if DEBUG.load(Ordering::Relaxed) {
        eprintln!(
            "[reflexe-vdp] firmware={} engine={:?}",
            config.firmware.display(),
            config.engine
        );
    }
    match connector::start(config) {
        Ok((vdp, conn)) => {
            *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Running {
                vdp,
                conn,
                frame: None,
            })
        }
        Err(e) => fail(&e.to_string()),
    }
}

/// Wait while the VDP runs; once it stops, or the host asks it to, end it.
#[unsafe(no_mangle)]
pub extern "C" fn vdp_loop() {
    loop {
        let done = with(|r| {
            *LAST.lock().unwrap_or_else(|e| e.into_inner()) = r.vdp.status();
            r.vdp.is_finished() || STOPPING.load(Ordering::Relaxed)
        });
        match done {
            None => {
                fail("VDP loop entered before setup");
                return;
            }
            Some(true) => break,
            Some(false) => std::thread::sleep(Duration::from_millis(5)),
        }
    }

    let Some(running) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    running.vdp.stop();
    let vdp = running.vdp;
    let status = vdp.status();
    let result = vdp.join();
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Status {
        finished: true,
        ..status
    };
    match result {
        Ok(StopReason::Time | StopReason::Done) => shut_down_host(),
        Ok(_) => {}
        Err(e) => fail(&format!("ESP32 stopped or faulted: {e}")),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn vdp_shutdown() {
    STOPPING.store(true, Ordering::Relaxed);
}

/// Reset the ESP32, as its EN pin would (not in Fab's ABI: a host looks
/// it up as optional).
#[unsafe(no_mangle)]
pub extern "C" fn vdp_reset() {
    with(|r| r.conn.reset());
}

#[unsafe(no_mangle)]
pub extern "C" fn z80_uart0_is_cts() -> bool {
    with(|r| r.conn.cts()).unwrap_or(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn z80_send_to_vdp(byte: u8) {
    with(|r| r.conn.vdp_serial_tx.send(byte));
}

/// # Safety
/// `byte` must be valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn z80_recv_from_vdp(byte: *mut u8) -> bool {
    match with(|r| r.conn.vdp_serial_rx.try_recv().ok()).flatten() {
        Some(b) => {
            // SAFETY: the caller's.
            unsafe { *byte = b };
            true
        }
        None => false,
    }
}

/// # Safety
/// Each pointer must be valid for a write; `buffer` for 1024x768 RGB.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copyVgaFramebuffer(
    width: *mut u32,
    height: *mut u32,
    buffer: *mut u8,
    rate: *mut f32,
) {
    // SAFETY: the caller's.
    let out = unsafe { std::slice::from_raw_parts_mut(buffer, MAX_FRAME) };
    let (w, h, r) = with(|r| {
        if let Some(f) = r.conn.frame_rx.try_iter().last() {
            r.frame = Some(f);
        }
        match &r.frame {
            Some(f) => {
                out[..f.rgb888.len()].copy_from_slice(&f.rgb888);
                (
                    f.width as u32,
                    f.height as u32,
                    (1e6 / f.frame_period_us) as f32,
                )
            }
            None => (640, 480, 60.0),
        }
    })
    .unwrap_or((640, 480, 60.0));
    // SAFETY: the caller's.
    unsafe {
        *width = w;
        *height = h;
        *rate = r;
    }
}

/// The firmware has real VSync interrupts from its I2S model: the host's
/// presentation must not add another.
#[unsafe(no_mangle)]
pub extern "C" fn signal_vblank() {}

#[unsafe(no_mangle)]
pub extern "C" fn set_startup_screen_mode(mode: u32) {
    MODE.store(mode, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn setVdpDebugLogging(enabled: bool) {
    DEBUG.store(enabled, Ordering::Relaxed);
}

/// # Safety
/// `buffer` must be valid for `length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn getAudioSamples(buffer: *mut u8, length: u32) {
    // SAFETY: the caller's.
    let out = unsafe { std::slice::from_raw_parts_mut(buffer, length as usize) };
    if with(|r| r.conn.audio.read_into(out)).is_none() {
        out.fill(connector::SILENCE);
    }
}

/// A byte for the ESP32's UART0.
#[unsafe(no_mangle)]
pub extern "C" fn flexe_inject_ascii(byte: u8) {
    with(|r| r.conn.dbg_serial_tx.send(byte));
}

#[unsafe(no_mangle)]
pub extern "C" fn sendPS2KbEventToFabgl(code: u16, down: u8) {
    with(|r| {
        r.conn.key_tx.send(KeyEvent {
            scancode: code,
            down: down != 0,
        })
    });
}

/// Fab's on-screen keyboard's virtual keys are not guessed at: host keys
/// arrive as PS/2 codes.
#[unsafe(no_mangle)]
pub extern "C" fn sendVKeyEventToFabgl(_key: u32, _down: u8) {}

/// Fab's mouse packet: buttons and sign bits, X, Y (up) and wheel. Only
/// reaches the firmware when AGON_FLEXE_MOUSE connects a mouse.
///
/// # Safety
/// `packet` must be valid for 4 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sendHostMouseEventToFabgl(packet: *const u8) {
    if !MOUSE.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: the caller's.
    let p = unsafe { std::slice::from_raw_parts(packet, 4) };
    let signed = |v: u8, sign: u8| {
        if p[0] & sign != 0 {
            v as i16 - 256
        } else {
            v as i16
        }
    };
    let report = MouseReport {
        dx: signed(p[1], 0x10),
        dy: signed(p[2], 0x20),
        dz: p[3] as i8,
        buttons: p[0] & 7,
    };
    with(|r| r.conn.mouse_tx.send(report));
}

fn status() -> Status {
    with(|r| r.vdp.status()).unwrap_or_else(|| *LAST.lock().unwrap_or_else(|e| e.into_inner()))
}

#[unsafe(no_mangle)]
pub extern "C" fn dump_vdp_mem_stats() {
    let s = status();
    eprintln!(
        "[reflexe-vdp] cycles={} retired={} frames={} failed={}",
        s.cycles,
        s.retired,
        s.frames,
        flexe_vdp_failed() as u8
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn flexe_vdp_frames() -> u64 {
    status().frames
}

#[unsafe(no_mangle)]
pub extern "C" fn flexe_vdp_cycles() -> u64 {
    status().cycles
}

#[unsafe(no_mangle)]
pub extern "C" fn flexe_vdp_failed() -> bool {
    FAILED.load(Ordering::Relaxed) || status().failed
}

/// reflexe watches code pages, not ISYNC: none counted.
#[unsafe(no_mangle)]
pub extern "C" fn flexe_vdp_instruction_syncs() -> u64 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn flexe_vdp_code_invalidations() -> u64 {
    0
}
