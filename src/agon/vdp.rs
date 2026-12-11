//! The Agon VDP: the ESP32 running the VDP firmware, with the board around
//! it. A port of the adapter's `vdp_loop` (flexe-agon-emulator
//! `adapter/flexe_vdp.c`). MOS's UART2 bytes and the keyboard and mouse come
//! from scripts, as flexe-trace runs it, and from a host emulator through
//! a [`Link`] (see [`super::connector`], which runs it on its own thread).
//! This runs on the caller's thread, batch by batch, with no wall-clock
//! pacing: the headless harness and the trace checks use it directly.

use super::Board;
use super::connector::{Frame, Link};
use super::vga::Vga;
use crate::{Config, Error, Session};
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

/// Guest instructions per batch (the adapter's BATCH).
pub const BATCH: i32 = 10_000;
/// The ESP32 CPU clock the adapter's times assume.
pub const CPU_HZ: u64 = 240_000_000;
/// When the adapter enables the serial console (if
/// [`Options::serial_console`]), and when it then starts admitting MOS's
/// bytes.
const CONSOLE_AT: u64 = 300_000_000;
const ADMIT_AT: u64 = 302_400_000;
const CONSOLE_ENABLE: [u8; 4] = [23, 0, 254, 1];
const UART_FIFO: usize = 128;
const RTC_CNTL_INT_ST: u32 = 0x3FF4_8044;
const RTC_INT_ULP: u32 = 1 << 5;

/// A scripted key: emulated ms, PS/2 set-2 code (0xE0xx extended), down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedKey {
    pub ms: u64,
    pub code: u16,
    pub down: bool,
}

/// A scripted mouse event: emulated ms, movement (y up), wheel, buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedMouse {
    pub ms: u64,
    pub dx: i32,
    pub dy: i32,
    pub dz: i32,
    pub buttons: u32,
}

#[derive(Default)]
pub struct Options {
    /// Stop when the PRO CPU's cycle count reaches this (0: never).
    pub stop_cycles: u64,
    /// Stop after this many complete VGA frames (0: never).
    pub stop_frames: u64,
    /// Stop this many cycles after the VDP answers a general poll with this
    /// byte (VDU 23,0,&80,byte).
    pub done: Option<(u8, u64)>,
    /// The bytes MOS sends, admitted as UART2's FIFO has room.
    pub uart2_in: Vec<u8>,
    pub keys: Vec<TimedKey>,
    /// A mouse on the mouse port, with its script.
    pub mouse: Option<Vec<TimedMouse>>,
    /// A host emulator's input and output, besides the scripts.
    pub link: Option<Link>,
    /// Keep no copy of the output (UART bytes, audio) for artifacts: a live
    /// run that writes none.
    pub discard_output: bool,
    /// The PS/2 lines' rise time ([`super::ps2::RISE_US`] if none).
    pub ps2_rise_us: Option<u64>,
    /// A hack, copied from flexe's adapter: before admitting any of MOS's
    /// bytes, slip the VDP a command packet (VDU 23,0,&FE,1) that turns on
    /// its 'console mode', in which the firmware echoes every VDU byte to
    /// DBGSerial (UART0) and reads DBGSerial as keyboard input. MOS never
    /// sends this, so a real Agon boots with console mode off; it is here
    /// only so runs can be compared with flexe's, which always does it.
    pub serial_console: bool,
    /// End every batch where flexe does, even inside an interrupt handler,
    /// so runs can be compared with flexe's. Otherwise a core finishes its
    /// handler first (see [`Session::finish_handlers`]), as on hardware.
    pub flexe_batches: bool,
    /// Ignore the firmware's region protection, as flexe does: a load from
    /// an illegal region reads 0 and a store is dropped. Otherwise it
    /// faults, as on hardware (see [`crate::bus::Bus::region_protection`]),
    /// so a null pointer reaches the firmware's panic handler.
    pub flexe_regions: bool,
}

/// What the VDP sends out: UART bytes, video and audio.
#[derive(Default)]
pub struct Output {
    /// UART2: to MOS.
    pub vdp_to_mos: Vec<u8>,
    /// UART2 bytes admitted from the script: from MOS.
    pub mos_to_vdp: Vec<u8>,
    /// UART0: the ESP32's debug console.
    pub uart0: Vec<u8>,
    pub vga: Vga,
    /// I2S0's samples, the high byte of each (as the adapter's audio.raw).
    pub audio: Vec<u8>,
    pub audio_samples: u64,
    pub audio_rate: u32,
    pub error: Option<String>,
    link: Option<Rc<Link>>,
    discard: bool,
    packet: Packet,
    done_byte: Option<u8>,
    /// The PRO CPU's cycle count, published for the packet parser.
    now: u64,
    done_answered_at: Option<u64>,
}

/// VDP-to-MOS packet parsing: 0x80+ code, length, payload.
struct Packet {
    state: u8,
    code: u8,
    length: usize,
    used: usize,
    data: [u8; 256],
}

impl Default for Packet {
    fn default() -> Packet {
        Packet {
            state: 0,
            code: 0,
            length: 0,
            used: 0,
            data: [0; 256],
        }
    }
}

impl Output {
    fn uart2_byte(&mut self, byte: u8) {
        if !self.discard {
            self.vdp_to_mos.push(byte);
        }
        if let Some(link) = &self.link {
            link.serial_byte(byte);
        }

        let p = &mut self.packet;
        match p.state {
            0 => {
                if byte >= 0x80 {
                    p.code = byte;
                    p.state = 1;
                }
            }
            1 => {
                p.length = byte as usize;
                p.used = 0;
                p.state = if p.length != 0 { 2 } else { 0 };
            }
            _ => {
                p.data[p.used] = byte;
                p.used += 1;
                if p.used != p.length {
                    return;
                }
                p.state = 0;

                let (code, len, d) = (p.code, p.length, p.data);
                if code == 0x80
                    && len == 1
                    && Some(d[0]) == self.done_byte
                    && self.done_answered_at.is_none()
                {
                    self.done_answered_at = Some(self.now);
                }
                if code == 0x86 && len == 8 {
                    let width = d[0] as u32 | (d[1] as u32) << 8;
                    let height = d[2] as u32 | (d[3] as u32) << 8;
                    self.vga.select_geometry(width, height);
                }
            }
        }
    }

    fn audio(&mut self, data: &[u8], rate: u32, bits: u8, channels: u8) {
        if bits != 16 || channels != 1 || data.len() & 3 != 0 {
            self.error
                .get_or_insert_with(|| "unsupported audio DMA format".into());
            return;
        }
        self.audio_rate = rate;
        self.audio_samples += data.len() as u64 / 2;
        let high = (0..data.len()).step_by(2).map(|i| data[(i ^ 2) + 1]);
        if !self.discard {
            self.audio.extend(high.clone());
        }
        if let Some(link) = &self.link {
            link.audio(rate, high);
        }
    }

    fn uart0_byte(&mut self, byte: u8) {
        if !self.discard {
            self.uart0.push(byte);
        }
        if let Some(link) = &self.link {
            link.dbg_byte(byte);
        }
    }

    fn vga(&mut self, data: &[u8], rate: u32, bits: u8, channels: u8) {
        let frames = self.vga.frames;
        self.vga.capture(data, rate, bits, channels);
        if let Some(link) = &self.link
            && self.vga.frames != frames
        {
            let v = &self.vga;
            link.frame(Frame {
                width: v.width as u16,
                height: v.height as u16,
                frame_period_us: v.frame_period_us,
                rgb888: v.frame().to_vec(),
            });
        }
    }
}

/// Called at each of flexe-trace's batch points: 0 after the APP CPU's
/// RTC service run, 1 after the PRO CPU's batch, 2 after `post_batch`.
pub type BatchObserver = Box<dyn FnMut(u8, &Session) -> Result<(), Error>>;

pub struct Vdp {
    pub session: Session,
    pub on_batch: Option<BatchObserver>,
    pub board: Board,
    pub out: Rc<RefCell<Output>>,
    link: Option<Rc<Link>>,
    options: Options,
    console_sent: bool,
    /// The PRO CPU's cycle count at the last reset: start-up is timed from
    /// it.
    booted_at: u64,
    uart2_pos: usize,
    keys_next: usize,
    mouse_next: usize,
}

impl Vdp {
    pub fn new(config: &Config, mut options: Options) -> Result<Vdp, Error> {
        let mut session = Session::new(config)?;
        session.finish_handlers = !options.flexe_batches;
        session.bus.region_protection = !options.flexe_regions;
        let link = options.link.take().map(Rc::new);

        let out = Rc::new(RefCell::new(Output {
            done_byte: options.done.map(|(b, _)| b),
            link: link.clone(),
            discard: options.discard_output,
            ..Output::default()
        }));
        let sink = out.clone();
        session.bus.periph.uart_tx_sink = Some(Box::new(move |uart, byte| {
            let mut o = sink.borrow_mut();
            match uart {
                0 => o.uart0_byte(byte),
                2 => o.uart2_byte(byte),
                _ => {}
            }
        }));
        let sink = out.clone();
        session.bus.periph.i2s_tx_sink = Some(Box::new(move |port, data, rate, bits, channels| {
            let mut o = sink.borrow_mut();
            match port {
                0 => o.audio(data, rate, bits, channels),
                _ => o.vga(data, rate, bits, channels),
            }
        }));

        let mut board = Board::new(&mut session.bus, false, options.mouse.is_some());
        if let Some(us) = options.ps2_rise_us {
            board.set_rise_us(us);
        }
        if link.is_some() {
            board.keyboard.notices = Some(Vec::new());
            board.mouse.notices = Some(Vec::new());
        }
        Ok(Vdp {
            session,
            on_batch: None,
            board,
            out,
            link,
            options,
            console_sent: false,
            booted_at: 0,
            uart2_pos: 0,
            keys_next: 0,
            mouse_next: 0,
        })
    }

    pub fn cycles(&self) -> u64 {
        self.session.cpus[0].cycle_count
    }

    pub fn frames(&self) -> u64 {
        self.out.borrow().vga.frames
    }

    fn inject(&mut self, uart: usize, bytes: &[u8]) -> Result<(), Error> {
        if bytes.is_empty() {
            return Ok(());
        }
        let bus = &mut self.session.bus;
        let got = bus.periph.uart_rx_inject(&bus.mem, uart, bytes);
        if got != bytes.len() {
            return Err(Error::new(format!("UART{uart} input rejected")));
        }
        Ok(())
    }

    /// One iteration of the adapter's `vdp_loop`. Returns why the run
    /// stopped, if it did.
    pub fn run_batch(&mut self) -> Result<Option<&'static str>, Error> {
        // The adapter services the APP CPU's RTC interrupt (the ULP's wake)
        // before the PRO CPU's generic RTC handler can clear it.
        self.publish_now();
        let bus = &mut self.session.bus;
        if bus.periph.read(&mut bus.mem, RTC_CNTL_INT_ST).unwrap_or(0) & RTC_INT_ULP != 0 {
            self.session.run_core(1, BATCH);
            self.observe(0)?;
        }

        // The console-mode hack (see Options::serial_console), if wanted:
        // the VDP gets its enabling command packet before any of MOS's
        // bytes, which are then admitted as UART2's FIFO has room.
        let since_boot = self.cycles() - self.booted_at;
        if !self.console_sent && since_boot >= CONSOLE_AT {
            if !self.options.serial_console {
                self.console_sent = true;
            } else if UART_FIFO - self.session.bus.periph.uart_rx_pending(2) >= CONSOLE_ENABLE.len()
            {
                self.inject(2, &CONSOLE_ENABLE)?;
                self.console_sent = true;
            }
        }
        if self.console_sent && since_boot >= ADMIT_AT {
            if let Some(link) = self.link.clone() {
                self.admit_link(&link)?;
            }
            let space = UART_FIFO.saturating_sub(self.session.bus.periph.uart_rx_pending(2));
            let n = (self.options.uart2_in.len() - self.uart2_pos).min(space);
            let bytes = self.options.uart2_in[self.uart2_pos..][..n].to_vec();
            self.inject(2, &bytes)?;
            self.note_mos_bytes(&bytes);
            self.uart2_pos += n;
        }

        self.check_cores()?;
        self.session.run_core(0, BATCH);
        self.check_cores()?;
        self.observe(1)?;
        self.publish_now();
        let resets = self.session.resets;
        self.session.post_batch(BATCH)?;
        if self.session.resets != resets {
            self.after_reset();
        }
        self.check_cores()?;
        self.observe(2)?;

        let cycles = self.cycles();
        if let Some(e) = self.out.borrow_mut().error.take() {
            return Err(Error::new(e));
        }

        let o = &self.options;
        if o.stop_cycles != 0 && cycles >= o.stop_cycles {
            return Ok(Some("cycles"));
        }
        if o.stop_frames != 0 && self.frames() >= o.stop_frames {
            return Ok(Some("frames"));
        }
        let answered = self.out.borrow().done_answered_at;
        if let (Some(at), Some((_, settle))) = (answered, o.done)
            && cycles >= at + settle
        {
            return Ok(Some("done"));
        }

        // Scripted input, timed by the emulated clock, then the 8 MHz ULP
        // running the firmware's PS/2 code.
        let us = Board::now_us(&self.session.bus);
        while let Some(k) = self.options.keys.get(self.keys_next)
            && k.ms * (CPU_HZ / 1000) <= cycles
        {
            self.board.keyboard.key_event(k.code, k.down, us);
            self.keys_next += 1;
        }
        if let Some(script) = &self.options.mouse {
            while let Some(m) = script.get(self.mouse_next)
                && m.ms * (CPU_HZ / 1000) <= cycles
            {
                self.board.mouse.mouse_event(m.dx, m.dy, m.dz, m.buttons);
                self.mouse_next += 1;
            }
        }
        if let Some(link) = &self.link {
            let (keys, mouse) = link.take_events();
            for m in mouse {
                let (dx, dy, dz) = (m.dx as i32, m.dy as i32, m.dz as i32);
                self.board.mouse.mouse_event(dx, dy, dz, m.buttons as u32);
            }
            for k in keys {
                self.board.keyboard.key_event(k.scancode, k.down, us);
            }
        }
        self.board
            .run_to(&mut self.session.bus, cycles)
            .map_err(Error::new)?;

        if let Some(link) = &self.link {
            for device in [&mut self.board.keyboard, &mut self.board.mouse] {
                if let Some(notices) = &mut device.notices {
                    link.notices(notices);
                }
            }
            let [c0, c1] = &self.session.cpus;
            link.progress(c0.cycle_count, c0.insn_count + c1.insn_count);
        }
        Ok(None)
    }

    /// Reset the ESP32 as its EN pin would (see [`Session::hard_reset`]),
    /// at a batch boundary. What MOS and DBGSerial sent and the VDP has not
    /// yet taken is lost, as by a chip held in reset. The keyboard and
    /// mouse keep their state: they are not powered down.
    pub fn hard_reset(&mut self) -> Result<(), Error> {
        self.session.hard_reset()?;
        if let Some(link) = &self.link {
            link.discard_input();
        }
        self.after_reset();
        Ok(())
    }

    /// After a software reset: the firmware starts up again, so MOS's
    /// bytes wait for it as at power-on, and the PS/2 lines reach the new
    /// GPIO block.
    fn after_reset(&mut self) {
        self.booted_at = self.cycles();
        self.console_sent = false;
        if let Some(link) = &self.link {
            link.unready();
        }
        self.board.reattach(&mut self.session.bus);
    }

    /// The host's part of admission: once, the screen mode it asked for;
    /// then what MOS sent (UART2) and DBGSerial's input (UART0), as the
    /// FIFOs have room.
    fn admit_link(&mut self, link: &Link) -> Result<(), Error> {
        let periph = &mut self.session.bus.periph;
        if let Some(mode) = link.admit() {
            // As the adapter, whether the FIFO took it or not.
            periph.uart_rx_inject(&self.session.bus.mem, 2, &[22, mode]);
        }

        let space = UART_FIFO.saturating_sub(periph.uart_rx_pending(2));
        let space0 = UART_FIFO.saturating_sub(periph.uart_rx_pending(0));
        let (uart2, uart0) = link.take_input(space, space0);
        self.inject(2, &uart2)?;
        self.note_mos_bytes(&uart2);
        self.inject(0, &uart0)?;
        let periph = &self.session.bus.periph;
        link.set_uart(periph.uart_rx_pending(2), periph.uart_rx_flow_threshold(2));
        Ok(())
    }

    fn note_mos_bytes(&self, bytes: &[u8]) {
        let mut out = self.out.borrow_mut();
        if !out.discard {
            out.mos_to_vdp.extend_from_slice(bytes);
        }
    }

    /// Run on with no stop condition: a live run's host stops it once one
    /// is met.
    pub fn clear_stops(&mut self) {
        self.options.stop_cycles = 0;
        self.options.stop_frames = 0;
        self.options.done = None;
    }

    /// Stop on reaching either panic handler, given the firmware's ELF.
    pub fn break_on_panic(&mut self, elf: &[u8]) -> Result<(), Error> {
        let symbols = crate::elf::Symbols::parse(elf)?;
        for name in ["panic_abort", "esp_panic_handler"] {
            if let Some(addr) = symbols.get(name) {
                for cpu in &mut self.session.cpus {
                    cpu.breakpoints.push(addr);
                }
            }
        }
        Ok(())
    }

    /// Write the adapter's artifacts to `dir`: vdp-to-mos.bin,
    /// mos-to-vdp.bin, esp32-uart0.log, audio.raw, final.ppm and stats.json.
    pub fn write_artifacts(&self, dir: &Path, stopped: &str, failed: bool) -> Result<(), Error> {
        std::fs::create_dir_all(dir).map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
        let out = self.out.borrow();
        let frame = out.vga.ppm();
        let stats = self.stats_json(stopped, failed);
        let files: [(&str, &[u8]); 6] = [
            ("vdp-to-mos.bin", &out.vdp_to_mos),
            ("mos-to-vdp.bin", &out.mos_to_vdp),
            ("esp32-uart0.log", &out.uart0),
            ("audio.raw", &out.audio),
            ("final.ppm", &frame),
            ("stats.json", stats.as_bytes()),
        ];
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::write(&path, bytes)
                .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        }
        Ok(())
    }

    fn observe(&mut self, kind: u8) -> Result<(), Error> {
        match &mut self.on_batch {
            Some(f) => f(kind, &self.session),
            None => Ok(()),
        }
    }

    /// flexe's `current_cycles()` as UART output sees it: the PRO CPU's
    /// `cycle_count`, which its run loop stores back only when it returns.
    fn publish_now(&self) {
        self.out.borrow_mut().now = self.cycles();
    }

    fn check_cores(&self) -> Result<(), Error> {
        let [c0, c1] = &self.session.cpus;
        if c0.debug_break
            || c1.debug_break
            || c0.breakpoint_hit
            || c1.breakpoint_hit
            || c0.exception
            || c1.exception
        {
            return Err(Error::new(format!(
                "ESP32 stopped or faulted: PCs {:08x}/{:08x} cause {}/{}",
                c0.pc, c1.pc, c0.exccause, c1.exccause
            )));
        }
        Ok(())
    }

    /// Run until a stop condition. Returns the reason.
    pub fn run(&mut self) -> Result<&'static str, Error> {
        loop {
            if let Some(reason) = self.run_batch()? {
                return Ok(reason);
            }
        }
    }

    /// The adapter's stats.json.
    pub fn stats_json(&self, stopped: &str, failed: bool) -> String {
        let out = self.out.borrow();
        let [c0, c1] = &self.session.cpus;
        format!(
            "{{\"engine\":\"{}\",\"frames\":{},\"cycles\":{},\"retired\":{},\"uart_rx\":{},\
             \"uart_tx\":{},\"uart_delivered\":0,\"isync\":0,\"code_invalidations\":{},\"keys\":0,\
             \"failed\":{failed},\"unhandled\":0,\"unregistered\":{},\"unmapped\":{},\
             \"audio_samples\":{},\"audio_rate\":{},\"stopped\":\"{stopped}\",\"vga_skipped\":{}}}\n",
            if self.session.jit.is_some() {
                "jit"
            } else {
                "interp"
            },
            out.vga.frames,
            c0.cycle_count,
            c0.insn_count + c1.insn_count,
            out.mos_to_vdp.len(),
            out.vdp_to_mos.len(),
            self.session
                .jit
                .as_ref()
                .map_or(0, |j| j.stats.invalidations + j.stats.flushes),
            self.session.stubs.unregistered_calls,
            self.session.bus.mem.unmapped_count(),
            out.audio_samples,
            out.audio_rate,
            out.vga.skipped,
        )
    }
}

/// `<byte>:<seconds>` (AGON_FLEXE_DONE), the byte in C notation (decimal,
/// 0x hex, 0 octal), the seconds as cycles.
pub fn parse_done(text: &str) -> Option<(u8, u64)> {
    let (byte, settle) = text.split_once(':')?;
    let byte = if let Some(hex) = byte.strip_prefix("0x").or_else(|| byte.strip_prefix("0X")) {
        u8::from_str_radix(hex, 16).ok()?
    } else if byte.len() > 1 && byte.starts_with('0') {
        u8::from_str_radix(&byte[1..], 8).ok()?
    } else {
        byte.parse().ok()?
    };
    Some((byte, seconds(settle)?))
}

/// Seconds as cycles of the CPU clock.
pub fn seconds(text: &str) -> Option<u64> {
    match text.parse::<f64>() {
        Ok(s) if s >= 0.0 => Some((s * CPU_HZ as f64) as u64),
        _ => None,
    }
}

/// A key script: `<ms> <set-2 code in hex> d|u` per line, `#` comments.
pub fn parse_keys(text: &str) -> Result<Vec<TimedKey>, Error> {
    let mut keys: Vec<TimedKey> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }

        let bad = || Error::new(format!("keys line {}: bad or out of order", n + 1));
        let [ms, code, dir] = fields[..] else {
            return Err(bad());
        };
        let ms: u64 = ms.parse().map_err(|_| bad())?;
        let code = u16::from_str_radix(code.trim_start_matches("0x"), 16).map_err(|_| bad())?;
        let down = match dir.chars().next() {
            Some('d') => true,
            Some('u') => false,
            _ => return Err(bad()),
        };
        if keys.last().is_some_and(|k| ms < k.ms) {
            return Err(bad());
        }
        keys.push(TimedKey { ms, code, down });
    }
    Ok(keys)
}

/// A mouse script: `<ms> <dx> <dy> <dz> <buttons>` per line, `#` comments.
pub fn parse_mouse(text: &str) -> Result<Vec<TimedMouse>, Error> {
    let mut events: Vec<TimedMouse> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }

        let bad = || Error::new(format!("mouse line {}: bad or out of order", n + 1));
        let [ms, dx, dy, dz, buttons] = fields[..] else {
            return Err(bad());
        };
        let event = TimedMouse {
            ms: ms.parse().map_err(|_| bad())?,
            dx: dx.parse().map_err(|_| bad())?,
            dy: dy.parse().map_err(|_| bad())?,
            dz: dz.parse().map_err(|_| bad())?,
            buttons: buttons.parse().map_err(|_| bad())?,
        };
        if events.last().is_some_and(|e| event.ms < e.ms) {
            return Err(bad());
        }
        events.push(event);
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_scripts_parse_as_the_adapter_reads_them() {
        let keys = parse_keys("# boot\n2000 1c d\n2100 E075 u  # up arrow\n\n").unwrap();
        assert_eq!(
            keys,
            [
                TimedKey {
                    ms: 2000,
                    code: 0x1C,
                    down: true
                },
                TimedKey {
                    ms: 2100,
                    code: 0xE075,
                    down: false
                },
            ]
        );
        assert!(parse_keys("2000 1c x\n").is_err());
        assert!(parse_keys("2000 1c d\n1000 1c u\n").is_err());
    }

    #[test]
    fn mouse_scripts_parse_as_the_adapter_reads_them() {
        let events = parse_mouse("2500 10 -5 0 1 # drag\n").unwrap();
        assert_eq!(
            events,
            [TimedMouse {
                ms: 2500,
                dx: 10,
                dy: -5,
                dz: 0,
                buttons: 1
            }]
        );
        assert!(parse_mouse("2500 10 -5 0\n").is_err());
    }
}
