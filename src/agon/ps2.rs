//! Set-2 PS/2 keyboard and PS/2 mouse devices on the Agon's connectors
//! (the adapter's `ps2.c`). Keyboard clock/data are GPIO33/32, mouse
//! clock/data GPIO26/27. The firmware's own ULP program and decoder talk to
//! them over the wires.

use super::Access;
use super::connector::{KeyboardState, Leds, MouseCommand};

const STREAM_SIZE: usize = 4096;
const REPLY_SIZE: usize = 32;

/// How long a released line takes to read high, in microseconds. On an
/// Agon Light 2 (pull-ups and level shifters) a ULP that reads the clock
/// one instruction after releasing it still reads it low, while FabGL,
/// which reads it four instructions later (about 2.5 µs here), reads it
/// high. [`Board::set_rise_us`](super::Board::set_rise_us) changes it.
pub const RISE_US: u64 = 2;

/// A rise time as the adapter reads `AGON_FLEXE_PS2_RISE_US` (C `atol`,
/// negative as 0), for front ends.
pub fn parse_rise_us(text: &str) -> u64 {
    atol(text).max(0) as u64
}

/// C `atol`: leading whitespace, an optional sign, then digits.
fn atol(s: &str) -> i64 {
    let s = s.trim_start();
    let (negative, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let n = digits
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0i64, |n, b| {
            n.wrapping_mul(10).wrapping_add((b - b'0') as i64)
        });
    if negative { -n } else { n }
}

fn parity(b: u8) -> u16 {
    1 ^ (b.count_ones() as u16 & 1)
}

/// What the firmware asked of a device, for a host that follows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    /// The keyboard's typematic repeat or LEDs were set.
    Keyboard(KeyboardState),
    Mouse(MouseCommand),
}

/// One connector, with a keyboard, a mouse or nothing on it.
#[derive(Clone)]
pub struct Ps2 {
    bytes: Box<[u8; STREAM_SIZE]>,
    replies: [u8; REPLY_SIZE],
    head: usize,
    size: usize,
    rhead: usize,
    rsize: usize,
    held: Box<[bool; 512]>,
    enabled: bool,
    initialized: bool,
    clock: bool,
    receiving: bool,
    response: bool,
    pub fault: bool,
    bit: u32,
    phase: u32,
    leds: u32,
    parameter: u8,
    repeat_key: u32,
    word: u16,
    last: u8,
    next: u64,
    inhibit: u64,
    repeat_at: u64,
    delay_us: u64,
    period_us: u64,
    pub sent: u64,
    pub received: u64,
    clk: usize,
    dat: usize,
    mouse: bool,
    scaling2: bool,
    remote: bool,
    wrap: bool,
    id: u8,
    rate: u8,
    resolution: u8,
    rates: [u8; 3],
    buttons: u8,
    /// The lines are open collector: the device's own levels, and when each
    /// line, released by both sides, has risen (see [`Ps2::lines`]).
    device: bool,
    dev_clk: bool,
    dev_dat: bool,
    clk_low: bool,
    dat_low: bool,
    clk_rise_at: u64,
    dat_rise_at: u64,
    /// How long a released line takes to read high.
    pub rise_us: u64,
    /// When set, what the firmware asks of the device is noted here.
    pub notices: Option<Vec<Notice>>,
}

impl Default for Ps2 {
    fn default() -> Ps2 {
        Ps2 {
            bytes: Box::new([0; STREAM_SIZE]),
            replies: [0; REPLY_SIZE],
            head: 0,
            size: 0,
            rhead: 0,
            rsize: 0,
            held: Box::new([false; 512]),
            enabled: false,
            initialized: false,
            clock: false,
            receiving: false,
            response: false,
            fault: false,
            bit: 0,
            phase: 0,
            leds: 0,
            parameter: 0,
            repeat_key: 0,
            word: 0,
            last: 0,
            next: 0,
            inhibit: 0,
            repeat_at: 0,
            delay_us: 0,
            period_us: 0,
            sent: 0,
            received: 0,
            clk: 0,
            dat: 0,
            mouse: false,
            scaling2: false,
            remote: false,
            wrap: false,
            id: 0,
            rate: 0,
            resolution: 0,
            rates: [0; 3],
            buttons: 0,
            device: false,
            dev_clk: false,
            dev_dat: false,
            clk_low: false,
            dat_low: false,
            clk_rise_at: 0,
            dat_rise_at: 0,
            rise_us: RISE_US,
            notices: None,
        }
    }
}

impl Ps2 {
    /// A connector with nothing plugged in: its lines only have pull-ups
    /// (`agon_ps2_port_init`).
    pub fn port(a: &mut Access, clk: usize, dat: usize) -> Ps2 {
        let k = Ps2 {
            initialized: true,
            clk,
            dat,
            dev_clk: true,
            dev_dat: true,
            ..Ps2::default()
        };
        a.gpio_set_input(clk, true);
        a.gpio_set_input(dat, true);
        k
    }

    /// The keyboard on GPIO33/32 (`agon_ps2_init`).
    pub fn keyboard(a: &mut Access) -> Ps2 {
        let mut k = Ps2::port(a, 33, 32);
        k.defaults();
        k.device = true;
        k.clock = true;

        // The unused mouse connector has pull-ups too. A floating-low port
        // would look like an endless incoming frame to the firmware's ULP.
        a.gpio_set_input(26, true);
        a.gpio_set_input(27, true);
        k
    }

    /// A mouse on GPIO26/27 (`agon_ps2_mouse_init`). It powers up, passes
    /// its self test and sends AA 00, as a real one does.
    pub fn mouse(a: &mut Access) -> Ps2 {
        let mut m = Ps2::port(a, 26, 27);
        m.mouse_defaults();
        m.device = true;
        m.clock = true;
        m.mouse = true;
        m.put(0xAA, true);
        m.put(0x00, true);
        m
    }

    fn put(&mut self, b: u8, reply: bool) {
        if reply {
            if self.rsize == REPLY_SIZE {
                self.fault = true;
                return;
            }
            self.replies[(self.rhead + self.rsize) % REPLY_SIZE] = b;
            self.rsize += 1;
        } else {
            if self.size == STREAM_SIZE {
                self.fault = true;
                return;
            }
            self.bytes[(self.head + self.size) % STREAM_SIZE] = b;
            self.size += 1;
        }
    }

    fn put_all(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.put(b, false);
        }
    }

    fn scan(&mut self, key: u32, down: bool) {
        match key {
            0x62 => {
                if down {
                    self.put_all(&[0xE1, 0x14, 0x77, 0xE1, 0xF0, 0x14, 0xF0, 0x77]);
                }
            }
            0x17C => {
                if down {
                    self.put_all(&[0xE0, 0x12, 0xE0, 0x7C]);
                } else {
                    self.put_all(&[0xE0, 0xF0, 0x7C, 0xE0, 0xF0, 0x12]);
                }
            }
            _ => {
                if key & 0x100 != 0 {
                    self.put(0xE0, false);
                }
                if !down {
                    self.put(0xF0, false);
                }
                self.put(key as u8, false);
            }
        }
    }

    /// Drive the lines' levels into a GPIO block that has just reset.
    pub fn reattach(&self, a: &mut Access) {
        if self.initialized {
            a.gpio_set_input(self.clk, !self.clk_low);
            a.gpio_set_input(self.dat, !self.dat_low);
        }
    }

    /// The device lets a line go (true) or pulls it low.
    fn drive(&mut self, pin: usize, level: bool) {
        if pin == self.clk {
            self.dev_clk = level;
        } else {
            self.dev_dat = level;
        }
    }

    /// Update the levels the ESP32 reads from the lines: low while either
    /// side pulls them low, and for the rise time after both let go
    /// (`agon_ps2_lines`).
    pub fn lines(&mut self, a: &mut Access, us: u64) {
        if !self.initialized {
            return;
        }
        let (clk, dat) = (self.clk, self.dat);
        let (dev_clk, dev_dat) = (self.dev_clk, self.dev_dat);
        line(
            a,
            clk,
            !dev_clk,
            &mut self.clk_low,
            &mut self.clk_rise_at,
            self.rise_us,
            us,
        );
        line(
            a,
            dat,
            !dev_dat,
            &mut self.dat_low,
            &mut self.dat_rise_at,
            self.rise_us,
            us,
        );
    }

    fn note(&mut self, n: Notice) {
        if let Some(notices) = &mut self.notices {
            notices.push(n);
        }
    }

    /// The keyboard's typematic and LEDs, as the firmware set them.
    fn note_keyboard(&mut self) {
        let state = KeyboardState {
            delay_ms: (self.delay_us / 1000) as u16,
            rate_ms: ((self.period_us + 500) / 1000) as u16,
            leds: Leds::from_ps2_bits(self.leds as u8),
        };
        self.note(Notice::Keyboard(state));
    }

    fn defaults(&mut self) {
        self.enabled = true;
        self.delay_us = 500_000;
        self.period_us = 91_667;
        self.repeat_key = 0;
        self.leds = 0;
    }

    /// A key change, as a set-2 code (0xE0xx for extended keys)
    /// (`agon_ps2_event`).
    pub fn key_event(&mut self, code: u16, down: bool, us: u64) {
        if code == 0 || (code > 255 && code & 0xFF00 != 0xE000) {
            return;
        }
        let key = (code & 255) as u32 | if code & 0xFF00 != 0 { 0x100 } else { 0 };
        // Host repeat never sets device typematic.
        if self.held[key as usize] == down {
            return;
        }
        self.held[key as usize] = down;
        if self.enabled {
            self.scan(key, down);
        }
        if !down {
            if self.repeat_key == key {
                self.repeat_key = 0;
            }
            return;
        }

        // Modifiers and lock keys do not repeat.
        if matches!(
            code,
            0x12 | 0x59
                | 0x14
                | 0xE014
                | 0x11
                | 0xE011
                | 0xE01F
                | 0xE027
                | 0x58
                | 0x77
                | 0x7E
                | 0x62
                | 0xE07C
        ) {
            return;
        }
        self.repeat_key = key;
        self.repeat_at = us + self.delay_us;
    }

    fn mouse_defaults(&mut self) {
        self.enabled = false;
        self.rate = 100;
        self.resolution = 2;
        self.scaling2 = false;
        self.remote = false;
    }

    /// The movement packet: buttons, X and Y (9-bit, sign in byte 0, with
    /// overflow bits), and the wheel for an IntelliMouse.
    fn mouse_packet(&mut self, mut dx: i32, mut dy: i32, mut dz: i32, reply: bool) {
        if self.scaling2 {
            const MAP: [i32; 6] = [0, 1, 1, 3, 6, 9];
            let scale = |v: i32| {
                if v.abs() <= 5 {
                    v.signum() * MAP[v.unsigned_abs() as usize]
                } else {
                    2 * v
                }
            };
            dx = scale(dx);
            dy = scale(dy);
        }
        let ox = !(-256..=255).contains(&dx);
        let oy = !(-256..=255).contains(&dy);
        dx = dx.clamp(-256, 255);
        dy = dy.clamp(-256, 255);
        dz = dz.clamp(-8, 7);

        let head = 8
            | (self.buttons & 7)
            | if dx < 0 { 0x10 } else { 0 }
            | if dy < 0 { 0x20 } else { 0 }
            | if ox { 0x40 } else { 0 }
            | if oy { 0x80 } else { 0 };
        self.put(head, reply);
        self.put(dx as u8, reply);
        self.put(dy as u8, reply);
        if self.id == 3 {
            self.put(dz as u8, reply);
        }
    }

    /// Movement (counts; y up, as PS/2) and buttons (bit 0 left, 1 right,
    /// 2 middle): a movement packet if data reporting is on
    /// (`agon_ps2_mouse_event`).
    pub fn mouse_event(&mut self, dx: i32, dy: i32, dz: i32, buttons: u32) {
        if !self.mouse {
            return;
        }
        self.buttons = (buttons & 7) as u8;
        if self.enabled && !self.remote {
            self.mouse_packet(dx, dy, dz, false);
        }
    }

    fn mouse_command(&mut self, b: u8) {
        self.received += 1;
        if self.wrap && b != 0xFF && b != 0xEC {
            self.put(b, true);
            return;
        }
        if self.parameter != 0 {
            let cmd = std::mem::take(&mut self.parameter);
            if cmd == 0xF3 {
                if ![10, 20, 40, 60, 80, 100, 200].contains(&b) {
                    self.put(0xFE, true);
                    return;
                }
                self.rate = b;
                self.note(Notice::Mouse(MouseCommand::SampleRate(b)));
                self.rates = [self.rates[1], self.rates[2], b];
                if self.rates == [200, 100, 80] {
                    self.id = 3;
                }
            } else if cmd == 0xE8 {
                if b > 3 {
                    self.put(0xFE, true);
                    return;
                }
                self.resolution = b;
                self.note(Notice::Mouse(MouseCommand::Resolution(b)));
            }
            self.put(0xFA, true);
            return;
        }

        // A command discards movement not yet sent.
        self.head = 0;
        self.size = 0;
        match b {
            0xFF => {
                self.mouse_defaults();
                self.note(Notice::Mouse(MouseCommand::Reset));
                self.id = 0;
                self.wrap = false;
                self.put(0xFA, true);
                self.put(0xAA, true);
                self.put(0x00, true);
            }
            0xFE => self.put(self.last, true),
            0xF6 => {
                self.mouse_defaults();
                for c in [
                    MouseCommand::Disable,
                    MouseCommand::SampleRate(100),
                    MouseCommand::Resolution(2),
                    MouseCommand::Scaling(1),
                ] {
                    self.note(Notice::Mouse(c));
                }
                self.put(0xFA, true);
            }
            0xF5 => {
                self.enabled = false;
                self.note(Notice::Mouse(MouseCommand::Disable));
                self.put(0xFA, true);
            }
            0xF4 => {
                self.enabled = true;
                self.note(Notice::Mouse(MouseCommand::Enable));
                self.put(0xFA, true);
            }
            0xF3 | 0xE8 => {
                self.parameter = b;
                self.put(0xFA, true);
            }
            0xF2 => {
                self.put(0xFA, true);
                self.put(self.id, true);
            }
            0xF0 => {
                self.remote = true;
                self.put(0xFA, true);
            }
            0xEA => {
                self.remote = false;
                self.put(0xFA, true);
            }
            0xEB => {
                self.put(0xFA, true);
                self.mouse_packet(0, 0, 0, true);
            }
            0xEE => {
                self.wrap = true;
                self.put(0xFA, true);
            }
            0xEC => {
                self.wrap = false;
                self.put(0xFA, true);
            }
            0xE9 => {
                self.put(0xFA, true);
                let status = if self.remote { 0x40 } else { 0 }
                    | if self.enabled { 0x20 } else { 0 }
                    | if self.scaling2 { 0x10 } else { 0 }
                    | if self.buttons & 1 != 0 { 4 } else { 0 }
                    | if self.buttons & 4 != 0 { 2 } else { 0 }
                    | if self.buttons & 2 != 0 { 1 } else { 0 };
                self.put(status, true);
                self.put(self.resolution, true);
                self.put(self.rate, true);
            }
            0xE7 => {
                self.scaling2 = true;
                self.note(Notice::Mouse(MouseCommand::Scaling(2)));
                self.put(0xFA, true);
            }
            0xE6 => {
                self.scaling2 = false;
                self.note(Notice::Mouse(MouseCommand::Scaling(1)));
                self.put(0xFA, true);
            }
            _ => self.put(0xFE, true),
        }
    }

    fn command(&mut self, b: u8) {
        if self.mouse {
            self.mouse_command(b);
            return;
        }
        self.received += 1;
        if self.parameter != 0 {
            let cmd = std::mem::take(&mut self.parameter);
            self.put(0xFA, true);
            match cmd {
                0xED => {
                    self.leds = (b & 7) as u32;
                    self.note_keyboard();
                }
                0xF3 => {
                    self.delay_us = 250_000 * (1 + ((b as u64 >> 5) & 3));
                    self.period_us = 1_000_000 * (8 + (b as u64 & 7)) * (1 << ((b >> 3) & 3)) / 240;
                    self.note_keyboard();
                }
                0xF0 if b == 0 => self.put(2, true),
                0xF0 if b != 2 => {
                    self.rsize = self.rsize.wrapping_sub(1);
                    self.put(0xFE, true);
                }
                _ => {}
            }
            return;
        }

        match b {
            0xFF => {
                self.head = 0;
                self.size = 0;
                self.defaults();
                self.note_keyboard();
                self.put(0xFA, true);
                self.put(0xAA, true);
            }
            0xF2 => {
                self.put(0xFA, true);
                self.put(0xAB, true);
                self.put(0x83, true);
            }
            0xED | 0xF0 | 0xF3 => {
                self.parameter = b;
                self.put(0xFA, true);
            }
            0xEE => self.put(0xEE, true),
            0xF4 => {
                self.enabled = true;
                self.put(0xFA, true);
            }
            0xF5 => {
                self.enabled = false;
                self.head = 0;
                self.size = 0;
                self.repeat_key = 0;
                self.put(0xFA, true);
            }
            0xF6 => {
                self.defaults();
                self.note_keyboard();
                self.put(0xFA, true);
            }
            0xFE => self.put(self.last, true),
            _ => self.put(0xFE, true),
        }
    }

    fn sent(&mut self) {
        self.last = (self.word >> 1) as u8;
        self.sent += 1;
        if self.response {
            self.rhead = (self.rhead + 1) % REPLY_SIZE;
            self.rsize = self.rsize.wrapping_sub(1);
        } else {
            self.head = (self.head + 1) % STREAM_SIZE;
            self.size = self.size.wrapping_sub(1);
        }
    }

    fn device_tick(&mut self, a: &mut Access, us: u64) {
        let (clk, dat) = (self.clk, self.dat);
        let host_clk = !a.gpio_output_enabled(clk) || a.gpio_pin_level(clk);
        let host_dat = !a.gpio_output_enabled(dat) || a.gpio_pin_level(dat);

        if !host_clk {
            // The host may inhibit right after sampling the stop bit's
            // falling edge. That completes the byte even without a final
            // rising edge.
            if self.phase != 0 && !self.receiving && self.bit == 10 && !self.clock {
                self.sent();
            }
            if self.inhibit == 0 {
                self.inhibit = if us != 0 { us } else { 1 };
            }
            self.phase = 0;
            self.clock = true;
            self.drive(clk, true);
            self.drive(dat, true);
            return;
        }

        if self.inhibit != 0 {
            let request = !host_dat && us.wrapping_sub(self.inhibit) >= 100;
            self.inhibit = 0;
            if request {
                self.phase = 1;
                self.receiving = true;
                self.bit = 0;
                self.word = 0;
                self.clock = true;
                self.next = us + 40;
            }
        }

        if self.phase == 0 {
            // Give the host's ULP time to switch from TX back to RX.
            if us < self.next {
                return;
            }
            if self.enabled && self.repeat_key != 0 && us >= self.repeat_at {
                self.scan(self.repeat_key, true);
                self.repeat_at = us + self.period_us;
            }
            if self.rsize == 0 && self.size == 0 {
                return;
            }
            self.response = self.rsize > 0;
            if !self.response && !self.enabled && !self.mouse {
                return;
            }
            let b = if self.response {
                self.replies[self.rhead]
            } else {
                self.bytes[self.head]
            };
            self.word = ((b as u16) << 1) | (parity(b) << 9) | (1 << 10);
            self.phase = 1;
            self.receiving = false;
            self.bit = 0;
            self.clock = true;
            self.next = us + 40;
            self.drive(dat, false);
        }

        // A real keyboard keeps clocking while the host is busy: take every
        // clock phase that has elapsed, not just one per call, so a host
        // that polls too slowly misses edges as it would on hardware. The
        // host could not have changed the lines meanwhile, so host_dat still
        // holds.
        while self.phase != 0 && us >= self.next {
            self.next += 40;
            self.clock = !self.clock;
            if !self.clock {
                if self.receiving && self.bit == 10 {
                    // The line-control ACK.
                    self.drive(dat, false);
                }
                self.drive(clk, false);
                continue;
            }

            if self.receiving && self.bit < 10 && host_dat {
                self.word |= 1 << self.bit;
            }
            self.drive(clk, true);
            self.bit += 1;
            if self.bit == 11 {
                if self.receiving {
                    let b = self.word as u8;
                    if (self.word >> 8) & 1 != parity(b) || self.word & (1 << 9) == 0 {
                        self.put(0xFE, true);
                    } else {
                        self.command(b);
                    }
                } else {
                    self.sent();
                }
                self.phase = 0;
                self.drive(dat, true);
                self.next = us + 100;
            } else if !self.receiving {
                self.drive(dat, (self.word >> self.bit) & 1 != 0);
            }
        }
    }

    /// Whether a tick at `us` would change nothing: both lines high and let
    /// go by both sides, and the device (if any) idle, with nothing to send
    /// and no key repeat due. Most ticks find the ports so.
    fn quiet(&self, a: &Access, us: u64) -> bool {
        let host_low = |pin| a.gpio_output_enabled(pin) && !a.gpio_pin_level(pin);
        let lines = !self.clk_low
            && !self.dat_low
            && self.dev_clk
            && self.dev_dat
            && !host_low(self.clk)
            && !host_low(self.dat);
        let idle = !self.device
            || (self.phase == 0
                && self.inhibit == 0
                && self.rsize == 0
                && self.size == 0
                && !(self.enabled && self.repeat_key != 0 && us >= self.repeat_at));
        lines && idle
    }

    /// If [`tick`](Self::tick) does nothing at `us`, the first microsecond
    /// it may do something without the host or the user doing anything
    /// (`u64::MAX`: never).
    pub fn quiet_until(&self, a: &Access, us: u64) -> Option<u64> {
        if !self.initialized {
            return Some(u64::MAX);
        }
        if !self.quiet(a, us) {
            return None;
        }
        let repeating = self.device && self.enabled && self.repeat_key != 0;
        Some(if repeating { self.repeat_at } else { u64::MAX })
    }

    /// Advance the device to `us` (`agon_ps2_tick`).
    pub fn tick(&mut self, a: &mut Access, us: u64) {
        if !self.initialized || self.quiet(a, us) {
            return;
        }
        // The host's changes, for the device to see.
        self.lines(a, us);
        if self.device {
            self.device_tick(a, us);
        }
        self.lines(a, us);
    }
}

fn line(
    a: &mut Access,
    pin: usize,
    device_low: bool,
    low: &mut bool,
    rise_at: &mut u64,
    rise_us: u64,
    us: u64,
) {
    let host_low = a.gpio_output_enabled(pin) && !a.gpio_pin_level(pin);
    if host_low || device_low {
        if !*low {
            a.gpio_set_input(pin, false);
        }
        *low = true;
        *rise_at = 0;
        return;
    }
    if !*low {
        return;
    }
    if *rise_at == 0 {
        *rise_at = us + rise_us;
    }
    if us >= *rise_at {
        *low = false;
        *rise_at = 0;
        a.gpio_set_input(pin, true);
    }
}
