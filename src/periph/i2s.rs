//! I2S0/I2S1 with circular lldesc DMA (flexe I2S section). A descriptor
//! completes when its bytes would have left (or arrived) at the programmed
//! sample rate; the completion runs as a device event on the shared timeline.

use std::cell::Cell;
use std::collections::VecDeque;

use super::{EventSource, Peripherals};
use crate::mem::Memory;

pub const I2S0_BASE: u32 = 0x3FF4_F000;
pub const I2S1_BASE: u32 = 0x3FF6_D000;

const PORT_COUNT: usize = 2;
const REG_FILE_SIZE: u32 = 0x100;
const RX_FIFO_SIZE: usize = 64 * 1024;
const DMA_MAX_DESCRIPTORS: u32 = 128;
const DMA_MAX_BUFFER: u32 = 4095;
const INTR_SOURCES: [usize; PORT_COUNT] = [32, 33];

const CONF: u32 = 0x008;
const INT_RAW: u32 = 0x00C;
const INT_ST: u32 = 0x010;
const INT_ENA: u32 = 0x014;
const INT_CLR: u32 = 0x018;
const FIFO_CONF: u32 = 0x020;
const RXEOF_NUM: u32 = 0x024;
const OUT_LINK: u32 = 0x030;
const IN_LINK: u32 = 0x034;
const OUT_EOF_DESC: u32 = 0x038;
const IN_EOF_DESC: u32 = 0x03C;
const OUT_EOF_BUF: u32 = 0x040;
const INLINK_DSCR: u32 = 0x048;
const INLINK_DSCR_BF0: u32 = 0x04C;
const INLINK_DSCR_BF1: u32 = 0x050;
const OUTLINK_DSCR: u32 = 0x054;
const OUTLINK_DSCR_BF0: u32 = 0x058;
const OUTLINK_DSCR_BF1: u32 = 0x05C;
const LC_CONF: u32 = 0x060;
const CONF2: u32 = 0x0A8;
const CLKM_CONF: u32 = 0x0AC;
const SAMPLE_RATE: u32 = 0x0B0;
const STATE: u32 = 0x0BC;
const DATE: u32 = 0x0FC;

const CONF_TX_START: u32 = 1 << 4;
const CONF_RX_START: u32 = 1 << 5;
const CONF_TX_MONO: u32 = 1 << 14;
const CONF_RX_MONO: u32 = 1 << 15;
const FIFO_DSCR_EN: u32 = 1 << 12;
const LINK_ADDR_MASK: u32 = 0x000F_FFFF;
const LINK_STOP: u32 = 1 << 28;
const LINK_START: u32 = 1 << 29;
const LINK_RESTART: u32 = 1 << 30;
const LINK_PARK: u32 = 1 << 31;
const CLKM_APLL: u32 = 1 << 21;
const CONF2_LCD_EN: u32 = 1 << 5;
const CONF2_LCD_TX_WRX2: u32 = 1 << 1;

const INT_IN_DONE: u32 = 1 << 8;
const INT_IN_SUC_EOF: u32 = 1 << 9;
const INT_OUT_DONE: u32 = 1 << 11;
const INT_OUT_EOF: u32 = 1 << 12;
const INT_IN_DSCR_ERR: u32 = 1 << 13;
const INT_OUT_DSCR_ERR: u32 = 1 << 14;
const INT_IN_DSCR_EMPTY: u32 = 1 << 15;
const INT_OUT_TOTAL_EOF: u32 = 1 << 16;
const INT_VALID_MASK: u32 = 0x1FFFF;

const DESC_SIZE_MASK: u32 = 0x0000_0FFF;
const DESC_LENGTH_MASK: u32 = 0x00FF_F000;
const DESC_LENGTH_SHIFT: u32 = 12;
const DESC_EOF: u32 = 1 << 30;
const DESC_OWNER: u32 = 1 << 31;

/// Where transmitted bytes go: (port, data, sample rate, bits per sample,
/// channels).
pub type TxSink = Box<dyn FnMut(usize, &[u8], u32, u8, u8)>;

/// A ring's descriptors come in a few lengths, one after another.
const DESCRIPTOR_MEMOS: usize = 8;

/// A result and what it was worked out from.
type Memo<const N: usize> = Cell<([u32; N], u32)>;

/// `work()`, or what it was last time if that was `from` the same.
fn memo<const N: usize>(last: &Memo<N>, from: [u32; N], work: impl FnOnce() -> u32) -> u32 {
    let (key, value) = last.get();
    if key == from {
        return value;
    }
    let value = work();
    last.set((from, value));
    value
}

pub struct Port {
    regs: [u32; (REG_FILE_SIZE / 4) as usize],
    apll_hz: u32,
    int_raw: u32,
    int_ena: u32,
    tx_desc: u32,
    rx_desc: u32,
    tx_link_running: bool,
    rx_link_running: bool,
    tx_active: bool,
    rx_active: bool,
    tx_event_armed: bool,
    rx_event_armed: bool,
    next_tx_cycle: u64,
    next_rx_cycle: u64,
    rx_fifo: VecDeque<u8>,
    /// [`Port::sample_rate`]'s last answers, for RX and TX, and
    /// [`Port::descriptor_cycles`]'s, by length. No rate is worked out from
    /// all zeros.
    rates: [Memo<4>; 2],
    descriptors: [[Memo<3>; DESCRIPTOR_MEMOS]; 2],
}

impl Port {
    fn new() -> Port {
        let mut regs = [0; (REG_FILE_SIZE / 4) as usize];
        regs[(CONF / 4) as usize] = (1 << 17) | (1 << 16) | (1 << 9) | (1 << 8);
        regs[(FIFO_CONF / 4) as usize] = FIFO_DSCR_EN | (32 << 6) | 32;
        regs[(RXEOF_NUM / 4) as usize] = 64;
        regs[(LC_CONF / 4) as usize] = 1 << 8;
        regs[0x074 / 4] = (1 << 11) | 0x10;
        regs[(CLKM_CONF / 4) as usize] = 4;
        regs[(SAMPLE_RATE / 4) as usize] = (16 << 18) | (16 << 12) | (6 << 6) | 6;
        regs[(DATE / 4) as usize] = 0x0160_4201;
        Port {
            regs,
            apll_hz: 0,
            int_raw: 0,
            int_ena: 0,
            tx_desc: 0,
            rx_desc: 0,
            tx_link_running: false,
            rx_link_running: false,
            tx_active: false,
            rx_active: false,
            tx_event_armed: false,
            rx_event_armed: false,
            next_tx_cycle: 0,
            next_rx_cycle: 0,
            rx_fifo: VecDeque::new(),
            rates: Default::default(),
            descriptors: Default::default(),
        }
    }

    fn reg(&self, off: u32) -> u32 {
        self.regs[(off / 4) as usize]
    }

    fn bits_per_sample(&self, tx: bool) -> u32 {
        let rate = self.reg(SAMPLE_RATE);
        let bits = if tx {
            (rate >> 12) & 0x3F
        } else {
            (rate >> 18) & 0x3F
        };
        if bits == 0 || bits > 32 { 16 } else { bits }
    }

    /// LCD mode moves one data word per clock rather than stereo frames.
    fn channel_count(&self, tx: bool) -> u32 {
        if tx && self.reg(CONF2) & CONF2_LCD_EN != 0 {
            return 1;
        }
        let mono = if tx { CONF_TX_MONO } else { CONF_RX_MONO };
        if self.reg(CONF) & mono != 0 { 1 } else { 2 }
    }

    fn sample_rate(&self, tx: bool) -> u32 {
        let frame = self.bits_per_sample(tx) * self.channel_count(tx);
        let lcd = self.reg(CONF2) & (CONF2_LCD_EN | CONF2_LCD_TX_WRX2);
        let from = [
            self.reg(CLKM_CONF),
            self.reg(SAMPLE_RATE),
            frame << 16 | lcd,
            self.apll_hz,
        ];
        memo(&self.rates[tx as usize], from, || self.divide_clock(tx))
    }

    fn divide_clock(&self, tx: bool) -> u32 {
        let clkm = self.reg(CLKM_CONF);
        let num = match clkm & 0xFF {
            0 => 4,
            n => n,
        } as u64;
        let b = ((clkm >> 8) & 0x3F) as u64;
        let a = ((clkm >> 14) & 0x3F) as u64;
        let source_hz = if clkm & CLKM_APLL != 0 {
            self.apll_hz
        } else {
            160_000_000
        } as u64;
        let fraction_a = if a != 0 { a } else { 1 };
        let divider = num * fraction_a + if a != 0 { b } else { 0 };
        let module_hz = source_hz * fraction_a / divider;

        let rate = self.reg(SAMPLE_RATE);
        let bck_div = match if tx { rate & 0x3F } else { (rate >> 6) & 0x3F } {
            0 => 1,
            d => d,
        } as u64;
        let mut frame_bits = (self.bits_per_sample(tx) * self.channel_count(tx)) as u64;
        if tx && self.reg(CONF2) & CONF2_LCD_EN != 0 {
            // LCD WR runs at BCK/2; WRX2 makes it one write per BCK.
            frame_bits = if self.reg(CONF2) & CONF2_LCD_TX_WRX2 != 0 {
                1
            } else {
                2
            };
        }
        (module_hz / bck_div / frame_bits).clamp(1, u32::MAX as u64) as u32
    }

    /// CPU cycles (at flexe's fixed 240 MHz) one descriptor of `len` bytes
    /// takes.
    fn descriptor_cycles(&self, tx: bool, len: u32) -> u32 {
        let bytes_per_frame = self.bits_per_sample(tx).div_ceil(8) * self.channel_count(tx);
        let rate = self.sample_rate(tx);
        let from = [rate, bytes_per_frame, len];
        let n = (len.wrapping_mul(0x9E37_79B1) >> 29) as usize % DESCRIPTOR_MEMOS;
        memo(&self.descriptors[tx as usize][n], from, || {
            let bytes_per_second = rate as u64 * bytes_per_frame as u64;
            let cycles = if bytes_per_second != 0 {
                (len as u64 * 240_000_000).div_ceil(bytes_per_second)
            } else {
                100_000
            };
            cycles.clamp(1, i32::MAX as u64) as u32
        })
    }
}

pub struct I2s {
    pub port: [Port; PORT_COUNT],
    /// The bytes of the last TX buffer handed to the sink that was not
    /// contiguous, kept to reuse.
    tx_buffer: Vec<u8>,
}

impl I2s {
    pub fn new() -> I2s {
        I2s {
            port: [Port::new(), Port::new()],
            tx_buffer: Vec::new(),
        }
    }
}

impl Default for I2s {
    fn default() -> I2s {
        I2s::new()
    }
}

fn first_desc(link: u32) -> u32 {
    0x3FF0_0000 | (link & LINK_ADDR_MASK)
}

fn next_desc(next: u32) -> u32 {
    if next != 0 && next < 0x0010_0000 {
        0x3FF0_0000 | next
    } else {
        next
    }
}

/// Whether `len` bytes from `addr` are all mapped.
fn range_mapped(mem: &Memory, addr: u32, len: u32) -> bool {
    let mut addr = addr;
    let mut len = len;
    while len > 0 {
        let chunk = len.min(0x1000 - (addr & 0xFFF));
        if !mem.is_mapped(addr) {
            return false;
        }
        addr = addr.wrapping_add(chunk);
        len -= chunk;
    }
    true
}

fn read32(mem: &Memory, addr: u32) -> u32 {
    mem.ram_read32(addr).unwrap_or(0)
}

impl Peripherals {
    fn i2s_irq_update(&mut self, port: usize) {
        let s = &self.i2s.port[port];
        let status = s.int_raw & s.int_ena & INT_VALID_MASK;
        if status != 0 {
            self.assert_interrupt_status(INTR_SOURCES[port], status);
        } else {
            self.deassert_interrupt(INTR_SOURCES[port]);
        }
    }

    /// A descriptor failed: stop the link and raise the error status.
    fn i2s_descriptor_error(&mut self, port: usize, tx: bool) -> bool {
        let s = &mut self.i2s.port[port];
        if tx {
            s.int_raw |= INT_OUT_DSCR_ERR;
            s.tx_link_running = false;
            s.tx_active = false;
        } else {
            s.int_raw |= INT_IN_DSCR_ERR;
            s.rx_link_running = false;
            s.rx_active = false;
        }
        self.i2s_irq_update(port);
        false
    }

    fn i2s_process_tx_descriptor(&mut self, mem: &Memory, port: usize) -> bool {
        let desc = self.i2s.port[port].tx_desc;
        if desc == 0 || !range_mapped(mem, desc, 12) {
            return self.i2s_descriptor_error(port, true);
        }

        let ctrl = read32(mem, desc);
        let buf = read32(mem, desc + 4);
        let next = next_desc(read32(mem, desc + 8));
        let size = ctrl & DESC_SIZE_MASK;
        let len = (ctrl & DESC_LENGTH_MASK) >> DESC_LENGTH_SHIFT;
        let s = &mut self.i2s.port[port];
        s.regs[(OUTLINK_DSCR / 4) as usize] = desc;
        s.regs[(OUTLINK_DSCR_BF0 / 4) as usize] = next;
        s.regs[(OUTLINK_DSCR_BF1 / 4) as usize] = buf;

        if ctrl & DESC_OWNER == 0
            || len > size
            || len > DMA_MAX_BUFFER
            || (len != 0 && !range_mapped(mem, buf, len))
        {
            return self.i2s_descriptor_error(port, true);
        }

        if len != 0 && self.i2s_tx_sink.is_some() {
            let mut copy = std::mem::take(&mut self.i2s.tx_buffer);
            let data = match mem.bytes(buf, len) {
                Some(data) => data,
                None => {
                    mem.read_into(buf, len, &mut copy);
                    &copy
                }
            };
            let (rate, bits, channels) = (
                s.sample_rate(true),
                s.bits_per_sample(true),
                s.channel_count(true),
            );
            if let Some(sink) = &mut self.i2s_tx_sink {
                sink(port, data, rate, bits as u8, channels as u8);
            }
            self.i2s.tx_buffer = copy;
        }

        let s = &mut self.i2s.port[port];
        s.int_raw |= INT_OUT_DONE;
        if ctrl & DESC_EOF != 0 {
            s.regs[(OUT_EOF_DESC / 4) as usize] = desc;
            s.regs[(OUT_EOF_BUF / 4) as usize] = buf;
            s.int_raw |= INT_OUT_EOF;
        }
        if next == 0 {
            s.int_raw |= INT_OUT_TOTAL_EOF;
            s.tx_link_running = false;
            s.tx_active = false;
            s.tx_desc = 0;
        } else {
            s.tx_desc = next;
        }
        self.i2s_irq_update(port);
        true
    }

    fn i2s_process_rx_descriptor(&mut self, mem: &mut Memory, port: usize) -> bool {
        let desc = self.i2s.port[port].rx_desc;
        if desc == 0 || !range_mapped(mem, desc, 12) {
            return self.i2s_descriptor_error(port, false);
        }

        let mut ctrl = read32(mem, desc);
        let buf = read32(mem, desc + 4);
        let next = next_desc(read32(mem, desc + 8));
        let s = &mut self.i2s.port[port];
        // RX_EOF_NUM counts 32-bit FIFO words; lldesc sizes count bytes.
        let eof_bytes = s.reg(RXEOF_NUM) as u64 * 4;
        let mut len = ctrl & DESC_SIZE_MASK;
        if eof_bytes != 0 && len as u64 > eof_bytes {
            len = eof_bytes as u32;
        }
        s.regs[(INLINK_DSCR / 4) as usize] = desc;
        s.regs[(INLINK_DSCR_BF0 / 4) as usize] = next;
        s.regs[(INLINK_DSCR_BF1 / 4) as usize] = buf;

        if ctrl & DESC_OWNER == 0
            || len == 0
            || len > DMA_MAX_BUFFER
            || !range_mapped(mem, buf, len)
        {
            return self.i2s_descriptor_error(port, false);
        }

        for i in 0..len {
            let byte = s.rx_fifo.pop_front().unwrap_or(0);
            mem.ram_write8(buf + i, byte);
        }
        ctrl = (ctrl & !DESC_LENGTH_MASK) | ((len << DESC_LENGTH_SHIFT) & DESC_LENGTH_MASK);
        mem.ram_write32(desc, ctrl);

        s.regs[(IN_EOF_DESC / 4) as usize] = desc;
        s.int_raw |= INT_IN_DONE | INT_IN_SUC_EOF;
        if next == 0 {
            s.int_raw |= INT_IN_DSCR_EMPTY;
            s.rx_link_running = false;
            s.rx_active = false;
            s.rx_desc = 0;
        } else {
            s.rx_desc = next;
        }
        self.i2s_irq_update(port);
        true
    }

    /// Queue received bytes (flexe `periph_i2s_rx_push`); returns how many
    /// fit.
    pub fn i2s_rx_push(&mut self, port: usize, data: &[u8]) -> usize {
        let fifo = &mut self.i2s.port[port].rx_fifo;
        let accepted = data.len().min(RX_FIFO_SIZE - fifo.len());
        fifo.extend(&data[..accepted]);
        accepted
    }

    fn i2s_arm_event(&mut self, mem: &Memory, port: usize, tx: bool) {
        let s = &mut self.i2s.port[port];
        let (desc, active) = if tx {
            (s.tx_desc, s.tx_active)
        } else {
            (s.rx_desc, s.rx_active)
        };
        if !active || desc == 0 || !range_mapped(mem, desc, 4) {
            if tx {
                s.tx_event_armed = false;
            } else {
                s.rx_event_armed = false;
            }
            return;
        }

        let ctrl = read32(mem, desc);
        let len = if tx {
            (ctrl & DESC_LENGTH_MASK) >> DESC_LENGTH_SHIFT
        } else {
            ctrl & DESC_SIZE_MASK
        };
        let cycles = s.descriptor_cycles(tx, if len != 0 { len } else { 4 });
        let ccount = self.ccounts();
        let next = self.event_clock.now(ccount) + cycles as u64;
        let s = &mut self.i2s.port[port];
        if tx {
            s.next_tx_cycle = next;
            s.tx_event_armed = true;
        } else {
            s.next_rx_cycle = next;
            s.rx_event_armed = true;
        }
        self.i2s_kick(mem);
    }

    /// flexe's `i2s_kick` recomputes only the PRO CPU's next event.
    fn i2s_kick(&mut self, mem: &Memory) {
        self.kick_cores(mem, EventSource::I2s, &[0]);
    }

    /// flexe `periph_set_apll_frequency`: rates on the APLL re-arm.
    pub fn set_apll_frequency(&mut self, mem: &Memory, hz: u32) {
        for port in 0..PORT_COUNT {
            let s = &mut self.i2s.port[port];
            s.apll_hz = hz;
            if s.reg(CLKM_CONF) & CLKM_APLL == 0 {
                continue;
            }
            let (tx, rx) = (s.tx_active, s.rx_active);
            if tx {
                self.i2s_arm_event(mem, port, true);
            }
            if rx {
                self.i2s_arm_event(mem, port, false);
            }
        }
    }

    fn i2s_ring_descriptor_count(&self, mem: &Memory, first: u32) -> u32 {
        let mut desc = first;
        for count in 1..=DMA_MAX_DESCRIPTORS {
            if !range_mapped(mem, desc, 12) {
                return 0;
            }
            let next = next_desc(read32(mem, desc + 8));
            if next == first || next == 0 || next == desc {
                return count;
            }
            desc = next;
        }
        DMA_MAX_DESCRIPTORS
    }

    /// flexe `i2s_seed_ring`. With no compatibility ISR registered (none is,
    /// without an ELF) it completes exactly one descriptor up front.
    fn i2s_seed_ring(&mut self, mem: &mut Memory, port: usize, tx: bool) {
        let s = &self.i2s.port[port];
        let first = if tx { s.tx_desc } else { s.rx_desc };
        self.i2s_ring_descriptor_count(mem, first);
        if tx {
            self.i2s_process_tx_descriptor(mem, port);
        } else {
            self.i2s_process_rx_descriptor(mem, port);
        }
    }

    fn i2s_refresh_active(&mut self, mem: &mut Memory, port: usize) {
        let s = &self.i2s.port[port];
        let conf = s.reg(CONF);
        let dma = s.reg(FIFO_CONF) & FIFO_DSCR_EN != 0;
        let tx_active = dma && s.tx_link_running && conf & CONF_TX_START != 0;
        let rx_active = dma && s.rx_link_running && conf & CONF_RX_START != 0;

        if tx_active && !s.tx_active {
            self.i2s.port[port].tx_active = true;
            self.i2s_seed_ring(mem, port, true);
            if self.i2s.port[port].tx_active {
                self.i2s_arm_event(mem, port, true);
            }
        } else if !tx_active {
            let s = &mut self.i2s.port[port];
            s.tx_active = false;
            s.tx_event_armed = false;
        }

        let s = &self.i2s.port[port];
        if rx_active && !s.rx_active {
            self.i2s.port[port].rx_active = true;
            self.i2s_seed_ring(mem, port, false);
            if self.i2s.port[port].rx_active {
                self.i2s_arm_event(mem, port, false);
            }
        } else if !rx_active {
            let s = &mut self.i2s.port[port];
            s.rx_active = false;
            s.rx_event_armed = false;
        }
        self.i2s_kick(mem);
    }

    pub(super) fn i2s_next_fire(&mut self, core: usize) -> u32 {
        let mut best = None;
        for s in &self.i2s.port {
            for (armed, cycle) in [
                (s.tx_event_armed, s.next_tx_cycle),
                (s.rx_event_armed, s.next_rx_cycle),
            ] {
                if armed && best.is_none_or(|b| cycle < b) {
                    best = Some(cycle);
                }
            }
        }
        match best {
            None => u32::MAX,
            Some(deadline) => {
                let ccount = self.ccounts();
                self.event_clock.deadline_ccount(ccount, core, deadline)
            }
        }
    }

    pub(super) fn i2s_eval_events(&mut self, mem: &mut Memory) {
        let ccount = self.ccounts();
        let now = self.event_clock.now(ccount);
        for port in 0..PORT_COUNT {
            let s = &mut self.i2s.port[port];
            if s.tx_event_armed && now >= s.next_tx_cycle {
                s.tx_event_armed = false;
                self.i2s_process_tx_descriptor(mem, port);
                if self.i2s.port[port].tx_active {
                    self.i2s_arm_event(mem, port, true);
                }
            }

            let s = &mut self.i2s.port[port];
            if s.rx_event_armed && now >= s.next_rx_cycle {
                s.rx_event_armed = false;
                self.i2s_process_rx_descriptor(mem, port);
                if self.i2s.port[port].rx_active {
                    self.i2s_arm_event(mem, port, false);
                }
            }
        }
    }

    pub(super) fn i2s_read(&mut self, addr: u32) -> u32 {
        let port = (addr >= I2S1_BASE) as usize;
        let off = addr - if port == 1 { I2S1_BASE } else { I2S0_BASE };
        if off & 3 != 0 || off >= REG_FILE_SIZE {
            return 0;
        }

        let s = &self.i2s.port[port];
        match off {
            INT_RAW => s.int_raw,
            INT_ST => s.int_raw & s.int_ena,
            INT_ENA => s.int_ena,
            INT_CLR => 0,
            OUT_LINK => {
                (s.reg(off) & LINK_ADDR_MASK) | if s.tx_link_running { 0 } else { LINK_PARK }
            }
            IN_LINK => {
                (s.reg(off) & LINK_ADDR_MASK) | if s.rx_link_running { 0 } else { LINK_PARK }
            }
            STATE => (1 << 2) | (1 << 1) | !s.tx_active as u32,
            _ => s.reg(off),
        }
    }

    pub(super) fn i2s_write(&mut self, mem: &mut Memory, addr: u32, val: u32) {
        let port = (addr >= I2S1_BASE) as usize;
        let off = addr - if port == 1 { I2S1_BASE } else { I2S0_BASE };
        if off & 3 != 0 || off >= REG_FILE_SIZE {
            return;
        }

        let s = &mut self.i2s.port[port];
        match off {
            INT_RAW | INT_ST | OUT_EOF_DESC | IN_EOF_DESC | OUT_EOF_BUF | INLINK_DSCR
            | INLINK_DSCR_BF0 | INLINK_DSCR_BF1 | OUTLINK_DSCR | OUTLINK_DSCR_BF0
            | OUTLINK_DSCR_BF1 | STATE => {}
            INT_ENA => {
                s.int_ena = val & INT_VALID_MASK;
                self.i2s_irq_update(port);
            }
            INT_CLR => {
                s.int_raw &= !(val & INT_VALID_MASK);
                self.i2s_irq_update(port);
            }
            OUT_LINK | IN_LINK => {
                s.regs[(off / 4) as usize] = val & LINK_ADDR_MASK;
                let tx = off == OUT_LINK;
                let (desc, running) = if tx {
                    (&mut s.tx_desc, &mut s.tx_link_running)
                } else {
                    (&mut s.rx_desc, &mut s.rx_link_running)
                };
                if val & LINK_STOP != 0 {
                    *running = false;
                } else if val & (LINK_START | LINK_RESTART) != 0 {
                    *desc = first_desc(val);
                    *running = true;
                }
                self.i2s_refresh_active(mem, port);
            }
            CONF => {
                s.regs[(off / 4) as usize] = val;
                if val & 0b0101 != 0 {
                    s.tx_desc = first_desc(s.reg(OUT_LINK));
                }
                if val & 0b1010 != 0 {
                    s.rx_desc = first_desc(s.reg(IN_LINK));
                }
                self.i2s_refresh_active(mem, port);
            }
            LC_CONF => {
                s.regs[(off / 4) as usize] = val;
                if val & 2 != 0 {
                    s.tx_desc = first_desc(s.reg(OUT_LINK));
                }
                if val & 1 != 0 {
                    s.rx_desc = first_desc(s.reg(IN_LINK));
                }
            }
            FIFO_CONF => {
                s.regs[(off / 4) as usize] = val;
                self.i2s_refresh_active(mem, port);
            }
            CONF2 | CLKM_CONF | SAMPLE_RATE => {
                s.regs[(off / 4) as usize] = val;
                let (tx, rx) = (s.tx_active, s.rx_active);
                if tx {
                    self.i2s_arm_event(mem, port, true);
                }
                if rx {
                    self.i2s_arm_event(mem, port, false);
                }
            }
            _ => s.regs[(off / 4) as usize] = val,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Descriptors' times are remembered by length: they are what a port that
    /// remembers none works out, whatever else is set.
    #[test]
    fn remembered_descriptor_times_hold() {
        let mut port = Port::new();
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        for _ in 0..100_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (what, value) = (seed >> 60, (seed >> 16) as u32);
            match what {
                0 => port.regs[(CLKM_CONF / 4) as usize] = value,
                1 => port.regs[(SAMPLE_RATE / 4) as usize] = value,
                2 => port.regs[(CONF2 / 4) as usize] = value,
                3 => port.regs[(CONF / 4) as usize] = value,
                4 => port.apll_hz = value,
                _ => {
                    // Often one of a few, as in a ring.
                    let len = [640, 160, value & 0xFFC, 44][value as usize >> 30];
                    let tx = value & 1 << 20 != 0;
                    let fresh = Port {
                        regs: port.regs,
                        apll_hz: port.apll_hz,
                        ..Port::new()
                    };
                    let time = fresh.descriptor_cycles(tx, len);
                    assert_eq!(port.descriptor_cycles(tx, len), time, "{len} bytes");
                }
            }
        }
    }
}
