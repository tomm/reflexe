//! UART0/1/2 (flexe UART section). As in flexe, a transmitted byte leaves at
//! once: the TX FIFO always reads empty, and TXFIFO_EMPTY/TX_DONE are raised
//! as each byte goes. Received bytes come from the host ([`inject`]) into a
//! 128-byte FIFO; the RX timeout runs as a deferred event at the baud rate.
//!
//! [`inject`]: Peripherals::uart_rx_inject

use super::Peripherals;
use super::deferred::Deferred;
use crate::mem::Memory;

pub const UART_BASES: [u32; UART_COUNT] = [0x3FF4_0000, 0x3FF5_0000, 0x3FF6_E000];
pub const UART_COUNT: usize = 3;
pub const REGISTER_SIZE: u32 = 0x100;
const INTR_SOURCES: [usize; UART_COUNT] = [34, 35, 36];

const RX_FIFO_SIZE: usize = 128;
const INT_VALID_MASK: u32 = 0x7FFFF;
const RX_FULL_THRESHOLD_MASK: u32 = 0x7F;
const RX_TIMEOUT_ENABLE: u32 = 1 << 31;
const RX_FLOW_THRESHOLD_SHIFT: u32 = 16;
const RX_FLOW_THRESHOLD_MASK: u32 = 0x7F;
const RX_FLOW_ENABLE: u32 = 1 << 23;
const MEM_RX_STATUS: u32 = 0x60;
const FIFO_ADDRESS_MASK: u32 = 0x7FF;
const MEM_RX_READ_SHIFT: u32 = 2;
const MEM_RX_WRITE_SHIFT: u32 = 13;
const DATE: u32 = 0x78;
const DATE_RESET: u32 = 0x1512_2500;

const FIFO: u32 = 0x00;
const INT_RAW: u32 = 0x04;
const INT_ST: u32 = 0x08;
const INT_ENA: u32 = 0x0C;
const INT_CLR: u32 = 0x10;
const CLKDIV: u32 = 0x14;
const STATUS: u32 = 0x1C;
const CONF0: u32 = 0x20;
const CONF1: u32 = 0x24;

const INT_RXFIFO_FULL: u32 = 1 << 0;
const INT_TXFIFO_EMPTY: u32 = 1 << 1;
const INT_RXFIFO_OVF: u32 = 1 << 4;
const INT_RXFIFO_TOUT: u32 = 1 << 8;
const INT_TX_DONE: u32 = 1 << 14;

/// Where transmitted bytes go: (UART, byte).
pub type TxSink = Box<dyn FnMut(usize, u8)>;

pub struct Uart {
    rx: [u8; RX_FIFO_SIZE],
    rx_head: usize,
    rx_tail: usize,
    rx_count: usize,
    shadow: [u32; (REGISTER_SIZE / 4) as usize],
    int_raw: u32,
    int_ena: u32,
    /// Bytes transmitted and received, for reports.
    pub tx_bytes: u64,
    pub rx_bytes: u64,
}

impl Uart {
    fn new() -> Uart {
        let mut u = Uart {
            rx: [0; RX_FIFO_SIZE],
            rx_head: 0,
            rx_tail: 0,
            rx_count: 0,
            shadow: [0; (REGISTER_SIZE / 4) as usize],
            int_raw: 0,
            int_ena: 0,
            tx_bytes: 0,
            rx_bytes: 0,
        };
        u.shadow[(DATE / 4) as usize] = DATE_RESET;
        u
    }

    fn reg(&self, off: u32) -> u32 {
        self.shadow[(off / 4) as usize]
    }

    /// flexe `uart_refresh_level_conditions`.
    fn refresh_level_conditions(&mut self) {
        let full_threshold = self.reg(CONF1) & RX_FULL_THRESHOLD_MASK;
        if full_threshold > 0 && self.rx_count as u32 >= full_threshold {
            self.int_raw |= INT_RXFIFO_FULL;
        }
        if self.int_ena & INT_TXFIFO_EMPTY != 0 {
            self.int_raw |= INT_TXFIFO_EMPTY;
        }
    }
}

pub fn new_uarts() -> [Uart; UART_COUNT] {
    [Uart::new(), Uart::new(), Uart::new()]
}

/// The UART answering `addr`, and the register offset.
fn decode(addr: u32) -> Option<(usize, u32)> {
    UART_BASES
        .iter()
        .position(|&base| addr.wrapping_sub(base) < REGISTER_SIZE)
        .map(|n| (n, addr - UART_BASES[n]))
}

impl Peripherals {
    /// flexe `uart_intr_update`. The classic ESP32 never gates or resets a
    /// UART's clock in flexe, so a UART is always active.
    fn uart_intr_update(&mut self, n: usize) {
        let status = self.uart[n].int_raw & self.uart[n].int_ena;
        if status != 0 {
            self.assert_interrupt_status(INTR_SOURCES[n], status);
        } else {
            self.deassert_interrupt(INTR_SOURCES[n]);
        }
    }

    /// flexe `uart_rx_timeout_fire`.
    pub(super) fn uart_rx_timeout_fire(&mut self, n: usize) {
        let u = &mut self.uart[n];
        if u.rx_count != 0 && u.reg(CONF1) & RX_TIMEOUT_ENABLE != 0 {
            u.int_raw |= INT_RXFIFO_TOUT;
            self.uart_intr_update(n);
        }
    }

    /// flexe `uart_arm_rx_timeout`: (re)start the RX timeout, which
    /// counts `threshold` symbol times on the baud clock.
    fn uart_arm_rx_timeout(&mut self, mem: &Memory, n: usize) {
        self.cancel_deferred(mem, Deferred::UartRxTimeout(n));

        let u = &self.uart[n];
        let conf1 = u.reg(CONF1);
        if u.rx_count == 0 || conf1 & RX_TIMEOUT_ENABLE == 0 {
            return;
        }

        let threshold = ((conf1 >> 24) & 127) as u64;
        let clkdiv = u.reg(CLKDIV);
        let divider16 = (((clkdiv & 0xFFFFF) as u64) << 4) | ((clkdiv >> 20) & 15) as u64;

        // ESP-IDF 4.4 uart_ll_set_rx_tout: an APB-clocked threshold counts
        // baud/8; REF_TICK's has an eightfold hardware workaround.
        let apb = u.reg(CONF0) & (1 << 27) != 0;
        let numerator = divider16 * threshold * if apb { 8 } else { 1 };
        let denominator = if apb { 16 * 80 } else { 16 * 8 };
        let delay_us = numerator.div_ceil(denominator).max(1);
        self.schedule_deferred_us(mem, delay_us, Deferred::UartRxTimeout(n));
    }

    /// flexe `uart_emit_tx_byte` for a FIFO write.
    fn uart_emit_tx_byte(&mut self, n: usize, byte: u8) {
        self.uart[n].tx_bytes += 1;
        if let Some(sink) = self.uart_tx_sink.as_mut() {
            sink(n, byte);
        }

        // The byte has already left flexe's zero-depth FIFO.
        self.uart[n].int_raw |= INT_TXFIFO_EMPTY | INT_TX_DONE;
        self.uart_intr_update(n);
    }

    pub(super) fn uart_read(&mut self, mem: &Memory, addr: u32) -> u32 {
        let Some((n, off)) = decode(addr) else {
            return 0;
        };

        let u = &mut self.uart[n];
        match off {
            FIFO => {
                if u.rx_count == 0 {
                    return 0;
                }
                let byte = u.rx[u.rx_tail];
                u.rx_tail = (u.rx_tail + 1) % RX_FIFO_SIZE;
                u.rx_count -= 1;
                if u.rx_count == 0 {
                    self.cancel_deferred(mem, Deferred::UartRxTimeout(n));
                }
                byte as u32
            }
            INT_RAW => u.int_raw,
            INT_ST => u.int_raw & u.int_ena,
            INT_ENA => u.int_ena,
            INT_CLR => 0,
            // The TX FIFO drains at once.
            STATUS => u.rx_count as u32,
            MEM_RX_STATUS => {
                ((u.rx_tail as u32 & FIFO_ADDRESS_MASK) << MEM_RX_READ_SHIFT)
                    | ((u.rx_head as u32 & FIFO_ADDRESS_MASK) << MEM_RX_WRITE_SHIFT)
            }
            _ => u.reg(off),
        }
    }

    pub(super) fn uart_write(&mut self, mem: &Memory, addr: u32, val: u32) {
        let Some((n, off)) = decode(addr) else {
            return;
        };

        match off {
            FIFO => self.uart_emit_tx_byte(n, val as u8),
            INT_ENA => {
                // Enabling TXFIFO_EMPTY while the FIFO is empty raises it.
                self.uart[n].int_ena = val & INT_VALID_MASK;
                self.uart[n].refresh_level_conditions();
                self.uart_intr_update(n);
            }
            INT_CLR => {
                self.uart[n].int_raw &= !(val & INT_VALID_MASK);
                if val & INT_RXFIFO_TOUT != 0 {
                    self.uart_arm_rx_timeout(mem, n);
                }

                // FIFO threshold and TX empty are level-triggered.
                self.uart[n].refresh_level_conditions();
                self.uart_intr_update(n);
            }
            _ => {
                self.uart[n].shadow[(off / 4) as usize] = val;
                if off == CONF1 {
                    self.uart[n].refresh_level_conditions();
                    self.uart_arm_rx_timeout(mem, n);
                    self.uart_intr_update(n);
                }
            }
        }
    }

    /// flexe `periph_uart_rx_inject_num`: bytes that have arrived on UART
    /// `n`'s RX line. Returns how many the FIFO took.
    pub fn uart_rx_inject(&mut self, mem: &Memory, n: usize, data: &[u8]) -> usize {
        if n >= UART_COUNT {
            return 0;
        }

        let u = &mut self.uart[n];
        let mut accepted = 0;
        while accepted < data.len() && u.rx_count < RX_FIFO_SIZE {
            u.rx[u.rx_head] = data[accepted];
            u.rx_head = (u.rx_head + 1) % RX_FIFO_SIZE;
            u.rx_count += 1;
            accepted += 1;
        }
        u.rx_bytes += accepted as u64;

        // Injected bytes have already arrived: short packets get their
        // timeout from now, longer bursts also reach the FIFO threshold.
        u.refresh_level_conditions();
        if accepted > 0 {
            self.uart_arm_rx_timeout(mem, n);
        }
        if accepted < data.len() {
            self.uart[n].int_raw |= INT_RXFIFO_OVF;
        }
        self.uart_intr_update(n);
        accepted
    }

    /// UART `n`'s RTS threshold, if the firmware enabled hardware flow
    /// control (CONF1 `rx_flow_en`): RTS goes high while the RX FIFO holds
    /// more than this (`rx_flow_thrhd`). flexe does not model RTS.
    pub fn uart_rx_flow_threshold(&self, n: usize) -> Option<usize> {
        let conf1 = self.uart.get(n)?.reg(CONF1);
        (conf1 & RX_FLOW_ENABLE != 0)
            .then_some(((conf1 >> RX_FLOW_THRESHOLD_SHIFT) & RX_FLOW_THRESHOLD_MASK) as usize)
    }

    pub fn uart_rx_pending(&self, n: usize) -> usize {
        self.uart.get(n).map_or(0, |u| u.rx_count)
    }
}
