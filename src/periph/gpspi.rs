//! SPI2/SPI3, the general-purpose SPI masters (flexe `gp_spi_*` in
//! `spi_display.c`, ESP32 layout). Nothing is attached to them in the Agon
//! VDP, so a user transaction completes at once and moves no data. Their
//! DMA engines are not ported: starting a link only records the register.

use super::Peripherals;

pub const HOST_BASES: [u32; 2] = [0x3FF6_4000, 0x3FF6_5000];
const REGISTER_SIZE: u32 = 0x1000;
const INTR_SOURCES: [usize; 2] = [30, 31];
const DATE_RESET: u32 = 0x0160_4270;

const CMD: u32 = 0x000;
const ADDR: u32 = 0x004;
const USER: u32 = 0x01C;
const USER1: u32 = 0x020;
const USER2: u32 = 0x024;
const MOSI_DLEN: u32 = 0x028;
const MISO_DLEN: u32 = 0x02C;
const PIN: u32 = 0x034;
const SLAVE: u32 = 0x038;
const W0: u32 = 0x080;
const EXT2: u32 = 0x0F8;
const DMA_CONF: u32 = 0x100;
const DMA_OUT_LINK: u32 = 0x104;
const DMA_IN_LINK: u32 = 0x108;
const DMA_STATUS: u32 = 0x10C;
const DMA_INT_ENA: u32 = 0x110;
const DMA_INT_RAW: u32 = 0x114;
const DMA_INT_ST: u32 = 0x118;
const DMA_INT_CLR: u32 = 0x11C;
/// IN_ERR_EOF_DES … OUTLINK_DSCR_BF1: DMA status, never set unported.
const DMA_DESCRIPTORS: std::ops::RangeInclusive<u32> = 0x120..=0x144;
const DATE: u32 = 0x3FC;

const CMD_USR: u32 = 1 << 18;
const CMD_DEDICATED_MASK: u32 = 0xFFFF_0000 & !CMD_USR;
const FSM_COMMAND: u32 = 2;
const TRANS_DONE: u32 = 1 << 4;
const TRANS_INTEN: u32 = 1 << 9;
const DMA_IN_RST: u32 = 1 << 2;
const DMA_OUT_RST: u32 = 1 << 3;
const DMA_LINK_ADDR_MASK: u32 = 0x000F_FFFF;
const DMA_LINK_STOP: u32 = 1 << 28;
const DMA_LINK_START: u32 = 1 << 29;
const DMA_INT_MASK: u32 = 0x1FF;

#[derive(Clone, Copy)]
pub struct GpSpi {
    addr: u32,
    user: u32,
    user1: u32,
    user2: u32,
    mosi_dlen: u32,
    miso_dlen: u32,
    pin: u32,
    slave: u32,
    trans_done: bool,
    /// One read of EXT2 sees a dedicated command in flight.
    fsm_observation: u32,
    w: [u32; 16],
    dma_conf: u32,
    dma_out_link: u32,
    dma_in_link: u32,
    dma_int_ena: u32,
    dma_int_raw: u32,
    date: u32,
}

impl GpSpi {
    pub fn new() -> GpSpi {
        GpSpi {
            addr: 0,
            user: 0,
            user1: 0,
            user2: 0,
            mosi_dlen: 0,
            miso_dlen: 0,
            pin: 0x7,
            slave: 0,
            trans_done: false,
            fsm_observation: 0,
            w: [0; 16],
            dma_conf: 0,
            dma_out_link: 0,
            dma_in_link: 0,
            dma_int_ena: 0,
            dma_int_raw: 0,
            date: DATE_RESET,
        }
    }
}

impl Default for GpSpi {
    fn default() -> GpSpi {
        GpSpi::new()
    }
}

fn decode(addr: u32) -> Option<(usize, u32)> {
    HOST_BASES
        .iter()
        .position(|&b| addr.wrapping_sub(b) < REGISTER_SIZE)
        .map(|i| (i, addr - HOST_BASES[i]))
}

impl Peripherals {
    fn gp_spi_intr_update(&mut self, h: usize) {
        let s = &self.gp_spi[h];
        let active =
            (s.trans_done && s.slave & TRANS_INTEN != 0) || s.dma_int_raw & s.dma_int_ena != 0;
        if active {
            self.assert_interrupt(INTR_SOURCES[h]);
        } else {
            self.deassert_interrupt(INTR_SOURCES[h]);
        }
    }

    /// flexe `gp_spi_transact` with no device selected: TRANS_DONE drops,
    /// then rises as the transfer completes at once.
    fn gp_spi_transact(&mut self, h: usize) {
        self.gp_spi[h].trans_done = false;
        self.gp_spi_intr_update(h);
        self.gp_spi[h].trans_done = true;
        self.gp_spi_intr_update(h);
    }

    pub(super) fn gp_spi_read(&mut self, addr: u32) -> u32 {
        let Some((h, off)) = decode(addr) else {
            return 0;
        };

        let s = &mut self.gp_spi[h];
        match off {
            CMD => 0,
            ADDR => s.addr,
            USER => s.user,
            USER1 => s.user1,
            USER2 => s.user2,
            MOSI_DLEN => s.mosi_dlen,
            MISO_DLEN => s.miso_dlen,
            PIN => s.pin,
            SLAVE => s.slave | if s.trans_done { TRANS_DONE } else { 0 },
            EXT2 => std::mem::take(&mut s.fsm_observation),
            DMA_CONF => s.dma_conf,
            DMA_OUT_LINK => s.dma_out_link,
            DMA_IN_LINK => s.dma_in_link,
            DMA_STATUS => {
                (if s.dma_out_link & DMA_LINK_START != 0 {
                    2
                } else {
                    0
                }) | (if s.dma_in_link & DMA_LINK_START != 0 {
                    1
                } else {
                    0
                })
            }
            DMA_INT_ENA => s.dma_int_ena,
            DMA_INT_RAW => s.dma_int_raw,
            DMA_INT_ST => s.dma_int_raw & s.dma_int_ena,
            DMA_INT_CLR => 0,
            DATE => s.date,
            _ if DMA_DESCRIPTORS.contains(&off) => 0,
            W0..0x0C0 => s.w[((off - W0) / 4) as usize],
            _ => 0,
        }
    }

    pub(super) fn gp_spi_write(&mut self, addr: u32, val: u32) {
        let Some((h, off)) = decode(addr) else {
            return;
        };

        let s = &mut self.gp_spi[h];
        match off {
            CMD => {
                if val & CMD_USR != 0 {
                    self.gp_spi_transact(h);
                }
                if val & CMD_DEDICATED_MASK != 0 {
                    self.gp_spi[h].fsm_observation = FSM_COMMAND;
                }
            }
            ADDR => s.addr = val,
            USER => s.user = val,
            USER1 => s.user1 = val,
            USER2 => s.user2 = val,
            MOSI_DLEN => s.mosi_dlen = val,
            MISO_DLEN => s.miso_dlen = val,
            PIN => s.pin = val,
            // TRANS_DONE is writable both ways: spi_master sets it to raise
            // the interrupt that starts its first transaction.
            SLAVE => {
                s.slave = val & !TRANS_DONE;
                s.trans_done = val & TRANS_DONE != 0;
                self.gp_spi_intr_update(h);
            }
            DMA_CONF => {
                s.dma_conf = val;
                if val & DMA_OUT_RST != 0 {
                    s.dma_out_link &= !DMA_LINK_START;
                }
                if val & DMA_IN_RST != 0 {
                    s.dma_in_link &= !DMA_LINK_START;
                }
            }
            DMA_OUT_LINK | DMA_IN_LINK => {
                let link = if off == DMA_OUT_LINK {
                    &mut s.dma_out_link
                } else {
                    &mut s.dma_in_link
                };
                *link = val & (DMA_LINK_ADDR_MASK | DMA_LINK_START);
                if val & DMA_LINK_STOP != 0 {
                    *link &= !DMA_LINK_START;
                }
            }
            DMA_INT_ENA => {
                s.dma_int_ena = val & DMA_INT_MASK;
                self.gp_spi_intr_update(h);
            }
            DMA_INT_CLR => {
                s.dma_int_raw &= !(val & DMA_INT_MASK);
                self.gp_spi_intr_update(h);
            }
            W0..0x0C0 => s.w[((off - W0) / 4) as usize] = val,
            _ => {}
        }
    }
}
