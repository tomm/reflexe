//! SPI0/SPI1, the controllers in front of the flash and PSRAM buses (flexe
//! `spi_mem.c`, ESP32 layout). Commands complete at once. The NOR model
//! reads, programs and erases both flash backings; the quad PSRAM model
//! reads and writes the PSRAM backing.

use super::Peripherals;
use crate::mem::Memory;
use crate::target::Backing;

/// SPI0 (cache) and SPI1 (firmware flash access).
pub const HOST_BASES: [u32; 2] = [0x3FF4_3000, 0x3FF4_2000];
const REGISTER_SIZE: u32 = 0x1000;
const REGISTER_WORDS: usize = 64;
const BUFFER_WORDS: usize = 16;

const STATUS: u32 = 0x010;
const USER: u32 = 0x01C;
const USER1: u32 = 0x020;
const USER2: u32 = 0x024;
const MOSI_DLEN: u32 = 0x028;
const MISO_DLEN: u32 = 0x02C;
const PIN: u32 = 0x034;
const FSM: u32 = 0x0F8;
const BUFFER: u32 = 0x080;
const DATE: u32 = 0x3FC;
const DLEN_MASK: u32 = 0x00FF_FFFF;
const USER_RESET: u32 = 0x8000_0040;
const USER1_RESET: u32 = 0x5C00_0007;
const USER2_RESET: u32 = 0x7000_0000;
/// CS0 (flash) enabled; CS1 (PSRAM) and CS2 disabled.
const PIN_RESET: u32 = 0x6;
const DATE_RESET: u32 = 0x0160_4270;
const FLASH_CS: u32 = 0;
const PSRAM_CS: u32 = 1;
const PSRAM_ID: u64 = 0x0020_5D0D;

const CMD_FLASH_PE: u32 = 1 << 17;
const CMD_USR: u32 = 1 << 18;
const CMD_FLASH_HPM: u32 = 1 << 19;
const CMD_FLASH_RES: u32 = 1 << 20;
const CMD_FLASH_DP: u32 = 1 << 21;
const CMD_FLASH_CE: u32 = 1 << 22;
const CMD_FLASH_BE: u32 = 1 << 23;
const CMD_FLASH_SE: u32 = 1 << 24;
const CMD_FLASH_PP: u32 = 1 << 25;
const CMD_FLASH_WRSR: u32 = 1 << 26;
const CMD_FLASH_RDSR: u32 = 1 << 27;
const CMD_FLASH_RDID: u32 = 1 << 28;
const CMD_FLASH_WRDI: u32 = 1 << 29;
const CMD_FLASH_WREN: u32 = 1 << 30;
const CMD_FLASH_READ: u32 = 1 << 31;

const USER_MISO_HIGHPART: u32 = 1 << 24;
const USER_MOSI_HIGHPART: u32 = 1 << 25;
const USER_MOSI: u32 = 1 << 27;
const USER_MISO: u32 = 1 << 28;
const USER_ADDR: u32 = 1 << 30;
const USER_COMMAND: u32 = 1 << 31;

const SR_WIP: u8 = 1 << 0;
const SR_WEL: u8 = 1 << 1;

/// GD25Q32C SFDP (GigaDevice DS-00088 rev 4.1, tables 3-5); the GD25Q64C
/// differs only in the density byte at 0x37.
const GD25Q32C_SFDP: [u8; 100] = [
    0x53, 0x46, 0x44, 0x50, 0x00, 0x01, 0x01, 0xFF, 0x00, 0x00, 0x01, 0x09, 0x30, 0x00, 0x00,
    0xFF, //
    0xC8, 0x00, 0x01, 0x03, 0x60, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, //
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, //
    0xE5, 0x20, 0xF1, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x44, 0xEB, 0x08, 0x6B, 0x08, 0x3B, 0x42,
    0xBB, //
    0xEE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0xFF, 0x0C, 0x20, 0x0F,
    0x52, //
    0x10, 0xD8, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, //
    0x00, 0x36, 0x00, 0x27,
];

#[derive(Clone, Copy)]
struct Host {
    reg: [u32; REGISTER_WORDS],
    date: u32,
}

impl Host {
    fn new() -> Host {
        let mut reg = [0; REGISTER_WORDS];
        reg[(USER / 4) as usize] = USER_RESET;
        reg[(USER1 / 4) as usize] = USER1_RESET;
        reg[(USER2 / 4) as usize] = USER2_RESET;
        reg[(PIN / 4) as usize] = PIN_RESET;
        Host {
            reg,
            date: DATE_RESET,
        }
    }

    fn r(&self, off: u32) -> u32 {
        self.reg[(off / 4) as usize]
    }

    /// The first buffer word of the MOSI (`input` false) or MISO data.
    fn buffer_word(&self, input: bool) -> usize {
        let high = if input {
            USER_MISO_HIGHPART
        } else {
            USER_MOSI_HIGHPART
        };
        (BUFFER / 4) as usize + if self.r(USER) & high != 0 { 8 } else { 0 }
    }

    /// The data buffer from `word` on, as bytes.
    fn buffer_bytes(&self, word: usize) -> Vec<u8> {
        let end = (BUFFER / 4) as usize + BUFFER_WORDS;
        self.reg[word..end]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }

    /// flexe `spi_mem_data_bytes`.
    fn data_bytes(&self, dlen: u32, input: bool) -> usize {
        let high = if input {
            USER_MISO_HIGHPART
        } else {
            USER_MOSI_HIGHPART
        };
        let max = if self.r(USER) & high != 0 { 32 } else { 64 };
        let bits = (dlen & DLEN_MASK) + 1;
        (bits.div_ceil(8) as usize).min(max)
    }

    /// flexe `spi_mem_prepare_input` then a copy of `data` in: the whole
    /// buffer reads 0xFF past what the device returned.
    fn set_input(&mut self, data: &[u8]) {
        let base = (BUFFER / 4) as usize;
        self.reg[base..base + BUFFER_WORDS].fill(u32::MAX);
        let start = self.buffer_word(true) * 4;
        for (i, &b) in data.iter().enumerate() {
            let at = start + i;
            if at >= (base + BUFFER_WORDS) * 4 {
                break;
            }
            let w = &mut self.reg[at / 4];
            let shift = (at % 4) * 8;
            *w = (*w & !(0xFF << shift)) | (b as u32) << shift;
        }
    }

    fn set_input_u64(&mut self, value: u64, bytes: usize) {
        self.set_input(&value.to_le_bytes()[..bytes]);
    }
}

#[derive(Clone, Copy, Default)]
struct Nor {
    status: [u8; 3],
    powered_down: bool,
    address_4byte: bool,
    reset_armed: bool,
}

#[derive(Clone, Copy, Default)]
struct QuadPsram {
    qpi: bool,
    burst_32: bool,
    reset_armed: bool,
}

pub struct Spi {
    host: [Host; 2],
    flash: Nor,
    psram: QuadPsram,
    /// Physical flash ranges programmed or erased, (offset, length): code
    /// translated from them is stale (flexe `periph_flash_changed`).
    pub flash_changed: Vec<(u32, u32)>,
}

impl Spi {
    pub fn new() -> Spi {
        Spi {
            host: [Host::new(); 2],
            flash: Nor::default(),
            psram: QuadPsram::default(),
            flash_changed: Vec::new(),
        }
    }
}

impl Default for Spi {
    fn default() -> Spi {
        Spi::new()
    }
}

/// A decoded user-mode transaction (flexe `spi_mem_transaction_t`).
#[derive(Default)]
struct Transaction {
    opcode: u16,
    opcode_bits: u8,
    address: u32,
    mosi: Vec<u8>,
    miso_bytes: usize,
    opcode_valid: bool,
}

enum WriteResult {
    Allowed,
    Protected,
    Unsupported,
}

enum Device {
    None,
    Flash,
    Psram,
    Contention,
}

fn host_index(addr: u32) -> Option<(usize, u32)> {
    HOST_BASES
        .iter()
        .position(|&b| addr.wrapping_sub(b) < REGISTER_SIZE)
        .map(|i| (i, addr - HOST_BASES[i]))
}

fn known_offset(off: u32) -> bool {
    let off = off & !3;
    off <= 0x064 || (0x080..=0x0C0).contains(&off) || (0x0F0..=0x0FC).contains(&off) || off == DATE
}

fn is_gd25q32c(mem: &Memory) -> bool {
    mem.flash_jedec_id() == 0x0016_40C8 && mem.flash_physical_size() == 0x0040_0000
}

fn is_gd25q64c(mem: &Memory) -> bool {
    mem.flash_jedec_id() == 0x0017_40C8 && mem.flash_physical_size() == 0x0080_0000
}

/// SPI_ADDR holds the address phase left-aligned: the low byte-aligned
/// part of it after `consumed_bits` of command.
fn address_tail(value: u32, phase_bits: u32, consumed_bits: u32) -> u32 {
    if phase_bits > 32 || consumed_bits > phase_bits {
        return 0;
    }
    let keep = (phase_bits - consumed_bits) & !7;
    if keep == 0 {
        return 0;
    }
    let shift = 32 - consumed_bits - keep;
    let phase = value >> shift;
    if keep >= 32 {
        phase
    } else {
        phase & ((1 << keep) - 1)
    }
}

/// flexe `spi_mem_write_gate`: whether the GD25Q32C's block protection
/// (BP4..0, CMP) covers [offset, offset + bytes).
fn write_gate(flash: &Nor, mem: &Memory, offset: u32, bytes: u32) -> WriteResult {
    if !is_gd25q32c(mem) {
        // Another part's protection layout is unknown.
        return if flash.status[0] & 0x7C != 0 || flash.status[1] & 0x40 != 0 {
            WriteResult::Unsupported
        } else {
            WriteResult::Allowed
        };
    }

    let bp = (flash.status[0] as u32 >> 2) & 0x1F;
    let group = bp & 7;
    let cmp = flash.status[1] & 0x40 != 0;
    let size = mem.flash_physical_size();
    let (mut start, mut end) = (0, 0);
    if group == 0 || group == 7 {
        if (group == 0 && cmp) || (group == 7 && !cmp) {
            end = size;
        }
    } else {
        let length = if bp & 0x10 != 0 {
            0x1000 << if group > 4 { 3 } else { group - 1 }
        } else {
            0x10000 << (group - 1)
        };
        let bottom = bp & 0x08 != 0;
        (start, end) = match (cmp, bottom) {
            (true, true) => (length, size),
            (true, false) => (0, size - length),
            (false, true) => (0, length),
            (false, false) => (size - length, size),
        };
    }

    if bytes > 0 && offset < end && start < offset + bytes {
        WriteResult::Protected
    } else {
        WriteResult::Allowed
    }
}

impl Peripherals {
    /// Reset state that depends on the flash part.
    pub fn spi_attach(&mut self, mem: &Memory) {
        if is_gd25q32c(mem) {
            self.spi.flash.status[2] = 0x20; // DRV0
        }
    }

    pub(super) fn spi_read(&self, addr: u32) -> u32 {
        let Some((h, off)) = host_index(addr) else {
            return 0;
        };
        if !known_offset(off) {
            return 0;
        }

        let host = &self.spi.host[h];
        let off = off & !3;
        match off {
            // The command has completed and the state machine is idle.
            0 | FSM => 0,
            DATE => host.date,
            _ if off < (REGISTER_WORDS * 4) as u32 => host.r(off),
            _ => 0,
        }
    }

    pub(super) fn spi_write(&mut self, mem: &mut Memory, addr: u32, val: u32) {
        let Some((h, off)) = host_index(addr) else {
            return;
        };
        if !known_offset(off) {
            return;
        }

        let lane = off & 3;
        let off = off & !3;
        if off == 0 && lane == 0 {
            return self.spi_execute(mem, h, val);
        }
        if off == STATUS || off == FSM || off == DATE {
            return;
        }
        if off < (REGISTER_WORDS * 4) as u32 {
            // A narrow write lands its low byte in its lane.
            let reg = &mut self.spi.host[h].reg[(off / 4) as usize];
            if lane == 0 {
                *reg = val;
            } else {
                let shift = lane * 8;
                *reg = (*reg & !(0xFF << shift)) | (val & 0xFF) << shift;
            }
        }
    }

    /// flexe `spi_mem_execute`. A command nothing handled would reach
    /// flexe's catch-all handler, which only counts it.
    fn spi_execute(&mut self, mem: &mut Memory, h: usize, command: u32) {
        let _handled = if command & CMD_USR != 0 {
            self.spi_execute_user(mem, h)
        } else {
            self.spi_execute_dedicated(mem, h, command)
        };
    }

    fn spi_decode_user(&self, h: usize) -> Transaction {
        let host = &self.spi.host[h];
        let user = host.r(USER);
        let user1 = host.r(USER1);
        let user2 = host.r(USER2);
        let address = host.reg[1];

        let mut t = Transaction::default();
        let mut mosi = host.buffer_bytes(host.buffer_word(false));
        let mosi_bytes = if user & USER_MOSI != 0 {
            host.data_bytes(host.r(MOSI_DLEN), false)
        } else {
            0
        };
        if user & USER_MISO != 0 {
            t.miso_bytes = host.data_bytes(host.r(MISO_DLEN), true);
        }
        mosi.truncate(mosi_bytes);
        t.mosi = mosi;

        let address_bits = if user & USER_ADDR != 0 {
            ((user1 >> 26) & 0x3F) + 1
        } else {
            0
        };

        if user & USER_COMMAND != 0 {
            let command_bits = ((user2 >> 28) & 0xF) + 1;
            if command_bits == 8 || command_bits == 16 {
                t.opcode = if command_bits == 8 {
                    user2 as u8 as u16
                } else {
                    user2 as u16
                };
                t.opcode_bits = command_bits as u8;
                t.opcode_valid = true;
                t.address = address_tail(address, address_bits, 0);
                return t;
            }

            // ESP32's 32-Mbit PSRAM: a short all-zero command phase for
            // idle clocks, the opcode in the address phase's first byte.
            let command_mask = (1u32 << command_bits) - 1;
            if user2 & command_mask != 0 || address_bits < 8 {
                return t;
            }
        }

        if user & USER_ADDR != 0 && address_bits >= 8 {
            t.opcode = (address >> 24) as u16;
            t.opcode_bits = 8;
            t.opcode_valid = true;
            t.address = address_tail(address, address_bits, 8);
            return t;
        }

        // Raw MOSI data: leading zero bytes are padding, then the opcode.
        if user & USER_MOSI != 0
            && let Some(first) = t.mosi.iter().position(|&b| b != 0)
        {
            t.opcode = t.mosi[first] as u16;
            t.opcode_bits = 8;
            t.opcode_valid = true;
            t.mosi.drain(..=first);
        }
        t
    }

    fn spi_selected_device(&self, h: usize) -> Device {
        let disabled = self.spi.host[h].r(PIN);
        let flash = disabled & (1 << FLASH_CS) == 0;
        let psram = disabled & (1 << PSRAM_CS) == 0;
        match (flash, psram) {
            (true, true) => Device::Contention,
            (true, false) => Device::Flash,
            (false, true) => Device::Psram,
            (false, false) => Device::None,
        }
    }

    fn spi_execute_user(&mut self, mem: &mut Memory, h: usize) -> bool {
        let t = self.spi_decode_user(h);
        match self.spi_selected_device(h) {
            // The clocks still run with nothing selected.
            Device::None => {
                if t.miso_bytes > 0 {
                    self.spi.host[h].set_input(&[]);
                }
                true
            }
            _ if !t.opcode_valid => false,
            Device::Flash => self.spi_execute_flash(mem, h, &t),
            Device::Psram => self.spi_execute_psram(mem, h, &t),
            Device::Contention => false,
        }
    }

    fn spi_read_data(&mut self, mem: &Memory, h: usize, offset: u32, bytes: usize) {
        let size = mem.flash_physical_size();
        let data = if offset < size {
            let end = (offset as usize + bytes).min(size as usize);
            &mem.backing(Backing::FlashData)[offset as usize..end]
        } else {
            &[][..]
        };
        self.spi.host[h].set_input(data);
    }

    /// flexe `spi_mem_program`: NOR programming clears bits, within one
    /// 256-byte page.
    fn spi_program(&mut self, mem: &mut Memory, offset: u32, src: &[u8]) -> WriteResult {
        let size = mem.flash_physical_size();
        if offset >= size || src.is_empty() {
            return WriteResult::Allowed;
        }

        let page = offset & !0xFF;
        let gate = write_gate(&self.spi.flash, mem, page, 0x100);
        if !matches!(gate, WriteResult::Allowed) {
            return gate;
        }
        for (i, &b) in src.iter().enumerate() {
            let at = (page | ((offset + i as u32) & 0xFF)) as usize;
            mem.backing_mut(Backing::FlashData)[at] &= b;
            mem.backing_mut(Backing::FlashInsn)[at] &= b;
        }
        mem.note_backing_write(Backing::FlashData, page, 0x100);
        mem.note_backing_write(Backing::FlashInsn, page, 0x100);

        let first = (0x100 - (offset & 0xFF)).min(src.len() as u32);
        self.spi.flash_changed.push((offset, first));
        if src.len() as u32 > first {
            self.spi
                .flash_changed
                .push((page, src.len() as u32 - first));
        }
        WriteResult::Allowed
    }

    fn spi_erase(&mut self, mem: &mut Memory, offset: u32, size: u32) -> WriteResult {
        let flash_size = mem.flash_physical_size();
        if offset >= flash_size {
            return WriteResult::Allowed;
        }

        let size = size.min(flash_size - offset);
        let gate = write_gate(&self.spi.flash, mem, offset, size);
        if !matches!(gate, WriteResult::Allowed) {
            return gate;
        }
        let range = offset as usize..(offset + size) as usize;
        mem.backing_mut(Backing::FlashData)[range.clone()].fill(0xFF);
        mem.backing_mut(Backing::FlashInsn)[range].fill(0xFF);
        mem.note_backing_write(Backing::FlashData, offset, size);
        mem.note_backing_write(Backing::FlashInsn, offset, size);
        self.spi.flash_changed.push((offset, size));
        WriteResult::Allowed
    }

    /// A write-enabled program or erase; false when the part's protection
    /// layout is unknown.
    fn spi_nor_mutate(
        &mut self,
        mem: &mut Memory,
        op: impl FnOnce(&mut Self, &mut Memory) -> WriteResult,
    ) -> bool {
        if self.spi.flash.status[0] & SR_WEL != 0 {
            if matches!(op(self, mem), WriteResult::Unsupported) {
                return false;
            }
            self.spi.flash.status[0] &= !SR_WEL;
        }
        true
    }

    fn spi_execute_flash(&mut self, mem: &mut Memory, h: usize, t: &Transaction) -> bool {
        if t.opcode_bits != 8 {
            return false;
        }

        let opcode = t.opcode as u8;
        let offset = t.address;
        let flash = &mut self.spi.flash;
        let host = &mut self.spi.host[h];
        if flash.powered_down && opcode != 0xAB {
            host.set_input(&[]);
            return true;
        }

        let jedec = mem.flash_jedec_id();
        match opcode {
            // RDID, REMID
            0x9F | 0x90 => host.set_input(&jedec.to_le_bytes()),
            // Release power-down / electronic signature.
            0xAB => {
                flash.powered_down = false;
                host.set_input(&jedec.to_le_bytes());
            }
            0xB9 => flash.powered_down = true,
            0x05 => host.set_input(&(flash.status[0] as u32).to_le_bytes()),
            0x35 => host.set_input(&(flash.status[1] as u32).to_le_bytes()),
            0x15 => host.set_input(&(flash.status[2] as u32).to_le_bytes()),
            0x01 => {
                if flash.status[0] & SR_WEL != 0 && !t.mosi.is_empty() {
                    flash.status[0] =
                        (flash.status[0] & (SR_WIP | SR_WEL)) | (t.mosi[0] & !(SR_WIP | SR_WEL));
                    if t.mosi.len() >= 2 {
                        flash.status[1] = t.mosi[1];
                    }
                    flash.status[0] &= !SR_WEL;
                }
            }
            0x31 | 0x11 => {
                if flash.status[0] & SR_WEL != 0 && !t.mosi.is_empty() {
                    flash.status[if opcode == 0x31 { 1 } else { 2 }] = t.mosi[0];
                    flash.status[0] &= !SR_WEL;
                }
            }
            0x06 => flash.status[0] |= SR_WEL,
            0x04 => flash.status[0] &= !SR_WEL,
            // SFDP.
            0x5A => {
                let q64 = is_gd25q64c(mem);
                if !is_gd25q32c(mem) && !q64 {
                    return false;
                }
                let bytes: Vec<u8> = (0..t.miso_bytes as u32)
                    .map(|i| {
                        let a = offset + i;
                        match GD25Q32C_SFDP.get(a as usize) {
                            Some(_) if q64 && a == 0x37 => 0x03,
                            Some(&b) => b,
                            None => 0xFF,
                        }
                    })
                    .collect();
                host.set_input(&bytes);
            }
            0x03 | 0x0B | 0x3B | 0x6B | 0xBB | 0xEB => {
                self.spi_read_data(mem, h, offset, t.miso_bytes)
            }
            0x02 | 0x32 => {
                let src = t.mosi.clone();
                return self.spi_nor_mutate(mem, |p, m| p.spi_program(m, offset, &src));
            }
            0x20 => {
                return self.spi_nor_mutate(mem, |p, m| p.spi_erase(m, offset & !0xFFF, 0x1000));
            }
            0x52 => {
                return self.spi_nor_mutate(mem, |p, m| p.spi_erase(m, offset & !0x7FFF, 0x8000));
            }
            0xD8 => {
                return self.spi_nor_mutate(mem, |p, m| p.spi_erase(m, offset & !0xFFFF, 0x10000));
            }
            0x60 | 0xC7 => {
                let size = mem.flash_physical_size();
                return self.spi_nor_mutate(mem, |p, m| p.spi_erase(m, 0, size));
            }
            0x66 => flash.reset_armed = true,
            // RESET clears WIP/WEL and volatile modes, not protection,
            // quad-enable or drive strength.
            0x99 => {
                if flash.reset_armed {
                    flash.status[0] &= !(SR_WIP | SR_WEL);
                    if is_gd25q32c(mem) {
                        flash.status[1] &= 0x7B;
                        flash.status[2] &= 0x60;
                    }
                    flash.powered_down = false;
                    flash.address_4byte = false;
                    flash.reset_armed = false;
                }
            }
            0xB7 => flash.address_4byte = true,
            0xE9 => flash.address_4byte = false,
            _ => return false,
        }
        true
    }

    fn spi_execute_psram(&mut self, mem: &mut Memory, h: usize, t: &Transaction) -> bool {
        if t.opcode_bits != 8 {
            return false;
        }

        let psram = &mut self.spi.psram;
        let host = &mut self.spi.host[h];
        match t.opcode {
            0x9F => host.set_input_u64(PSRAM_ID, 8),
            // Read, fast read, quad fast read: the array wraps at its size.
            0x03 | 0x0B | 0xEB => {
                let array = mem.backing(Backing::Psram);
                if array.is_empty() {
                    host.set_input(&[]);
                } else {
                    let bytes: Vec<u8> = (0..t.miso_bytes)
                        .map(|i| array[(t.address as usize + i) % array.len()])
                        .collect();
                    host.set_input(&bytes);
                }
            }
            0x02 | 0x38 => {
                let array = mem.backing_mut(Backing::Psram);
                let len = array.len();
                if len != 0 {
                    for (i, &b) in t.mosi.iter().enumerate() {
                        array[(t.address as usize + i) % len] = b;
                    }
                }
            }
            0x35 => psram.qpi = true,
            0xF5 => psram.qpi = false,
            0x66 => psram.reset_armed = true,
            0x99 => {
                if psram.reset_armed {
                    *psram = QuadPsram::default();
                }
            }
            0xC0 => psram.burst_32 = !psram.burst_32,
            // The optional 2T training commands.
            0x5E | 0x5F => {}
            _ => return false,
        }
        true
    }

    /// flexe `spi_mem_execute_dedicated`: CMD's one-bit flash commands.
    fn spi_execute_dedicated(&mut self, mem: &mut Memory, h: usize, command: u32) -> bool {
        let mut handled = false;
        let addr = self.spi.host[h].reg[1];
        // The ESP32 packs the program length in the address's top byte.
        let offset = addr & 0x00FF_FFFF;
        let jedec = mem.flash_jedec_id();

        if command & CMD_FLASH_RDID != 0 {
            self.spi.host[h].set_input(&jedec.to_le_bytes());
            handled = true;
        }
        if command & CMD_FLASH_RDSR != 0 {
            let s = self.spi.flash.status;
            self.spi.host[h].reg[(STATUS / 4) as usize] =
                s[0] as u32 | (s[1] as u32) << 8 | (s[2] as u32) << 16;
            handled = true;
        }
        if command & CMD_FLASH_WRDI != 0 {
            self.spi.flash.status[0] &= !SR_WEL;
            handled = true;
        }
        if command & CMD_FLASH_WREN != 0 {
            self.spi.flash.status[0] |= SR_WEL;
            handled = true;
        }
        if command & CMD_FLASH_WRSR != 0 {
            let flash = &mut self.spi.flash;
            if flash.status[0] & SR_WEL != 0 {
                let host = &self.spi.host[h];
                let value = host.reg[host.buffer_word(false)];
                flash.status[0] =
                    (flash.status[0] & (SR_WIP | SR_WEL)) | (value as u8 & !(SR_WIP | SR_WEL));
                flash.status[1] = (value >> 8) as u8;
                flash.status[0] &= !SR_WEL;
            }
            handled = true;
        }
        if command & CMD_FLASH_READ != 0 {
            let host = &self.spi.host[h];
            let bytes = host.data_bytes(host.r(MISO_DLEN), true);
            self.spi_read_data(mem, h, offset, bytes);
            handled = true;
        }
        if command & CMD_FLASH_PP != 0 {
            let host = &self.spi.host[h];
            let mut bytes = (addr >> 24) as usize;
            if bytes == 0 {
                bytes = host.data_bytes(host.r(MOSI_DLEN), false);
            }
            let mut src = host.buffer_bytes(host.buffer_word(false));
            src.truncate(bytes.min(64));
            if !self.spi_nor_mutate(mem, |p, m| p.spi_program(m, offset, &src)) {
                return false;
            }
            handled = true;
        }
        for (bit, align, size) in [
            (CMD_FLASH_SE, 0xFFF, 0x1000),
            (CMD_FLASH_BE, 0xFFFF, 0x10000),
        ] {
            if command & bit != 0 {
                if !self.spi_nor_mutate(mem, |p, m| p.spi_erase(m, offset & !align, size)) {
                    return false;
                }
                handled = true;
            }
        }
        if command & CMD_FLASH_CE != 0 {
            let size = mem.flash_physical_size();
            if !self.spi_nor_mutate(mem, |p, m| p.spi_erase(m, 0, size)) {
                return false;
            }
            handled = true;
        }
        if command & CMD_FLASH_RES != 0 {
            self.spi.flash.powered_down = false;
            self.spi.host[h].reg[(STATUS / 4) as usize] = jedec;
            handled = true;
        }
        if command & CMD_FLASH_DP != 0 {
            self.spi.flash.powered_down = true;
            handled = true;
        }
        if command & CMD_FLASH_HPM != 0 {
            handled = true;
        }
        let _ = CMD_FLASH_PE;
        handled
    }
}
