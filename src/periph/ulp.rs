//! The ESP32's ULP FSM coprocessor, covering the instructions the Agon
//! firmware's PS/2 program uses (flexe-agon-emulator's `ulp.c`).
//! Instruction encoding: ESP-IDF `ulp.h`.

/// What the ULP reaches: RTC registers and RTC slow memory as whole words,
/// and the wake signal to the CPUs.
pub trait UlpBus {
    fn read32(&mut self, addr: u32) -> u32;
    fn write32(&mut self, addr: u32, value: u32);
    fn ulp_wake(&mut self);
}

const SENS_SAR_START_FORCE: u32 = 0x3FF4_882C;
const START_MASK: u32 = 0x300;
const START_STROBE: u32 = 0x200;
const RTC_SLOW: u32 = 0x5000_0000;
const PROGRAM_WORDS: u16 = 2048;
const REGISTER_BASES: [u32; 4] = [0x3FF4_8000, 0x3FF4_8400, 0x3FF4_8800, 0x3FF4_8C00];

#[derive(Clone, Default)]
pub struct Ulp {
    pub r: [u16; 4],
    pub pc: u16,
    pub stage: u8,
    pub running: bool,
    pub zero: bool,
    pub overflow: bool,
    pub fault: bool,
    pub ticks: u64,
    pub instructions: u64,
}

impl Ulp {
    /// Execute one instruction (`agon_ulp_step`). Returns its cost in ULP
    /// clocks, or zero on an instruction the model does not support.
    pub fn step(&mut self, a: &mut impl UlpBus) -> u32 {
        match self.execute(a) {
            Some(cost) => cost,
            None => {
                eprintln!("[reflexe] unsupported ULP instruction at word {}", self.pc);
                self.fault = true;
                0
            }
        }
    }

    fn execute(&mut self, a: &mut impl UlpBus) -> Option<u32> {
        if !self.running {
            let start = a.read32(SENS_SAR_START_FORCE);
            if start & START_MASK != START_MASK {
                return Some(4);
            }
            self.pc = ((start >> 11) & 0x7FF) as u16;
            self.running = true;
            // START is a strobe, not a perpetual restart after HALT.
            a.write32(SENS_SAR_START_FORCE, start & !START_STROBE);
        }
        if self.pc >= PROGRAM_WORDS {
            return None;
        }

        let i = a.read32(RTC_SLOW + 4 * self.pc as u32);
        let op = i >> 28;
        let sub = (i >> 25) & 7;
        let d = (i & 3) as usize;
        let s = ((i >> 2) & 3) as usize;
        let mut next = self.pc.wrapping_add(1);
        let mut cost = 4;

        match op {
            // REG_WR, REG_RD.
            1 | 2 => {
                let addr = REGISTER_BASES[((i >> 8) & 3) as usize] + 4 * (i & 255);
                let lo = (i >> 18) & 31;
                let hi = (i >> 23) & 31;
                if hi < lo {
                    return None;
                }
                let mask = u32::MAX >> (31 - (hi - lo));
                let value = a.read32(addr);
                if op == 2 {
                    self.r[0] = ((value >> lo) & mask) as u16;
                } else {
                    let field = ((i >> 10) & 255 & mask) << lo;
                    a.write32(addr, (value & !(mask << lo)) | field);
                }
                cost = 8;
            }

            // WAIT.
            4 => cost = 6 + (i & 0xFFFF),

            // ST, LD.
            6 | 13 => {
                let addr = self.r[s] as u32 + ((i >> 10) & 0x7FF);
                if addr >= PROGRAM_WORDS as u32 || (op == 6 && sub != 4) {
                    return None;
                }
                let word = RTC_SLOW + 4 * addr;
                if op == 13 {
                    self.r[d] = (a.read32(word) & 0xFFFF) as u16;
                } else {
                    let tagged = ((self.pc as u32) << 21) | ((d as u32) << 16) | self.r[d] as u32;
                    a.write32(word, tagged);
                }
                cost = 8;
            }

            // ALU.
            7 => {
                let sel = (i >> 21) & 15;
                if sub == 2 {
                    let imm = ((i >> 4) & 255) as u8;
                    match sel {
                        0 => self.stage = self.stage.wrapping_add(imm),
                        1 => self.stage = self.stage.wrapping_sub(imm),
                        2 => self.stage = 0,
                        _ => return None,
                    }
                } else {
                    if sub > 1 {
                        return None;
                    }
                    let x = self.r[s] as u32;
                    let y = if sub != 0 {
                        (i >> 4) & 0xFFFF
                    } else {
                        self.r[((i >> 4) & 3) as usize] as u32
                    };
                    let v = match sel {
                        0 => x.wrapping_add(y),
                        1 => x.wrapping_sub(y),
                        2 => x & y,
                        3 => x | y,
                        4 => {
                            if sub != 0 {
                                y
                            } else {
                                x
                            }
                        }
                        5 if y < 16 => x << y,
                        6 if y < 16 => x >> y,
                        5 | 6 => 0,
                        _ => return None,
                    };
                    self.r[d] = v as u16;
                    self.zero = self.r[d] == 0;
                    self.overflow = match sel {
                        0 => v > 0xFFFF,
                        1 => x < y,
                        _ => false,
                    };
                }
            }

            // JUMP, JUMPR, JUMPS.
            8 => match sub {
                0 => {
                    let kind = (i >> 22) & 7;
                    let take = match kind {
                        0 => true,
                        1 => self.zero,
                        2 => self.overflow,
                        _ => return None,
                    };
                    if take {
                        next = if i & (1 << 21) != 0 {
                            self.r[d]
                        } else {
                            ((i >> 2) & 0x7FF) as u16
                        };
                    }
                }
                1 | 2 => {
                    let take = if sub == 1 {
                        let imm = (i & 0xFFFF) as u16;
                        if i & (1 << 16) != 0 {
                            self.r[0] >= imm
                        } else {
                            self.r[0] < imm
                        }
                    } else {
                        let imm = (i & 255) as u8;
                        match (i >> 15) & 3 {
                            0 => self.stage < imm,
                            1 => self.stage >= imm,
                            2 => self.stage <= imm,
                            _ => return None,
                        }
                    };
                    if take {
                        let off = ((i >> 17) & 127) as u16;
                        next = if i & (1 << 24) != 0 {
                            self.pc.wrapping_sub(off)
                        } else {
                            self.pc.wrapping_add(off)
                        };
                    }
                }
                _ => return None,
            },

            // WAKE.
            9 => {
                if sub != 0 {
                    return None;
                }
                if i & 1 != 0 {
                    a.ulp_wake();
                }
            }

            // HALT.
            11 => self.running = false,

            _ => return None,
        }

        self.pc = next;
        self.instructions += 1;
        Some(cost)
    }
}
