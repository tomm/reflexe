//! The RTC page: RTC_CNTL, RTCIO, SENS and RTC_I2C, which flexe serves
//! with one handler (`rtc_cntl_read` / `rtc_cntl_write`). Sleep, wake,
//! touch and the SAR ADC are register-level only: requests are recorded,
//! and nothing sleeps, as in flexe.

use super::Peripherals;
use crate::mem::Memory;

pub const RTC_BASE: u32 = 0x3FF4_8000;
const RTCIO_BASE: u32 = 0x3FF4_8400;
const SENS_BASE: u32 = 0x3FF4_8800;
const RTC_I2C_BASE: u32 = 0x3FF4_8C00;
const RTCIO_SIZE: u32 = 0x100;
const SENS_SIZE: u32 = 0x100;
const RTC_I2C_SIZE: u32 = 0x088;

const RTC_CORE_INTR_SOURCE: usize = 46;
const RTC_SLOW_CLK_HZ: u64 = 150_000;
const CPU_PERIOD_CONF_MASK: u32 = 0xE000_0000;
const CLK_CONF_MASK: u32 = 0xFFFF_FFF0;

// RTC_CNTL.
const OPTIONS0: u32 = 0x000;
pub const OPTIONS0_REG: u32 = RTC_BASE + OPTIONS0;
pub const SW_SYS_RST: u32 = 1 << 31;
pub const SW_PROCPU_RST: u32 = 1 << 5;
pub const SW_APPCPU_RST: u32 = 1 << 4;
const SLP_TIMER0: u32 = 0x004;
const SLP_TIMER1: u32 = 0x008;
const TIME_UPDATE: u32 = 0x00C;
const TIME0: u32 = 0x010;
const TIME1: u32 = 0x014;
const STATE0: u32 = 0x018;
const RESET_STATE: u32 = 0x034;
const WAKEUP_STATE: u32 = 0x038;
const INT_ENA: u32 = 0x03C;
const INT_RAW: u32 = 0x040;
const INT_ST: u32 = 0x044;
const INT_CLR: u32 = 0x048;
const STORE0: u32 = 0x04C;
const EXT_WAKEUP_CONF: u32 = 0x060;
const CPU_PERIOD_CONF: u32 = 0x068;
const CLK_CONF: u32 = 0x070;
const DIG_PWC: u32 = 0x084;
const EXT_WAKEUP1: u32 = 0x0CC;
const SLEEP_EN: u32 = 1 << 31;
const DG_WRAP_PD_EN: u32 = 1 << 31;
const TOUCH_SLP_TIMER_EN: u32 = 1 << 23;
const WAKEUP_ENA_SHIFT: u32 = 11;
const WAKEUP_ENA_MASK: u32 = 0x7FF;
const TOUCH_INT: u32 = 1 << 6;

// RTCIO.
const GPIO_OUT: u32 = 0x000;
const GPIO_OUT_W1TS: u32 = 0x004;
const GPIO_OUT_W1TC: u32 = 0x008;
const GPIO_ENABLE: u32 = 0x00C;
const GPIO_ENABLE_W1TS: u32 = 0x010;
const GPIO_ENABLE_W1TC: u32 = 0x014;
const GPIO_STATUS: u32 = 0x018;
const GPIO_STATUS_W1TS: u32 = 0x01C;
const GPIO_STATUS_W1TC: u32 = 0x020;
const GPIO_IN: u32 = 0x024;
const DAC1: u32 = 0x084;
const DAC2: u32 = 0x088;
const EXT_WAKEUP0: u32 = 0x0BC;
const GPIO_DATA_SHIFT: u32 = 14;
const CHANNELS: usize = 18;
/// RTC channel → GPIO (rtc_io_channel.h).
const CHANNEL_GPIO: [usize; CHANNELS] = [
    36, 37, 38, 39, 34, 35, 25, 26, 33, 32, 4, 0, 2, 15, 13, 12, 14, 27,
];
/// Each channel's pad-hold bit: (register, bit).
const HOLD: [(u32, u32); CHANNELS] = [
    (0x7C, 31),
    (0x7C, 30),
    (0x7C, 29),
    (0x7C, 28),
    (0x80, 31),
    (0x80, 30),
    (0x84, 29),
    (0x88, 29),
    (0x8C, 29),
    (0x8C, 24),
    (0x94, 31),
    (0x98, 31),
    (0x9C, 31),
    (0xA0, 31),
    (0xA4, 31),
    (0xA8, 31),
    (0xAC, 31),
    (0xB0, 31),
];

// SENS.
const SAR_START_FORCE: u32 = 0x02C;
const SAR_SLAVE_ADDR1: u32 = 0x03C;
const SAR_SLAVE_ADDR4: u32 = 0x048;
const SAR_I2C_CTRL: u32 = 0x050;
const SAR_MEAS_START1: u32 = 0x054;
const SAR_TOUCH_THRES1: u32 = 0x05C;
const SAR_TOUCH_OUT1: u32 = 0x070;
const SAR_TOUCH_CTRL2: u32 = 0x084;
const SAR_TOUCH_ENABLE: u32 = 0x08C;
const SAR_MEAS_START2: u32 = 0x094;
const I2C_ADDR_FIELDS_MASK: u32 = 0x003F_FFFF;
const I2C_DONE: u32 = 1 << 30;
const I2C_CTRL_MASK: u32 = 0x3FFF_FFFF;
const I2C_START: u32 = 1 << 28;
const I2C_START_FORCE: u32 = 1 << 29;
const SAR_EN_PAD_MASK: u32 = 0xFFF << 19;
const SAR_START: u32 = 1 << 17;
const SAR_DONE: u32 = 1 << 16;
const SAR_CONFIG_MASK: u32 = 0xFFFE_0000;
const TOUCH_PAD_COUNT: usize = 10;
const TOUCH_STATUS_MASK: u32 = 0x3FF;
const TOUCH_MEAS_DONE: u32 = 1 << 10;
const TOUCH_START_FSM_EN: u32 = 1 << 11;
const TOUCH_START_EN: u32 = 1 << 12;
const TOUCH_START_FORCE: u32 = 1 << 13;
const TOUCH_MEAS_EN_CLR: u32 = 1 << 30;
const TOUCH_WORKEN_MASK: u32 = 0x3FF;

// RTC_I2C.
const I2C_SCL_LOW: u32 = 0x000;
const I2C_CTRL: u32 = 0x004;
const I2C_DEBUG_STATUS: u32 = 0x008;
const I2C_TIMEOUT: u32 = 0x00C;
const I2C_SLAVE_ADDR: u32 = 0x010;
const I2C_DATA: u32 = 0x01C;
const I2C_INT_RAW: u32 = 0x020;
const I2C_INT_CLR: u32 = 0x024;
const I2C_INT_ENA: u32 = 0x028;
const I2C_INT_ST: u32 = 0x02C;
const I2C_SDA_DUTY: u32 = 0x030;
const I2C_SCL_HIGH: u32 = 0x038;
const I2C_SCL_START: u32 = 0x040;
const I2C_SCL_STOP: u32 = 0x044;
const I2C_COMMAND0: u32 = 0x048;
const I2C_COMMAND_COUNT: u32 = 16;
const I2C_COMMAND_MASK: u32 = 0x8000_3FFF;
const I2C_CTRL_WRITABLE: u32 = 0xF3;
const I2C_CTRL_MASTER: u32 = 1 << 4;
const I2C_DEBUG_MASK: u32 = 0x7E00_007F;
const I2C_DEBUG_BYTE_TRANS: u32 = 1 << 6;
const I2C_DEBUG_BUS_BUSY: u32 = 1 << 4;
const I2C_DEBUG_ARB_LOST: u32 = 1 << 3;
const I2C_DEBUG_TIMED_OUT: u32 = 1 << 2;
const I2C_DEBUG_ACK_VAL: u32 = 1 << 0;
const I2C_PERIOD19_MASK: u32 = 0x0007_FFFF;
const I2C_PERIOD20_MASK: u32 = 0x000F_FFFF;
const I2C_SLAVE_ADDR_MASK: u32 = 0x8000_7FFF;
const I2C_INT_RAW_TIMEOUT: u32 = 1 << 7;
const I2C_INT_RAW_TRANS_DONE: u32 = 1 << 6;
const I2C_INT_RAW_MASTER_DONE: u32 = 1 << 5;
const I2C_INT_RAW_MASK: u32 = 0xF8;
const I2C_INT_ENA_MASK: u32 = 0x1E0;
const I2C_INT_SHIFTED_MASK: u32 = 0x1F0;

/// RESET_STATE's reset causes (ESP32 `RESET_REASON`): power-on, a
/// software reset of the digital system (SW_SYS_RST) and of the PRO CPU
/// (SW_PROCPU_RST, ESP-IDF's `esp_restart`).
pub const RESET_POWERON: u32 = 1;
pub const RESET_SW_SYS: u32 = 3;
pub const RESET_SW_CPU: u32 = 12;

pub struct Rtc {
    pub reset_cause: u32,
    time_latched: u64,
    slp_target: u64,
    state0: u32,
    wakeup_ena: u32,
    wakeup_cause: u32,
    store: [u32; 4],
    ext_wakeup_conf: u32,
    ext_wakeup0: u32,
    ext_wakeup1: u32,
    dig_pwc: u32,
    int_ena: u32,
    int_raw: u32,
    cpu_period_conf: u32,
    clk_conf: u32,
    /// Firmware asked to reboot (OPTIONS0 SW_SYS_RST or SW_PROCPU_RST).
    pub reset_requested: bool,
    /// The reset cause RESET_STATE reports after the requested reset.
    pub requested_reset_cause: u32,
    /// Firmware asked to sleep (STATE0 SLEEP_EN); deep if the digital
    /// domain powers down.
    pub sleep_requested: bool,
    pub sleep_deep: bool,

    rtcio: [u32; (RTCIO_SIZE / 4) as usize],
    sens: [u32; (SENS_SIZE / 4) as usize],
    adc_done: [bool; 2],
    adc_result: [u16; 2],
    /// Host-supplied ADC readings, 10 channels per SAR unit.
    pub adc_value: [u16; 20],
    touch_status: u32,
    /// Host-supplied touch readings (high when untouched).
    pub touch_value: [u16; TOUCH_PAD_COUNT],

    i2c: [u32; (RTC_I2C_SIZE / 4) as usize],
    i2c_data: u8,
    i2c_done: bool,
    i2c_int_raw: u32,
    i2c_int_ena: u32,
}

impl Rtc {
    /// What a software reset leaves of `old`, the RTC domain's state, with
    /// the cause it reports: the store registers. A hard reset leaves
    /// nothing: [`Rtc::new`]'s power-on state stands.
    pub fn after_reset(&mut self, old: &Rtc) {
        self.store = old.store;
        self.reset_cause = old.requested_reset_cause;
    }

    pub fn new() -> Rtc {
        let mut r = Rtc {
            reset_cause: RESET_POWERON,
            time_latched: 0,
            slp_target: 0,
            state0: 0,
            wakeup_ena: 0,
            wakeup_cause: 0,
            store: [0; 4],
            ext_wakeup_conf: 0,
            ext_wakeup0: 0,
            ext_wakeup1: 0,
            dig_pwc: 0,
            int_ena: 0,
            int_raw: 0,
            // The 160 MHz PLL clock the bootloader would have selected.
            cpu_period_conf: 1 << 30,
            clk_conf: (1 << 27) | 0x2210,
            reset_requested: false,
            requested_reset_cause: RESET_POWERON,
            sleep_requested: false,
            sleep_deep: false,
            rtcio: [0; (RTCIO_SIZE / 4) as usize],
            sens: [0; (SENS_SIZE / 4) as usize],
            adc_done: [false; 2],
            adc_result: [0; 2],
            adc_value: [0; 20],
            touch_status: 0,
            touch_value: [0xFFFF; TOUCH_PAD_COUNT],
            i2c: [0; (RTC_I2C_SIZE / 4) as usize],
            i2c_data: 0,
            i2c_done: false,
            i2c_int_raw: 0,
            i2c_int_ena: 0,
        };

        // STORE1 is RTC_SLOW_CLK_CAL, which the bootloader would have
        // calibrated: the slow-clock period in microseconds, Q13.19.
        r.store[1] = ((1_000_000u64 << 19) / RTC_SLOW_CLK_HZ) as u32;
        // Both SAR units at 12 bits; the DAC pads disabled, drive 2.
        r.sens[(SAR_START_FORCE / 4) as usize] = 0xF;
        r.rtcio[(DAC1 / 4) as usize] = 2 << 30;
        r.rtcio[(DAC2 / 4) as usize] = 2 << 30;
        r
    }

    fn rtcio_reg(&self, off: u32) -> u32 {
        self.rtcio[(off / 4) as usize]
    }

    fn sens_reg(&self, off: u32) -> u32 {
        self.sens[(off / 4) as usize]
    }

    fn channel_held(&self, ch: usize) -> bool {
        let (off, bit) = HOLD[ch];
        self.rtcio_reg(off) >> bit & 1 != 0
    }

    fn touch_threshold(&self, pad: usize) -> u16 {
        let reg = self.sens_reg(SAR_TOUCH_THRES1 + (pad / 2) as u32 * 4);
        if pad & 1 != 0 {
            reg as u16
        } else {
            (reg >> 16) as u16
        }
    }
}

impl Default for Rtc {
    fn default() -> Rtc {
        Rtc::new()
    }
}

impl Peripherals {
    fn rtc_irq_update(&mut self) {
        if self.rtc.int_raw & self.rtc.int_ena != 0 {
            self.assert_interrupt(RTC_CORE_INTR_SOURCE);
        } else {
            self.deassert_interrupt(RTC_CORE_INTR_SOURCE);
        }
    }

    /// flexe `rtc_slow_ticks`: the RTC slow clock from emulated time.
    fn rtc_slow_ticks(&mut self, mem: &Memory) -> u64 {
        let mhz = mem
            .ram_read32(super::timg::CPU_TICKS_PER_US_ADDR)
            .unwrap_or(0);
        let mhz = if (10..=240).contains(&mhz) { mhz } else { 160 } as u64;
        let us = self.timg_clock.now(self.ccounts()) / mhz;
        us * RTC_SLOW_CLK_HZ / 1_000_000
    }

    /// RTC_GPIO_IN: a pad RTC drives reads back its output, the rest the
    /// GPIO block's input level (they are the same pads).
    fn rtcio_input_word(&self) -> u32 {
        let out = self.rtc.rtcio_reg(GPIO_OUT) >> GPIO_DATA_SHIFT;
        let en = self.rtc.rtcio_reg(GPIO_ENABLE) >> GPIO_DATA_SHIFT;
        let mut word = 0;
        for (ch, &gpio) in CHANNEL_GPIO.iter().enumerate() {
            let level = if gpio < 32 {
                self.gpio.input >> gpio
            } else {
                self.gpio.input1 >> (gpio - 32)
            } & 1
                != 0;
            let bit = if en >> ch & 1 != 0 {
                out >> ch & 1 != 0
            } else {
                level
            };
            if bit {
                word |= 1 << ch;
            }
        }
        word << GPIO_DATA_SHIFT
    }

    /// flexe `rtcio_publish_pads`: RTC-driven pads into the GPIO shadow.
    fn rtcio_publish_pads(&mut self, en_before: u32) {
        let out = self.rtc.rtcio_reg(GPIO_OUT) >> GPIO_DATA_SHIFT;
        let en = self.rtc.rtcio_reg(GPIO_ENABLE) >> GPIO_DATA_SHIFT;
        let was_en = en_before >> GPIO_DATA_SHIFT;
        for (ch, &gpio) in CHANNEL_GPIO.iter().enumerate() {
            if self.rtc.channel_held(ch) {
                continue;
            }

            let bit = 1 << ch;
            let mask = 1 << (gpio % 32);
            let g = &mut self.gpio;
            let (g_out, g_en) = if gpio < 32 {
                (&mut g.out, &mut g.enable)
            } else {
                (&mut g.out1, &mut g.enable1)
            };
            if en & bit != 0 {
                *g_en |= mask;
                if out & bit != 0 {
                    *g_out |= mask;
                } else {
                    *g_out &= !mask;
                }
            } else if was_en & bit != 0 {
                // Handed back: stop driving, keep the level.
                *g_en &= !mask;
            }
        }
    }

    fn rtcio_read(&self, off: u32) -> u32 {
        match off {
            _ if off & 3 != 0 => 0,
            GPIO_OUT_W1TS | GPIO_OUT_W1TC | GPIO_ENABLE_W1TS | GPIO_ENABLE_W1TC
            | GPIO_STATUS_W1TS | GPIO_STATUS_W1TC => 0,
            GPIO_IN => self.rtcio_input_word(),
            _ => self.rtc.rtcio_reg(off),
        }
    }

    fn rtcio_write(&mut self, off: u32, val: u32) {
        if off & 3 != 0 {
            return;
        }

        let en_before = self.rtc.rtcio_reg(GPIO_ENABLE);
        let r = &mut self.rtc.rtcio;
        let i = (off / 4) as usize;
        match off {
            GPIO_OUT_W1TS => r[(GPIO_OUT / 4) as usize] |= val,
            GPIO_OUT_W1TC => r[(GPIO_OUT / 4) as usize] &= !val,
            GPIO_ENABLE_W1TS => r[(GPIO_ENABLE / 4) as usize] |= val,
            GPIO_ENABLE_W1TC => r[(GPIO_ENABLE / 4) as usize] &= !val,
            GPIO_STATUS_W1TS => {
                r[(GPIO_STATUS / 4) as usize] |= val;
                return;
            }
            GPIO_STATUS_W1TC => {
                r[(GPIO_STATUS / 4) as usize] &= !val;
                return;
            }
            GPIO_IN => return,
            EXT_WAKEUP0 => {
                self.rtc.ext_wakeup0 = val;
                r[i] = val;
                return;
            }
            _ => {
                // DAC1/DAC2 changes would reach a DAC listener; there is none.
                r[i] = val;
                if off != GPIO_OUT && off != GPIO_ENABLE {
                    return;
                }
            }
        }
        self.rtcio_publish_pads(en_before);
    }

    fn sens_read(&self, off: u32) -> u32 {
        if off & 3 != 0 {
            return 0;
        }

        let r = &self.rtc;
        let mut val = r.sens_reg(off);
        if off == SAR_SLAVE_ADDR4 {
            val &= I2C_ADDR_FIELDS_MASK;
            val |= (r.i2c_data as u32) << 22;
            if r.i2c_done {
                val |= I2C_DONE;
            }
        }
        if let Some(unit) = sens_measure_unit(off) {
            val &= SAR_CONFIG_MASK;
            if r.adc_done[unit] {
                val |= SAR_DONE;
            }
            val |= r.adc_result[unit] as u32;
        }
        if off == SAR_TOUCH_CTRL2 {
            // The low ten bits are status, not a stored field.
            val = (val & !TOUCH_STATUS_MASK) | (r.touch_status & TOUCH_STATUS_MASK);
        }
        val
    }

    fn sens_write(&mut self, off: u32, val: u32) {
        if off & 3 != 0 {
            return;
        }

        let i = (off / 4) as usize;
        let Some(unit) = sens_measure_unit(off) else {
            match off {
                SAR_SLAVE_ADDR1..=SAR_SLAVE_ADDR4 => self.rtc.sens[i] = val & I2C_ADDR_FIELDS_MASK,
                SAR_TOUCH_CTRL2 => {
                    // MEAS_DONE and the status bits are the hardware's.
                    let done = self.rtc.sens[i] & TOUCH_MEAS_DONE;
                    if val & TOUCH_MEAS_EN_CLR != 0 {
                        self.rtc.touch_status = 0;
                    }
                    self.rtc.sens[i] =
                        (val & !(TOUCH_STATUS_MASK | TOUCH_MEAS_DONE | TOUCH_MEAS_EN_CLR)) | done;
                    let forced = TOUCH_START_FORCE | TOUCH_START_EN;
                    if val & forced == forced || val & TOUCH_START_FSM_EN != 0 {
                        self.touch_run_measurement();
                    }
                }
                SAR_TOUCH_ENABLE => {
                    self.rtc.sens[i] = val;
                    self.touch_run_measurement();
                }
                SAR_I2C_CTRL => {
                    let before = self.rtc.sens[i];
                    let val = val & I2C_CTRL_MASK;
                    self.rtc.sens[i] = val;
                    let start = I2C_START_FORCE | I2C_START;
                    if before & I2C_START == 0 && val & start == start {
                        self.rtc_i2c_execute_sens(val & 0x0FFF_FFFF);
                    }
                }
                _ => self.rtc.sens[i] = val,
            }
            return;
        };

        // DONE and DATA are read-only. A low START clears DONE; a high one
        // converts at once, from the first enabled pad's host value.
        let r = &mut self.rtc;
        r.sens[i] = val & SAR_CONFIG_MASK;
        if val & SAR_START == 0 {
            r.adc_done[unit] = false;
            return;
        }

        let enabled = (val & SAR_EN_PAD_MASK) >> 19;
        let channel = (0..12).find(|&c| enabled & (1 << c) != 0).unwrap_or(12);
        let raw = if channel < 10 {
            r.adc_value[unit * 10 + channel]
        } else {
            0
        };
        let width = (r.sens_reg(SAR_START_FORCE) >> (unit * 2)) & 3;
        r.adc_result[unit] = raw & ((1u32 << (9 + width)) - 1) as u16;
        r.adc_done[unit] = true;
    }

    fn touch_fsm_running(&self) -> bool {
        self.rtc.sens_reg(SAR_TOUCH_CTRL2) & TOUCH_START_FSM_EN != 0
            || self.rtc.state0 & TOUCH_SLP_TIMER_EN != 0
    }

    fn touch_run_measurement(&mut self) {
        let r = &mut self.rtc;
        let worken = r.sens_reg(SAR_TOUCH_ENABLE) & TOUCH_WORKEN_MASK;
        let before = r.touch_status;
        for pad in 0..TOUCH_PAD_COUNT {
            if worken & (1 << pad) == 0 {
                // A disabled pad measures nothing and cannot be touched.
                r.touch_status &= !(1 << pad);
                continue;
            }

            let value = r.touch_value[pad];
            let out = &mut r.sens[(SAR_TOUCH_OUT1 / 4) as usize + pad / 2];
            *out = if pad & 1 != 0 {
                (*out & 0xFFFF_0000) | value as u32
            } else {
                (*out & 0x0000_FFFF) | (value as u32) << 16
            };

            let threshold = r.touch_threshold(pad);
            if threshold != 0 && value < threshold {
                r.touch_status |= 1 << pad;
            } else {
                r.touch_status &= !(1 << pad);
            }
        }

        r.sens[(SAR_TOUCH_CTRL2 / 4) as usize] |= TOUCH_MEAS_DONE;
        if r.touch_status & !before != 0 {
            r.int_raw |= TOUCH_INT;
            self.rtc_irq_update();
        }
    }

    /// flexe `rtc_i2c_execute_sens`. No RTC I2C devices are attached, so a
    /// read returns 0xFF and nothing acknowledges.
    fn rtc_i2c_execute_sens(&mut self, control: u32) {
        let r = &mut self.rtc;
        let write = control & (1 << 27) != 0;
        let debug = &mut r.i2c[(I2C_DEBUG_STATUS / 4) as usize];

        r.i2c_done = false;
        *debug &= !(I2C_DEBUG_BYTE_TRANS
            | I2C_DEBUG_BUS_BUSY
            | I2C_DEBUG_ARB_LOST
            | I2C_DEBUG_TIMED_OUT
            | I2C_DEBUG_ACK_VAL);
        *debug |= I2C_DEBUG_BUS_BUSY;

        if r.i2c[(I2C_CTRL / 4) as usize] & I2C_CTRL_MASTER == 0 {
            let debug = &mut r.i2c[(I2C_DEBUG_STATUS / 4) as usize];
            *debug &= !I2C_DEBUG_BUS_BUSY;
            *debug |= I2C_DEBUG_TIMED_OUT;
            r.i2c_int_raw |= I2C_INT_RAW_TIMEOUT;
            r.i2c_done = true;
            return;
        }

        if !write {
            r.i2c_data = 0xFF;
        }
        let debug = &mut r.i2c[(I2C_DEBUG_STATUS / 4) as usize];
        *debug &= !I2C_DEBUG_BUS_BUSY;
        *debug |= I2C_DEBUG_BYTE_TRANS | I2C_DEBUG_ACK_VAL;
        r.i2c_int_raw |= I2C_INT_RAW_TRANS_DONE | I2C_INT_RAW_MASTER_DONE;
        r.i2c_done = true;
    }

    fn rtc_i2c_read(&self, off: u32) -> u32 {
        let r = &self.rtc;
        match off {
            _ if off & 3 != 0 => 0,
            I2C_DATA => r.i2c_data as u32,
            I2C_INT_RAW => r.i2c_int_raw & I2C_INT_RAW_MASK,
            I2C_INT_CLR => 0,
            I2C_INT_ENA => r.i2c_int_ena,
            I2C_INT_ST => (r.i2c_int_raw << 1) & r.i2c_int_ena & I2C_INT_ENA_MASK,
            _ => r.i2c[(off / 4) as usize],
        }
    }

    fn rtc_i2c_write(&mut self, off: u32, val: u32) {
        if off & 3 != 0 {
            return;
        }

        let r = &mut self.rtc;
        let reg = &mut r.i2c[(off / 4) as usize];
        match off {
            _ if (I2C_COMMAND0..I2C_COMMAND0 + I2C_COMMAND_COUNT * 4).contains(&off) => {
                *reg = val & I2C_COMMAND_MASK
            }
            I2C_SCL_LOW => *reg = val & I2C_PERIOD19_MASK,
            I2C_CTRL => *reg = val & I2C_CTRL_WRITABLE,
            I2C_DEBUG_STATUS => *reg = val & I2C_DEBUG_MASK,
            I2C_TIMEOUT | I2C_SDA_DUTY | I2C_SCL_HIGH | I2C_SCL_START | I2C_SCL_STOP => {
                *reg = val & I2C_PERIOD20_MASK
            }
            I2C_SLAVE_ADDR => *reg = val & I2C_SLAVE_ADDR_MASK,
            I2C_INT_CLR => r.i2c_int_raw &= !((val & I2C_INT_SHIFTED_MASK) >> 1),
            I2C_INT_ENA => r.i2c_int_ena = val & I2C_INT_ENA_MASK,
            _ => {}
        }
    }

    pub(super) fn rtc_read(&mut self, mem: &Memory, addr: u32) -> u32 {
        let _ = mem;
        if (RTC_I2C_BASE..RTC_I2C_BASE + RTC_I2C_SIZE).contains(&addr) {
            return self.rtc_i2c_read(addr - RTC_I2C_BASE);
        }
        if (SENS_BASE..SENS_BASE + SENS_SIZE).contains(&addr) {
            return self.sens_read(addr - SENS_BASE);
        }
        if (RTCIO_BASE..RTCIO_BASE + RTCIO_SIZE).contains(&addr) {
            return self.rtcio_read(addr - RTCIO_BASE);
        }

        let r = &self.rtc;
        match addr - RTC_BASE {
            TIME_UPDATE => 1 << 30, // time always valid
            TIME0 => r.time_latched as u32,
            TIME1 => (r.time_latched >> 32) as u32,
            SLP_TIMER0 => r.slp_target as u32,
            SLP_TIMER1 => (r.slp_target >> 32) as u32,
            STATE0 => r.state0,
            // The reset cause, in both the PRO and APP CPU fields.
            RESET_STATE => r.reset_cause | r.reset_cause << 6,
            WAKEUP_STATE => r.wakeup_ena << WAKEUP_ENA_SHIFT | r.wakeup_cause,
            off @ STORE0..0x05C if off & 3 == 0 => r.store[((off - STORE0) / 4) as usize],
            EXT_WAKEUP_CONF => r.ext_wakeup_conf,
            EXT_WAKEUP1 => r.ext_wakeup1,
            DIG_PWC => r.dig_pwc,
            INT_ENA => r.int_ena,
            INT_RAW => r.int_raw,
            INT_ST => r.int_raw & r.int_ena,
            CPU_PERIOD_CONF => r.cpu_period_conf,
            CLK_CONF => r.clk_conf,
            0x0A8 => 0x2210,      // CLK_CONF: clocks ready
            0x0B0 => 0x0028_0028, // RTC_XTAL_FREQ: 40 MHz, both halves
            _ => 0,
        }
    }

    pub(super) fn rtc_write(&mut self, mem: &Memory, addr: u32, val: u32) {
        if (RTC_I2C_BASE..RTC_I2C_BASE + RTC_I2C_SIZE).contains(&addr) {
            return self.rtc_i2c_write(addr - RTC_I2C_BASE, val);
        }
        if (SENS_BASE..SENS_BASE + SENS_SIZE).contains(&addr) {
            return self.sens_write(addr - SENS_BASE, val);
        }
        if (RTCIO_BASE..RTCIO_BASE + RTCIO_SIZE).contains(&addr) {
            return self.rtcio_write(addr - RTCIO_BASE, val);
        }

        let r = &mut self.rtc;
        match addr - RTC_BASE {
            // SW_SYS_RST or SW_PROCPU_RST reboots; SW_APPCPU_RST is how
            // the PRO CPU starts the APP CPU.
            OPTIONS0 => {
                if val & (SW_SYS_RST | SW_PROCPU_RST) != 0 {
                    r.reset_requested = true;
                    r.requested_reset_cause = if val & SW_SYS_RST != 0 {
                        RESET_SW_SYS
                    } else {
                        RESET_SW_CPU
                    };
                }
            }
            // Latch the slow counter for a consistent TIME0/TIME1 pair.
            TIME_UPDATE => self.rtc.time_latched = self.rtc_slow_ticks(mem),
            SLP_TIMER0 => r.slp_target = (r.slp_target & !0xFFFF_FFFF) | val as u64,
            SLP_TIMER1 => {
                r.slp_target = (r.slp_target & 0xFFFF_FFFF) | ((val & 0xFFFF) as u64) << 32
            }
            STATE0 => {
                r.state0 = val;
                if val & SLEEP_EN != 0 {
                    r.sleep_deep = r.dig_pwc & DG_WRAP_PD_EN != 0;
                    r.sleep_requested = true;
                }
            }
            WAKEUP_STATE => r.wakeup_ena = (val >> WAKEUP_ENA_SHIFT) & WAKEUP_ENA_MASK,
            off @ STORE0..0x05C if off & 3 == 0 => r.store[((off - STORE0) / 4) as usize] = val,
            EXT_WAKEUP_CONF => r.ext_wakeup_conf = val,
            EXT_WAKEUP1 => r.ext_wakeup1 = val,
            DIG_PWC => r.dig_pwc = val,
            // Enabling an already-latched source delivers it.
            INT_ENA => {
                r.int_ena = val;
                self.rtc_irq_update();
            }
            // RTC_CORE is level-sensitive.
            INT_CLR => {
                r.int_raw &= !val;
                self.rtc_irq_update();
            }
            CPU_PERIOD_CONF => r.cpu_period_conf = val & CPU_PERIOD_CONF_MASK,
            CLK_CONF => r.clk_conf = val & CLK_CONF_MASK,
            _ => {}
        }
    }

    /// flexe `periph_ulp_wake`: the ULP's WAKE raises RTC_CNTL's SAR
    /// interrupt.
    pub fn rtc_ulp_wake(&mut self) {
        self.rtc.int_raw |= 1 << 5;
        self.rtc_irq_update();
    }

    /// Whether the touch FSM scans continuously (for a future sleep model).
    pub fn rtc_touch_running(&self) -> bool {
        self.touch_fsm_running()
    }
}

fn sens_measure_unit(off: u32) -> Option<usize> {
    match off {
        SAR_MEAS_START1 => Some(0),
        SAR_MEAS_START2 => Some(1),
        _ => None,
    }
}
