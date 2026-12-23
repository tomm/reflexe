//! Xtensa LX6 CPU state (flexe `xtensa_cpu_t`, architectural part).
//!
//! `#[repr(C)]` keeps field offsets fixed for generated code. Execution lives
//! elsewhere; this module only holds state, reset and register-window access.

use crate::regfile::RegFile;
use crate::target;

// ===== Special register numbers (RSR/WSR/XSR) =====
pub mod sr {
    pub const LBEG: u32 = 0;
    pub const LEND: u32 = 1;
    pub const LCOUNT: u32 = 2;
    pub const SAR: u32 = 3;
    pub const BR: u32 = 4;
    pub const LITBASE: u32 = 5;
    pub const SCOMPARE1: u32 = 12;
    pub const ACCLO: u32 = 16;
    pub const ACCHI: u32 = 17;
    pub const MR0: u32 = 32;
    pub const WINDOWBASE: u32 = 72;
    pub const WINDOWSTART: u32 = 73;
    pub const IBREAKENABLE: u32 = 96;
    pub const MEMCTL: u32 = 97;
    pub const ATOMCTL: u32 = 99;
    pub const DDR: u32 = 104;
    pub const IBREAKA0: u32 = 128;
    pub const DBREAKA0: u32 = 144;
    pub const DBREAKC0: u32 = 160;
    pub const CONFIGID0: u32 = 176;
    pub const EPC1: u32 = 177;
    pub const DEPC: u32 = 192;
    pub const EPS2: u32 = 194;
    pub const CONFIGID1: u32 = 208;
    pub const EXCSAVE1: u32 = 209;
    pub const CPENABLE: u32 = 224;
    pub const INTSET: u32 = 226;
    pub const INTCLEAR: u32 = 227;
    pub const INTENABLE: u32 = 228;
    pub const PS: u32 = 230;
    pub const VECBASE: u32 = 231;
    pub const EXCCAUSE: u32 = 232;
    pub const DEBUGCAUSE: u32 = 233;
    pub const CCOUNT: u32 = 234;
    pub const PRID: u32 = 235;
    pub const ICOUNT: u32 = 236;
    pub const ICOUNTLEVEL: u32 = 237;
    pub const EXCVADDR: u32 = 238;
    pub const CCOMPARE0: u32 = 240;
    pub const MISC0: u32 = 244;
}

// ===== User register numbers (RUR/WUR) =====
pub mod ur {
    pub const EXPSTATE: u32 = 230;
    pub const THREADPTR: u32 = 231;
    pub const FCR: u32 = 232;
    pub const FSR: u32 = 233;
    pub const F64R_LO: u32 = 234;
    pub const F64R_HI: u32 = 235;
    pub const F64S: u32 = 236;
}

// ===== EXCCAUSE values =====
pub mod exccause {
    pub const ILLEGAL: u32 = 0;
    pub const SYSCALL: u32 = 1;
    pub const IFETCH_ERROR: u32 = 2;
    pub const LOAD_STORE_ERROR: u32 = 3;
    pub const LEVEL1_INT: u32 = 4;
    pub const ALLOCA: u32 = 5;
    pub const DIVIDE_BY_ZERO: u32 = 6;
    pub const PRIVILEGED: u32 = 8;
    pub const LOAD_STORE_ALIGN: u32 = 9;
    pub const LOAD_PROHIBITED: u32 = 28;
    pub const STORE_PROHIBITED: u32 = 29;
}

// ===== Vector offsets from VECBASE =====
pub mod vecofs {
    pub const WINDOW_OVERFLOW4: u32 = 0x000;
    pub const WINDOW_UNDERFLOW4: u32 = 0x040;
    pub const WINDOW_OVERFLOW8: u32 = 0x080;
    pub const WINDOW_UNDERFLOW8: u32 = 0x0C0;
    pub const WINDOW_OVERFLOW12: u32 = 0x100;
    pub const WINDOW_UNDERFLOW12: u32 = 0x140;
    pub const LEVEL2_INT: u32 = 0x180;
    pub const LEVEL3_INT: u32 = 0x1C0;
    pub const LEVEL4_INT: u32 = 0x200;
    pub const LEVEL5_INT: u32 = 0x240;
    pub const DEBUG_EXC: u32 = 0x280;
    pub const NMI: u32 = 0x2C0;
    pub const KERNEL_EXC: u32 = 0x300;
    pub const USER_EXC: u32 = 0x340;
    pub const DOUBLE_EXC: u32 = 0x3C0;
}

// ===== PS fields =====
pub mod ps {
    pub const INTLEVEL_MASK: u32 = 0xF;
    pub const EXCM: u32 = 1 << 4;
    pub const UM: u32 = 1 << 5;
    pub const OWB_SHIFT: u32 = 8;
    pub const CALLINC_SHIFT: u32 = 16;
    pub const WOE: u32 = 1 << 18;
    /// The reserved bits in the bytes that hold OWB, CALLINC and WOE.
    pub const RESERVED: u32 = 0x00F8_F000;

    pub fn intlevel(ps: u32) -> u32 {
        ps & INTLEVEL_MASK
    }

    pub fn excm(ps: u32) -> bool {
        ps & EXCM != 0
    }

    pub fn owb(ps: u32) -> u32 {
        (ps >> OWB_SHIFT) & 0xF
    }

    pub fn callinc(ps: u32) -> u32 {
        (ps >> CALLINC_SHIFT) & 3
    }

    pub fn woe(ps: u32) -> bool {
        ps & WOE != 0
    }

    /// PS.INTLEVEL, raised to EXCM_LEVEL while PS.EXCM is set.
    pub fn effective_intlevel(ps: u32) -> u32 {
        if excm(ps) {
            intlevel(ps).max(super::EXCM_LEVEL)
        } else {
            intlevel(ps)
        }
    }
}

/// ESP32 XCHAL_EXCM_LEVEL: exception mode masks interrupt levels 1-3.
pub const EXCM_LEVEL: u32 = 3;

/// PRID values ESP-IDF uses to tell the cores apart.
pub const PRID_PRO: u32 = 0xCDCD;
pub const PRID_APP: u32 = 0xABAB;

#[repr(C)]
#[derive(Clone)]
pub struct Cpu {
    // ----- Hot: touched by nearly every instruction -----
    /// Physical address registers; a0..a15 are a window into them.
    pub ar: RegFile,
    pub pc: u32,
    pub ccount: u32,
    /// Nearest CCOMPARE (or peripheral event) in CCOUNT terms.
    pub next_timer_event: u32,
    /// `next_timer_event` passes over event passes that would change nothing
    /// ([`Cpu::settle_event`]): flexe has one at `skip_from`, if that is yet
    /// to come, and every `skip_step` cycles from there. Zero: it does not.
    pub skip_from: u32,
    pub skip_step: u32,
    /// Idle event passes may be passed over: the core is in a run that will
    /// settle them.
    pub skip_events: bool,
    pub windowbase: u32,
    pub ps: u32,
    pub sar: u32,
    pub lbeg: u32,
    pub lend: u32,
    pub lcount: u32,
    pub intenable: u32,
    /// INTERRUPT: pending lines. Peripherals set and clear external lines
    /// here directly, as on flexe.
    pub interrupt: u32,
    pub windowstart: u32,
    pub prid: u32,
    /// The JIT's, while a chain of traces runs.
    pub(crate) chain: crate::jit::Ctx,
    /// Boolean registers b0..b15.
    pub br: u32,
    pub running: bool,
    /// Halted by WAITI.
    pub halted: bool,
    pub exception: bool,
    /// Stopped by BREAK/BREAK.N.
    pub debug_break: bool,
    /// The last instruction changed PC (a control-flow boundary).
    pub pc_written: bool,
    /// INTERRUPT or INTENABLE changed: check for deliverable interrupts.
    pub irq_check: bool,
    /// Consumed by the first ENTRY: write a caller stack pointer into the
    /// first frame's save area, as the bootloader's call would have.
    pub seed_entry_link: bool,
    /// A failed S32C1I saw the other core own an ESP-IDF spinlock: end the
    /// batch early so the owner can run.
    pub core_handoff: bool,
    /// WINDOWSTART bits for WB+1..WB+3, cached for the per-instruction
    /// window-overflow check.
    pub window_hazard: u8,

    // ----- Time -----
    /// Elapsed cycles: time, not work. Advances while halted too.
    pub cycle_count: u64,
    /// Guest instructions retired.
    pub insn_count: u64,
    /// Guest time skipped without executing, in microseconds.
    pub virtual_time_us: u64,

    // ----- Exceptions and interrupts -----
    pub vecbase: u32,
    pub exccause: u32,
    pub excvaddr: u32,
    /// EPC1..EPC7 at indices 0..6.
    pub epc: [u32; 7],
    /// EPS2..EPS7 at indices 1..6 (index 0 unused).
    pub eps: [u32; 7],
    /// EXCSAVE1..EXCSAVE7 at indices 0..6.
    pub excsave: [u32; 7],
    pub depc: u32,
    pub ccompare: [u32; 3],
    pub int_level: [u8; 32],

    // ----- Other special registers -----
    pub scompare1: u32,
    pub misc: [u32; 4],
    pub litbase: u32,
    pub atomctl: u32,
    pub memctl: u32,
    pub icount: u32,
    pub icountlevel: u32,
    pub debugcause: u32,
    pub ibreakenable: u32,
    pub ibreaka: [u32; 2],
    pub dbreaka: [u32; 2],
    pub dbreakc: [u32; 2],
    pub configid0: u32,
    pub configid1: u32,
    pub cpenable: u32,
    pub core_id: u32,

    // ----- MAC16 -----
    pub acclo: u32,
    pub acchi: u32,
    pub mr: [u32; 4],

    // ----- User registers and FP coprocessor -----
    pub expstate: u32,
    pub threadptr: u32,
    pub fcr: u32,
    pub fsr: u32,
    pub f64r_lo: u32,
    pub f64r_hi: u32,
    pub f64s: u32,
    /// FP registers f0..f15, as raw single-precision bits.
    pub fr: [u32; 16],

    // ----- Emulator bookkeeping -----
    /// Raise window overflow/underflow into the guest's own vectors once
    /// they are installed (flexe's default). Until then, and always when
    /// false, spills and fills are synthesized.
    pub real_window_vectors: bool,
    pub breakpoints: Vec<u32>,
    pub breakpoint_hit: bool,
    pub breakpoint_hit_addr: u32,
    /// PC of the previous dispatch, for diagnosing invalid-PC traps.
    pub prev_pc: u32,
    /// Bookkeeping of the synthesized window spill/fill.
    pub spill: Box<SpillState>,
    /// Instructions left in the current batch, published only around a hook
    /// call so native stubs can decline a span that would overrun it
    /// (0: unbounded).
    pub native_span_room: u32,
}

pub const SPILL_STACK_DEPTH: usize = 32;

/// Where synthesized spills put each window, so fills can find it again.
#[derive(Clone)]
pub struct SpillStack {
    pub base: [u32; SPILL_STACK_DEPTH],
    /// a0..a3 of each spill.
    pub core: [[u32; 4]; SPILL_STACK_DEPTH],
    /// a4..a11 of each spill.
    pub extra: [[u32; 8]; SPILL_STACK_DEPTH],
    pub depth: usize,
}

#[derive(Clone)]
pub struct SpillState {
    pub stack: [SpillStack; 16],
    /// Most recent spill base per window.
    pub base: [u32; 16],
}

impl Default for SpillState {
    fn default() -> SpillState {
        let empty = SpillStack {
            base: [0; SPILL_STACK_DEPTH],
            core: [[0; 4]; SPILL_STACK_DEPTH],
            extra: [[0; 8]; SPILL_STACK_DEPTH],
            depth: 0,
        };
        SpillState {
            stack: std::array::from_fn(|_| empty.clone()),
            base: [0; 16],
        }
    }
}

impl Cpu {
    /// State after reset (flexe `xtensa_cpu_reset_for_target`), as PRO_CPU.
    pub fn new() -> Cpu {
        let mut ar = RegFile::new();
        ar.set_callsizes(&[2; 16]);
        Cpu {
            ar,
            pc: target::RESET_VECTOR,
            ccount: 0,
            next_timer_event: u32::MAX,
            skip_from: 0,
            skip_step: 0,
            skip_events: false,
            windowbase: 0,
            ps: ps::WOE | ps::EXCM | 0xF,
            sar: 0,
            lbeg: 0,
            lend: 0,
            lcount: 0,
            intenable: 0,
            interrupt: 0,
            chain: Default::default(),
            br: 0,
            windowstart: 1,
            running: true,
            halted: false,
            exception: false,
            debug_break: false,
            // The first step counts as a control transfer, so PC hooks see
            // the entry PC.
            pc_written: true,
            irq_check: false,
            seed_entry_link: false,
            core_handoff: false,
            window_hazard: 0,
            cycle_count: 0,
            insn_count: 0,
            virtual_time_us: 0,
            vecbase: target::VECBASE_RESET,
            exccause: 0,
            excvaddr: 0,
            epc: [0; 7],
            eps: [0; 7],
            excsave: [0; 7],
            depc: 0,
            ccompare: [0; 3],
            int_level: target::INTERRUPT_LEVEL,
            scompare1: 0,
            misc: [0; 4],
            litbase: 0,
            atomctl: 0x28,
            memctl: 0,
            icount: 0,
            icountlevel: 0,
            debugcause: 0,
            ibreakenable: 0,
            ibreaka: [0; 2],
            dbreaka: [0; 2],
            dbreakc: [0; 2],
            configid0: target::CONFIGID0,
            configid1: target::CONFIGID1,
            prid: PRID_PRO,
            cpenable: 0,
            core_id: 0,
            acclo: 0,
            acchi: 0,
            mr: [0; 4],
            expstate: 0,
            threadptr: 0,
            fcr: 0,
            fsr: 0,
            f64r_lo: 0,
            f64r_hi: 0,
            f64s: 0,
            fr: [0; 16],
            // Default every slot to CALL8, the near-universal call size.
            real_window_vectors: true,
            breakpoints: Vec::new(),
            breakpoint_hit: false,
            breakpoint_hit_addr: 0,
            prev_pc: 0,
            spill: Box::default(),
            native_span_room: 0,
        }
    }

    /// The next event pass as flexe has it, whether or not it is one that
    /// `next_timer_event` passes over.
    #[inline(always)]
    pub fn flexe_event(&self) -> u32 {
        if self.skip_step == 0 {
            return self.next_timer_event;
        }
        let since = self.ccount.wrapping_sub(self.skip_from);
        if (since as i32) < 0 {
            return self.skip_from;
        }
        let done = since / self.skip_step;
        let next = self.skip_from as u64 + (done as u64 + 1) * self.skip_step as u64;
        next.min(self.next_timer_event as u64) as u32
    }

    /// Go back to flexe's event passes, as something may have changed that
    /// they depend on.
    #[inline(always)]
    pub fn settle_event(&mut self) {
        self.next_timer_event = self.flexe_event();
        self.skip_step = 0;
    }

    /// Refresh the cached WINDOWSTART bits for WB+1..WB+3.
    #[inline(always)]
    pub fn window_hazard_refresh(&mut self) {
        if !self.real_window_vectors {
            self.window_hazard = 0;
            return;
        }

        let ws = self.windowstart & 0xFFFF;
        let shift = (self.windowbase + 1) & 0xF;
        self.window_hazard = (((ws | (ws << 16)) >> shift) & 7) as u8;
    }

    /// Whether a pending, enabled interrupt is above `ps`'s level.
    pub fn irq_is_deliverable(&self, ps: u32) -> bool {
        let mut pending = self.interrupt & self.intenable;
        let level = ps::effective_intlevel(ps);
        while pending != 0 {
            let line = pending.trailing_zeros() as usize;
            if self.int_level[line] as u32 > level {
                return true;
            }
            pending &= pending - 1;
        }
        false
    }

    pub fn effective_intlevel(&self) -> u32 {
        ps::effective_intlevel(self.ps)
    }

    pub fn request_irq_check(&mut self) {
        self.irq_check = true;
    }

    /// RSR/XSR.
    pub fn sr_read(&self, n: u32) -> u32 {
        match n {
            sr::LBEG => self.lbeg,
            sr::LEND => self.lend,
            sr::LCOUNT => self.lcount,
            sr::SAR => self.sar,
            sr::BR => self.br,
            sr::LITBASE => self.litbase,
            sr::SCOMPARE1 => self.scompare1,
            sr::ACCLO => self.acclo,
            sr::ACCHI => self.acchi,
            32..=35 => self.mr[(n - sr::MR0) as usize],
            sr::WINDOWBASE => self.windowbase,
            sr::WINDOWSTART => self.windowstart,
            sr::IBREAKENABLE => self.ibreakenable,
            sr::MEMCTL => self.memctl,
            sr::ATOMCTL => self.atomctl,
            128 | 129 => self.ibreaka[(n - sr::IBREAKA0) as usize],
            144 | 145 => self.dbreaka[(n - sr::DBREAKA0) as usize],
            160 | 161 => self.dbreakc[(n - sr::DBREAKC0) as usize],
            sr::CONFIGID0 => self.configid0,
            177..=183 => self.epc[(n - sr::EPC1) as usize],
            sr::DEPC => self.depc,
            194..=199 => self.eps[(n - sr::EPS2 + 1) as usize],
            sr::CONFIGID1 => self.configid1,
            209..=215 => self.excsave[(n - sr::EXCSAVE1) as usize],
            sr::CPENABLE => self.cpenable,
            sr::INTSET => self.interrupt,
            sr::INTENABLE => self.intenable,
            sr::PS => self.ps,
            sr::VECBASE => self.vecbase,
            sr::EXCCAUSE => self.exccause,
            sr::DEBUGCAUSE => self.debugcause,
            sr::CCOUNT => self.ccount,
            sr::PRID => self.prid,
            sr::ICOUNT => self.icount,
            sr::ICOUNTLEVEL => self.icountlevel,
            sr::EXCVADDR => self.excvaddr,
            240..=242 => self.ccompare[(n - sr::CCOMPARE0) as usize],
            244..=247 => self.misc[(n - sr::MISC0) as usize],
            _ => 0,
        }
    }

    /// Physical index of window register a`n`.
    #[inline(always)]
    pub fn ar_index(&self, n: u32) -> usize {
        ((self.windowbase * 4 + n) & 63) as usize
    }

    #[inline(always)]
    pub fn a(&self, n: u32) -> u32 {
        self.ar[self.ar_index(n)]
    }

    #[inline(always)]
    pub fn set_a(&mut self, n: u32, val: u32) {
        let i = self.ar_index(n);
        self.ar[i] = val;
    }
}

impl Default for Cpu {
    fn default() -> Cpu {
        Cpu::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_state() {
        let cpu = Cpu::new();

        assert_eq!(cpu.pc, 0x4000_0400);
        assert_eq!(cpu.ps, 0x0004_001F);
        assert_eq!(cpu.windowstart, 1);
        assert_eq!(cpu.prid, 0xCDCD);
    }

    #[test]
    fn register_window() {
        let mut cpu = Cpu::new();
        cpu.windowbase = 15;

        cpu.set_a(5, 42);
        assert_eq!(cpu.ar[(60 + 5) & 63], 42);
        assert_eq!(cpu.a(5), 42);
    }
}
