//! The classic ESP32 interrupt matrix (flexe `intr_matrix_*`): each
//! peripheral source routes to one CPU interrupt line per core.

use super::Peripherals;

pub const SOURCE_COUNT: usize = 71;

/// Map registers DPORT exposes per core.
pub const MAP_SOURCE_COUNT: u32 = 69;
const MAP_RESET: u8 = 16;

/// Lines 6/15/16 (CCOMPARE), 7/29 (software) and 11 (profiling) are
/// core-local: the map registers keep writes naming them, but no source
/// can drive them. ESP-IDF disconnects sources by mapping them to 6.
pub const INTERNAL_LINES: u32 = (1 << 6) | (1 << 7) | (1 << 11) | (1 << 15) | (1 << 16) | (1 << 29);

pub struct IntrMatrix {
    pub map: [[u8; SOURCE_COUNT]; 2],
    source_level: [bool; SOURCE_COUNT],
    /// Each core's level of every source `s`, in bit `s`.
    levels: [u128; 2],
    /// The sources each core routes to each line, by bit.
    routed: [[u128; 32]; 2],
    pending_sources: [u32; 3],
    source_status: [u32; SOURCE_COUNT],
}

impl IntrMatrix {
    pub fn new() -> IntrMatrix {
        let mut routed = [0; 32];
        routed[MAP_RESET as usize] = (1 << SOURCE_COUNT) - 1;
        IntrMatrix {
            map: [[MAP_RESET; SOURCE_COUNT]; 2],
            source_level: [false; SOURCE_COUNT],
            levels: [0; 2],
            routed: [routed; 2],
            pending_sources: [0; 3],
            source_status: [0; SOURCE_COUNT],
        }
    }

    pub fn source_level(&self, source: usize) -> bool {
        self.source_level[source]
    }

    /// The sources `core` routes to any of `lines`, with their levels.
    pub fn sources_on(&self, core: usize, lines: u32) -> Vec<(usize, bool)> {
        (0..SOURCE_COUNT)
            .filter(|&s| {
                (self.map[core & 1][s] as u32) < 32 && lines & (1 << self.map[core & 1][s]) != 0
            })
            .map(|s| (s, self.levels[core & 1] >> s & 1 != 0))
            .collect()
    }

    fn set_level(&mut self, core: usize, source: usize, assert: bool) {
        self.levels[core] = self.levels[core] & !(1 << source) | (assert as u128) << source;
    }

    /// Mark `source` pending or not, without driving it.
    pub fn set_pending(&mut self, source: usize, pending: bool) {
        let bit = 1 << (source % 32);
        if pending {
            self.pending_sources[source / 32] |= bit;
        } else {
            self.pending_sources[source / 32] &= !bit;
        }
    }
}

impl Default for IntrMatrix {
    fn default() -> IntrMatrix {
        IntrMatrix::new()
    }
}

fn routeable(cpu_int: u32) -> bool {
    cpu_int <= 31 && INTERNAL_LINES & (1 << cpu_int) == 0
}

impl Peripherals {
    /// flexe `intr_matrix_refresh_cpu_line`.
    fn intr_refresh_line(&mut self, core: usize, cpu_int: u32) {
        if !routeable(cpu_int) {
            return;
        }

        let m = &self.intr;
        let asserted = m.levels[core] & m.routed[core][cpu_int as usize] != 0;
        self.drive_line(core, 1 << cpu_int, asserted);
    }

    pub(super) fn drive_line(&mut self, core: usize, mask: u32, on: bool) {
        let deliver = self.deliver_irqs;
        let link = &mut self.cores[core];
        link.drive(mask, on);
        if !deliver {
            link.take_lines();
        }
    }

    /// flexe `intr_matrix_map_source`.
    pub fn intr_map_source(&mut self, core: usize, source: usize, cpu_int: u32) {
        if core > 1 || source >= SOURCE_COUNT || cpu_int > 31 {
            return;
        }
        let old = self.intr.map[core][source] as u32;
        self.intr.map[core][source] = cpu_int as u8;
        self.intr.routed[core][old as usize] &= !(1 << source);
        self.intr.routed[core][cpu_int as usize] |= 1 << source;
        self.intr_refresh_line(core, old);
        self.intr_refresh_line(core, cpu_int);
    }

    /// flexe `intr_matrix_update_source`: set one source's level on both
    /// cores.
    pub fn intr_update_source(&mut self, source: usize, assert: bool) {
        if source >= SOURCE_COUNT {
            return;
        }
        self.intr.source_level[source] = assert;
        for core in 0..2 {
            self.intr.set_level(core, source, assert);
            let line = self.intr.map[core][source] as u32;
            self.intr_refresh_line(core, line);
        }
    }

    /// flexe `intr_matrix_update_source_core`: GPIO routes per core.
    pub fn intr_update_source_core(&mut self, core: usize, source: usize, assert: bool) {
        if core > 1 || source >= SOURCE_COUNT {
            return;
        }
        self.intr.set_level(core, source, assert);
        let line = self.intr.map[core][source] as u32;
        self.intr_refresh_line(core, line);
        self.intr.source_level[source] =
            (self.intr.levels[0] | self.intr.levels[1]) >> source & 1 != 0;
    }

    /// flexe `periph_assert_interrupt`.
    pub fn assert_interrupt(&mut self, source: usize) {
        if source >= SOURCE_COUNT {
            return;
        }
        self.intr.pending_sources[source / 32] |= 1 << (source % 32);
        self.intr_update_source(source, true);
    }

    /// flexe `periph_assert_interrupt_status`: assert with the status bits
    /// that caused it.
    pub fn assert_interrupt_status(&mut self, source: usize, status: u32) {
        if source >= SOURCE_COUNT {
            return;
        }
        self.intr.pending_sources[source / 32] |= 1 << (source % 32);
        self.intr.source_status[source] = status;
        self.intr_update_source(source, true);
    }

    /// flexe `periph_deassert_interrupt`.
    pub fn deassert_interrupt(&mut self, source: usize) {
        if source >= SOURCE_COUNT {
            return;
        }
        self.intr.pending_sources[source / 32] &= !(1 << (source % 32));
        self.intr.source_status[source] = 0;
        self.intr_update_source(source, false);
    }

    /// flexe `periph_intr_matrix_set` (the ROM's `intr_matrix_set`).
    pub fn intr_matrix_set(&mut self, core: usize, cpu_int: u32, source: u32) {
        if (source as usize) < SOURCE_COUNT {
            self.intr_map_source(core, source as usize, cpu_int);
        }
    }
}
