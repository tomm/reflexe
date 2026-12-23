//! Unit tests for the device models against flexe's behaviour.

use super::Peripherals;
use crate::mem::Memory;
use crate::target::Backing;

const UART2: u32 = 0x3FF6_E000;
const SPI1: u32 = 0x3FF4_2000;
const GPIO: u32 = 0x3FF4_4000;
const RTCIO: u32 = 0x3FF4_8400;
const DPORT_APP_GPIO_MAP: u32 = 0x3FF0_0000 + 0x218 + 22 * 4;

fn setup() -> (Peripherals, Memory) {
    let mut p = Peripherals::new();
    p.attach([0, 0]);
    let mem = Memory::new(0).unwrap();
    p.spi_attach(&mem);
    (p, mem)
}

#[test]
fn uart_fifo_and_rx_timeout() {
    let (mut p, mut mem) = setup();

    // CONF1: RX timeout enabled, threshold 10 symbol times.
    p.write(&mut mem, UART2 + 0x24, (1 << 31) | (10 << 24), 4);
    assert_eq!(p.uart_rx_inject(&mem, 2, b"hi"), 2);
    assert_eq!(p.read(&mut mem, UART2 + 0x1C), Some(2));
    assert_eq!(p.read(&mut mem, UART2 + 0x04).unwrap() & (1 << 8), 0);

    // The timeout is a deferred event: due once the clock passes it.
    let ccount = 100_000_000;
    p.cores[0].ccount = ccount;
    p.cores[1].ccount = ccount;
    p.eval_events(&mut mem, 0);
    assert_ne!(p.read(&mut mem, UART2 + 0x04).unwrap() & (1 << 8), 0);

    assert_eq!(p.read(&mut mem, UART2), Some(b'h' as u32));
    assert_eq!(p.read(&mut mem, UART2), Some(b'i' as u32));
    assert_eq!(p.read(&mut mem, UART2 + 0x1C), Some(0));
}

#[test]
fn uart_tx_raises_empty_and_done() {
    let (mut p, mut mem) = setup();
    p.write(&mut mem, UART2, b'x' as u32, 4);
    assert_eq!(p.read(&mut mem, UART2 + 0x04).unwrap() & 0x4002, 0x4002);
    assert_eq!(p.uart[2].tx_bytes, 1);
}

#[test]
fn spi_flash_read_program_erase() {
    let (mut p, mut mem) = setup();
    mem.load_flash(&[0x12, 0x34, 0x56, 0x78, 0xFF, 0xFF, 0xFF, 0xFF]);

    // Dedicated READ of 32 bits at offset 0 lands in W0.
    p.write(&mut mem, SPI1 + 0x04, 0, 4);
    p.write(&mut mem, SPI1 + 0x2C, 31, 4);
    p.write(&mut mem, SPI1, 1 << 31, 4);
    assert_eq!(p.read(&mut mem, SPI1 + 0x80), Some(0x7856_3412));

    // Page program only clears bits, and needs write enable.
    p.write(&mut mem, SPI1 + 0x80, 0x0000_00F0, 4);
    p.write(&mut mem, SPI1 + 0x04, 1 << 24 | 4, 4);
    p.write(&mut mem, SPI1, 1 << 25, 4);
    assert_eq!(mem.backing(Backing::FlashData)[4], 0xFF);
    p.write(&mut mem, SPI1, 1 << 30, 4);
    p.write(&mut mem, SPI1, 1 << 25, 4);
    assert_eq!(mem.backing(Backing::FlashData)[4], 0xF0);
    assert_eq!(mem.backing(Backing::FlashInsn)[4], 0xF0);

    // Sector erase.
    p.write(&mut mem, SPI1, 1 << 30, 4);
    p.write(&mut mem, SPI1 + 0x04, 0, 4);
    p.write(&mut mem, SPI1, 1 << 24, 4);
    assert!(
        mem.backing(Backing::FlashData)[..0x1000]
            .iter()
            .all(|&b| b == 0xFF)
    );
    assert_eq!(p.spi.flash_changed.len(), 2);
}

#[test]
fn gpio_edge_interrupt_routes_to_its_core() {
    let (mut p, mut mem) = setup();

    // GPIO source 22 to APP CPU line 5; pin 33 falling edge, APP CPU.
    p.write(&mut mem, DPORT_APP_GPIO_MAP, 5, 4);
    p.write(&mut mem, GPIO + 0x88 + 33 * 4, (2 << 7) | (1 << 13), 4);
    p.gpio_set_input(33, true);
    assert_eq!(p.cores[1].lines & (1 << 5), 0);
    p.gpio_set_input(33, false);
    assert_ne!(p.cores[1].lines & (1 << 5), 0);
    assert_eq!(p.read(&mut mem, GPIO + 0x50), Some(1 << 1));
    assert_eq!(p.read(&mut mem, GPIO + 0x74), Some(1 << 1));

    // Clearing the status lowers it.
    p.write(&mut mem, GPIO + 0x58, 1 << 1, 4);
    assert_eq!(p.cores[1].lines & (1 << 5), 0);
}

#[test]
fn rtcio_shares_pads_with_gpio() {
    let (mut p, mut mem) = setup();

    // RTC channel 9 is GPIO32: its input reads through RTC_GPIO_IN.
    p.gpio_set_input(32, true);
    assert_ne!(p.read(&mut mem, RTCIO + 0x24).unwrap() & (1 << (14 + 9)), 0);

    // Driving it from RTC enables the GPIO output with that level.
    p.write(&mut mem, RTCIO + 0x10, 1 << (14 + 9), 4);
    p.write(&mut mem, RTCIO + 0x04, 1 << (14 + 9), 4);
    assert!(p.gpio_output_enabled(32));
    assert_ne!(p.gpio.out1 & 1, 0);
}

/// A ULP with plain word memory, for running programs in isolation.
struct UlpMem {
    words: std::collections::HashMap<u32, u32>,
    wakes: u32,
}

impl super::ulp::UlpBus for UlpMem {
    fn read32(&mut self, addr: u32) -> u32 {
        self.words.get(&addr).copied().unwrap_or(0)
    }

    fn write32(&mut self, addr: u32, value: u32) {
        self.words.insert(addr, value);
    }

    fn ulp_wake(&mut self) {
        self.wakes += 1;
    }
}

#[test]
fn ulp_runs_a_loop_stores_and_wakes() {
    const START: u32 = 0x3FF4_882C;
    let program = [
        7 << 28 | 1 << 25 | 4 << 21,               // MOVE r0, 0
        7 << 28 | 1 << 25 | 1 << 4,                // ADD r0, r0, 1
        8 << 28 | 1 << 25 | 1 << 24 | 1 << 17 | 3, // JUMPR -1, 3, LT
        6 << 28 | 4 << 25 | 100 << 10 | 1 << 2,    // ST r0, r1, 100
        9 << 28 | 1,                               // WAKE
        11 << 28,                                  // HALT
    ];
    let mut m = UlpMem {
        words: (0..)
            .zip(program)
            .map(|(i, w)| (0x5000_0000 + 4 * i, w))
            .collect(),
        wakes: 0,
    };

    // Not started: it idles.
    let mut ulp = super::ulp::Ulp::default();
    assert_eq!(ulp.step(&mut m), 4);
    assert!(!ulp.running);

    m.words.insert(START, 0x300);
    let mut cost = 0;
    while ulp.running || cost == 0 {
        cost += ulp.step(&mut m);
    }
    assert!(!ulp.fault);
    assert_eq!(m.words[&START], 0x100);
    assert_eq!(ulp.r[0], 3);
    assert_eq!(m.words[&(0x5000_0000 + 4 * 100)], 3 << 21 | 3);
    assert_eq!(m.wakes, 1);
    assert_eq!(ulp.instructions, 10);
    assert_eq!(cost, 9 * 4 + 8);

    // HALT stops it until START is strobed again.
    assert_eq!(ulp.step(&mut m), 4);
    assert!(!ulp.running);
}

/// Event passes leave LACT uncounted while its alarm is not due. Nothing may
/// tell: not its registers, its interrupts or the next events, whatever is
/// written meanwhile, and whatever happens to its clock.
#[test]
fn lact_waits_unseen() {
    const LACT: u32 = 0x3FF5_F070;
    const PERIP_CLK_EN: u32 = 0x3FF0_00C0;
    const MHZ: u32 = 0x3FFE_01E0;
    let mut seed = 0x1234_5678_9ABC_DEF1_u64;
    let mut random = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as u32 % n
    };

    let (mut waited, mut fired) = (0, 0);
    for _ in 0..300 {
        // The second is made to count before each step, so never waits.
        let mut both = [setup(), setup()];
        let mut ccount = [0u32; 2];
        for step in 0..300 {
            let core = random(2) as usize;
            let far = [10, 300, 5_000, 200_000][random(4) as usize];
            ccount[core] = ccount[core].wrapping_add(random(far));
            let group = 0x1000 * (random(8) == 0) as u32;
            let (op, small, bits) = (random(24), random(3_000), random(1 << 10));

            let seen = [0, 1].map(|i| {
                let (p, mem) = &mut both[i];
                if i == 1 && p.timg.settle_lacts() {
                    waited += 1;
                }
                p.cores[0].ccount = ccount[0];
                p.cores[1].ccount = ccount[1];

                let reg = |off: u32| LACT + group + off;
                let mut got = 0;
                match op {
                    0 | 1 => {
                        let mut config = (bits & 7) << 10 | (2 + (bits >> 3 & 3)) << 13;
                        config |= ((bits & 0x60 != 0) as u32) << 31;
                        config |= ((bits & 0x180 != 0) as u32) << 30;
                        config |= (bits >> 9) << 29;
                        p.write(mem, reg(0), config, 4);
                    }
                    2 | 3 => {
                        let now = p.lact_counter_at(mem, core, group as usize / 0x1000, 0);
                        let alarm = (now.unwrap() + small as u64).wrapping_sub(500);
                        p.write(mem, reg(0x14), alarm as u32, 4);
                        p.write(mem, reg(0x18), (alarm >> 32) as u32, 4);
                    }
                    4 => _ = p.write(mem, reg(0x1C), small, 4),
                    5 => _ = p.write(mem, reg(0x24), 1, 4),
                    6 => _ = p.write(mem, reg(0x28), bits & 8, 4),
                    7 => _ = p.write(mem, reg(0x34), u32::MAX, 4),
                    8 if bits < 300 => {
                        let on = if bits < 100 { 0 } else { u32::MAX };
                        p.write(mem, PERIP_CLK_EN, on, 4);
                    }
                    9 if bits < 300 => {
                        mem.ram_write32(MHZ, [80, 160, 240][bits as usize % 3]);
                    }
                    10 => got = p.read(mem, reg(8)).unwrap() as u64,
                    11 => got = p.read(mem, reg(0x2C)).unwrap() as u64,
                    12 => {
                        let group = group as usize / 0x1000;
                        got = p.lact_counter_at(mem, core, group, small).unwrap_or(1);
                    }
                    13..16 => got = p.next_event(mem, core) as u64,
                    _ => got = p.eval_events(mem, core) as u64,
                }
                if op == 11 && got != 0 {
                    fired += 1;
                }
                let cores = p
                    .cores
                    .map(|c| (c.lines, c.event, c.kicked, c.dirty, c.check));
                (got, cores)
            });
            assert_eq!(seen[0], seen[1], "step {step}, operation {op}");
        }
    }
    assert!(
        waited > 10_000 && fired > 100,
        "{waited} waits, {fired} seen"
    );
}

/// A line is up while any source that a core routes to it is, whatever is
/// routed where meanwhile.
#[test]
fn interrupt_lines_follow_the_matrix() {
    // Of the sources and lines, a few, so that they meet.
    const SOURCES: [usize; 4] = [0, 17, 49, 68];
    const LINES: [u32; 3] = [2, 3, 5];
    const MAPS: [u32; 2] = [0x3FF0_0104, 0x3FF0_0218];
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as usize % n
    };

    let (mut p, mut mem) = setup();
    let mut map = [[None; 4]; 2];
    let mut level = [false; 4];
    let mut ups = 0;
    for step in 0..5_000 {
        let (s, core) = (random(4), random(2));
        if random(2) == 0 {
            let line = LINES[random(3)];
            map[core][s] = Some(line);
            p.write(&mut mem, MAPS[core] + 4 * SOURCES[s] as u32, line, 4);
        } else {
            level[s] = random(2) == 0;
            if level[s] {
                p.assert_interrupt(SOURCES[s]);
            } else {
                p.deassert_interrupt(SOURCES[s]);
            }
        }

        for core in 0..2 {
            for line in LINES {
                let up = (0..4).any(|s| level[s] && map[core][s] == Some(line));
                let is = p.cores[core].lines & 1 << line != 0;
                assert_eq!(is, up, "step {step}, core {core}, line {line}");
                ups += up as u32;
            }
        }
    }
    assert!(ups > 1_000, "the lines were seldom up");
}
