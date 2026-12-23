//! The machine reflexe builds must match flexe's before the first instruction.
//!
//! The golden file comes from
//! `target/flexe-trace/flexe-trace --firmware FW --out DIR --dump-initial F`,
//! with a `firmware <sha256>` line prepended. Regenerate it when the firmware
//! changes.

use std::fmt::Write;
use std::path::Path;

use reflexe::cpu::Cpu;
use reflexe::target::{BACKINGS, Backing};
use reflexe::{Config, Session};
use sha2::{Digest, Sha256};

const FIRMWARE: &str = "agon-vdp/.pio/build/esp32dev/firmware.bin";
const GOLDEN: &str = "tests/golden/flexe-initial-state.txt";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

fn describe_cpu(out: &mut String, c: &Cpu) {
    let k = c.core_id;
    writeln!(out, "cpu{k}.pc {:08x}", c.pc).unwrap();
    writeln!(out, "cpu{k}.ps {:08x}", c.ps).unwrap();
    writeln!(out, "cpu{k}.windowbase {}", c.windowbase).unwrap();
    writeln!(out, "cpu{k}.windowstart {:08x}", c.windowstart).unwrap();
    writeln!(out, "cpu{k}.vecbase {:08x}", c.vecbase).unwrap();
    writeln!(out, "cpu{k}.prid {:08x}", c.prid).unwrap();
    writeln!(out, "cpu{k}.atomctl {:08x}", c.atomctl).unwrap();
    writeln!(out, "cpu{k}.configid0 {:08x}", c.configid0).unwrap();
    writeln!(out, "cpu{k}.configid1 {:08x}", c.configid1).unwrap();
    writeln!(out, "cpu{k}.ccount {:08x}", c.ccount).unwrap();
    writeln!(out, "cpu{k}.next_timer_event {:08x}", c.next_timer_event).unwrap();
    writeln!(out, "cpu{k}.running {}", c.running as u8).unwrap();
    writeln!(out, "cpu{k}.seed_entry_link {}", c.seed_entry_link as u8).unwrap();
    writeln!(out, "cpu{k}.pc_written {}", c.pc_written as u8).unwrap();
    writeln!(out, "cpu{k}.cycle_count {}", c.cycle_count).unwrap();

    for (i, v) in (0..64).map(|i| (i, c.ar[i])) {
        if v != 0 {
            writeln!(out, "cpu{k}.ar{i} {v:08x}").unwrap();
        }
    }

    let levels: Vec<String> = c.int_level.iter().map(u8::to_string).collect();
    writeln!(out, "cpu{k}.int_level {}", levels.join(" ")).unwrap();
}

/// The same text flexe-trace's `--dump-initial` writes.
fn describe(session: &Session) -> String {
    let mut out = String::new();
    let mem = session.mem();

    // Guest-call stacks are host memory in flexe, not a backing.
    for b in BACKINGS.into_iter().filter(|&b| b != Backing::GuestCall) {
        let digest = Sha256::digest(mem.backing(b));
        writeln!(
            out,
            "backing {} {:08x} {}",
            b.name(),
            mem.backing_size(b),
            hex(&digest)
        )
        .unwrap();
    }

    for run in mem.mapped_runs() {
        writeln!(
            out,
            "map {:08x} {:08x} {} {:08x}",
            run.start,
            run.end_inclusive,
            run.backing.name(),
            run.backing_offset
        )
        .unwrap();
    }

    writeln!(out, "flash_usable_size {:08x}", mem.flash_usable_size()).unwrap();
    describe_cpu(&mut out, session.cpu(0));
    describe_cpu(&mut out, session.cpu(1));
    for (addr, name) in &session.stubs.registered {
        writeln!(out, "hook {addr:08x} {name}").unwrap();
    }
    out
}

#[test]
fn matches_flexe() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let firmware = root.join(FIRMWARE);
    if !firmware.exists() {
        eprintln!("skipping: {} not built", firmware.display());
        return;
    }

    let golden = std::fs::read_to_string(root.join(GOLDEN)).unwrap();
    let (header, expected) = golden.split_once('\n').unwrap();
    let config = Config::from_file(&firmware).unwrap();

    let sha = hex(&Sha256::digest(&config.firmware));
    assert_eq!(
        header,
        format!("firmware {sha}"),
        "firmware differs from the golden's; regenerate it"
    );

    let session = Session::new(&config).unwrap();
    let actual = describe(&session);
    for (a, e) in actual.lines().zip(expected.lines()) {
        assert_eq!(a, e);
    }
    assert_eq!(actual.lines().count(), expected.lines().count());
}

#[test]
fn flash_mmu_tables_seeded() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let firmware = root.join(FIRMWARE);
    if !firmware.exists() {
        return;
    }

    let session = Session::new(&Config::from_file(&firmware).unwrap()).unwrap();
    let dport = &session.periph().dport;

    // DROM pages 0..4 map flash pages 1..5; IROM starts at entry 77.
    for core in 0..2 {
        assert_eq!(dport.flash_mmu_entry(core, 0), 1);
        assert_eq!(dport.flash_mmu_entry(core, 4), 5);
        assert_eq!(dport.flash_mmu_entry(core, 5), 0x100);
        assert_eq!(dport.flash_mmu_entry(core, 77), 6);
        assert_eq!(dport.flash_mmu_entry(core, 76), 0x100);
    }
}
