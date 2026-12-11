//! reflexe's interpreter must follow flexe instruction for instruction.
//!
//! Records a short full-state trace with the flexe harness
//! (`tools/flexe-trace/build.sh`) and replays it. Skipped when the harness
//! or the firmware has not been built. Longer runs: `trace-diff`.

use std::path::Path;
use std::process::Command;

use reflexe::replay::Replay;
use reflexe::trace::TraceReader;
use reflexe::{Config, Session};

const FIRMWARE: &str = "agon-vdp/.pio/build/esp32dev/firmware.bin";
const HARNESS: &str = "target/flexe-trace/flexe-trace";

/// Through boot to the point both cores run the firmware's tasks.
const CYCLES: &str = "40000000";

#[test]
fn boot_matches_flexe() {
    if !Path::new(HARNESS).exists() || !Path::new(FIRMWARE).exists() {
        eprintln!("skipped: needs {HARNESS} and {FIRMWARE}");
        return;
    }

    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lockstep");
    std::fs::create_dir_all(&out).unwrap();
    let trace = out.join("boot.bin");
    let status = Command::new(HARNESS)
        .args([
            "--firmware",
            FIRMWARE,
            "--cycles",
            CYCLES,
            "--trace-full",
            "--out",
        ])
        .arg(&out)
        .arg("--trace")
        .arg(&trace)
        .status()
        .unwrap();
    assert!(status.success(), "flexe-trace failed");

    let session = Session::new(&Config::from_file(FIRMWARE).unwrap()).unwrap();
    let mut replay = Replay::new(session, TraceReader::open(&trace).unwrap()).unwrap();
    if let Err(divergence) = replay.run(u64::MAX).unwrap() {
        panic!("{}", divergence.report);
    }

    let s = &replay.summary;
    assert!(
        s.per_core[0] > 1_000_000 && s.per_core[1] > 100_000,
        "too short a run: {s:?}"
    );
    assert_eq!(s.adopted, 0);
    assert_eq!(s.interrupts_forced, 0);
}
