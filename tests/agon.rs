//! The headless Agon VDP against flexe: the M0 scenario (text, five screen
//! modes, drawing, a sound, a key press, mouse movement and a final general
//! poll) run free on both, with byte-identical artifacts required, from
//! reflexe's interpreter and from its JIT.
//!
//! Needs the flexe-trace harness (`tools/flexe-trace/build.sh`) and the
//! firmware; skipped without them.

use std::path::Path;
use std::process::Command;

use reflexe::Config;
use reflexe::agon::vdp::{self, CPU_HZ, Options, Vdp};
use reflexe::jit::JitConfig;

const HARNESS: &str = "target/flexe-trace/flexe-trace";
const FIRMWARE: &str = "agon-vdp/.pio/build/esp32dev/firmware.bin";
const MOUSE: &str = "2500 10 5 0 0\n2600 -3 -2 1 1\n2700 0 0 0 0\n";

#[test]
fn scenario_matches_flexe() {
    if !Path::new(HARNESS).exists() || !Path::new(FIRMWARE).exists() {
        eprintln!("skipped: needs {HARNESS} and {FIRMWARE}");
        return;
    }

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("agon");
    std::fs::create_dir_all(&dir).unwrap();
    let status = Command::new("python3")
        .arg("tools/flexe-trace/scenario.py")
        .arg(&dir)
        .status()
        .unwrap();
    assert!(status.success(), "scenario.py failed");
    std::fs::write(dir.join("mouse.txt"), MOUSE).unwrap();

    let flexe = dir.join("flexe");
    let status = Command::new(HARNESS)
        .args([
            "--firmware",
            FIRMWARE,
            "--done",
            "0x42:0.5",
            "--no-poll-spin",
            "--out",
        ])
        .arg(&flexe)
        .arg("--uart2-in")
        .arg(dir.join("uart2-in.bin"))
        .arg("--keys")
        .arg(dir.join("keys.txt"))
        .arg("--mouse")
        .arg(dir.join("mouse.txt"))
        .status()
        .unwrap();
    assert!(status.success(), "flexe-trace failed");

    for jit in [false, true] {
        let options = Options {
            done: Some((0x42, CPU_HZ / 2)),
            uart2_in: std::fs::read(dir.join("uart2-in.bin")).unwrap(),
            keys: vdp::parse_keys(&std::fs::read_to_string(dir.join("keys.txt")).unwrap()).unwrap(),
            mouse: Some(vdp::parse_mouse(MOUSE).unwrap()),
            // flexe-trace always applies the console-mode hack.
            serial_console: true,
            // Scheduled as flexe's, with its memory, for identical artifacts.
            flexe_batches: true,
            flexe_regions: true,
            ..Options::default()
        };
        run_and_compare(options, jit, "done", &flexe);
    }
}

/// Run reflexe on `options` and require the artifacts flexe left in `flexe`.
fn run_and_compare(options: Options, jit: bool, stop: &str, flexe: &Path) {
    let engine = if jit { "JIT" } else { "interpreter" };
    let read = |name: &str| std::fs::read(flexe.join(name)).unwrap();
    let stats = String::from_utf8(read("stats.json")).unwrap();

    let mut vdp = Vdp::new(&Config::from_file(FIRMWARE).unwrap(), options).unwrap();
    if jit {
        vdp.session.enable_jit(&JitConfig::default()).unwrap();
    }
    assert_eq!(vdp.run().unwrap(), stop, "{engine}");

    let out = vdp.out.borrow();
    assert!(
        out.vdp_to_mos == read("vdp-to-mos.bin"),
        "{engine}: VDP-to-MOS bytes differ"
    );
    assert!(
        out.uart0 == read("uart0.log"),
        "{engine}: UART0 logs differ"
    );
    assert!(out.audio == read("audio.raw"), "{engine}: audio differs");
    assert!(
        out.vga.ppm() == read("final.ppm"),
        "{engine}: final frames differ"
    );

    let cycles = vdp.cycles();
    assert!(
        stats.contains(&format!("\"cycles\":[{cycles},{cycles}]")),
        "{engine}: cycles differ: {stats}"
    );
    assert!(
        stats.contains(&format!("\"frames\":{},", out.vga.frames)),
        "{engine}: frames differ: {stats}"
    );
    let [c0, c1] = &vdp.session.cpus;
    assert!(
        stats.contains(&format!(
            "\"insn_count\":[{},{}]",
            c0.insn_count, c1.insn_count
        )),
        "{engine}: instruction counts differ: {stats}"
    );
}

/// Emulated seconds the steady-state workloads run: the end of
/// `tools/bench/bench.sh`'s window.
const STEADY_SECONDS: u64 = 7;

/// The steady-state benchmark workloads (`tools/bench/bench.sh`) run past
/// the end of boot, with reflexe's JIT, against flexe's interpreter. flexe's
/// artifacts are made once and kept under `target/steady-golden`, keyed by
/// the firmware and the input, so a run costs only reflexe's time.
#[test]
#[ignore]
fn steady_state_matches_flexe() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    if !Path::new(HARNESS).exists() || !Path::new(FIRMWARE).exists() {
        eprintln!("skipped: needs {HARNESS} and {FIRMWARE}");
        return;
    }
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("steady");
    std::fs::create_dir_all(&tmp).unwrap();
    let status = Command::new("python3")
        .arg("tools/bench/steady.py")
        .arg(&tmp)
        .arg("400")
        .status()
        .unwrap();
    assert!(status.success(), "steady.py failed");
    let busy = std::fs::read(tmp.join("uart2-in.bin")).unwrap();
    let idle = vec![0x17, 0x00, 0x80, 0x01];
    let firmware = std::fs::read(FIRMWARE).unwrap();

    for (name, input) in [("idle", idle), ("busy", busy)] {
        let mut h = DefaultHasher::new();
        (&firmware, &input, STEADY_SECONDS).hash(&mut h);
        let golden = Path::new("target/steady-golden").join(format!("{name}-{:016x}", h.finish()));
        if !golden.join("stats.json").exists() {
            std::fs::create_dir_all(&golden).unwrap();
            let input_path = golden.join("uart2-in.bin");
            std::fs::write(&input_path, &input).unwrap();
            let status = Command::new(HARNESS)
                .args(["--firmware", FIRMWARE, "--no-poll-spin", "--seconds"])
                .arg(STEADY_SECONDS.to_string())
                .arg("--uart2-in")
                .arg(&input_path)
                .arg("--out")
                .arg(&golden)
                .status()
                .unwrap();
            assert!(status.success(), "flexe-trace failed on {name}");
        }

        let options = Options {
            stop_cycles: STEADY_SECONDS * CPU_HZ,
            uart2_in: input,
            // flexe-trace always applies the console-mode hack.
            serial_console: true,
            // Scheduled as flexe's, with its memory, for identical artifacts.
            flexe_batches: true,
            flexe_regions: true,
            ..Options::default()
        };
        run_and_compare(options, true, "cycles", &golden);
    }
}

/// A software reset, as `esp_restart` asks for one: the firmware boots
/// again, then answers MOS (a general poll sent once it is up again).
#[test]
fn a_software_reset_boots_the_firmware_again() {
    if !Path::new(FIRMWARE).exists() {
        eprintln!("skipped: needs {FIRMWARE}");
        return;
    }

    let options = Options {
        done: Some((0x42, CPU_HZ / 10)),
        uart2_in: vec![23, 0, 0x80, 0x42],
        ..Options::default()
    };
    let mut vdp = Vdp::new(&Config::from_file(FIRMWARE).unwrap(), options).unwrap();
    vdp.session.enable_jit(&JitConfig::default()).unwrap();

    // Reset before MOS's bytes are admitted, a second after power-on, as
    // the firmware's write to RTC_CNTL_OPTIONS0 would ask.
    let reset_at = CPU_HZ;
    while vdp.cycles() < reset_at {
        assert_eq!(vdp.run_batch().unwrap(), None);
    }
    let boots = |vdp: &Vdp| {
        let log = String::from_utf8_lossy(&vdp.out.borrow().uart0).into_owned();
        log.matches("disableCore1WDT").count()
    };
    let before = boots(&vdp);
    vdp.session.bus.periph.rtc.reset_requested = true;
    vdp.session.bus.periph.rtc.requested_reset_cause = reflexe::periph::rtc::RESET_SW_CPU;

    let stop = loop {
        if let Some(stop) = vdp.run_batch().unwrap() {
            break stop;
        }
        assert!(vdp.cycles() < 6 * CPU_HZ, "no answer after the reset");
    };
    assert_eq!(stop, "done");
    assert_eq!(vdp.session.resets, 1);
    assert_eq!(boots(&vdp), before + 1, "the firmware's start-up again");
    assert_eq!(vdp.out.borrow().vdp_to_mos.last(), Some(&0x42));
}

/// A hard reset, as the host asks for one: the firmware boots again from
/// power-on, with RAM and the RTC domain cleared and the clock running on,
/// then answers MOS (a general poll sent once it is up again).
#[test]
fn a_hard_reset_boots_the_firmware_from_power_on() {
    use reflexe::periph::rtc::{RESET_POWERON, RESET_SW_CPU, RTC_BASE};

    if !Path::new(FIRMWARE).exists() {
        eprintln!("skipped: needs {FIRMWARE}");
        return;
    }

    let options = Options {
        done: Some((0x42, CPU_HZ / 10)),
        uart2_in: vec![23, 0, 0x80, 0x42],
        ..Options::default()
    };
    let mut vdp = Vdp::new(&Config::from_file(FIRMWARE).unwrap(), options).unwrap();
    vdp.session.enable_jit(&JitConfig::default()).unwrap();

    let reset_at = CPU_HZ;
    while vdp.cycles() < reset_at {
        assert_eq!(vdp.run_batch().unwrap(), None);
    }
    let boots = |vdp: &Vdp| {
        let log = String::from_utf8_lossy(&vdp.out.borrow().uart0).into_owned();
        log.matches("disableCore1WDT").count()
    };
    let before = boots(&vdp);

    // What a software reset would keep: an RTC store register, RTC slow
    // memory, the cause the firmware last asked for.
    const STORE0: u32 = RTC_BASE + 0x4C;
    const RTC_SLOW_END: u32 = 0x5000_1FFC;
    let bus = &mut vdp.session.bus;
    assert!(bus.periph.write(&mut bus.mem, STORE0, 0xDEAD_BEEF, 4));
    assert!(bus.mem.ram_write32(RTC_SLOW_END, 0xFEED_F00D));
    bus.periph.rtc.reset_cause = RESET_SW_CPU;
    bus.periph.rtc.requested_reset_cause = RESET_SW_CPU;

    vdp.hard_reset().unwrap();
    assert!(vdp.cycles() >= reset_at, "the clock runs on");
    let bus = &mut vdp.session.bus;
    assert_eq!(bus.periph.read(&mut bus.mem, STORE0), Some(0));
    assert_eq!(bus.mem.ram_read32(RTC_SLOW_END), Some(0));
    assert_eq!(bus.periph.rtc.reset_cause, RESET_POWERON);

    let stop = loop {
        if let Some(stop) = vdp.run_batch().unwrap() {
            break stop;
        }
        assert!(vdp.cycles() < 6 * CPU_HZ, "no answer after the reset");
    };
    assert_eq!(stop, "done");
    assert_eq!(vdp.session.resets, 1);
    assert_eq!(boots(&vdp), before + 1, "the firmware's start-up again");

    // The poll's answer, then the mode the firmware announces, as from
    // power-on (a software reset sends them the other way round).
    let to_mos = vdp.out.borrow().vdp_to_mos.clone();
    assert_eq!(to_mos.first_chunk(), Some(&[0x80, 1, 0x42]), "{to_mos:?}");
}
