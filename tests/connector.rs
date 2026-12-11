//! The Rust API a host emulator uses: start the VDP, talk to it through the
//! connector, stop it. Run as fast as the host allows (no real-time
//! pacing). The tests run in parallel, so two VDPs share the process.

use crossbeam_channel::RecvTimeoutError;
use std::path::Path;
use std::time::{Duration, Instant};

use reflexe::agon::connector::{DbgSerialOut, KeyEvent, MouseCommand, SILENCE, Script, StopReason};
use reflexe::{ReflexeConfig, ReflexeConnector, start};

const FIRMWARE: &str = "agon-vdp/.pio/build/esp32dev/firmware.bin";
const LIMIT: Duration = Duration::from_secs(60);

fn config() -> Option<ReflexeConfig> {
    if !Path::new(FIRMWARE).exists() {
        eprintln!("skipping: no firmware at {FIRMWARE}");
        return None;
    }
    let mut c = ReflexeConfig::new(FIRMWARE);
    c.realtime = false;
    c.dbg_serial_out = DbgSerialOut::Connector;
    Some(c)
}

/// Read what the VDP sends MOS until `done` holds of it.
fn read_until(
    conn: &ReflexeConnector,
    got: &mut Vec<u8>,
    what: &str,
    done: impl Fn(&[u8]) -> bool,
) {
    let start = Instant::now();
    while !done(got) {
        match conn.vdp_serial_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(b) => got.push(b),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => panic!("the VDP stopped before {what}"),
        }
        assert!(start.elapsed() < LIMIT, "no {what}");
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn a_host_drives_the_vdp_through_the_connector() {
    let Some(config) = config() else { return };
    let (vdp, conn) = start(config).unwrap();

    // Clear to send only once the firmware is ready for MOS.
    assert!(!conn.cts(), "clear to send at power on");
    let start_wait = Instant::now();
    while !conn.cts() {
        assert!(start_wait.elapsed() < LIMIT, "never clear to send");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        conn.vdp_serial_tx.cts(),
        "the sender agrees with the connector"
    );
    assert!(vdp.status().cycles >= 302_400_000);

    // A general poll: the VDP answers once it has processed what came
    // before.
    let mut got = Vec::new();
    for b in [23, 0, 0x80, 0x42] {
        conn.vdp_serial_tx.send(b).unwrap();
    }
    read_until(&conn, &mut got, "the poll's answer", |v| {
        contains(v, &[0x80, 1, 0x42])
    });

    // A key press, through the emulated PS/2 keyboard and the firmware's
    // ULP program: a keyboard packet to MOS.
    let before = got.len();
    conn.key_tx.send(KeyEvent::down(0x1C)).unwrap();
    conn.key_tx.send(KeyEvent::up(0x1C)).unwrap();
    read_until(&conn, &mut got, "a keyboard packet", |v| {
        contains(&v[before..], &[0x81, 4])
    });

    // What the firmware set up on the devices.
    let keyboard: Vec<_> = conn.keyboard_rx.try_iter().collect();
    assert!(!keyboard.is_empty(), "no keyboard state");
    let mouse: Vec<_> = conn.mouse_rx.try_iter().collect();
    assert!(mouse.contains(&MouseCommand::Enable), "{mouse:?}");

    // Video: complete frames at the mode's rate.
    let frame = conn.frame_rx.recv_timeout(LIMIT).unwrap();
    assert!((320..=1024).contains(&frame.width), "{}", frame.width);
    assert_eq!(
        frame.rgb888.len(),
        frame.width as usize * frame.height as usize * 3
    );
    assert!(
        (12_000.0..20_000.0).contains(&frame.frame_period_us),
        "{}",
        frame.frame_period_us
    );
    assert!(frame.rgb888.iter().any(|&b| b != 0), "a blank screen");

    // Audio, and the debug console.
    assert_eq!(conn.audio.sample_rate(), 16384);
    assert!(conn.audio.available() > 0, "no audio");
    let samples = conn.audio.read(conn.audio.available() + 10);
    assert_eq!(samples.last(), Some(&SILENCE));
    let console: Vec<u8> = conn.dbg_serial_rx.try_iter().collect();
    assert!(!console.is_empty(), "no debug console output");

    // A hard reset: not clear to send while the firmware boots again, with
    // the clock running on, then it answers MOS.
    let cycles = vdp.status().cycles;
    conn.reset();
    let reset_wait = Instant::now();
    while conn.cts() {
        assert!(reset_wait.elapsed() < LIMIT, "still clear to send");
        std::thread::sleep(Duration::from_millis(1));
    }
    while !conn.cts() {
        assert!(reset_wait.elapsed() < LIMIT, "never clear to send again");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(vdp.status().cycles >= cycles + 302_400_000);

    let before = got.len();
    for b in [23, 0, 0x80, 0x43] {
        conn.vdp_serial_tx.send(b).unwrap();
    }
    read_until(&conn, &mut got, "the poll's answer after the reset", |v| {
        contains(&v[before..], &[0x80, 1, 0x43])
    });
    let console: Vec<u8> = conn.dbg_serial_rx.try_iter().collect();
    assert!(
        contains(&console, b"disableCore1WDT"),
        "no start-up on the debug console"
    );

    vdp.stop();
    assert_eq!(vdp.join().unwrap(), StopReason::Stopped);
    // What it sent before it stopped, then its end closed.
    let ended = loop {
        match conn.vdp_serial_rx.recv_timeout(Duration::from_secs(1)) {
            Ok(_) => continue,
            Err(e) => break e,
        }
    };
    assert_eq!(ended, RecvTimeoutError::Disconnected);
    assert!(!conn.cts(), "clear to send after the end");
    assert!(
        !conn.vdp_serial_tx.cts(),
        "sender clear to send after the end"
    );
}

#[test]
fn a_script_stops_the_run() {
    let Some(mut config) = config() else { return };
    config.script = Script {
        stop_frames: Some(2),
        ..Script::default()
    };
    let (vdp, conn) = start(config).unwrap();
    assert_eq!(vdp.join().unwrap(), StopReason::Frames);
    assert_eq!(conn.frame_rx.try_iter().count(), 2);

    let bad = ReflexeConfig::new("no/such/firmware.bin");
    assert!(start(bad).is_err());
}
