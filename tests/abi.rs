//! The VDP ABI as a host emulator drives it: the VDP on its own thread,
//! paced to real time, with the eZ80's UART, a key and the video and audio
//! going through the exported functions. Its own test binary: the ABI's
//! state is global.

use std::path::Path;
use std::time::{Duration, Instant};

use reflexe::agon::abi::*;

const FIRMWARE: &str = "agon-vdp/.pio/build/esp32dev/firmware.bin";
const ELF: &str = "agon-vdp/.pio/build/esp32dev/firmware.elf";

/// Wait for `done`, reading what the VDP sends meanwhile into `from_vdp`.
fn wait(what: &str, from_vdp: &mut Vec<u8>, mut done: impl FnMut(&[u8]) -> bool) {
    let start = Instant::now();
    loop {
        let mut b = 0u8;
        // SAFETY: a valid byte.
        while unsafe { z80_recv_from_vdp(&mut b) } {
            from_vdp.push(b);
        }
        if done(from_vdp) {
            return;
        }
        assert!(!flexe_vdp_failed(), "the VDP failed waiting for {what}");
        assert!(start.elapsed() < Duration::from_secs(60), "no {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn send(bytes: &[u8], from_vdp: &mut Vec<u8>) {
    for &b in bytes {
        wait("clear to send", from_vdp, |_| z80_uart0_is_cts());
        z80_send_to_vdp(b);
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn a_host_drives_the_vdp_through_the_abi() {
    if !Path::new(FIRMWARE).exists() {
        eprintln!("skipping: no firmware at {FIRMWARE}");
        return;
    }
    let root = std::env::current_dir().unwrap();
    let artifacts = root.join("target/abi-test");
    let _ = std::fs::remove_dir_all(&artifacts);
    // SAFETY: before any thread of this test binary reads the environment.
    unsafe {
        std::env::set_var("AGON_FLEXE_FIRMWARE", root.join(FIRMWARE));
        std::env::set_var("AGON_FLEXE_ARTIFACTS", &artifacts);
        if Path::new(ELF).exists() {
            std::env::set_var("AGON_FLEXE_ELF", root.join(ELF));
        }
    }

    let vdp = std::thread::spawn(|| {
        vdp_setup();
        vdp_loop();
    });
    let mut from_vdp = Vec::new();

    // A general poll: the VDP answers once it has processed what came
    // before.
    send(&[23, 0, 0x80, 0x42], &mut from_vdp);
    wait("the poll's answer", &mut from_vdp, |v| {
        contains(v, &[0x80, 1, 0x42])
    });

    // A key, from PS/2 through the ULP to the firmware: a keyboard packet.
    let before = from_vdp.len();
    sendPS2KbEventToFabgl(0x1C, 1);
    sendPS2KbEventToFabgl(0x1C, 0);
    wait("a keyboard packet", &mut from_vdp, |v| {
        contains(&v[before..], &[0x81, 4])
    });

    wait("a frame", &mut from_vdp, |_| flexe_vdp_frames() > 0);
    let mut frame = vec![0u8; 1024 * 768 * 3];
    let (mut w, mut h, mut rate) = (0u32, 0u32, 0f32);
    // SAFETY: valid outputs, the frame big enough.
    unsafe { copyVgaFramebuffer(&mut w, &mut h, frame.as_mut_ptr(), &mut rate) };
    assert!(
        (320..=1024).contains(&w) && (200..=768).contains(&h),
        "{w}x{h}"
    );
    assert!(rate > 50.0 && rate < 80.0, "{rate} Hz");
    assert!(
        frame[..(w * h * 3) as usize].iter().any(|&b| b != 0),
        "a blank screen"
    );

    let mut audio = [0u8; 256];
    // SAFETY: a valid buffer.
    unsafe { getAudioSamples(audio.as_mut_ptr(), audio.len() as u32) };

    vdp_shutdown();
    vdp.join().unwrap();
    assert!(!flexe_vdp_failed());
    assert!(flexe_vdp_cycles() > 300_000_000);

    let stats = std::fs::read_to_string(artifacts.join("stats.json")).unwrap();
    assert!(stats.contains("\"engine\":\"jit\""), "{stats}");
    assert!(stats.contains("\"failed\":false"), "{stats}");
    assert!(stats.contains("\"stopped\":\"signal\""), "{stats}");
    let sent = std::fs::read(artifacts.join("vdp-to-mos.bin")).unwrap();
    assert!(
        sent.starts_with(&from_vdp),
        "the artifact is not what the host read"
    );
    let received = std::fs::read(artifacts.join("mos-to-vdp.bin")).unwrap();
    assert_eq!(received, [23, 0, 0x80, 0x42]);
}
