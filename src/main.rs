use std::process::ExitCode;

use reflexe::{Config, Session};

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: reflexe FIRMWARE.bin");
        return ExitCode::from(2);
    };

    let session = match Config::from_file(&path).and_then(|config| Session::new(&config)) {
        Ok(session) => session,
        Err(e) => {
            eprintln!("reflexe: {e}");
            return ExitCode::FAILURE;
        }
    };

    let info = &session.load.info;
    println!(
        "loaded {path}: entry {:#010x}, {} segments, {} MiB flash",
        info.entry_point,
        session.load.segments.len(),
        info.flash_size >> 20
    );
    for s in &session.load.segments {
        println!("  {:#010x} {:#8x} bytes", s.addr, s.size);
    }
    ExitCode::SUCCESS
}
