//! Replay a flexe full-state trace on reflexe and report the first
//! divergence.
//!
//! usage: trace-diff [--trace-driven] FIRMWARE.bin TRACE[.zst] [MAX_DISPATCHES]
//!
//! Interrupts and the ULP and PS/2 devices are reflexe's own, checked
//! against the trace; `--trace-driven` takes them from the trace instead.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use reflexe::replay::Replay;
use reflexe::trace::TraceReader;
use reflexe::{Config, Session};

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().collect();
    let trace_driven = args.iter().any(|a| a == "--trace-driven");
    args.retain(|a| a != "--trace-driven");
    if args.len() < 3 {
        eprintln!("usage: trace-diff [--trace-driven] FIRMWARE.bin TRACE[.zst] [MAX_DISPATCHES]");
        return ExitCode::from(2);
    }
    let limit = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(u64::MAX);

    let replay = Config::from_file(&args[1])
        .and_then(|config| Session::new(&config))
        .and_then(|session| Replay::new(session, TraceReader::open(Path::new(&args[2]))?));
    let mut replay = match replay {
        Ok(mut r) => {
            if trace_driven {
                r.use_trace_driven();
            }
            // As flexe-trace's PS/2 model reads it.
            if let Ok(rise) = std::env::var("AGON_FLEXE_PS2_RISE_US")
                && !rise.is_empty()
            {
                r.ps2_rise_us = reflexe::agon::ps2::parse_rise_us(&rise);
            }
            r
        }
        Err(e) => {
            eprintln!("trace-diff: {e}");
            return ExitCode::from(2);
        }
    };

    let start = Instant::now();
    let outcome = replay.run(limit);
    let s = &replay.summary;
    eprintln!(
        "{} dispatches (core 0: {}, core 1: {}), {} hooks ({} native, {} from the trace, {} adopted), \
         {} forced interrupts, {:.1}s",
        s.dispatches,
        s.per_core[0],
        s.per_core[1],
        s.hooks,
        s.native_stubs,
        s.stub_states,
        s.adopted,
        s.interrupts_forced,
        start.elapsed().as_secs_f64()
    );

    let uarts = &replay.session.bus.periph.uart;
    eprintln!(
        "UART bytes out/in: UART0 {}/{}, UART1 {}/{}, UART2 {}/{}",
        uarts[0].tx_bytes,
        uarts[0].rx_bytes,
        uarts[1].tx_bytes,
        uarts[1].rx_bytes,
        uarts[2].tx_bytes,
        uarts[2].rx_bytes
    );
    if let Some(board) = replay.board() {
        let ulp = &replay.session.bus.periph.ulp;
        eprintln!(
            "ULP: {} instructions, {} ticks; PS/2 keyboard bytes sent/received: {}/{}",
            ulp.instructions, ulp.ticks, board.keyboard.sent, board.keyboard.received
        );
    }

    for (index, core, pc, pending) in &s.forced_examples {
        eprintln!(
            "  forced interrupt: dispatch {index} core {core} pc {pc:#010x} pending {pending:#010x}"
        );
    }

    match outcome {
        Ok(Ok(())) => {
            println!("no divergence");
            ExitCode::SUCCESS
        }
        Ok(Err(d)) => {
            print!("{}", d.report);
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("trace-diff: {e}");
            ExitCode::from(2)
        }
    }
}
