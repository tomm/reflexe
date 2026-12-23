//! reflexe: an ESP32 (Xtensa LX6) emulator for the Agon VDP firmware,
//! ported from flexe.

pub mod agon;
pub mod bus;
pub mod cpu;
pub mod elf;
pub mod hash;
pub mod interp;
pub mod jit;
pub mod loader;
pub mod mem;
pub mod periph;
pub mod regfile;
pub mod replay;
pub mod rom;
pub mod session;
pub mod stubs;
pub mod target;
pub mod trace;

pub use agon::connector::{Reflexe, ReflexeConfig, ReflexeConnector, start};
pub use session::{Config, Session};

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
