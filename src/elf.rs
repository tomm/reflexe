//! Symbol lookup in a little-endian ELF32 file (the firmware's ELF), for
//! diagnostics: the adapter's breakpoints on panic handlers.

use std::collections::HashMap;

use crate::Error;

const SHT_SYMTAB: u32 = 2;
const SYMBOL_SIZE: usize = 16;

/// An ELF file's symbols, by name. A name defined twice keeps its first
/// address.
pub struct Symbols(HashMap<String, u32>);

impl Symbols {
    pub fn parse(bytes: &[u8]) -> Result<Symbols, Error> {
        let bad = || Error::new("not a little-endian ELF32 file");
        if bytes.len() < 0x34 || bytes[..4] != *b"\x7fELF" || bytes[4] != 1 || bytes[5] != 1 {
            return Err(bad());
        }
        let u16_at = |at: usize| -> Option<u16> {
            Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
        };
        let u32_at = |at: usize| -> Option<u32> {
            Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
        };

        let sections = u32_at(0x20).ok_or_else(bad)? as usize;
        let entry_size = u16_at(0x2E).ok_or_else(bad)? as usize;
        let count = u16_at(0x30).ok_or_else(bad)? as usize;
        let section = |i: usize| sections + i * entry_size;

        let mut symbols = HashMap::new();
        for i in 0..count {
            let header = section(i);
            if u32_at(header + 4).ok_or_else(bad)? != SHT_SYMTAB {
                continue;
            }
            let offset = u32_at(header + 0x10).ok_or_else(bad)? as usize;
            let size = u32_at(header + 0x14).ok_or_else(bad)? as usize;
            let strings = section(u32_at(header + 0x18).ok_or_else(bad)? as usize);
            let names = u32_at(strings + 0x10).ok_or_else(bad)? as usize;
            let names_size = u32_at(strings + 0x14).ok_or_else(bad)? as usize;
            let names = bytes.get(names..names + names_size).ok_or_else(bad)?;

            for at in (offset..offset + size).step_by(SYMBOL_SIZE) {
                let (Some(name), Some(value)) = (u32_at(at), u32_at(at + 4)) else {
                    return Err(bad());
                };
                let Some(tail) = names.get(name as usize..) else {
                    continue;
                };
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if end == 0 {
                    continue;
                }
                let name = String::from_utf8_lossy(&tail[..end]).into_owned();
                symbols.entry(name).or_insert(value);
            }
        }
        Ok(Symbols(symbols))
    }

    pub fn get(&self, name: &str) -> Option<u32> {
        self.0.get(name).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny ELF32: a null section, a symbol table and its strings.
    fn elf(symbols: &[(&str, u32)]) -> Vec<u8> {
        let mut names = vec![0u8];
        let mut table = vec![0u8; SYMBOL_SIZE];
        for (name, value) in symbols {
            table.extend_from_slice(&(names.len() as u32).to_le_bytes());
            table.extend_from_slice(&value.to_le_bytes());
            table.extend_from_slice(&[0; 8]);
            names.extend_from_slice(name.as_bytes());
            names.push(0);
        }

        let table_at = 0x34;
        let names_at = table_at + table.len();
        let sections_at = names_at + names.len();
        let mut f = vec![0u8; 0x34];
        f[..6].copy_from_slice(b"\x7fELF\x01\x01");
        f[0x20..0x24].copy_from_slice(&(sections_at as u32).to_le_bytes());
        f[0x2E..0x30].copy_from_slice(&40u16.to_le_bytes());
        f[0x30..0x32].copy_from_slice(&3u16.to_le_bytes());
        f.extend_from_slice(&table);
        f.extend_from_slice(&names);

        let header = |kind: u32, offset: usize, size: usize, link: u32| {
            let mut h = vec![0u8; 40];
            h[4..8].copy_from_slice(&kind.to_le_bytes());
            h[0x10..0x14].copy_from_slice(&(offset as u32).to_le_bytes());
            h[0x14..0x18].copy_from_slice(&(size as u32).to_le_bytes());
            h[0x18..0x1C].copy_from_slice(&link.to_le_bytes());
            h
        };
        f.extend(header(0, 0, 0, 0));
        f.extend(header(SHT_SYMTAB, table_at, table.len(), 2));
        f.extend(header(3, names_at, names.len(), 0));
        f
    }

    #[test]
    fn finds_symbols_by_name() {
        let s = Symbols::parse(&elf(&[("panic_abort", 0x400d_1234), ("x", 7), ("x", 9)])).unwrap();
        assert_eq!(s.get("panic_abort"), Some(0x400d_1234));
        assert_eq!(s.get("x"), Some(7));
        assert_eq!(s.get("esp_panic_handler"), None);
        assert!(Symbols::parse(b"not an elf").is_err());
    }

    /// The firmware's own ELF, when it has been built.
    #[test]
    fn finds_the_firmware_panic_handlers() {
        let Ok(bytes) = std::fs::read("agon-vdp/.pio/build/esp32dev/firmware.elf") else {
            return;
        };
        let s = Symbols::parse(&bytes).unwrap();
        assert!(s.get("panic_abort").is_some_and(|a| a >> 24 == 0x40));
        assert!(s.get("esp_panic_handler").is_some_and(|a| a >> 24 == 0x40));
    }
}
