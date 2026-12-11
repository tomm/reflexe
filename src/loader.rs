//! ESP app image loader (flexe `loader.c`), standalone-app path only.
//!
//! The image is laid out as a factory flash would be: a copy at flash offset
//! 0x10000, internal-RAM segments copied in, a synthesized partition table at
//! 0x8000, and the flash MMU seeded the way the second-stage bootloader
//! leaves it.

use md5::{Digest, Md5};

use crate::Error;
use crate::bus::Bus;
use crate::mem::Memory;
use crate::target::{self, Backing};

const HEADER_SIZE: usize = 24;
const MAX_SEGMENTS: usize = 16;

/// Load addresses below this are reserved blocks (padding, MD5) that are
/// parsed but never copied into memory.
const RESERVED_LOAD_ADDR_END: u32 = 0x1000_0000;

/// Facts from an image header, before anything is loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub chip_id: u16,
    pub flash_size: u32,
    pub entry_point: u32,
    pub segment_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub addr: u32,
    pub size: u32,
    /// Offset of the segment's data from the start of the image.
    pub image_offset: u32,
}

#[derive(Clone, Debug)]
pub struct LoadResult {
    pub info: ImageInfo,
    pub segments: Vec<Segment>,
}

fn le16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Read and check an image header (flexe `loader_probe_bin`).
pub fn probe(image: &[u8]) -> Result<ImageInfo, Error> {
    if image.len() < HEADER_SIZE {
        return Err(Error::new("image too short for an ESP image header"));
    }
    if image[0] != 0xE9 {
        return Err(Error::new(format!(
            "bad magic {:#04x}: only standalone app images are supported",
            image[0]
        )));
    }
    if is_merged_flash_image(image) {
        return Err(Error::new(
            "merged flash images are not supported; use the app .bin",
        ));
    }

    let chip_id = le16(&image[12..]);
    if chip_id != target::IMAGE_CHIP_ID {
        return Err(Error::new(format!(
            "image chip ID {chip_id:#06x} is not a classic ESP32"
        )));
    }

    let flash_size_code = image[3] >> 4;
    if flash_size_code > 7 {
        return Err(Error::new(format!(
            "unsupported flash-size code {flash_size_code:#x}"
        )));
    }

    Ok(ImageInfo {
        chip_id,
        flash_size: 1 << (20 + flash_size_code),
        entry_point: le32(&image[4..]),
        segment_count: image[1] as usize,
    })
}

/// A bootloader image followed by a partition table and an app at their
/// usual offsets.
fn is_merged_flash_image(image: &[u8]) -> bool {
    let pt = target::PARTITION_TABLE_OFFSET as usize;
    let app = target::DEFAULT_APP_OFFSET as usize;
    if image.len() < app + HEADER_SIZE {
        return false;
    }

    let entry = &image[pt..pt + 32];
    let offset = le32(&entry[4..]);
    let size = le32(&entry[8..]);
    entry[0] == 0xAA
        && entry[1] == 0x50
        && entry[2] <= 1
        && offset >= target::PARTITION_TABLE_OFFSET + 0x1000
        && offset & 0xFFF == 0
        && size != 0
        && offset as u64 + size as u64 <= target::MAXIMUM_FLASH_SIZE as u64
        && image[app] == 0xE9
        && le16(&image[app + 12..]) == target::IMAGE_CHIP_ID
}

/// Load a standalone app image into a freshly built machine.
pub fn load(bus: &mut Bus, image: &[u8]) -> Result<LoadResult, Error> {
    let info = probe(image)?;

    let capacity = bus.mem.flash_physical_size();
    if info.flash_size > capacity {
        return Err(Error::new(format!(
            "image declares {} MiB of flash, memory provides {} MiB",
            info.flash_size >> 20,
            capacity >> 20
        )));
    }

    let app_offset = target::DEFAULT_APP_OFFSET;
    if image.len() as u64 > (info.flash_size - app_offset) as u64 {
        return Err(Error::new(format!(
            "app image of {} bytes does not fit {:#x} bytes of flash at {app_offset:#x}",
            image.len(),
            info.flash_size
        )));
    }

    let at = app_offset as usize;
    bus.mem.backing_mut(Backing::FlashData)[at..at + image.len()].copy_from_slice(image);
    bus.mem.backing_mut(Backing::FlashInsn)[at..at + image.len()].copy_from_slice(image);

    let segments = parse_segments(&mut bus.mem, image, &info)?;
    synthesize_partition_table(&mut bus.mem, image.len() as u32, info.flash_size)?;
    seed_flash_mmu(bus, &segments, app_offset)?;
    Ok(LoadResult { info, segments })
}

/// Load the image again after a software reset (flexe
/// `loader_rebuild_bin_for_target`): its internal-memory segments and the
/// flash MMU, keeping flash as the firmware left it.
pub fn reload(bus: &mut Bus, image: &[u8]) -> Result<LoadResult, Error> {
    let info = probe(image)?;
    let segments = parse_segments(&mut bus.mem, image, &info)?;
    seed_flash_mmu(bus, &segments, target::DEFAULT_APP_OFFSET)?;
    Ok(LoadResult { info, segments })
}

/// Walk the segment table, copying internal-memory segments (flexe
/// `loader_parse_image`). Flash segments are reached through the MMU.
fn parse_segments(mem: &mut Memory, image: &[u8], info: &ImageInfo) -> Result<Vec<Segment>, Error> {
    if info.segment_count < 1 || info.segment_count > MAX_SEGMENTS {
        return Err(Error::new(format!(
            "bad segment count {}",
            info.segment_count
        )));
    }

    let mut segments = Vec::with_capacity(info.segment_count);
    let mut pos = HEADER_SIZE;
    for i in 0..info.segment_count {
        let header = image
            .get(pos..pos + 8)
            .ok_or_else(|| Error::new(format!("segment {i} header truncated")))?;
        let addr = le32(header);
        let size = le32(&header[4..]);
        pos += 8;

        if size > 16 * 1024 * 1024 {
            return Err(Error::new(format!("segment {i} too large: {size}")));
        }
        let data = image
            .get(pos..pos + size as usize)
            .ok_or_else(|| Error::new(format!("segment {i} data truncated")))?;

        let in_drom = (target::DROM_START..target::DROM_END).contains(&addr);
        let in_irom = (target::IROM_START..target::IROM_END).contains(&addr);
        let end = addr as u64 + size as u64;
        if (in_drom && end > target::DROM_END as u64) || (in_irom && end > target::IROM_END as u64)
        {
            return Err(Error::new(format!(
                "segment {i} crosses its flash window at {addr:#010x} ({size} bytes)"
            )));
        }
        if !in_drom && !in_irom && addr >= RESERVED_LOAD_ADDR_END {
            mem.load(addr, data)
                .map_err(|e| Error::new(format!("segment {i} at {addr:#010x}: {e}")))?;
        }

        segments.push(Segment {
            addr,
            size,
            image_offset: pos as u32,
        });
        pos += size as usize;
    }
    Ok(segments)
}

// ===== Partition table =====
// A bare app image carries no partition table, but ESP-IDF reads one from
// flash 0x8000 during startup. Synthesize what esptool would emit: factory
// app, nvs, phy_init, coredump, then a filesystem partition on the rest.

const PT_TYPE_APP: u8 = 0x00;
const PT_TYPE_DATA: u8 = 0x01;
const PT_SUB_FACTORY: u8 = 0x00;
const PT_SUB_PHY: u8 = 0x01;
const PT_SUB_NVS: u8 = 0x02;
const PT_SUB_COREDUMP: u8 = 0x03;
const PT_SUB_SPIFFS: u8 = 0x82;

/// ESP ROM `crc32_le`: zlib CRC-32.
pub fn crc32_le(crc: u32, data: &[u8]) -> u32 {
    let mut crc = !crc;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xEDB8_8320 } else { 0 };
        }
    }
    !crc
}

fn partition_entry(
    table: &mut [u8],
    index: usize,
    kind: u8,
    subtype: u8,
    offset: u32,
    size: u32,
    label: &str,
) {
    let p = &mut table[index * 32..index * 32 + 32];
    p[0] = 0xAA;
    p[1] = 0x50;
    p[2] = kind;
    p[3] = subtype;
    p[4..8].copy_from_slice(&offset.to_le_bytes());
    p[8..12].copy_from_slice(&size.to_le_bytes());
    p[12..32].fill(0);
    let label = &label.as_bytes()[..label.len().min(15)];
    p[12..12 + label.len()].copy_from_slice(label);
}

fn synthesize_partition_table(
    mem: &mut Memory,
    app_size: u32,
    usable_flash_size: u32,
) -> Result<(), Error> {
    let flash_size = mem.backing_size(Backing::FlashData).min(usable_flash_size);
    let pt_offset = target::PARTITION_TABLE_OFFSET;
    if pt_offset > flash_size || flash_size - pt_offset < 0x1000 {
        return Err(Error::new("no room for a partition table"));
    }

    // Respect a table that is already there.
    let flash = mem.backing(Backing::FlashData);
    if flash[pt_offset as usize] == 0xAA && flash[pt_offset as usize + 1] == 0x50 {
        return Ok(());
    }

    let mut table = [0xFFu8; 0x1000];
    let factory_size = (app_size + 0xFFFF) & !0xFFFF;
    let mut off = target::DEFAULT_APP_OFFSET;
    let mut n = 0;
    let mut erase = Vec::new();

    partition_entry(
        &mut table,
        n,
        PT_TYPE_APP,
        PT_SUB_FACTORY,
        off,
        factory_size,
        "factory",
    );
    n += 1;
    off += factory_size;

    let fits = |off: u32, size: u32| off <= flash_size && flash_size - off >= size;
    if fits(off, 0x6000) {
        partition_entry(&mut table, n, PT_TYPE_DATA, PT_SUB_NVS, off, 0x6000, "nvs");
        erase.push((off, 0x6000));
        n += 1;
        off += 0x6000;
    }
    if fits(off, 0x1000) {
        partition_entry(
            &mut table,
            n,
            PT_TYPE_DATA,
            PT_SUB_PHY,
            off,
            0x1000,
            "phy_init",
        );
        erase.push((off, 0x1000));
        n += 1;
        off += 0x1000;
    }
    if fits(off, 0x10000) {
        partition_entry(
            &mut table,
            n,
            PT_TYPE_DATA,
            PT_SUB_COREDUMP,
            off,
            0x10000,
            "coredump",
        );
        erase.push((off, 0x10000));
        n += 1;
        off += 0x10000;
    }

    // A filesystem partition starts on a 64 KiB erase-block boundary.
    off = (off + 0xFFFF) & !0xFFFF;
    if fits(off, 0x10000) {
        partition_entry(
            &mut table,
            n,
            PT_TYPE_DATA,
            PT_SUB_SPIFFS,
            off,
            flash_size - off,
            "spiffs",
        );
        n += 1;
    }

    // MD5 entry (magic 0xEBEB, digest at +16) over the entries, then CRC32
    // over the entries and the MD5 entry.
    let digest = Md5::digest(&table[..n * 32]);
    let md5 = &mut table[n * 32..n * 32 + 32];
    md5[0] = 0xEB;
    md5[1] = 0xEB;
    md5[16..32].copy_from_slice(&digest);
    let crc = crc32_le(0, &table[..n * 32 + 32]);
    table[n * 32 + 32..n * 32 + 36].copy_from_slice(&crc.to_le_bytes());

    let at = pt_offset as usize;
    mem.backing_mut(Backing::FlashData)[at..at + table.len()].copy_from_slice(&table);
    mem.backing_mut(Backing::FlashInsn)[at..at + table.len()].copy_from_slice(&table);

    // Only the data view is erased, as in flexe.
    for (offset, size) in erase {
        mem.backing_mut(Backing::FlashData)[offset as usize..(offset + size) as usize].fill(0xFF);
    }
    Ok(())
}

// ===== Flash MMU =====

/// Write a DPORT MMU table entry through the bus if a device models it.
fn write_mmio_if_modeled(bus: &mut Bus, addr: u32, val: u32) {
    if bus.periph.is_modeled(addr) {
        bus.write32(addr, val);
    }
}

/// Seed the PRO and APP flash MMU tables as the ROM bootloader leaves them
/// (flexe `loader_seed_esp32_flash_mmu`): every entry invalid except the
/// app's DROM pages (0..63) and the IROM pages covering its flash text.
fn seed_flash_mmu(bus: &mut Bus, segments: &[Segment], app_flash_offset: u32) -> Result<(), Error> {
    let page_size = target::FLASH_MMU_PAGE_SIZE;
    let [pro, app] = target::FLASH_MMU_TABLE_BASE;

    bus.mem
        .unmap_range(target::DROM_START, target::DROM_END - target::DROM_START)?;
    bus.mem
        .unmap_range(target::IROM_START, target::IROM_END - target::IROM_START)?;
    for e in 0..target::FLASH_MMU_ENTRY_COUNT {
        write_mmio_if_modeled(bus, pro + e * 4, target::FLASH_MMU_INVALID_ENTRY);
        write_mmio_if_modeled(bus, app + e * 4, target::FLASH_MMU_INVALID_ENTRY);
    }

    // DROM: enough pages from 0x3F400000 to cover every DROM segment.
    let mut drom_pages = 0;
    for s in segments {
        let end = s.addr.wrapping_add(s.size);
        if (0x3F40_0000..0x3F80_0000).contains(&s.addr) && end > 0x3F40_0000 {
            drom_pages = drom_pages.max((end - 0x3F40_0000).div_ceil(0x10000));
        }
    }
    let drom_pages = drom_pages.clamp(1, 64);
    for e in 0..drom_pages {
        let physical = e + app_flash_offset / page_size;
        write_mmio_if_modeled(bus, pro + e * 4, physical);
        write_mmio_if_modeled(bus, app + e * 4, physical);
        bus.mem.map_backing_range(
            target::DROM_START + e * page_size,
            Backing::FlashData,
            physical * page_size,
            page_size,
        )?;
    }

    // IROM: entry e covers 0x40000000 + (e - 64) * 64 KiB, for segments in
    // the flash instruction window only.
    for s in segments {
        if !(0x400D_0000..0x4040_0000).contains(&s.addr) || s.size == 0 {
            continue;
        }

        let first = 64 + ((s.addr & 0x3F_FFFF) >> 16);
        let last = 64 + (((s.addr + s.size - 1) & 0x3F_FFFF) >> 16);
        for e in first..=last.min(127) {
            let vbase = 0x4000_0000 + (e - 64) * 0x10000;
            // Wraps for the first page, whose base lies below the segment.
            let flash = app_flash_offset
                .wrapping_add(s.image_offset)
                .wrapping_add(vbase.wrapping_sub(s.addr));
            let page = flash / page_size;
            write_mmio_if_modeled(bus, pro + e * 4, page);
            write_mmio_if_modeled(bus, app + e * 4, page);
            bus.mem
                .map_backing_range(vbase, Backing::FlashInsn, page * page_size, page_size)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_zlib() {
        assert_eq!(crc32_le(0, b"123456789"), 0xCBF4_3926);
    }
}
