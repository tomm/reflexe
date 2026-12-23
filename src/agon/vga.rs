//! The Agon's VGA output: the firmware streams 8-bit pixels to I2S1, with
//! HSync in bit 6 and VSync in bit 7 and 2 bits each of R, G and B below.
//! This decodes that stream into frames, as the adapter's `capture_vga`
//! does: the raster from the sync edges, cropped by the modeline of the
//! mode the firmware last reported.

const RASTER_COLUMNS: usize = 1408;
const RASTER_ROWS: usize = 1200;

/// One of the Agon VDP's standard modelines.
struct Timing {
    width: u32,
    height: u32,
    h_total: u32,
    h_sync: u32,
    v_total: u32,
    v_sync: u32,
    repeat: u32,
}

const MODES: [Timing; 9] = [
    Timing {
        width: 640,
        height: 480,
        h_total: 800,
        h_sync: 656,
        v_total: 525,
        v_sync: 490,
        repeat: 1,
    },
    Timing {
        width: 640,
        height: 240,
        h_total: 800,
        h_sync: 656,
        v_total: 262,
        v_sync: 245,
        repeat: 2,
    },
    Timing {
        width: 320,
        height: 240,
        h_total: 400,
        h_sync: 328,
        v_total: 262,
        v_sync: 245,
        repeat: 2,
    },
    Timing {
        width: 320,
        height: 200,
        h_total: 400,
        h_sync: 328,
        v_total: 224,
        v_sync: 206,
        repeat: 2,
    },
    Timing {
        width: 512,
        height: 384,
        h_total: 672,
        h_sync: 524,
        v_total: 403,
        v_sync: 385,
        repeat: 2,
    },
    Timing {
        width: 640,
        height: 512,
        h_total: 844,
        h_sync: 664,
        v_total: 533,
        v_sync: 513,
        repeat: 2,
    },
    Timing {
        width: 640,
        height: 256,
        h_total: 844,
        h_sync: 664,
        v_total: 267,
        v_sync: 257,
        repeat: 4,
    },
    Timing {
        width: 800,
        height: 600,
        h_total: 1056,
        h_sync: 840,
        v_total: 628,
        v_sync: 601,
        repeat: 1,
    },
    Timing {
        width: 1024,
        height: 768,
        h_total: 1344,
        h_sync: 1048,
        v_total: 806,
        v_sync: 771,
        repeat: 1,
    },
];

/// Where a published frame is in its raster.
#[derive(Clone, Copy)]
struct Crop {
    left: usize,
    top: usize,
    repeat: usize,
}

pub struct Vga {
    /// The raster being scanned, and the one that the last complete frame
    /// was. They change places at each frame, so publishing copies nothing.
    rasters: [Vec<u8>; 2],
    /// Which of them is being scanned.
    scanned: usize,
    /// For each row, which of them has it as it is, and how many columns
    /// were scanned into it since the other had.
    latest: Vec<(u8, u16)>,
    /// Where the last complete frame is in the other raster.
    shown: Crop,
    /// That frame as packed RGB, made when first asked for.
    rgb: std::cell::OnceCell<Vec<u8>>,
    scan_x: u32,
    scan_y: u32,
    scan_columns: u32,
    scan_rows: u32,
    previous_pixel: u8,
    scan_started: bool,
    screen_width: u32,
    screen_height: u32,
    crop_left: u32,
    crop_top: u32,
    scan_repeat: u32,
    expected_columns: u32,
    expected_rows: u32,
    /// The last complete frame's size.
    pub width: u32,
    pub height: u32,
    pub pixel_rate: u32,
    /// The last complete frame's rate, in Hz, and period, in µs.
    pub rate: f32,
    pub frame_period_us: f64,
    pub frames: u64,
    /// DMA buffers in a format other than 8-bit mono, skipped.
    pub skipped: u64,
}

impl Default for Vga {
    fn default() -> Vga {
        Vga::new()
    }
}

/// The sync bits of eight pixels.
const SYNCS: u64 = 0xC0C0_C0C0_C0C0_C0C0;

/// Pixels looked at together for a change of the sync levels.
const BLOCK: usize = 64;

/// Put the bytes of DMA words into pixel order: each word carries its bytes
/// in swapped halves, so 2, 3, 0, 1. Returns the bits in which any differs
/// from `previous`, gathered into a word.
#[inline(always)]
fn put_in_order(data: &[u8], pixels: &mut [u8], previous: u8) -> u32 {
    let levels = u32::from_ne_bytes([previous; 4]);
    let words = data.as_chunks::<4>().0;
    let mut changes = 0;
    for (p, w) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        let w = u32::from_ne_bytes(*w);
        changes |= w ^ levels;
        *p = w.rotate_left(16).to_ne_bytes();
    }
    changes
}

impl Vga {
    /// 640x480 until the firmware reports a mode.
    pub fn new() -> Vga {
        Vga {
            rasters: std::array::from_fn(|_| vec![0; RASTER_ROWS * RASTER_COLUMNS]),
            scanned: 0,
            latest: vec![(0, 0); RASTER_ROWS],
            shown: Crop {
                left: 0,
                top: 0,
                repeat: 1,
            },
            rgb: std::cell::OnceCell::new(),
            scan_x: 0,
            scan_y: 0,
            scan_columns: 0,
            scan_rows: 0,
            previous_pixel: 0,
            scan_started: false,
            screen_width: 640,
            screen_height: 480,
            crop_left: 144,
            crop_top: 34,
            scan_repeat: 1,
            expected_columns: 800,
            expected_rows: 525,
            width: 640,
            height: 480,
            pixel_rate: 0,
            rate: 60.0,
            frame_period_us: 1e6 / 60.0,
            frames: 0,
            skipped: 0,
        }
    }

    /// The last complete frame, as packed RGB.
    pub fn frame(&self) -> &[u8] {
        let (width, height) = (self.width as usize, self.height as usize);
        self.rgb.get_or_init(|| {
            let raster = &self.rasters[self.scanned ^ 1];
            let Crop { left, top, repeat } = self.shown;
            let mut rgb = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                let row = (top + y * repeat) * RASTER_COLUMNS;
                let line = &raster[row + left..][..width];
                rgb.extend(line.iter().flat_map(|&c| RGB[c as usize & 0x3F]));
            }
            rgb
        })
    }

    /// The frame in binary PPM, as the adapter writes `final.ppm`.
    pub fn ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(self.frame());
        out
    }

    /// The firmware's mode report (VDP packet 0x86): choose the crop of
    /// that mode's modeline. An unknown size keeps the current crop.
    pub fn select_geometry(&mut self, width: u32, height: u32) {
        let Some(t) = MODES
            .iter()
            .find(|t| t.width == width && t.height == height)
        else {
            eprintln!("reflexe-agon: unsupported visible geometry {width}x{height}");
            return;
        };
        self.screen_width = width;
        self.screen_height = height;
        self.crop_left = t.h_total - t.h_sync;
        self.crop_top = (t.v_total - t.v_sync) * t.repeat - 1;
        self.scan_repeat = t.repeat;
        self.expected_columns = t.h_total;
        self.expected_rows = t.v_total * t.repeat;
    }

    /// An I2S1 DMA buffer (flexe's TX callback arguments).
    pub fn capture(&mut self, data: &[u8], rate: u32, bits: u8, channels: u8) {
        if bits != 8 || channels != 1 || data.len() & 3 != 0 {
            self.skipped += 1;
            return;
        }
        self.pixel_rate = rate;

        let (blocks, rest) = data.as_chunks::<BLOCK>();
        for block in blocks {
            let mut pixels = [0; BLOCK];
            let changes = put_in_order(block, &mut pixels, self.previous_pixel);
            if changes & 0xC0C0_C0C0 == 0 {
                self.store_block(&pixels);
            } else {
                self.scan_edges(&pixels);
            }
            self.previous_pixel = pixels[BLOCK - 1];
        }
        if !rest.is_empty() {
            let mut pixels = [0; BLOCK];
            let pixels = &mut pixels[..rest.len()];
            put_in_order(rest, pixels, self.previous_pixel);
            self.scan_edges(pixels);
            self.previous_pixel = pixels[rest.len() - 1];
        }
    }

    /// Pixels that may have sync edges among them. Runs between edges go to
    /// the raster whole; at an edge, its effect, then its pixel.
    fn scan_edges(&mut self, pixels: &[u8]) {
        let mut previous = self.previous_pixel;
        let mut start = 0;
        let mut at = 0;
        while at < pixels.len() {
            // Eight with no falling edge at a time.
            if let Some(word) = pixels[at..].first_chunk::<8>() {
                let w = u64::from_le_bytes(*word);
                if (w << 8 | previous as u64) & !w & SYNCS == 0 {
                    previous = word[7];
                    at += 8;
                    continue;
                }
            }

            let end = (at + 8).min(pixels.len());
            for i in at..end {
                let c = pixels[i];
                if previous & !c & 0xC0 != 0 {
                    self.store_run(&pixels[start..i]);
                    self.sync_edges(previous, c);
                    start = i;
                }
                previous = c;
            }
            at = end;
        }
        self.store_run(&pixels[start..]);
    }

    /// The scan leaves its row. What it did not reach there is as it was,
    /// which only the other raster may have.
    fn end_row(&mut self) {
        let y = self.scan_y as usize;
        if !self.scan_started || y >= RASTER_ROWS {
            return;
        }
        let reached = self.scan_x.min(RASTER_COLUMNS as u32) as u16;
        let (at, columns) = self.latest[y];
        if at as usize == self.scanned {
            self.latest[y].1 = columns.max(reached);
            return;
        }

        self.latest[y] = (self.scanned as u8, reached);
        if reached < columns {
            let row = y * RASTER_COLUMNS;
            let rest = row + reached as usize..row + columns as usize;
            let [a, b] = &mut self.rasters;
            let (to, from) = if self.scanned == 0 { (a, b) } else { (b, a) };
            to[rest.clone()].copy_from_slice(&from[rest]);
        }
    }

    /// What a pixel after `previous` does on a falling sync edge.
    fn sync_edges(&mut self, previous: u8, c: u8) {
        self.end_row();

        // VSync falling: the end of a frame.
        if c & 0x80 == 0 && previous & 0x80 != 0 {
            if self.scan_started && (self.scan_y as usize) < RASTER_ROWS {
                self.scan_rows = self.scan_y + 1;
                self.publish_frame();
            }
            self.scan_started = true;
            self.scan_y = u32::MAX;
        }

        // HSync falling: the end of a line.
        if c & 0x40 == 0 && previous & 0x40 != 0 {
            if self.scan_x != 0 {
                self.scan_columns = self.scan_x;
            }
            self.scan_x = 0;
            self.scan_y = self.scan_y.wrapping_add(1);
        }
    }

    /// [`Self::store_run`], for a block.
    #[inline(always)]
    fn store_block(&mut self, pixels: &[u8; BLOCK]) {
        let (x, y) = (self.scan_x as usize, self.scan_y as usize);
        if self.scan_started && y < RASTER_ROWS && x + BLOCK <= RASTER_COLUMNS {
            let raster = &mut self.rasters[self.scanned][y * RASTER_COLUMNS + x..];
            *raster.first_chunk_mut().expect("the row has room") = *pixels;
            self.scan_x += BLOCK as u32;
        } else {
            self.store_run(pixels);
        }
    }

    /// Pixels with no sync edge among them, from the scan position on.
    fn store_run(&mut self, run: &[u8]) {
        // The column count wraps as the pixel-by-pixel scan's would.
        let to_wrap = (u32::MAX - self.scan_x) as usize + 1;
        if run.len() > to_wrap {
            self.store_wrapping(run, to_wrap);
            return;
        }
        if self.scan_started && (self.scan_y as usize) < RASTER_ROWS {
            let x = self.scan_x as usize;
            if x < RASTER_COLUMNS {
                let row = self.scan_y as usize * RASTER_COLUMNS;
                let rest = &mut self.rasters[self.scanned][row + x..row + RASTER_COLUMNS];
                match rest.get_mut(..run.len()) {
                    Some(to) => to.copy_from_slice(run),
                    None => rest.copy_from_slice(&run[..rest.len()]),
                }
            }
        }
        self.scan_x = self.scan_x.wrapping_add(run.len() as u32);
    }

    #[cold]
    fn store_wrapping(&mut self, run: &[u8], to_wrap: usize) {
        // The row has been scanned to its end, which the count forgets.
        self.end_row();
        self.store_run(&run[..to_wrap]);
        self.store_run(&run[to_wrap..]);
    }

    /// Mode changes briefly expose incomplete rasters: only a complete frame
    /// with the selected modeline is published.
    fn publish_frame(&mut self) {
        if self.scan_columns != self.expected_columns
            || self.scan_rows != self.expected_rows
            || (self.crop_left + self.screen_width) as usize > RASTER_COLUMNS
            || (self.crop_top + (self.screen_height - 1) * self.scan_repeat) as usize >= RASTER_ROWS
        {
            return;
        }

        // The next frame is scanned over the one before this.
        self.scanned ^= 1;
        self.shown = Crop {
            left: self.crop_left as usize,
            top: self.crop_top as usize,
            repeat: self.scan_repeat as usize,
        };
        self.rgb = std::cell::OnceCell::new();

        self.width = self.screen_width;
        self.height = self.screen_height;
        let pixels = (self.expected_columns * self.expected_rows) as f64;
        // In f32, as the adapter's output_rate.
        self.rate = self.pixel_rate as f32 / (self.expected_columns * self.expected_rows) as f32;
        self.frame_period_us = pixels * 1e6 / self.pixel_rate as f64;
        self.frames += 1;
    }
}

/// Each 6-bit pixel as 8-bit RGB: two bits per channel, red lowest.
const RGB: [[u8; 3]; 64] = {
    let mut t = [[0; 3]; 64];
    let mut c = 0;
    while c < 64 {
        t[c] = [
            (c as u8 & 3) * 85,
            (c as u8 >> 2 & 3) * 85,
            (c as u8 >> 4 & 3) * 85,
        ];
        c += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    /// One raster, and the frame copied out of it.
    struct Copied {
        raster: Vec<u8>,
        frame: Vec<u8>,
    }

    /// The capture as flexe's callback does it, a pixel at a time, with only
    /// the scan's state in `v`.
    fn capture_by_pixel(v: &mut Vga, to: &mut Copied, data: &[u8]) {
        for i in 0..data.len() {
            let c = data[i ^ 2];
            if c & 0x80 == 0 && v.previous_pixel & 0x80 != 0 {
                if v.scan_started && (v.scan_y as usize) < RASTER_ROWS {
                    v.scan_rows = v.scan_y + 1;
                    let frames = v.frames;
                    v.publish_frame();
                    if v.frames != frames {
                        to.frame.clear();
                        for y in 0..v.height {
                            let row = (v.crop_top + y * v.scan_repeat) as usize * RASTER_COLUMNS;
                            let line = &to.raster[row + v.crop_left as usize..][..v.width as usize];
                            to.frame
                                .extend(line.iter().flat_map(|&c| RGB[c as usize & 0x3F]));
                        }
                    }
                }
                v.scan_started = true;
                v.scan_y = u32::MAX;
            }
            if c & 0x40 == 0 && v.previous_pixel & 0x40 != 0 {
                if v.scan_x != 0 {
                    v.scan_columns = v.scan_x;
                }
                v.scan_x = 0;
                v.scan_y = v.scan_y.wrapping_add(1);
            }
            if v.scan_started
                && (v.scan_y as usize) < RASTER_ROWS
                && (v.scan_x as usize) < RASTER_COLUMNS
            {
                to.raster[v.scan_y as usize * RASTER_COLUMNS + v.scan_x as usize] = c;
            }
            v.scan_x = v.scan_x.wrapping_add(1);
            v.previous_pixel = c;
        }
    }

    fn state(v: &Vga) -> (u32, u32, u32, u32, u8, bool, u64, u32, u32) {
        (
            v.scan_x,
            v.scan_y,
            v.scan_columns,
            v.scan_rows,
            v.previous_pixel,
            v.scan_started,
            v.frames,
            v.width,
            v.height,
        )
    }

    /// Run-based capture matches the pixel-by-pixel loop: random signal
    /// with sync pulses of random lengths, in buffers of random sizes, for
    /// a small mode whose frames complete.
    #[test]
    fn capture_matches_pixel_by_pixel() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as u32
        };

        let (mut fast, mut slow) = (Vga::new(), Vga::new());
        for v in [&mut fast, &mut slow] {
            v.select_geometry(512, 384);
        }

        // Lines of 672 with an HSync pulse; every 806 lines (403 doubled),
        // VSync. A frame whose last line has another width is dropped, as
        // the third is. Some others are short too, and show what was there.
        let mut signal = Vec::new();
        for line in 0..8000u32 {
            let vsync = if line % 806 < 3 { 0 } else { 0x80 };
            let width = match line % 806 {
                805 if line / 806 == 2 => 500,
                1..805 if next(8) == 0 => 530 + next(300),
                _ => 672,
            };
            let pulse = 1 + next(2) * 60;
            for x in 0..width {
                let hsync = if (524..524 + pulse).contains(&x) {
                    0
                } else {
                    0x40
                };
                signal.push(vsync | hsync | next(64) as u8);
            }
        }

        // To DMA byte order, then out in random sized buffers.
        let words = signal.len() / 4;
        let mut bytes = Vec::with_capacity(words * 4);
        for w in signal[..words * 4].as_chunks::<4>().0 {
            bytes.extend_from_slice(&[w[2], w[3], w[0], w[1]]);
        }
        let mut copied = Copied {
            raster: vec![0; RASTER_ROWS * RASTER_COLUMNS],
            frame: Vec::new(),
        };
        let mut at = 0;
        while at < bytes.len() {
            let n = ((1 + next(2048)) as usize * 4).min(bytes.len() - at);
            let before = fast.frames;
            fast.capture(&bytes[at..at + n], 1, 8, 1);
            let frames = fast.frames;
            capture_by_pixel(&mut slow, &mut copied, &bytes[at..at + n]);
            assert_eq!(state(&fast), state(&slow), "after byte {at}");
            if frames > before {
                assert!(fast.frame() == copied.frame, "frame {frames}");
            }
            at += n;
        }
        assert!(fast.frames >= 6, "few frames completed: {:?}", state(&fast));
    }
}
