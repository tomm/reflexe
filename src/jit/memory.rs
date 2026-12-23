//! Memory for generated code, with blocks packed one after another.
//!
//! cranelift-jit's own providers seal a page at every finalize, so each
//! block, finalized on its own, began on a page of its own. Every block's
//! entry then fell in the same instruction-cache set, and each block took
//! an iTLB entry. Here the blocks of every compiler in the process share
//! chunks that are readable, writable and executable throughout: a compiler
//! thread writes new code while the emulation thread runs older code on the
//! same page, so no page's protection may change once it is in use. Sharing
//! keeps the code of all compiler threads together, in the order it was
//! compiled.
//!
//! macOS on Apple Silicon allows such memory only as `MAP_JIT` (which
//! `region` asks for), and each thread then sees all of it as either
//! writable or executable. A thread switches to writing when it allocates
//! and back when it finalizes; other threads go on running code meanwhile.

use std::io;
use std::sync::Mutex;

use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider};
use cranelift_module::ModuleResult;

/// Memory below 2 GB, whose addresses generated code holds in shorter
/// instructions. Zeroed. None if there is none to be had.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn map_low(len: usize, executable: bool) -> Option<*mut u8> {
    use libc::*;
    let exec = if executable { PROT_EXEC } else { 0 };
    // SAFETY: a new mapping, wherever there is room.
    let p = unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE | exec,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
            -1,
            0,
        )
    };
    (p != MAP_FAILED).then_some(p.cast())
}

/// Give back `len` bytes at `p`, from [`map_low`] and out of use.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn unmap_low(p: *mut u8, len: usize) {
    // SAFETY: the caller's mapping, which nothing uses any more.
    unsafe { libc::munmap(p.cast(), len) };
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn map_low(_len: usize, _executable: bool) -> Option<*mut u8> {
    None
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn unmap_low(_p: *mut u8, _len: usize) {}

/// A slice that generated code points into: in low memory, if possible. It is
/// never moved, nor dropped before the code.
pub enum Low<T: Copy> {
    Mapped(*mut T, usize),
    Boxed(*mut T, usize),
}

impl<T: Copy> Low<T> {
    pub fn new(value: T, len: usize) -> Low<T> {
        let bytes = len * size_of::<T>();
        assert!(bytes > 0 && align_of::<T>() <= 4096);
        let Some(p) = map_low(bytes, false) else {
            let boxed = vec![value; len].into_boxed_slice();
            return Low::Boxed(Box::into_raw(boxed).cast(), len);
        };
        let p = p.cast::<T>();
        for i in 0..len {
            // SAFETY: in the mapping, which is aligned for any type here.
            unsafe { p.add(i).write(value) };
        }
        Low::Mapped(p, len)
    }

    pub fn as_mut_ptr(&self) -> *mut T {
        match *self {
            Low::Mapped(p, _) | Low::Boxed(p, _) => p,
        }
    }
}

impl<T: Copy> Drop for Low<T> {
    fn drop(&mut self) {
        match *self {
            Low::Mapped(p, len) => unmap_low(p.cast(), len * size_of::<T>()),
            // SAFETY: from a box in `new`.
            Low::Boxed(p, len) => {
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) })
            }
        }
    }
}

/// Each chunk's size. A chunk is mapped when the last one fills, and is
/// committed by the OS only as it is written.
const CHUNK: usize = 16 << 20;

/// Where each block starts: a cache line.
const ALIGN: usize = 64;

/// The current chunk, shared by every compiler.
struct Chunk {
    base: usize,
    len: usize,
    pos: usize,
}

static CODE: Mutex<Chunk> = Mutex::new(Chunk {
    base: 0,
    len: 0,
    pos: 0,
});

/// Traces spread over far more pages than the instruction TLB has entries
/// for. Only a hint: it may not be to be had.
#[cfg(target_os = "linux")]
fn ask_for_huge_pages(base: usize, len: usize) {
    // SAFETY: the range was just mapped, and the advice changes no contents.
    unsafe { libc::madvise(base as *mut libc::c_void, len, libc::MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
fn ask_for_huge_pages(_base: usize, _len: usize) {}

/// Let this thread write code, or run it: see the module's documentation.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn let_thread_write(write: bool) {
    // SAFETY: a thread that may write runs no generated code until it
    // finalizes what it wrote.
    unsafe { libc::pthread_jit_write_protect_np(!write as libc::c_int) };
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn let_thread_write(_write: bool) {}

impl Chunk {
    fn allocate(&mut self, size: usize, align: usize) -> io::Result<*mut u8> {
        let mut at = self.pos.next_multiple_of(align);
        if self.base == 0 || at + size > self.len {
            let len = size.max(CHUNK).next_multiple_of(region::page::size());
            self.base = match map_low(len, true) {
                Some(p) => p as usize,
                None => {
                    let mut chunk = region::alloc(len, region::Protection::READ_WRITE_EXECUTE)
                        .map_err(io::Error::other)?;
                    let p = chunk.as_mut_ptr::<u8>() as usize;
                    std::mem::forget(chunk);
                    p
                }
            };
            ask_for_huge_pages(self.base, len);
            self.len = len;
            at = 0;
        }

        self.pos = at + size;
        Ok((self.base + at) as *mut u8)
    }
}

/// A compiler's view of the shared chunks. Code lives as long as the
/// process, as cranelift-jit's does unless freed: blocks stay linked to
/// each other across compilers.
pub struct PackedMemory {
    /// What this compiler allocated since its last finalize.
    unflushed: Vec<(usize, usize)>,
}

impl PackedMemory {
    pub fn new() -> PackedMemory {
        PackedMemory {
            unflushed: Vec::new(),
        }
    }
}

impl JITMemoryProvider for PackedMemory {
    fn allocate(&mut self, size: usize, align: u64, _kind: JITMemoryKind) -> io::Result<*mut u8> {
        let align = (align as usize).max(ALIGN);
        let p = CODE.lock().unwrap().allocate(size, align)?;
        self.unflushed.push((p as usize, size));
        let_thread_write(true);
        Ok(p)
    }

    unsafe fn free_memory(&mut self) {
        // Blocks link to each other across compilers: code is never freed.
    }

    /// Make the code written since the last finalize safe to run, where
    /// the processor needs that (on x86-64 it does not).
    fn finalize(&mut self, _branch_protection: BranchProtection) -> ModuleResult<()> {
        let_thread_write(false);

        for (p, len) in self.unflushed.drain(..) {
            // SAFETY: the range was allocated above and lies in a chunk.
            unsafe {
                wasmtime_jit_icache_coherence::clear_cache(p as *const _, len)
                    .expect("clearing the instruction cache");
            }
        }
        wasmtime_jit_icache_coherence::pipeline_flush_mt().expect("flushing pipelines");
        Ok(())
    }
}
