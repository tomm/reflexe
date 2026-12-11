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

use std::io;
use std::sync::Mutex;

use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider};
use cranelift_module::ModuleResult;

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

impl Chunk {
    fn allocate(&mut self, size: usize, align: usize) -> io::Result<*mut u8> {
        let mut at = self.pos.next_multiple_of(align);
        if self.base == 0 || at + size > self.len {
            let len = size.max(CHUNK).next_multiple_of(region::page::size());
            let mut chunk = region::alloc(len, region::Protection::READ_WRITE_EXECUTE)
                .map_err(io::Error::other)?;
            self.base = chunk.as_mut_ptr::<u8>() as usize;
            std::mem::forget(chunk);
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
        Ok(p)
    }

    unsafe fn free_memory(&mut self) {
        // Blocks link to each other across compilers: code is never freed.
    }

    /// Make the code written since the last finalize safe to run, where
    /// the processor needs that (on x86-64 it does not).
    fn finalize(&mut self, _branch_protection: BranchProtection) -> ModuleResult<()> {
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
