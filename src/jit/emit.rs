//! Cranelift code generation for a trace.
//!
//! A trace is a path the guest took ([`super::record`]): straight-line
//! code here, through its branches, jumps, calls and returns, with an exit
//! wherever a run may leave that path. It keeps the guest's registers as
//! values, whichever window they belong to, and writes them through to the
//! CPU. What else changes (PS, WINDOWBASE, WINDOWSTART, SAR) it only tracks,
//! and stores at the exits.
//!
//! Traces chain by tail calls ([`TraceArgs`] says what they pass on), each
//! exit to a fixed target through a [`Link`] and those to a PC from a
//! register through a table ([`DynEntry`]). A chain returns to Rust when it
//! cannot go on: at an exit not linked yet, before an instruction it cannot
//! run, or where the batch ends or a timer event falls due. It has then
//! executed a whole number of instructions, all retired but the last, whose
//! `finish_dispatch` is the caller's, as after the interpreter's execute.

use std::collections::{HashMap, HashSet};
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, JumpTableData, MemFlagsData, SigRef, Signature, Type, Value,
    types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_codegen::{Context, settings, settings::Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::JitConfig;
use super::decode::{
    Bin, Cond, Div, Insn, LinkExit, Op, Sar, Skip, SrSource, SrTarget, Test, Trace, Un, link_exits,
};
use super::helpers;
use super::memory::PackedMemory;
use super::window;
use crate::bus::Bus;
use crate::cpu::{Cpu, ps};
use crate::interp::{NativeStub, NoHooks, PcHook};
use crate::mem::{CODE_LINE_SHIFT, RawViews, Reach, Region};
use crate::regfile::{CALLSIZE, ROW};
use crate::target::DATA_SRAM;

/// What generated code needs beyond the CPU's state: guest memory and the
/// bus, and the chain's bookkeeping. It is part of the [`Cpu`] so that one
/// pointer reaches both, but only means something during a chain.
#[repr(C)]
#[derive(Clone)]
pub struct Ctx {
    /// The CCOUNT a trace may run to, for the traces a chain goes on to: the
    /// end of the batch or the next timer event. Already past while a
    /// zero-overhead loop is active, so that a trace looks whether the loop
    /// may end inside it ([`Emitter::head_check`]).
    pub limit: u32,
    /// The same, loop or no loop.
    pub real_limit: u32,
    /// The distance to the next live window ([`window_distance`]), as a
    /// helper left it.
    pub dist: i32,
    /// The current window's registers, as a hook left them.
    pub regs: *mut u32,
    /// `Memory::raw_views`.
    pub sram: i64,
    pub psram: i64,
    pub near_read: *const i64,
    pub near_write: *const i64,
    pub host: *const i64,
    pub code_lines: *const u8,
    /// The table of dynamic links ([`DYN_ENTRIES`]).
    pub dyn_links: *const DynEntry,
    /// An exit found its link empty: the JIT may fill it.
    pub miss: *mut Link,
    /// An exit to the CPU's PC found no link for it in the table.
    pub dyn_miss: u32,
    /// The CCOUNT up to which `ran` and the CPU's cycle count are up to
    /// date.
    pub counted: u32,
    /// Instructions the chain ran before that.
    pub ran: u32,
    /// The batch's room when the chain began.
    pub room: u32,
    pub bus: *mut Bus,
    /// The window vectors are canonical ones that hooks run, so
    /// [`super::window`] may.
    pub native_vectors: bool,
    /// Someone watches the dispatches.
    pub observed: bool,
    /// The instruction that a trace's stepping version begins with.
    pub at: u32,
    /// Instructions among those run that were not dispatches of their own.
    pub folded: u32,
    /// Window faults that ran in the chain.
    pub faults: u32,
    /// The hooks, and the function that has them run the one at the CPU's PC
    /// ([`helpers::hook`]).
    pub hooks: *mut (),
    pub run_hook: HookFn,
}

/// Runs a hook in a chain: `(cpu, ccount)`. Returns 0 if the chain must
/// leave, with the CPU saying where, else the CCOUNT after it, and
/// [`helpers::WENT_ON`].
pub type HookFn = unsafe extern "C" fn(*mut Cpu, u32) -> u64;

/// A chain's return value: the address of the [`Link`] that says where it
/// stopped (0: the CPU says), and one of these.
pub const LEAVE_MASK: u64 = 7;
/// The next instruction is the interpreter's to run.
pub const LEAVE_SLOW: u64 = 1;
/// The last instruction was a helper's, and CCOUNT does not count it yet.
pub const LEAVE_HELPER: u64 = 2;

/// The link a chain's first trace follows: none, and Rust has seen that no
/// loop's end cuts it.
const ENTERED: u64 = 4;

/// Where an exit goes, and how it gets there.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Link {
    /// The target's code, or [`Stubs::unlinked`].
    pub code: usize,
    pub pc: u32,
    pub prev_pc: u32,
    /// PC_WRITTEN.
    pub written: bool,
    /// The JIT will not link it (a hook at the target).
    pub never: bool,
    /// Waiting for the target's code.
    pub queued: bool,
    /// For a [`Site`]: which of the trace's instructions is next, and the
    /// trace. 0 for an exit's link.
    pub at: u32,
    pub trace: u32,
}

/// Where a trace is before one of its instructions. Its `code` is the trace's
/// stepping version ([`Compiler::compile_steps`]), or 0.
pub type Site = Link;

/// An entry of the dynamic link table.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DynEntry {
    pub code: usize,
    pub pc: u32,
}

/// Entries in the dynamic link table: exits to a PC from a register (JX,
/// CALLX, RETW) find their target there. A target may be in either of the
/// [`DYN_WAYS`] entries of its set, so two hot targets that share a set do
/// not keep evicting each other.
pub const DYN_ENTRIES: usize = 4096;
pub const DYN_WAYS: usize = 2;

/// The first entry of target `pc`'s set, as generated code finds it.
pub fn dyn_set(pc: u32) -> usize {
    ((pc >> 1) ^ (pc >> 12)) as usize & (DYN_ENTRIES - DYN_WAYS)
}

/// A distance to the next live window beyond any there can be: accesses are
/// not checked. ENTRY is then the interpreter's.
pub const UNCHECKED: i32 = 1 << 20;

/// A trace's code, in the tail-call convention, so entered through
/// [`EnterFn`].
pub type TraceFn = *const u8;

/// Calls a trace from Rust: `(trace, cpu, ccount, regs, dist)`, to the
/// chain's return value.
pub type EnterFn = unsafe extern "C" fn(TraceFn, *mut Cpu, u32, *mut u32, i32) -> u64;

/// Code every trace shares.
#[derive(Clone, Copy)]
pub struct Stubs {
    /// What an empty link's code is: it leaves, naming the link.
    pub unlinked: usize,
    /// What a link to a hook leads to: it runs it, then goes on.
    pub hook: usize,
    /// Goes on to a PC from a register, by the dynamic link table.
    dyn_exit: usize,
    /// Runs a RETW, then goes on as `dyn_exit`.
    retw_exit: usize,
    /// Runs a window overflow and its vector, then goes on as `dyn_exit` to
    /// the instruction that faulted.
    overflow_exit: usize,
    /// Goes on in the stepping version of a trace that has too little time
    /// left for itself, if there is one.
    late_exit: usize,
}

const OFF_PC: i32 = offset_of!(Cpu, pc) as i32;
const OFF_PREV_PC: i32 = offset_of!(Cpu, prev_pc) as i32;
const OFF_PC_WRITTEN: i32 = offset_of!(Cpu, pc_written) as i32;
const OFF_CCOUNT: i32 = offset_of!(Cpu, ccount) as i32;
const OFF_WINDOWBASE: i32 = offset_of!(Cpu, windowbase) as i32;
const OFF_WINDOWSTART: i32 = offset_of!(Cpu, windowstart) as i32;
const OFF_PS: i32 = offset_of!(Cpu, ps) as i32;
const OFF_SAR: i32 = offset_of!(Cpu, sar) as i32;
const OFF_LBEG: i32 = offset_of!(Cpu, lbeg) as i32;
const OFF_LEND: i32 = offset_of!(Cpu, lend) as i32;
const OFF_LCOUNT: i32 = offset_of!(Cpu, lcount) as i32;
const OFF_EPC1: i32 = offset_of!(Cpu, epc) as i32;
const OFF_BR: i32 = offset_of!(Cpu, br) as i32;
const OFF_INTERRUPT: i32 = offset_of!(Cpu, interrupt) as i32;
const OFF_INTENABLE: i32 = offset_of!(Cpu, intenable) as i32;
const OFF_IRQ_CHECK: i32 = offset_of!(Cpu, irq_check) as i32;
const OFF_SCOMPARE1: i32 = offset_of!(Cpu, scompare1) as i32;
const OFF_CORE_ID: i32 = offset_of!(Cpu, core_id) as i32;
const OFF_CORE_HANDOFF: i32 = offset_of!(Cpu, core_handoff) as i32;

/// ESP-IDF's free spinlock word, and each core's owner word (its PRID), as
/// S32C1I's handoff check in the interpreter knows them.
const SPINLOCK_FREE: u32 = 0xB33F_FFFF;
const SPINLOCK_OWNER: [u32; 2] = [crate::cpu::PRID_PRO, crate::cpu::PRID_APP];

const CHAIN: i32 = offset_of!(Cpu, chain) as i32;
const CTX_LIMIT: i32 = CHAIN + offset_of!(Ctx, limit) as i32;
const CTX_REAL_LIMIT: i32 = CHAIN + offset_of!(Ctx, real_limit) as i32;
const CTX_AT: i32 = CHAIN + offset_of!(Ctx, at) as i32;
const CTX_DIST: i32 = CHAIN + offset_of!(Ctx, dist) as i32;
const CTX_REGS: i32 = CHAIN + offset_of!(Ctx, regs) as i32;
const CTX_HOST: i32 = CHAIN + offset_of!(Ctx, host) as i32;
const CTX_NEAR_READ: i32 = CHAIN + offset_of!(Ctx, near_read) as i32;
const CTX_NEAR_WRITE: i32 = CHAIN + offset_of!(Ctx, near_write) as i32;
const CTX_CODE_LINES: i32 = CHAIN + offset_of!(Ctx, code_lines) as i32;
const CTX_SRAM: i32 = CHAIN + offset_of!(Ctx, sram) as i32;
const CTX_PSRAM: i32 = CHAIN + offset_of!(Ctx, psram) as i32;
const CTX_DYN_LINKS: i32 = CHAIN + offset_of!(Ctx, dyn_links) as i32;
const CTX_MISS: i32 = CHAIN + offset_of!(Ctx, miss) as i32;
const CTX_DYN_MISS: i32 = CHAIN + offset_of!(Ctx, dyn_miss) as i32;

const CTX_RUN_HOOK: i32 = CHAIN + offset_of!(Ctx, run_hook) as i32;

const LINK_CODE: i32 = offset_of!(Link, code) as i32;
const LINK_PC: i32 = offset_of!(Link, pc) as i32;
const LINK_PREV_PC: i32 = offset_of!(Link, prev_pc) as i32;
const LINK_AT: i32 = offset_of!(Link, at) as i32;
const DYN_CODE: i32 = offset_of!(DynEntry, code) as i32;
const DYN_PC: i32 = offset_of!(DynEntry, pc) as i32;

/// The PS bits that decide whether window accesses are checked, and whether
/// traces may then store OWB and CALLINC as bytes ([`window_distance`]).
pub const PS_CHECKED: u32 = ps::WOE | ps::EXCM | ps::RESERVED;

/// The bytes of PS with OWB and CALLINC, the hosts being little-endian.
const OFF_PS_OWB: i32 = OFF_PS + 1;
const OFF_PS_CALLINC: i32 = OFF_PS + 2;

/// The byte with CALLINC where windows are checked.
fn callinc_byte(n: u8) -> i64 {
    (ps::WOE >> 16) as i64 | n as i64
}

/// A trace without a stepping version looks at the time left at least every
/// this many instructions. Others see at the head to having time for all.
pub const CHECKPOINT: usize = 8;

/// The instructions a trace must have time for to begin.
pub fn first_check(trace: &Trace) -> usize {
    if trace.steps() {
        trace.insns.len()
    } else {
        trace.insns.len().min(CHECKPOINT)
    }
}

// SAFETY: the pointers are only followed during a chain, by the thread that
// set them for it.
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

impl Default for Ctx {
    fn default() -> Ctx {
        Ctx {
            limit: 0,
            real_limit: 0,
            dist: 0,
            regs: std::ptr::null_mut(),
            near_read: std::ptr::null(),
            near_write: std::ptr::null(),
            sram: 0,
            psram: 0,
            host: std::ptr::null(),
            code_lines: std::ptr::null(),
            dyn_links: std::ptr::null(),
            miss: std::ptr::null_mut(),
            dyn_miss: 0,
            counted: 0,
            ran: 0,
            room: 0,
            bus: std::ptr::null_mut(),
            native_vectors: false,
            observed: false,
            at: 0,
            folded: 0,
            faults: 0,
            hooks: std::ptr::null_mut(),
            run_hook: helpers::hook::<NoHooks>,
        }
    }
}

impl Ctx {
    pub fn new<H: PcHook>(bus: &mut Bus, hooks: &mut H, dyn_links: &[DynEntry], room: u32) -> Ctx {
        let RawViews {
            host,
            near_read,
            near_write,
            code_lines,
            sram,
            psram,
        } = bus.mem.raw_views();
        Ctx {
            near_read,
            near_write,
            sram,
            psram,
            host,
            code_lines,
            dyn_links: dyn_links.as_ptr(),
            room,
            observed: bus.dispatch_observer.is_some(),
            bus,
            hooks: (hooks as *mut H).cast(),
            run_hook: helpers::hook::<H>,
            ..Ctx::default()
        }
    }
}

/// Set the chain's limits, with `cpu.ccount` retired and `counted` up to
/// date.
pub fn set_limits(cpu: &mut Cpu) {
    let to_event = (cpu.next_timer_event as u64).saturating_sub(cpu.ccount as u64);
    let chain = &mut cpu.chain;
    let left = to_event.min((chain.room - chain.ran) as u64) as u32;
    chain.real_limit = cpu.ccount.wrapping_add(left);
    chain.limit = if cpu.lcount == 0 {
        chain.real_limit
    } else {
        cpu.ccount.wrapping_sub(1)
    };
}

/// The calling convention of traces and the stubs between them.
///
/// Cranelift makes tail calls only from `Tail` functions, officially, and
/// those save and restore whatever they use of the platform's callee-saved
/// registers: for a chain, at every trace, though nothing needs them kept but
/// what entered it. `Winch` is `Tail` without callee-saved registers, as
/// long as every argument and the result are in registers. All that stands in
/// the way of its tail calls are the verifier and a debug assertion, which
/// release builds are without. (With `Tail`, all works the same, slower.)
const CHAIN_CONV: CallConv = if cfg!(all(target_arch = "x86_64", not(debug_assertions))) {
    CallConv::Winch
} else {
    CallConv::Tail
};

/// The machine flags every compiler here uses.
fn isa_flags(config: &JitConfig) -> Result<settings::Flags, String> {
    let mut flags = settings::builder();
    flags
        .set("opt_level", config.opt_level.cranelift_name())
        .map_err(|e| e.to_string())?;
    flags
        .set("regalloc_algorithm", config.regalloc.cranelift_name())
        .map_err(|e| e.to_string())?;
    // The differential tests check translations; the verifier would
    // dominate compile time.
    flags
        .set(
            "enable_verifier",
            if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            },
        )
        .map_err(|e| e.to_string())?;
    flags.set("is_pic", "false").map_err(|e| e.to_string())?;
    // Cranelift's tail calls, which chain blocks, rely on frame pointers.
    flags
        .set("preserve_frame_pointers", "true")
        .map_err(|e| e.to_string())?;
    Ok(settings::Flags::new(flags))
}

fn new_module(config: &JitConfig) -> Result<JITModule, String> {
    let isa = cranelift_native::builder()
        .map_err(|e| e.to_string())?
        .finish(isa_flags(config)?)
        .map_err(|e| e.to_string())?;
    let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
    builder.memory_provider(Box::new(PackedMemory::new()));
    Ok(JITModule::new(builder))
}

/// A trace's signature, tail callable: `(cpu, link, regs, left, ccount,
/// dist)`: the link followed (0: the CPU holds PC, PREV_PC and PC_WRITTEN),
/// the current window's registers ([`window::settle`]), the time left up to
/// [`Ctx::limit`], CCOUNT with every instruction so far retired, and the
/// distance to the next live window. The CPU's WINDOWBASE is only up to date
/// in Rust.
///
/// The order is for x86-64, where only the first four are in registers that
/// need no prefix: `ccount` and `dist` live as long as the trace and are
/// little used.
fn trace_signature(ptr: Type) -> Signature {
    chain_signature(ptr, ptr, types::I32)
}

/// The dynamic exit's: a trace's, with `prev_pc` for `link` and `pc` for
/// `left`.
fn dyn_exit_signature(ptr: Type) -> Signature {
    chain_signature(ptr, types::I32, types::I32)
}

/// The RETW and overflow exits': a trace's, with `pc` for `left`, before the
/// instruction there, reached by `link`.
fn retw_exit_signature(ptr: Type) -> Signature {
    chain_signature(ptr, ptr, types::I32)
}

/// The late exit's: a trace's, with `site` for `left`, where `link` says how
/// the trace got there.
fn late_exit_signature(ptr: Type) -> Signature {
    chain_signature(ptr, ptr, ptr)
}

fn chain_signature(ptr: Type, second: Type, fourth: Type) -> Signature {
    let mut sig = Signature::new(CHAIN_CONV);
    let i32t = types::I32;
    sig.params
        .extend([ptr, second, ptr, fourth, i32t, i32t].map(AbiParam::new));
    sig.returns.push(AbiParam::new(types::I64));
    sig
}

/// `v + n` where `v` is not needed again, as on the way out. Cranelift adds a
/// constant in place with four bytes of it on x86-64, but subtracts it with
/// one if that will do.
fn bump(b: &mut FunctionBuilder, v: Value, n: i32) -> Value {
    if n == 0 {
        return v;
    }
    let ty = b.func.dfg.value_type(v);
    let back = b.ins().iconst(
        ty,
        if ty == types::I32 {
            -n as u32 as i64
        } else {
            -n as i64
        },
    );
    b.ins().isub(v, back)
}

/// The time left from `ccount` to the limit at `limit` in the context.
fn time_left(b: &mut FunctionBuilder, cpu: Value, limit: i32, ccount: Value) -> Value {
    let limit = b.ins().load(types::I32, trusted(), cpu, limit);
    b.ins().isub(limit, ccount)
}

fn trusted() -> MemFlagsData {
    MemFlagsData::trusted()
}

/// Compile a stub with `build` and return its address.
fn build_stub(
    module: &mut JITModule,
    name: &str,
    sig: Signature,
    build: impl FnOnce(&mut FunctionBuilder, &[Value]),
) -> Result<usize, String> {
    let mut ctx = module.make_context();
    ctx.func.signature = sig.clone();
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let params = b.block_params(entry).to_vec();
    build(&mut b, &params);
    b.seal_all_blocks();
    b.finalize(module.isa().frontend_config());

    let id = module
        .declare_function(name, Linkage::Local, &sig)
        .map_err(|e| e.to_string())?;
    module
        .define_function(id, &mut ctx)
        .map_err(|e| format!("{e:?}"))?;
    module.finalize_definitions().map_err(|e| e.to_string())?;
    Ok(module.get_finalized_function(id) as usize)
}

/// Go on to `pc` through the dynamic link table, or leave.
fn go_dynamic(
    b: &mut FunctionBuilder,
    ptr: Type,
    cpu: Value,
    ccount: Value,
    regs: Value,
    dist: Value,
    pc: Value,
) {
    let t = trusted();
    let a = b.ins().ushr_imm_u(pc, 1);
    let c = b.ins().ushr_imm_u(pc, 12);
    let h = b.ins().bxor(a, c);
    let h = b.ins().band_imm_u(h, (DYN_ENTRIES - DYN_WAYS) as i64);
    let h = b.ins().uextend(ptr, h);
    let size = std::mem::size_of::<DynEntry>();
    let off = b.ins().ishl_imm_u(h, size.trailing_zeros() as i64);
    let table = b.ins().load(ptr, t, cpu, CTX_DYN_LINKS);
    let first = b.ins().iadd(table, off);

    let go = b.create_block();
    let entry = b.append_block_param(go, ptr);
    let second = b.create_block();
    let miss = b.create_block();
    b.set_cold_block(miss);
    let cached = b.ins().load(types::I32, t, first, DYN_PC);
    let same = b.ins().icmp(IntCC::Equal, cached, pc);
    b.ins().brif(same, go, &[first.into()], second, &[]);

    b.switch_to_block(second);
    let other = b.ins().iadd_imm_s(first, size as i64);
    let cached = b.ins().load(types::I32, t, other, DYN_PC);
    let same = b.ins().icmp(IntCC::Equal, cached, pc);
    b.ins().brif(same, go, &[other.into()], miss, &[]);

    b.switch_to_block(miss);
    b.ins().store(t, ccount, cpu, OFF_CCOUNT);
    store_window(b, cpu, regs);
    let one = b.ins().iconst(types::I32, 1);
    b.ins().store(t, one, cpu, CTX_DYN_MISS);
    let zero = b.ins().iconst(types::I64, 0);
    b.ins().return_(&[zero]);

    b.switch_to_block(go);
    let sig = b.import_signature(trace_signature(ptr));
    let code = b.ins().load(ptr, t, entry, DYN_CODE);
    let none = b.ins().iconst(ptr, 0);
    let left = time_left(b, cpu, CTX_LIMIT, ccount);
    b.ins()
        .return_call_indirect(sig, code, &[cpu, none, regs, left, ccount, dist]);
}

/// The window whose registers are at `regs`, in the low four bits.
fn window_at(b: &mut FunctionBuilder, regs: Value) -> Value {
    let at = b.ins().ireduce(types::I32, regs);
    b.ins().ushr_imm_u(at, ROW.trailing_zeros() as i64)
}

/// Bring WINDOWBASE up to date.
fn store_window(b: &mut FunctionBuilder, cpu: Value, regs: Value) {
    let w = window_at(b, regs);
    let w = b.ins().band_imm_u(w, 15);
    b.ins().store(trusted(), w, cpu, OFF_WINDOWBASE);
}

/// Store where a transfer went.
fn store_transfer(b: &mut FunctionBuilder, cpu: Value, prev_pc: Value, pc: Value) {
    let t = trusted();
    let yes = b.ins().iconst(types::I8, 1);
    b.ins().store(t, pc, cpu, OFF_PC);
    b.ins().store(t, prev_pc, cpu, OFF_PREV_PC);
    b.ins().store(t, yes, cpu, OFF_PC_WRITTEN);
}

/// The code every trace shares and the way into traces, in a module of
/// their own.
pub struct Enter {
    _module: JITModule,
    pub f: EnterFn,
    pub stubs: Stubs,
}

impl Enter {
    pub fn new() -> Result<Enter, String> {
        let mut module = new_module(&JitConfig::default())?;
        let ptr = module.isa().pointer_type();
        let conv = module.isa().default_call_conv();

        let mut sig = Signature::new(conv);
        let i32t = types::I32;
        sig.params
            .extend([ptr, ptr, i32t, ptr, i32t].map(AbiParam::new));
        sig.returns.push(AbiParam::new(types::I64));
        let enter = build_stub(&mut module, "enter", sig, |b, p| {
            let sig = b.import_signature(trace_signature(ptr));
            let link = b.ins().iconst(ptr, ENTERED as i64);
            let (cpu, ccount, regs, dist) = (p[1], p[2], p[3], p[4]);
            let left = time_left(b, cpu, CTX_LIMIT, ccount);
            let args = [cpu, link, regs, left, ccount, dist];
            let call = b.ins().call_indirect(sig, p[0], &args);
            let r = b.inst_results(call)[0];
            b.ins().return_(&[r]);
        })?;

        let sig = trace_signature(ptr);
        let unlinked = build_stub(&mut module, "unlinked", sig, |b, p| {
            let (cpu, link, regs, ccount) = (p[0], p[1], p[2], p[4]);
            b.ins().store(trusted(), ccount, cpu, OFF_CCOUNT);
            store_window(b, cpu, regs);
            b.ins().store(trusted(), link, cpu, CTX_MISS);
            b.ins().return_(&[link]);
        })?;

        let sig = dyn_exit_signature(ptr);
        let dyn_exit = build_stub(&mut module, "dyn_exit", sig, |b, p| {
            let (cpu, prev_pc, regs, pc, ccount, dist) = (p[0], p[1], p[2], p[3], p[4], p[5]);
            store_transfer(b, cpu, prev_pc, pc);
            go_dynamic(b, ptr, cpu, ccount, regs, dist, pc);
        })?;

        let sig = trace_signature(ptr);
        let hook = build_stub(&mut module, "hook", sig, |b, p| {
            build_hook(b, ptr, conv, p);
        })?;

        let sig = retw_exit_signature(ptr);
        let retw_exit = build_stub(&mut module, "retw_exit", sig.clone(), |b, p| {
            build_retw_exit(b, ptr, conv, p);
        })?;
        let overflow_exit = build_stub(&mut module, "overflow_exit", sig, |b, p| {
            let (cpu, regs, pc) = (p[0], p[2], p[3]);
            store_window(b, cpu, regs);
            let ccount = window_fault(b, ptr, conv, window::overflow, p);
            let dist = b.ins().load(types::I32, trusted(), cpu, CTX_DIST);
            go_dynamic(b, ptr, cpu, ccount, regs, dist, pc);
        })?;

        let sig = late_exit_signature(ptr);
        let late_exit = build_stub(&mut module, "late_exit", sig, |b, p| {
            build_late_exit(b, ptr, p);
        })?;

        // SAFETY: built with EnterFn's signature in the platform convention.
        let f = unsafe { std::mem::transmute::<usize, EnterFn>(enter) };
        Ok(Enter {
            _module: module,
            f,
            stubs: Stubs {
                unlinked,
                hook,
                dyn_exit,
                retw_exit,
                overflow_exit,
                late_exit,
            },
        })
    }
}

/// Go on in a trace's stepping version, or leave if there is none or no time
/// for one instruction.
fn build_late_exit(b: &mut FunctionBuilder, ptr: Type, p: &[Value]) {
    let (cpu, link, regs, site, ccount, dist) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    let t = trusted();
    let i32t = types::I32;
    let code = b.ins().load(ptr, t, site, LINK_CODE);
    let limit = b.ins().load(i32t, t, cpu, CTX_REAL_LIMIT);
    let left = b.ins().isub(limit, ccount);
    let timed = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, left, 0);
    let zero = b.ins().iconst(ptr, 0);
    let code = b.ins().select(timed, code, zero);
    let go = b.create_block();
    let leave = b.create_block();
    b.ins().brif(code, go, &[], leave, &[]);

    b.switch_to_block(leave);
    b.ins().store(t, ccount, cpu, OFF_CCOUNT);
    store_window(b, cpu, regs);
    b.ins().return_(&[link]);

    b.switch_to_block(go);
    let at = b.ins().load(i32t, t, site, LINK_AT);
    b.ins().store(t, at, cpu, CTX_AT);
    let sig = b.import_signature(trace_signature(ptr));
    b.ins()
        .return_call_indirect(sig, code, &[cpu, link, regs, left, ccount, dist]);
}

/// Run the hook where a link leads (or, with no link, at the CPU's PC), then
/// go on to where it returned, or leave.
fn build_hook(b: &mut FunctionBuilder, ptr: Type, conv: CallConv, p: &[Value]) {
    let (cpu, link, regs, ccount) = (p[0], p[1], p[2], p[4]);
    let t = trusted();
    let (i32t, i64t) = (types::I32, types::I64);
    store_window(b, cpu, regs);
    let linked = b.create_block();
    let run = b.create_block();
    b.ins().brif(link, linked, &[], run, &[]);

    b.switch_to_block(linked);
    let pc = b.ins().load(i32t, t, link, LINK_PC);
    let prev_pc = b.ins().load(i32t, t, link, LINK_PREV_PC);
    store_transfer(b, cpu, prev_pc, pc);
    b.ins().jump(run, &[]);

    b.switch_to_block(run);
    let mut sig = Signature::new(conv);
    sig.params.extend([ptr, i32t].map(AbiParam::new));
    sig.returns.push(AbiParam::new(i64t));
    let sig = b.import_signature(sig);
    let f = b.ins().load(ptr, t, cpu, CTX_RUN_HOOK);
    let call = b.ins().call_indirect(sig, f, &[cpu, ccount]);
    let r = b.inst_results(call)[0];
    let on = b.create_block();
    let leave = b.create_block();
    b.set_cold_block(leave);
    b.ins().brif(r, on, &[], leave, &[]);

    b.switch_to_block(leave);
    let none = b.ins().iconst(i64t, 0);
    b.ins().return_(&[none]);

    b.switch_to_block(on);
    let ccount = b.ins().ireduce(i32t, r);
    let regs = b.ins().load(ptr, t, cpu, CTX_REGS);
    let dist = b.ins().load(i32t, t, cpu, CTX_DIST);
    let pc = b.ins().load(i32t, t, cpu, OFF_PC);
    go_dynamic(b, ptr, cpu, ccount, regs, dist, pc);
}

/// Run a window fault with a function of [`window`], for a stub whose
/// parameters are `p`, WINDOWBASE being up to date. If it will not, leave for
/// the interpreter to run the
/// instruction. Returns the CCOUNT after the vector.
fn window_fault(
    b: &mut FunctionBuilder,
    ptr: Type,
    conv: CallConv,
    f: unsafe extern "C" fn(*mut Cpu, u32, u32) -> u64,
    p: &[Value],
) -> Value {
    let (cpu, link, pc, ccount, dist) = (p[0], p[1], p[3], p[4], p[5]);
    let (i32t, i64t) = (types::I32, types::I64);
    let checked = b.create_block();
    let done = b.create_block();
    let slow = b.create_block();
    b.set_cold_block(slow);
    let unchecked = b
        .ins()
        .icmp_imm_s(IntCC::SignedGreaterThan, dist, window::FARTHEST as i64);
    b.ins().brif(unchecked, slow, &[], checked, &[]);

    b.switch_to_block(checked);
    let mut sig = Signature::new(conv);
    sig.params.extend([ptr, i32t, i32t].map(AbiParam::new));
    sig.returns.push(AbiParam::new(i64t));
    let sig = b.import_signature(sig);
    let f = b.ins().iconst(ptr, f as usize as i64);
    let call = b.ins().call_indirect(sig, f, &[cpu, ccount, pc]);
    let r = b.inst_results(call)[0];
    b.ins().brif(r, done, &[], slow, &[]);

    b.switch_to_block(slow);
    b.ins().store(trusted(), ccount, cpu, OFF_CCOUNT);
    let left = b.ins().bor_imm_u(link, LEAVE_SLOW as i64);
    b.ins().return_(&[left]);

    b.switch_to_block(done);
    b.ins().ireduce(i32t, r)
}

/// WINDOWSTART's bits as they come from window `wb` on (its low four bits),
/// twice round.
fn windows_from(b: &mut FunctionBuilder, ws: Value, wb: Value) -> Value {
    let twice = b.ins().ishl_imm_u(ws, 16);
    let twice = b.ins().bor(ws, twice);
    b.ins().rotr(twice, wb)
}

/// The distance from window `wb` to the next live one, as
/// [`window_distance`] has it.
fn distance_ahead(b: &mut FunctionBuilder, ws: Value, wb: Value) -> Value {
    let ahead = windows_from(b, ws, wb);
    let ahead = b.ins().ushr_imm_u(ahead, 1);
    let ahead = b.ins().ctz(ahead);
    b.ins().iadd_imm_s(ahead, 1)
}

/// RETW as the interpreter runs it when a0 holds the call size, after filling
/// the caller's window if it is not live. For a frame from before the window
/// ABI, or where windows are not checked, the chain leaves before it.
fn build_retw_exit(b: &mut FunctionBuilder, ptr: Type, conv: CallConv, p: &[Value]) {
    let (cpu, regs, at, ccount, dist) = (p[0], p[2], p[3], p[4], p[5]);
    let t = trusted();
    let i32t = types::I32;
    let ws = b.ins().load(i32t, t, cpu, OFF_WINDOWSTART);
    let a0 = b.ins().load(i32t, t, regs, 0);

    // The call size, as bytes between the two windows' registers.
    let back = b.ins().ushr_imm_u(a0, 30 - ROW.trailing_zeros() as i64);
    let back = b.ins().band_imm_u(back, 3 * ROW as i64);
    let wide = b.ins().uextend(ptr, back);
    let caller = b.ins().isub(regs, wide);
    let ret_wb = window_at(b, caller);
    let live = windows_from(b, ws, ret_wb);
    let sized = b.ins().icmp_imm_u(IntCC::NotEqual, back, 0);
    let checked = b
        .ins()
        .icmp_imm_s(IntCC::SignedLessThanOrEqual, dist, window::FARTHEST as i64);
    let ok = b.ins().band(sized, checked);
    let ok = b.ins().uextend(i32t, ok);
    let ok = b.ins().band(ok, live);
    let go = b.create_block();
    let after = b.append_block_param(go, i32t);
    let ws_after = b.append_block_param(go, i32t);
    let fault = b.create_block();
    b.set_cold_block(fault);
    b.ins()
        .brif(ok, go, &[ccount.into(), ws.into()], fault, &[]);

    b.switch_to_block(fault);
    store_window(b, cpu, regs);
    let filled = window_fault(b, ptr, conv, window::underflow, p);
    let refilled = b.ins().load(i32t, t, cpu, OFF_WINDOWSTART);
    b.ins().jump(go, &[filled.into(), refilled.into()]);

    b.switch_to_block(go);
    let (ccount, ws) = (after, ws_after);
    let wb = window_at(b, regs);
    let mine = window_bits(b, 1, wb);
    let ws = b.ins().band_not(ws, mine);
    b.ins().store(t, ws, cpu, OFF_WINDOWSTART);

    let dist = distance_ahead(b, ws, ret_wb);
    let pc = b.ins().band_imm_u(a0, 0x3FFF_FFFF);
    let region = b.ins().band_imm_u(at, 0xC000_0000);
    let pc = b.ins().bor(pc, region);
    store_transfer(b, cpu, at, pc);
    let ccount = b.ins().iadd_imm_s(ccount, 1);
    go_dynamic(b, ptr, cpu, ccount, caller, dist, pc);
}

pub struct Compiler {
    module: JITModule,
    ctx: Context,
    fctx: FunctionBuilderContext,
    /// The platform's convention, for helpers.
    call_conv: CallConv,
    frontend: TargetFrontendConfig,
    ptr: Type,
    stubs: Stubs,
    /// Print the IR of the trace at this PC (`REFLEXE_JIT_DUMP`, in hex).
    dump: Option<u32>,
    /// Traces compiled, to name each uniquely.
    count: u64,
}

impl Compiler {
    pub fn new(config: &JitConfig, stubs: Stubs) -> Result<Compiler, String> {
        let module = new_module(config)?;
        Ok(Compiler {
            ctx: module.make_context(),
            fctx: FunctionBuilderContext::new(),
            call_conv: module.isa().default_call_conv(),
            frontend: module.isa().frontend_config(),
            ptr: module.isa().pointer_type(),
            module,
            stubs,
            dump: config.dump,
            count: 0,
        })
    }

    fn signature(&self, params: &[Type], ret: Option<Type>) -> Signature {
        let mut sig = Signature::new(self.call_conv);
        sig.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        sig.returns.extend(ret.map(AbiParam::new));
        sig
    }

    /// Compile a trace. `links` is the address of its links, one for each of
    /// [`link_exits`] in order; `sites` that of its [`sites`].
    pub fn compile(
        &mut self,
        trace: &Trace,
        links: usize,
        sites: usize,
    ) -> Result<TraceFn, String> {
        self.build(trace, links, sites, false)
    }

    /// Compile a trace's stepping version, which begins at any of its
    /// instructions ([`Ctx::at`]) and stops after any, when time is up. Each
    /// instruction finds everything in the CPU and leaves it there. For
    /// events and the ends of batches, which come anywhere in a trace.
    pub fn compile_steps(
        &mut self,
        trace: &Trace,
        links: usize,
        sites: usize,
    ) -> Result<TraceFn, String> {
        self.build(trace, links, sites, true)
    }

    fn build(
        &mut self,
        trace: &Trace,
        links: usize,
        sites: usize,
        steps: bool,
    ) -> Result<TraceFn, String> {
        let insns = &trace.insns;
        let ptr = self.ptr;
        let i32t = types::I32;
        let sig = trace_signature(ptr);
        self.ctx.func.signature = sig.clone();
        let exec_sig = self.signature(&[ptr, i32t, ptr], None);
        let step_sig = self.signature(&[ptr, i32t, ptr], Some(i32t));
        let load_sig = self.signature(&[ptr, i32t, i32t, ptr], Some(types::I64));
        let store_sig = self.signature(&[ptr, i32t, i32t, ptr, i32t], Some(types::I64));
        let fault_sig = self.signature(&[ptr, i32t, i32t], Some(types::I64));
        let irq_due_sig = self.signature(&[ptr, i32t], Some(i32t));
        let distance_sig = self.signature(&[ptr], Some(i32t));
        let rotated_sig = self.signature(&[ptr, ptr], Some(i32t));

        let mut b = FunctionBuilder::new(&mut self.ctx.func, &mut self.fctx);
        let sigs = Sigs {
            trace: b.import_signature(sig.clone()),
            dyn_exit: b.import_signature(dyn_exit_signature(ptr)),
            retw_exit: b.import_signature(retw_exit_signature(ptr)),
            late_exit: b.import_signature(late_exit_signature(ptr)),
            exec: b.import_signature(exec_sig),
            step: b.import_signature(step_sig),
            load: b.import_signature(load_sig),
            store: b.import_signature(store_sig),
            fault: b.import_signature(fault_sig),
            irq_due: b.import_signature(irq_due_sig),
            distance: b.import_signature(distance_sig),
            rotated: b.import_signature(rotated_sig),
        };
        if steps {
            Emitter::new(&mut b, ptr, trace, links, sites, self.stubs, sigs, true).steps(&mut b);
        } else {
            Emitter::new(&mut b, ptr, trace, links, sites, self.stubs, sigs, false).trace(&mut b);
        }
        b.seal_all_blocks();
        b.finalize(self.frontend);
        let dump = self.dump == Some(insns[0].pc) && !steps;
        if dump {
            for i in insns {
                eprintln!("; {:#010x} {:?} {:?} {:?}", i.pc, i.op, i.into, i.reach);
            }
            eprintln!("{}", self.ctx.func.display());
        }

        // Named for the guest code, which profilers then show: the PC,
        // the length and a serial number.
        self.count += 1;
        let kind = if steps { "s" } else { "x" };
        let name = format!("{kind}{:08x}_{}_{}", insns[0].pc, insns.len(), self.count);
        let id = self
            .module
            .declare_function(&name, Linkage::Local, &sig)
            .map_err(|e| e.to_string())?;
        self.module
            .define_function(id, &mut self.ctx)
            .map_err(|e| format!("{e:?}"))?;
        if dump && let Some(compiled) = self.ctx.compiled_code() {
            // For tools/bench/annotate.sh, which matches it to perf's samples.
            let hex: String = compiled
                .code_buffer()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            eprintln!("; code {name} {hex}");
        }
        self.module.clear_context(&mut self.ctx);
        self.module
            .finalize_definitions()
            .map_err(|e| e.to_string())?;
        Ok(self.module.get_finalized_function(id))
    }
}

#[derive(Clone, Copy)]
struct Sigs {
    trace: SigRef,
    dyn_exit: SigRef,
    retw_exit: SigRef,
    late_exit: SigRef,
    exec: SigRef,
    step: SigRef,
    /// [`helpers::load`]'s and [`helpers::store`]'s.
    load: SigRef,
    store: SigRef,
    /// [`window::overflow`]'s.
    fault: SigRef,
    /// [`helpers::irq_due`]'s.
    irq_due: SigRef,
    /// [`window::distance`]'s.
    distance: SigRef,
    /// [`window::rotated`]'s.
    rotated: SigRef,
}

/// PS as the trace knows it: the bits of `base` (the CPU's, if None), but
/// for the fields set since.
#[derive(Clone, Copy, Default)]
struct PsState {
    base: Option<Value>,
    callinc: Option<u8>,
    /// PS.OWB is the window at this offset from the trace's first.
    owb: Option<i32>,
    intlevel: Option<u8>,
    /// Where the CPU's copy is out of date ([`PsState::CALLINC`],
    /// [`PsState::OWB`], or anywhere).
    dirty: u8,
}

impl PsState {
    const CALLINC: u8 = 1;
    const OWB: u8 = 2;
    const ALL: u8 = 4;
}

/// SAR.
#[derive(Clone, Copy)]
enum SarState {
    /// The CPU's, not looked at yet.
    Memory,
    /// Loaded or computed, 0..63.
    Value(Value),
    Const(u32),
    /// The low 5 bits of a value (SSR, and SSA8L).
    Right(Value),
    /// 32 less the low 5 bits of a value (SSL, and SSA8B).
    Left(Value),
}

/// A host pointer for the guest addresses near a base register's value.
#[derive(Clone, Copy)]
struct Near {
    host: Value,
    /// Checked for stores, not only loads.
    writable: bool,
}

/// What the trace knows at a point along it. Every value was computed on the
/// way there, so an exit may use them; what an exit computes for itself goes
/// into a copy.
#[derive(Clone)]
struct State {
    /// The window, as an offset from the trace's first.
    w: i32,
    /// The CPU's WINDOWBASE, likewise, if it is up to date.
    stored_w: Option<i32>,
    /// Registers, by offset from the first window's a0, modulo 64.
    regs: [Option<Value>; 64],
    /// Those the CPU's copy is out of date for (bits by the same index):
    /// the trace writes them again before it is needed.
    pending: u64,
    /// Where each window's registers were last, in rows from the first
    /// window's. They are not elsewhere while the trace runs, but where a
    /// spill turned the ring; nothing is then pending.
    rows: [i32; 16],
    /// WINDOWSTART as last loaded or stored, and the windows it lacks or has
    /// too many (bits by offset from the first window, modulo 16).
    ws: Option<Value>,
    ws_set: u16,
    ws_clear: u16,
    /// Windows whose bit in `ws` is known to be set, likewise.
    ws_had: u16,
    /// Windows known to be live, likewise.
    live: u16,
    ps: PsState,
    /// What PS.CALLINC is, if known.
    callinc: Option<u8>,
    sar: SarState,
    sar_dirty: bool,
    scompare1: Option<Value>,
    /// LEND and LBEG, if known.
    lend: Option<u32>,
    lbeg: Option<u32>,
    near: HashMap<Value, Near>,
    /// The next live window ahead of the first is further than this.
    reach: i32,
    /// Windows are checked, and overflows vectored: ENTRY may run.
    vectored: bool,
    /// Windows are checked: RETW may run.
    checked: bool,
    /// The distance from the first window to the next live one ahead.
    dist: Value,
}

impl State {
    /// At a trace's start: all is in the CPU, and its window is live.
    fn new(dist: Value) -> State {
        State {
            w: 0,
            stored_w: None,
            regs: [None; 64],
            pending: 0,
            rows: [0; 16],
            ws: None,
            ws_set: 0,
            ws_clear: 0,
            ws_had: 1,
            live: 1,
            ps: PsState::default(),
            callinc: None,
            sar: SarState::Memory,
            sar_dirty: false,
            scompare1: None,
            lend: None,
            lbeg: None,
            near: HashMap::new(),
            reach: 0,
            vectored: false,
            checked: false,
            dist,
        }
    }
}

struct Emitter<'a> {
    ptr: Type,
    insns: &'a [Insn],
    /// [`Trace::loops`].
    loops: bool,
    cpu: Value,
    /// CCOUNT before the first instruction, less the window vectors run
    /// since.
    ccount0: Value,
    /// The time left then.
    left0: Value,
    /// The link followed to the trace.
    link: Value,
    /// The first window's registers.
    regs: Value,
    /// Where the trace begins: `(ccount, limit, regs, dist, link)`.
    head: Block,
    /// Where it leaves for Rust: `(ccount, regs, the return value)`.
    leave: Block,
    st: State,
    /// Values known when compiling.
    consts: HashMap<Value, u32>,
    /// A value that is another plus a constant.
    derived: HashMap<Value, (Value, i64)>,
    /// Values PS had here, all with the same [`PS_CHECKED`] bits.
    ps_values: HashSet<Value>,
    /// [`Self::sram`], once loaded.
    sram: Option<Value>,
    /// `sites[i]` says where the trace is before instruction `i` (from 1).
    sites: usize,
    links: usize,
    exits: Vec<LinkExit>,
    /// [`rewritten`].
    rewritten: Vec<bool>,
    /// The instruction being emitted.
    at: usize,
    /// This is the stepping version.
    steps: bool,
    /// This is not, but there can be one, to go on in where there is too
    /// little time for the trace.
    stepped: bool,
    /// Windows were checked when recorded: the first look at the windows
    /// ahead is one that proves it.
    ranged: bool,
    stubs: Stubs,
    sigs: Sigs,
}

/// Whether what each instruction writes to a register is written over later
/// in the trace, before anything that needs the CPU's copy. The register is
/// then only stored by the exits between.
fn rewritten(insns: &[Insn]) -> Vec<bool> {
    let mut rewritten = vec![false; insns.len()];
    let mut writers = [None; 64];
    let mut w = 0i32;
    for (i, insn) in insns.iter().enumerate() {
        let looks_ahead = matches!(insn.op, Op::Wsr(_, SrTarget::Ps)) && insn.size == 1;
        if insn.calls_out() || looks_ahead || matches!(insn.op, Op::Rotw(_)) {
            writers = [None; 64];
        }
        if matches!(insn.op, Op::Entry(..)) {
            w += insn.size as i32;
        }
        if let Some(r) = insn.writes() {
            let slot = (w * 4 + r as i32) as usize & 63;
            if let Some(before) = writers[slot].replace(i) {
                rewritten[before] = true;
            }
        }
        match insn.op {
            Op::Retw => w -= insn.size as i32,
            Op::Rotw(n) => w += n,
            _ => {}
        }
    }
    rewritten
}

/// Where trace `trace` is before each of its instructions, and after its
/// last.
pub fn sites(insns: &[Insn], trace: u32) -> Vec<Site> {
    let none = Link {
        code: 0,
        pc: 0,
        prev_pc: 0,
        written: false,
        never: true,
        queued: false,
        at: 0,
        trace,
    };
    let after = insns.iter().enumerate().map(|(i, insn)| Link {
        pc: insn.next(),
        prev_pc: insn.pc,
        written: insn.into.is_some(),
        at: i as u32 + 1,
        ..none
    });
    std::iter::once(none).chain(after).collect()
}

/// `mask` rotated: bits by offset from window `wb`, to WINDOWSTART's.
fn window_bits(b: &mut FunctionBuilder, mask: u16, wb: Value) -> Value {
    let m = b.ins().iconst(types::I32, (mask as u32 * 0x1_0001) as i64);
    let m = b.ins().rotl(m, wb);
    b.ins().band_imm_u(m, 0xFFFF)
}

impl<'a> Emitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        b: &mut FunctionBuilder,
        ptr: Type,
        trace: &'a Trace,
        links: usize,
        sites: usize,
        stubs: Stubs,
        sigs: Sigs,
        steps: bool,
    ) -> Emitter<'a> {
        let insns = &trace.insns[..];
        let i32t = types::I32;
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let p = b.block_params(entry).to_vec();

        let head = b.create_block();
        for ty in [ptr, ptr, i32t, i32t, i32t] {
            b.append_block_param(head, ty);
        }
        let (link, regs, ccount, dist) = (p[1], p[2], p[4], p[5]);
        // A loop no longer matters where only one instruction runs at a time.
        let left = if steps {
            time_left(b, p[0], CTX_REAL_LIMIT, ccount)
        } else {
            p[3]
        };
        b.ins()
            .jump(head, &[link, regs, left, ccount, dist].map(Into::into));
        let leave = b.create_block();
        b.append_block_param(leave, i32t);
        b.append_block_param(leave, ptr);
        b.append_block_param(leave, types::I64);
        b.set_cold_block(leave);

        b.switch_to_block(head);
        let h = b.block_params(head).to_vec();
        Emitter {
            ptr,
            insns,
            loops: trace.loops && !steps,
            cpu: p[0],
            ccount0: h[3],
            left0: h[2],
            regs: h[1],
            link: h[0],
            head,
            leave,
            st: State::new(h[4]),
            consts: HashMap::new(),
            derived: HashMap::new(),
            ps_values: HashSet::new(),
            sram: None,
            sites,
            links,
            exits: link_exits(insns),
            rewritten: rewritten(insns),
            at: 0,
            steps,
            stepped: !steps && trace.steps(),
            ranged: trace.checked,
            stubs,
            sigs,
        }
    }

    fn trace(mut self, b: &mut FunctionBuilder) {
        self.head_check(b);
        let mut check = false;
        for i in 0..self.insns.len() {
            if check || !self.stepped && i > 0 && i % CHECKPOINT == 0 {
                self.checkpoint(b, i);
            }
            self.insn(b, i);
            check = self.rechecks(i);
        }
        self.leaving(b);
    }

    /// The stepping version ([`Compiler::compile_steps`]).
    fn steps(mut self, b: &mut FunctionBuilder) {
        let i32t = types::I32;
        let n = self.insns.len();
        let steps: Vec<Block> = (0..n)
            .map(|_| {
                let step = b.create_block();
                for ty in [i32t, i32t, i32t, self.ptr] {
                    b.append_block_param(step, ty);
                }
                step
            })
            .collect();
        let at = b.ins().load(i32t, trusted(), self.cpu, CTX_AT);
        let ccount0 = b.ins().isub(self.ccount0, at);
        let left0 = b.ins().iadd(self.left0, at);
        let args = [ccount0, left0, self.st.dist, self.regs].map(Into::into);
        let calls: Vec<_> = steps
            .iter()
            .map(|&step| b.func.dfg.block_call(step, &args))
            .collect();
        let table = JumpTableData::new(calls[0], &calls);
        let table = b.create_jump_table(table);
        b.ins().br_table(at, table);

        for i in 0..n {
            b.switch_to_block(steps[i]);
            let p = b.block_params(steps[i]).to_vec();
            (self.ccount0, self.left0, self.regs) = (p[0], p[1], p[3]);
            self.st = State::new(p[2]);
            self.consts.clear();
            self.derived.clear();
            self.ps_values.clear();
            self.sram = None;
            let over = b
                .ins()
                .icmp_imm_s(IntCC::SignedLessThan, self.left0, i as i64 + 1);
            self.exit_if(b, over, |e, b| e.exit_before(b, i, 0));

            self.insn(b, i);
            if i + 1 < n {
                self.flush(b);
                let dist = self.dist(b);
                let regs = self.regs(b);
                let args = [self.ccount0, self.left0, dist, regs].map(Into::into);
                b.ins().jump(steps[i + 1], &args);
            }
        }
        self.leaving(b);
    }

    /// Return to Rust.
    fn leaving(&mut self, b: &mut FunctionBuilder) {
        b.switch_to_block(self.leave);
        let p = b.block_params(self.leave).to_vec();
        b.ins().store(trusted(), p[0], self.cpu, OFF_CCOUNT);
        store_window(b, self.cpu, p[1]);
        b.ins().return_(&[p[2]]);
    }

    // ===== Constants and registers =====

    fn k32(&mut self, b: &mut FunctionBuilder, v: u32) -> Value {
        let value = b.ins().iconst(types::I32, v as i64);
        self.consts.insert(value, v);
        value
    }

    /// The current window's registers.
    fn regs(&self, b: &mut FunctionBuilder) -> Value {
        self.regs_of(b, self.st.w)
    }

    /// Those of the window at offset `w`.
    fn regs_of(&self, b: &mut FunctionBuilder, w: i32) -> Value {
        if w == 0 {
            return self.regs;
        }
        b.ins().iadd_imm_s(self.regs, w as i64 * ROW as i64)
    }

    /// The window at offset `w`, in the low four bits.
    fn window(&self, b: &mut FunctionBuilder, w: i32) -> Value {
        let regs = self.regs_of(b, w);
        window_at(b, regs)
    }

    /// Where a register of the current window is, as an index into
    /// [`State::regs`].
    fn slot(&self, r: u8) -> usize {
        (self.st.w * 4 + r as i32) as usize & 63
    }

    /// [`Self::slot`], for an access.
    fn reach(&mut self, r: u8) -> usize {
        let slot = self.slot(r);
        let row = self.st.w + r as i32 / 4;
        debug_assert!(r < 4 || row <= self.st.reach, "a{r} may be elsewhere");
        self.st.rows[slot / 4] = row;
        slot
    }

    /// A register's offset from the first window's.
    fn place(&self, slot: usize) -> i32 {
        self.st.rows[slot / 4] * ROW as i32 + 4 * (slot % 4) as i32
    }

    fn get(&mut self, b: &mut FunctionBuilder, r: u8) -> Value {
        let slot = self.reach(r);
        if let Some(v) = self.st.regs[slot] {
            return v;
        }
        let off = self.place(slot);
        let v = b.ins().load(types::I32, trusted(), self.regs, off);
        self.st.regs[slot] = Some(v);
        v
    }

    fn set(&mut self, b: &mut FunctionBuilder, r: u8, v: Value) {
        let slot = self.reach(r);
        self.st.regs[slot] = Some(v);
        if self.rewritten[self.at] {
            self.st.pending |= 1 << slot;
        } else {
            self.st.pending &= !(1 << slot);
            self.store_slot(b, slot, v);
        }
    }

    fn store_slot(&mut self, b: &mut FunctionBuilder, slot: usize, v: Value) {
        let off = self.place(slot);
        b.ins().store(trusted(), v, self.regs, off);
    }

    // ===== PS and SAR =====

    /// PS, brought up to date as a value.
    fn ps(&mut self, b: &mut FunctionBuilder) -> Value {
        let ps = self.st.ps;
        let mut v = match ps.base {
            Some(v) => v,
            None => b.ins().load(types::I32, trusted(), self.cpu, OFF_PS),
        };
        let mut clear = 0u32;
        let mut set = 0u32;
        if let Some(n) = ps.callinc {
            clear |= 3 << ps::CALLINC_SHIFT;
            set |= (n as u32) << ps::CALLINC_SHIFT;
        }
        if let Some(level) = ps.intlevel {
            clear |= ps::INTLEVEL_MASK;
            set |= level as u32;
        }
        if ps.owb.is_some() {
            clear |= 0xF << ps::OWB_SHIFT;
        }
        if clear != 0 {
            v = b.ins().band_imm_u(v, !clear as i64);
        }
        if set != 0 {
            v = b.ins().bor_imm_u(v, set as i64);
        }
        if let Some(w) = ps.owb {
            let at = self.regs_of(b, w);
            let at = b.ins().ireduce(types::I32, at);
            let shift = ps::OWB_SHIFT - ROW.trailing_zeros();
            let w = b.ins().ishl_imm_u(at, shift as i64);
            let w = b.ins().band_imm_u(w, 0xF << ps::OWB_SHIFT);
            v = b.ins().bor(v, w);
        }
        self.ps_values.insert(v);
        self.st.ps = PsState {
            base: Some(v),
            dirty: if ps.dirty == 0 { 0 } else { PsState::ALL },
            ..PsState::default()
        };
        v
    }

    fn set_callinc(&mut self, n: u8) {
        self.st.callinc = Some(n);
        self.st.ps.callinc = Some(n);
        self.st.ps.dirty |= PsState::CALLINC;
    }

    /// SAR as a value, 0..63.
    fn sar(&mut self, b: &mut FunctionBuilder) -> Value {
        let v = match self.st.sar {
            SarState::Memory => {
                let v = b.ins().load(types::I32, trusted(), self.cpu, OFF_SAR);
                b.ins().band_imm_u(v, 63)
            }
            SarState::Value(v) => return v,
            SarState::Const(k) => b.ins().iconst(types::I32, k as i64),
            SarState::Right(v) => b.ins().band_imm_u(v, 31),
            SarState::Left(v) => {
                let v = b.ins().band_imm_u(v, 31);
                let k = b.ins().iconst(types::I32, 32);
                b.ins().isub(k, v)
            }
        };
        if matches!(self.st.sar, SarState::Memory) {
            self.st.sar = SarState::Value(v);
        }
        v
    }

    fn set_sar(&mut self, sar: SarState) {
        self.st.sar = sar;
        self.st.sar_dirty = true;
    }

    // ===== Exits =====

    /// Store what the trace only tracks: the CPU is then as the
    /// instructions so far left it, but for PC, CCOUNT and WINDOWBASE.
    fn flush(&mut self, b: &mut FunctionBuilder) {
        let t = trusted();
        while self.st.pending != 0 {
            let slot = self.st.pending.trailing_zeros() as usize;
            let v = self.st.regs[slot].expect("a pending register's value");
            self.store_slot(b, slot, v);
            self.st.pending &= self.st.pending - 1;
        }
        self.flush_ps(b);
        if self.st.sar_dirty {
            let v = self.sar(b);
            b.ins().store(t, v, self.cpu, OFF_SAR);
            self.st.sar_dirty = false;
        }
        if self.st.ws_set | self.st.ws_clear != 0 {
            let mut ws = self.windowstart(b);
            let wb0 = self.window(b, 0);
            if self.st.ws_set != 0 {
                let bits = window_bits(b, self.st.ws_set, wb0);
                ws = b.ins().bor(ws, bits);
            }
            if self.st.ws_clear != 0 {
                let bits = window_bits(b, self.st.ws_clear, wb0);
                ws = b.ins().band_not(ws, bits);
            }
            b.ins().store(t, ws, self.cpu, OFF_WINDOWSTART);
            self.st.ws = Some(ws);
            self.st.ws_set = 0;
            self.st.ws_clear = 0;
            self.st.ws_had = self.st.live;
        }
    }

    fn flush_ps(&mut self, b: &mut FunctionBuilder) {
        let t = trusted();
        let ps = self.st.ps;
        if ps.dirty == 0 {
            return;
        }
        if ps.dirty & PsState::ALL != 0 || !self.st.checked {
            let v = self.ps(b);
            b.ins().store(t, v, self.cpu, OFF_PS);
            self.st.ps.dirty = 0;
            return;
        }

        // A call or an ENTRY changes one field, which is all there is in its
        // byte but for WOE, set.
        if ps.dirty & PsState::CALLINC != 0 {
            let n = ps.callinc.expect("what a call set");
            let v = b.ins().iconst(types::I8, callinc_byte(n));
            b.ins().store(t, v, self.cpu, OFF_PS_CALLINC);
        }
        if ps.dirty & PsState::OWB != 0 {
            let w = self.window(b, ps.owb.expect("what ENTRY set"));
            let w = b.ins().band_imm_u(w, 15);
            b.ins().istore8(t, w, self.cpu, OFF_PS_OWB);
        }
        match ps.base {
            Some(_) => self.st.ps.dirty = 0,
            None => self.st.ps = PsState::default(),
        }
    }

    /// [`Self::flush`], and WINDOWBASE, for a call to Rust that looks.
    fn flush_all(&mut self, b: &mut FunctionBuilder) {
        self.flush(b);
        if self.st.stored_w != Some(self.st.w) {
            let regs = self.regs(b);
            store_window(b, self.cpu, regs);
            self.st.stored_w = Some(self.st.w);
        }
    }

    /// Return `r` to Rust, with CCOUNT.
    fn leave(&self, b: &mut FunctionBuilder, ccount: Value, r: Value) {
        let regs = self.regs(b);
        b.ins().jump(self.leave, &[ccount, regs, r].map(Into::into));
    }

    /// WINDOWSTART, but for the pending changes.
    fn windowstart(&mut self, b: &mut FunctionBuilder) -> Value {
        if let Some(v) = self.st.ws {
            return v;
        }
        let v = b
            .ins()
            .load(types::I32, trusted(), self.cpu, OFF_WINDOWSTART);
        self.st.ws = Some(v);
        v
    }

    /// Emit an exit in a cold block of its own, taken where `cond` holds.
    fn exit_if(
        &mut self,
        b: &mut FunctionBuilder,
        cond: Value,
        exit: impl FnOnce(&mut Self, &mut FunctionBuilder),
    ) {
        let side = b.create_block();
        let on = b.create_block();
        b.set_cold_block(side);
        // What goes on in a cold block is as cold.
        if b.current_block()
            .is_some_and(|here| b.func.layout.is_cold(here))
        {
            b.set_cold_block(on);
        }
        b.ins().brif(cond, side, &[], on, &[]);

        b.switch_to_block(side);
        self.apart(|e| exit(e, b));
        b.switch_to_block(on);
    }

    /// Run `f` on a copy of the state, for code the trace does not go on
    /// from.
    fn apart(&mut self, f: impl FnOnce(&mut Self)) {
        let state = self.st.clone();
        let sram = self.sram;
        f(self);
        self.st = state;
        self.sram = sram;
    }

    /// CCOUNT with `k` of the trace's instructions run.
    fn ccount(&self, b: &mut FunctionBuilder, k: usize) -> Value {
        if k == 0 {
            return self.ccount0;
        }
        b.ins().iadd_imm_s(self.ccount0, k as i64)
    }

    /// Where the trace is before instruction `k`.
    fn site(&self, b: &mut FunctionBuilder, k: usize) -> Value {
        if k == 0 {
            return self.link;
        }
        let at = self.sites + k * std::mem::size_of::<Link>();
        b.ins().iconst(self.ptr, at as i64)
    }

    /// Return to Rust before instruction `k`.
    fn exit_before(&mut self, b: &mut FunctionBuilder, k: usize, flags: u64) {
        self.flush(b);
        let ccount = self.ccount(b, k);
        let mut r = self.site(b, k);
        if flags != 0 {
            r = b.ins().bor_imm_u(r, flags as i64);
        }
        self.leave(b, ccount, r);
    }

    /// Leave before instruction `k`, for want of time to go on to the next
    /// checkpoint.
    fn exit_late(&mut self, b: &mut FunctionBuilder, k: usize) {
        self.flush(b);
        let (regs, ccount, dist) = self.passed_on(b, k);
        let link = self.site(b, k);
        let at = self.sites + k * std::mem::size_of::<Site>();
        let site = b.ins().iconst(self.ptr, at as i64);
        let stub = b.ins().iconst(self.ptr, self.stubs.late_exit as i64);
        b.ins().return_call_indirect(
            self.sigs.late_exit,
            stub,
            &[self.cpu, link, regs, site, ccount, dist],
        );
    }

    /// The distance from the current window to the next live one.
    fn dist(&self, b: &mut FunctionBuilder) -> Value {
        bump(b, self.st.dist, -self.st.w)
    }

    /// What every exit into the chain passes on, with `k` instructions run:
    /// the window's registers, CCOUNT and the distance.
    fn passed_on(&self, b: &mut FunctionBuilder, k: usize) -> (Value, Value, Value) {
        let regs = bump(b, self.regs, self.st.w * ROW as i32);
        let ccount = bump(b, self.ccount0, k as i32);
        (regs, ccount, self.dist(b))
    }

    /// Leave after instruction `i` by its link for `taken`.
    fn exit_link(&mut self, b: &mut FunctionBuilder, i: usize, taken: bool) {
        let n = self
            .exits
            .iter()
            .position(|e| e.insn == i && e.taken == taken)
            .expect("every exit to a fixed target has a link");
        self.flush(b);
        let at = self.links + n * std::mem::size_of::<Link>();
        let link = b.ins().iconst(self.ptr, at as i64);
        if !self.current_live() {
            // Where the interpreter must run, it may be.
            let ccount = self.ccount(b, i + 1);
            self.leave(b, ccount, link);
            return;
        }
        let (regs, ccount, dist) = self.passed_on(b, i + 1);
        let home = taken && self.loops && self.exits[n].target == self.insns[0].pc;

        if home {
            // Round a loop that the trace sees to the end of.
            let insn = &self.insns[i];
            let limit = if insn.lbeg.is_some() && !self.cuts(insn.fall()) {
                CTX_REAL_LIMIT
            } else {
                CTX_LIMIT
            };
            let left = time_left(b, self.cpu, limit, ccount);
            let args = [link, regs, left, ccount, dist];
            b.ins().jump(self.head, &args.map(Into::into));
            return;
        }
        let left = time_left(b, self.cpu, CTX_LIMIT, ccount);
        let code = b.ins().load(self.ptr, trusted(), link, LINK_CODE);
        b.ins().return_call_indirect(
            self.sigs.trace,
            code,
            &[self.cpu, link, regs, left, ccount, dist],
        );
    }

    /// Return to Rust after instruction `i`, a transfer to `pc`.
    fn exit_to(&mut self, b: &mut FunctionBuilder, i: usize, pc: Value) {
        self.flush(b);
        let prev = b.ins().iconst(types::I32, self.insns[i].pc as i64);
        store_transfer(b, self.cpu, prev, pc);
        let ccount = self.ccount(b, i + 1);
        let none = b.ins().iconst(types::I64, 0);
        self.leave(b, ccount, none);
    }

    /// Leave after instruction `i`, a transfer to a PC from a register.
    fn exit_dynamic(&mut self, b: &mut FunctionBuilder, i: usize, pc: Value) {
        if !self.current_live() {
            self.exit_to(b, i, pc);
            return;
        }
        self.flush(b);
        let (regs, ccount, dist) = self.passed_on(b, i + 1);
        let prev = b.ins().iconst(types::I32, self.insns[i].pc as i64);
        let stub = b.ins().iconst(self.ptr, self.stubs.dyn_exit as i64);
        b.ins().return_call_indirect(
            self.sigs.dyn_exit,
            stub,
            &[self.cpu, prev, regs, pc, ccount, dist],
        );
    }

    /// Leave before instruction `i`, a RETW, which the stub runs.
    fn exit_retw(&mut self, b: &mut FunctionBuilder, i: usize) {
        let stub = self.stubs.retw_exit;
        self.exit_faulting(b, i, stub);
    }

    /// Leave before instruction `i` by a stub that knows what to do there.
    fn exit_faulting(&mut self, b: &mut FunctionBuilder, i: usize, stub: usize) {
        self.flush(b);
        let (regs, ccount, dist) = self.passed_on(b, i);
        let site = self.site(b, i);
        let pc = b.ins().iconst(types::I32, self.insns[i].pc as i64);
        let stub = b.ins().iconst(self.ptr, stub as i64);
        b.ins().return_call_indirect(
            self.sigs.retw_exit,
            stub,
            &[self.cpu, site, regs, pc, ccount, dist],
        );
    }

    /// The instructions the trace must have time for at `i`: up to the next
    /// checkpoint.
    fn next_check(&self, i: usize) -> usize {
        if self.steps {
            return i + 1;
        }
        let next = if self.stepped {
            self.insns.len()
        } else {
            (i / CHECKPOINT + 1) * CHECKPOINT
        };
        let called = (i..self.insns.len()).find(|&j| self.rechecks(j));
        next.min(self.insns.len())
            .min(called.map_or(usize::MAX, |j| j + 1))
    }

    /// Whether the trace looks at the time after instruction `i`: a helper
    /// may have moved the timer event.
    fn rechecks(&self, i: usize) -> bool {
        self.insns[i].calls_out() && !self.direct(i)
    }

    /// Whether instruction `i` is a device access the trace makes itself
    /// ([`helpers::load`]).
    fn direct(&self, i: usize) -> bool {
        let insn = &self.insns[i];
        self.stepped
            && i + 1 < self.insns.len()
            && insn.reach == Reach::Device
            && matches!(insn.op, Op::Load(_, _, _, 4, _) | Op::Store(_, _, _, 4))
    }

    /// Whether a loop ending at `lend` would cut the trace, or have looped
    /// back rather than come to it.
    fn cuts(&self, lend: u32) -> bool {
        let inner = &self.insns[..self.insns.len() - 1];
        lend == self.insns[0].pc || inner.iter().any(|i| i.loop_end() == Some(lend))
    }

    /// The first checkpoint. The limit is past if a zero-overhead loop is
    /// active, too: then the trace may still run if the loop does not end
    /// inside it, but where the trace sees to that.
    fn head_check(&mut self, b: &mut FunctionBuilder) {
        let t = trusted();
        let i32t = types::I32;
        let end = self.next_check(0) as i64;
        let body = b.create_block();
        // Without checkpoints, only a helper looks at the time again, and
        // then afresh.
        let left = (!self.stepped).then(|| b.append_block_param(body, i32t));
        let late = b.create_block();
        b.set_cold_block(late);
        let over = b.ins().icmp_imm_s(IntCC::SignedLessThan, self.left0, end);
        let args: Vec<_> = left.map(|_| self.left0.into()).into_iter().collect();
        b.ins().brif(over, late, &[], body, &args);

        b.switch_to_block(late);
        let limit = b.ins().load(i32t, t, self.cpu, CTX_REAL_LIMIT);
        let real = b.ins().isub(limit, self.ccount0);
        let over = b.ins().icmp_imm_s(IntCC::SignedLessThan, real, end);
        let lcount = b.ins().load(i32t, t, self.cpu, OFF_LCOUNT);
        let lend = b.ins().load(i32t, t, self.cpu, OFF_LEND);
        let inner = &self.insns[..self.insns.len() - 1];
        let ends = inner.iter().filter_map(Insn::loop_end);
        let ends = ends.chain([self.insns[0].pc]);
        let lo = ends.clone().min().expect("the head");
        let hi = ends.max().expect("the head");
        let from = b.ins().iadd_imm_s(lend, -(lo as i32) as i64);
        let mut cut = b
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, from, (hi - lo) as i64);
        let seen_to = self.insns.iter().find(|i| i.lbeg.is_some());
        if let Some(end) = seen_to.map(Insn::fall)
            && !self.cuts(end)
        {
            let other = b.ins().icmp_imm_u(IntCC::NotEqual, lend, end as i64);
            cut = b.ins().band(cut, other);
        }
        let active = b.ins().icmp_imm_u(IntCC::NotEqual, lcount, 0);
        let cut = b.ins().band(cut, active);
        let unseen = b
            .ins()
            .icmp_imm_u(IntCC::NotEqual, self.link, ENTERED as i64);
        let cut = b.ins().band(cut, unseen);
        self.exit_if(b, cut, |e, b| e.exit_before(b, 0, 0));
        self.exit_if(b, over, |e, b| e.exit_late(b, 0));
        let past = b.ins().load(i32t, t, self.cpu, CTX_LIMIT);
        let limit = b.ins().select(active, past, limit);
        b.ins().store(t, limit, self.cpu, CTX_LIMIT);
        let args: Vec<_> = left.map(|_| real.into()).into_iter().collect();
        b.ins().jump(body, &args);

        b.switch_to_block(body);
        self.left0 = left.unwrap_or(self.left0);
    }

    /// Leave before instruction `i` unless there is time to run up to the
    /// next checkpoint.
    fn checkpoint(&mut self, b: &mut FunctionBuilder, i: usize) {
        let end = self.next_check(i);
        let over = b
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, self.left0, end as i64);
        self.exit_if(b, over, |e, b| e.exit_late(b, i));
    }

    /// Whether the current window is known to be live. Others trust that a
    /// trace begins in one that is; only ROTW goes to one that may not be.
    fn current_live(&self) -> bool {
        self.st.live & window_bit(self.st.w) != 0
    }

    /// Leave before instruction `i` if the current window is not live.
    fn guard_live(&mut self, b: &mut FunctionBuilder, i: usize) {
        if self.current_live() {
            return;
        }
        self.flush(b);
        let ws = self.windowstart(b);
        let wb = self.window(b, self.st.w);
        let live = windows_from(b, ws, wb);
        let live = b.ins().band_imm_u(live, 1);
        let dead = b.ins().icmp_imm_u(IntCC::Equal, live, 0);
        self.exit_if(b, dead, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        self.st.live |= window_bit(self.st.w);
    }

    /// Have instruction `i`, no ENTRY, reach only free windows, `need` of
    /// them: the overflows it raises run here. The stub would go on to a
    /// trace that trusts the current window to be live.
    fn overflow_here(&mut self, b: &mut FunctionBuilder, i: usize, need: i32) {
        let t = trusted();
        let i32t = types::I32;
        let reach = self.st.w + need;
        self.flush_all(b);
        let look = b.create_block();
        for _ in 0..3 {
            b.append_block_param(look, i32t);
        }
        let args = [self.ccount0, self.left0, self.st.dist];
        b.ins().jump(look, &args.map(Into::into));

        b.switch_to_block(look);
        let p = b.block_params(look).to_vec();
        (self.ccount0, self.left0, self.st.dist) = (p[0], p[1], p[2]);
        let bad = self.blocked(b, reach, false);
        let fault = b.create_block();
        let on = b.create_block();
        b.ins().brif(bad, fault, &[], on, &[]);

        b.switch_to_block(fault);
        let ccount = self.ccount(b, i);
        let pc = b.ins().iconst(i32t, self.insns[i].pc as i64);
        let f = b
            .ins()
            .iconst(self.ptr, window::overflow as *const () as i64);
        let args = [self.cpu, ccount, pc];
        let call = b.ins().call_indirect(self.sigs.fault, f, &args);
        let r = b.inst_results(call)[0];
        let slow = b.ins().icmp_imm_u(IntCC::Equal, r, 0);
        self.exit_if(b, slow, |e, b| e.exit_before(b, i, LEAVE_SLOW));

        // The CPU says where it is if there is no time to go on.
        let after = b.ins().ireduce(i32t, r);
        let ccount0 = b.ins().iadd_imm_s(after, -(i as i64));
        let limit = b.ins().load(i32t, t, self.cpu, CTX_REAL_LIMIT);
        let left = b.ins().isub(limit, ccount0);
        let end = self.next_check(i) as i64;
        let over = b.ins().icmp_imm_s(IntCC::SignedLessThan, left, end);
        self.exit_if(b, over, |e, b| {
            let none = b.ins().iconst(types::I64, 0);
            e.leave(b, after, none);
        });
        let dist = b.ins().load(i32t, t, self.cpu, CTX_DIST);
        let dist = b.ins().iadd_imm_s(dist, self.st.w as i64);
        b.ins()
            .jump(look, &[ccount0.into(), left.into(), dist.into()]);

        // What may have been spilled, and PS.OWB, which a fault sets.
        b.switch_to_block(on);
        self.st.ps = PsState::default();
        for w in self.st.w + 1..=reach {
            self.st.live &= !window_bit(w);
            self.st.regs[(w * 4) as usize & 63] = None;
        }
        self.st.ws = None;
        self.st.ws_had = self.st.live;
        self.st.reach = reach;
    }

    /// Whether a window is live as far ahead as `reach` from the first, or,
    /// if `proves`, windows are not checked.
    fn blocked(&self, b: &mut FunctionBuilder, reach: i32, proves: bool) -> Value {
        if proves {
            let d = b.ins().iadd_imm_s(self.st.dist, -(reach as i64) - 1);
            return b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, d, 63);
        }
        b.ins()
            .icmp_imm_s(IntCC::SignedLessThanOrEqual, self.st.dist, reach as i64)
    }

    /// Leave before instruction `i` if a window in reach of it is live: it
    /// faults, or spills. `need`: how many windows ahead it reaches.
    fn check_window(&mut self, b: &mut FunctionBuilder, i: usize, need: i32, entry: bool) {
        if !self.current_live() {
            if entry {
                self.guard_live(b, i);
            } else if need > 0 && self.st.w + need > self.st.reach {
                self.overflow_here(b, i, need);
                return;
            }
        }

        let reach = self.st.w + need;
        let known = need == 0 || reach <= self.st.reach;
        if known && (!entry || self.st.vectored) {
            return;
        }
        let reach = reach.max(self.st.reach);
        let proves = !self.st.vectored && (entry || self.ranged);
        let bad = self.blocked(b, reach, proves);
        self.exit_if(b, bad, |e, b| {
            let stub = e.stubs.overflow_exit;
            e.exit_faulting(b, i, stub);
        });
        self.st.reach = reach;
        self.st.vectored |= proves;
        self.st.checked |= proves;
    }

    /// Leave before instruction `i`, for the interpreter, if it touches a
    /// register of a live window that flexe does not check it for: the trace
    /// has that register elsewhere.
    fn check_unchecked(&mut self, b: &mut FunctionBuilder, i: usize) {
        let ahead = self.insns[i].highest() as i32 / 4;
        let reach = self.st.w + ahead;
        if ahead == 0 || reach <= self.st.reach {
            return;
        }
        let live = b
            .ins()
            .icmp_imm_s(IntCC::SignedLessThanOrEqual, self.st.dist, reach as i64);
        self.exit_if(b, live, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        self.st.reach = reach;
    }

    // ===== Memory =====

    /// What `v` is an offset from, and the offset.
    fn root(&self, v: Value) -> (Value, i64) {
        self.derived.get(&v).copied().unwrap_or((v, 0))
    }

    /// `v` plus a constant.
    fn plus(&mut self, b: &mut FunctionBuilder, v: Value, imm: i32) -> Value {
        if let Some(&k) = self.consts.get(&v) {
            return self.k32(b, k.wrapping_add(imm as u32));
        }
        let (root, off) = self.root(v);
        let off = off + imm as i64;
        if off == 0 {
            return root;
        }
        let sum = b.ins().iadd_imm_s(root, off as i32 as i64);
        self.derived.insert(sum, (root, off));
        sum
    }

    /// The host address of `base + off` for an access of `size` bytes, as a
    /// pointer and an offset. The trace leaves before instruction `i` if the
    /// address is not plain RAM (or, for a store, may hold translated code).
    fn host(
        &mut self,
        b: &mut FunctionBuilder,
        i: usize,
        base: Value,
        off: u32,
        size: u8,
        store: bool,
    ) -> (Value, i32) {
        if let Some(&k) = self.consts.get(&base) {
            let addr = k.wrapping_add(off);
            if DATA_SRAM.contains(&addr) && DATA_SRAM.contains(&(addr + size as u32 - 1)) {
                let start = Region::Sram.inside().start;
                return (self.sram(b), addr.wrapping_sub(start) as i32);
            }
        }
        if self.insns[i].reach == Reach::Exact {
            return (self.exact_host(b, i, base, off, size, store), 0);
        }

        // Within a page either side of where the root points.
        let (mut root, mut delta) = self.root(base);
        let near = -4096..=4096 - size as i64;
        if !near.contains(&(delta + off as i64)) {
            (root, delta) = (base, 0);
        }
        let at = (delta + off as i64) as i32;
        if let Some(n) = self.st.near.get(&root)
            && (n.writable || !store)
        {
            return (n.host, at);
        }

        if let Reach::Region(region) = self.insns[i].reach {
            let host = self.region_host(b, i, region, root);
            let writable = true;
            self.st.near.insert(root, Near { host, writable });
            return (host, at);
        }

        let writable = store || self.stores_later(i, base);
        let table = if writable {
            CTX_NEAR_WRITE
        } else {
            CTX_NEAR_READ
        };
        let entry = self.page_entry(b, table, root);
        let bad = b.ins().icmp_imm_u(IntCC::Equal, entry, 0);
        self.exit_if(b, bad, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        let host = match self.st.near.get(&root) {
            Some(n) => n.host,
            None => {
                let wide = b.ins().uextend(self.ptr, root);
                b.ins().iadd(entry, wide)
            }
        };
        self.st.near.insert(root, Near { host, writable });
        (host, at)
    }

    /// The host address of `root`, which was in `region` when recorded. If it
    /// is not now, by the page table, for loads and stores alike.
    fn region_host(
        &mut self,
        b: &mut FunctionBuilder,
        i: usize,
        region: Region,
        root: Value,
    ) -> Value {
        let t = trusted();
        let inside = b.create_block();
        let outside = b.create_block();
        b.set_cold_block(outside);
        let on = b.create_block();
        let host = b.append_block_param(on, self.ptr);
        let range = region.inside();
        let from = b.ins().iadd_imm_s(root, -(range.start as i64));
        let is = b
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, from, range.len() as i64);
        b.ins().brif(is, inside, &[], outside, &[]);

        b.switch_to_block(outside);
        let entry = self.page_entry(b, CTX_NEAR_WRITE, root);
        let bad = b.ins().icmp_imm_u(IntCC::Equal, entry, 0);
        self.exit_if(b, bad, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        let wide = b.ins().uextend(self.ptr, root);
        let elsewhere = b.ins().iadd(entry, wide);
        b.ins().jump(on, &[elsewhere.into()]);

        b.switch_to_block(inside);
        let start = b.ins().load(
            types::I64,
            t,
            self.cpu,
            match region {
                Region::Sram => CTX_SRAM,
                Region::Psram => CTX_PSRAM,
            },
        );
        let wide = b.ins().uextend(self.ptr, from);
        let there = b.ins().iadd(start, wide);
        b.ins().jump(on, &[there.into()]);

        b.switch_to_block(on);
        host
    }

    /// Whether the base register of a load is soon stored through too, as
    /// the trace went.
    fn stores_later(&self, i: usize, base: Value) -> bool {
        let r = match self.insns[i].op {
            Op::Load(_, r, ..) => r,
            _ => return false,
        };
        debug_assert!(self.st.regs[self.slot(r)] == Some(base));
        for insn in &self.insns[i + 1..] {
            match insn.op {
                Op::Store(_, s, ..) if s == r => return insn.reach != Reach::Exact,
                Op::Call(..) | Op::CallReg(..) | Op::Retw => return false,
                Op::Load(d, ..) if d == r => return false,
                _ => {}
            }
        }
        false
    }

    /// The host address where [`Region::Sram`]'s inside starts.
    fn sram(&mut self, b: &mut FunctionBuilder) -> Value {
        if let Some(v) = self.sram {
            return v;
        }
        let v = b.ins().load(types::I64, trusted(), self.cpu, CTX_SRAM);
        self.sram = Some(v);
        v
    }

    /// `addr`'s entry in a page table of the context's.
    fn page_entry(&self, b: &mut FunctionBuilder, table: i32, addr: Value) -> Value {
        let table = b.ins().load(self.ptr, trusted(), self.cpu, table);
        let page = b.ins().ushr_imm_u(addr, 12);
        let page = b.ins().uextend(self.ptr, page);
        let off = b.ins().ishl_imm_u(page, 3);
        let slot = b.ins().iadd(table, off);
        b.ins().load(types::I64, trusted(), slot, 0)
    }

    /// [`Self::host`] by the address's own page, and for a store its code
    /// lines.
    fn exact_host(
        &mut self,
        b: &mut FunctionBuilder,
        i: usize,
        base: Value,
        off: u32,
        size: u8,
        store: bool,
    ) -> Value {
        let addr = b.ins().iadd_imm_s(base, off as i64);
        let entry = self.page_entry(b, CTX_HOST, addr);
        let bad = b.ins().icmp_imm_s(IntCC::SignedLessThan, entry, 0);
        self.exit_if(b, bad, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        let wide = b.ins().uextend(self.ptr, addr);
        let host = b.ins().iadd(entry, wide);
        if !store {
            return host;
        }

        let lines = b.ins().load(self.ptr, trusted(), self.cpu, CTX_CODE_LINES);
        let mut code = None;
        for at in [0, size as i64 - 1] {
            let p = b.ins().iadd_imm_s(host, at);
            let line = b.ins().ushr_imm_u(p, CODE_LINE_SHIFT as i64);
            let line = b.ins().iadd(lines, line);
            let c = b.ins().uload8(types::I32, trusted(), line, 0);
            code = Some(match code {
                None => c,
                Some(first) => b.ins().bor(first, c),
            });
        }
        self.exit_if(b, code.expect("two lines"), |e, b| {
            e.exit_before(b, i, LEAVE_SLOW)
        });
        host
    }

    fn load(
        &mut self,
        b: &mut FunctionBuilder,
        i: usize,
        base: Value,
        off: u32,
        size: u8,
        signed: bool,
    ) -> Value {
        let (host, at) = self.host(b, i, base, off, size, false);
        let g = guest();
        match (size, signed) {
            (1, _) => b.ins().uload8(types::I32, g, host, at),
            (2, false) => b.ins().uload16(types::I32, g, host, at),
            (2, true) => b.ins().sload16(types::I32, g, host, at),
            _ => b.ins().load(types::I32, g, host, at),
        }
    }

    fn store(
        &mut self,
        b: &mut FunctionBuilder,
        i: usize,
        base: Value,
        off: u32,
        v: Value,
        size: u8,
    ) {
        let (host, at) = self.host(b, i, base, off, size, true);
        let g = guest();
        match size {
            1 => b.ins().istore8(g, v, host, at),
            2 => b.ins().istore16(g, v, host, at),
            _ => b.ins().store(g, v, host, at),
        };
    }

    // ===== Helpers =====

    /// Run instruction `i` with the interpreter. The trace goes on after it
    /// if [`helpers::step`] says the machine still can. `writes`: all it may
    /// have written of the registers, if known.
    fn helper(&mut self, b: &mut FunctionBuilder, i: usize, writes: Option<Option<u8>>) {
        self.flush_all(b);
        let insn = &self.insns[i];
        let rest = &self.insns[i + 1..];
        let ends = rest[..rest.len().saturating_sub(1)]
            .iter()
            .filter_map(Insn::loop_end);
        let cont = Box::leak(Box::new(helpers::Cont {
            pc: insn.pc,
            raw: insn.raw,
            len: insn.len,
            lend_lo: ends.clone().min().unwrap_or(1),
            lend_hi: ends.max().unwrap_or(0),
            need: 0,
        }));
        let cont = b
            .ins()
            .iconst(self.ptr, cont as *const helpers::Cont as i64);
        let ccount = self.ccount(b, i);
        let args = [self.cpu, ccount, cont];

        if rest.is_empty() {
            let f = b
                .ins()
                .iconst(self.ptr, helpers::execute as *const () as i64);
            b.ins().call_indirect(self.sigs.exec, f, &args);
            let r = b.ins().iconst(types::I64, LEAVE_HELPER as i64);
            b.ins().return_(&[r]);
            return;
        }
        let f = b.ins().iconst(self.ptr, helpers::step as *const () as i64);
        let call = b.ins().call_indirect(self.sigs.step, f, &args);
        let go = b.inst_results(call)[0];
        let stop = b.ins().icmp_imm_u(IntCC::Equal, go, 0);
        self.exit_if(b, stop, |_, b| {
            let r = b.ins().iconst(types::I64, LEAVE_HELPER as i64);
            b.ins().return_(&[r]);
        });

        // The window has not moved, but all else may have changed.
        let t = trusted();
        match writes {
            Some(None) => {}
            Some(Some(r)) => {
                let slot = self.slot(r);
                self.st.regs[slot] = None;
            }
            None => self.st.regs = [None; 64],
        }
        let limit = b.ins().load(types::I32, t, self.cpu, CTX_REAL_LIMIT);
        self.left0 = b.ins().isub(limit, self.ccount0);
        let dist = b.ins().load(types::I32, t, self.cpu, CTX_DIST);
        self.st.dist = if self.st.w == 0 {
            dist
        } else {
            b.ins().iadd_imm_s(dist, self.st.w as i64)
        };
        self.st.reach = i32::MIN;
        self.st.vectored = false;
        self.st.checked = false;
        self.st.ws = None;
        self.st.live = window_bit(self.st.w);
        self.st.ws_had = self.st.live;
        self.st.ps = PsState::default();
        self.st.callinc = None;
        self.st.sar = SarState::Memory;
        self.st.scompare1 = None;
        self.st.lend = None;
        self.st.lbeg = None;
        self.ps_values.clear();
    }

    /// Instruction `i`, a [`direct`](Self::direct) device access.
    fn device(&mut self, b: &mut FunctionBuilder, i: usize) {
        let insn = &self.insns[i];
        let cont = Box::leak(Box::new(helpers::Cont {
            pc: insn.pc,
            raw: insn.raw,
            len: insn.len,
            lend_lo: 1,
            lend_hi: 0,
            need: (self.next_check(i) - i) as u32,
        }));
        let (base, off) = match insn.op {
            Op::Load(_, base, off, ..) | Op::Store(_, base, off, _) => (base, off),
            _ => unreachable!("only loads and stores are direct"),
        };
        let base = self.get(b, base);
        let addr = self.plus(b, base, off as i32);
        let ccount = self.ccount(b, i);
        let cont = cont as *const helpers::Cont as i64;
        let cont = b.ins().iconst(self.ptr, cont);
        let (to, r) = match insn.op {
            Op::Store(v, ..) => {
                let v = self.get(b, v);
                let f = helpers::store as *const () as i64;
                let f = b.ins().iconst(self.ptr, f);
                let args = [self.cpu, ccount, addr, cont, v];
                let call = b.ins().call_indirect(self.sigs.store, f, &args);
                (None, b.inst_results(call)[0])
            }
            Op::Load(d, ..) => {
                let f = helpers::load as *const () as i64;
                let f = b.ins().iconst(self.ptr, f);
                let args = [self.cpu, ccount, addr, cont];
                let call = b.ins().call_indirect(self.sigs.load, f, &args);
                (Some(d), b.inst_results(call)[0])
            }
            _ => unreachable!("only loads and stores are direct"),
        };
        let how = b.ins().ushr_imm_u(r, 32);
        let v = b.ins().ireduce(types::I32, r);

        let side = b.create_block();
        let on = b.create_block();
        b.set_cold_block(side);
        b.ins().brif(how, side, &[], on, &[]);

        b.switch_to_block(side);
        let refused = helpers::ACCESS_REFUSED as i64;
        let refused = b.ins().icmp_imm_u(IntCC::Equal, how, refused);
        self.exit_if(b, refused, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        self.apart(|e| {
            if let Some(d) = to {
                e.set(b, d, v);
            }
            let leave = helpers::ACCESS_LEAVE as i64;
            let leave = b.ins().icmp_imm_u(IntCC::Equal, how, leave);
            e.exit_if(b, leave, |e, b| {
                e.flush_all(b);
                let r = b.ins().iconst(types::I64, LEAVE_HELPER as i64);
                b.ins().return_(&[r]);
            });
            e.exit_unless_masked(b, on, |e, b| e.exit_for_irq(b, i));
        });

        b.switch_to_block(on);
        if let Some(d) = to {
            self.set(b, d, v);
        }
    }

    /// The interpreter asked for an interrupt check after instruction `i`.
    /// If an interrupt is due the trace leaves, for the dispatch's own check.
    fn irq_check(&mut self, b: &mut FunctionBuilder, i: usize) {
        self.exit_if_due(b, |e, b| e.exit_for_irq(b, i));
    }

    /// Take `exit` if an enabled interrupt is pending, and PS does not mask
    /// it: one being serviced stays pending for a while.
    fn exit_if_due(
        &mut self,
        b: &mut FunctionBuilder,
        exit: impl FnOnce(&mut Self, &mut FunctionBuilder),
    ) {
        let t = trusted();
        let pending = b.ins().load(types::I32, t, self.cpu, OFF_INTERRUPT);
        let enabled = b.ins().load(types::I32, t, self.cpu, OFF_INTENABLE);
        let some = b.ins().band(pending, enabled);
        let side = b.create_block();
        let on = b.create_block();
        b.set_cold_block(side);
        b.ins().brif(some, side, &[], on, &[]);

        b.switch_to_block(side);
        self.apart(|e| e.exit_unless_masked(b, on, exit));
        b.switch_to_block(on);
    }

    /// With an enabled interrupt pending, take `exit` if PS does not mask it,
    /// and go to `on` if it does.
    fn exit_unless_masked(
        &mut self,
        b: &mut FunctionBuilder,
        on: Block,
        exit: impl FnOnce(&mut Self, &mut FunctionBuilder),
    ) {
        let ps = self.ps(b);
        let f = helpers::irq_due as *const () as i64;
        let f = b.ins().iconst(self.ptr, f);
        let call = b.ins().call_indirect(self.sigs.irq_due, f, &[self.cpu, ps]);
        let due = b.inst_results(call)[0];
        let out = b.create_block();
        b.set_cold_block(out);
        b.ins().brif(due, out, &[], on, &[]);

        b.switch_to_block(out);
        exit(self, b);
    }

    fn exit_for_irq(&mut self, b: &mut FunctionBuilder, i: usize) {
        let yes = b.ins().iconst(types::I8, 1);
        b.ins().store(trusted(), yes, self.cpu, OFF_IRQ_CHECK);
        self.exit_before(b, i + 1, 0);
    }

    // ===== Instructions =====

    /// What `c` comes to, if that is known when compiling.
    fn known(&self, c: Cond) -> Option<bool> {
        let k = |r: u8| self.consts.get(&self.st.regs[self.slot(r)]?).copied();
        Some(match c {
            Cond::Zero(a, test) => {
                let v = k(a)? as i32;
                match test {
                    Test::Eqz => v == 0,
                    Test::Nez => v != 0,
                    Test::Ltz => v < 0,
                    Test::Gez => v >= 0,
                }
            }
            Cond::Imm(a, m, c) => {
                let v = k(a)? as i32;
                [v == c, v != c, v < c, v >= c][m as usize]
            }
            Cond::ImmU(a, below, c) => (k(a)? < c) == below,
            Cond::Regs(r, s, t) => {
                let (s, t) = (k(s)?, k(t)?);
                let holds = match r & 7 {
                    0 => s & t == 0,
                    1 => s == t,
                    2 => (s as i32) < t as i32,
                    3 => s < t,
                    4 => !s & t == 0,
                    5 => s >> (t & 31) & 1 == 0,
                    _ => return None,
                };
                holds == (r < 8)
            }
            Cond::Bit(a, bit, set) => (k(a)? >> bit & 1 != 0) == set,
            Cond::Bool(..) => return None,
        })
    }

    fn cond(&mut self, b: &mut FunctionBuilder, c: Cond) -> Value {
        match c {
            Cond::Zero(a, test) => {
                let v = self.get(b, a);
                self.test(b, v, test)
            }
            Cond::Imm(a, m, c) => {
                let v = self.get(b, a);
                let cc = [
                    IntCC::Equal,
                    IntCC::NotEqual,
                    IntCC::SignedLessThan,
                    IntCC::SignedGreaterThanOrEqual,
                ][m as usize];
                b.ins().icmp_imm_s(cc, v, c as i64)
            }
            Cond::ImmU(a, below, c) => {
                let v = self.get(b, a);
                let cc = if below {
                    IntCC::UnsignedLessThan
                } else {
                    IntCC::UnsignedGreaterThanOrEqual
                };
                b.ins().icmp_imm_s(cc, v, c as i64)
            }
            Cond::Regs(r, s, t) => {
                let vs = self.get(b, s);
                let vt = self.get(b, t);
                let bit = |b: &mut FunctionBuilder| {
                    let sh = b.ins().band_imm_s(vt, 31);
                    let one = b.ins().iconst(types::I32, 1);
                    let m = b.ins().ishl(one, sh);
                    b.ins().band(vs, m)
                };
                match r {
                    0 | 8 => {
                        let x = b.ins().band(vs, vt);
                        let cc = if r == 0 {
                            IntCC::Equal
                        } else {
                            IntCC::NotEqual
                        };
                        b.ins().icmp_imm_s(cc, x, 0)
                    }
                    4 | 12 => {
                        let n = b.ins().bnot(vs);
                        let x = b.ins().band(n, vt);
                        let cc = if r == 4 {
                            IntCC::Equal
                        } else {
                            IntCC::NotEqual
                        };
                        b.ins().icmp_imm_s(cc, x, 0)
                    }
                    5 | 13 => {
                        let x = bit(b);
                        let cc = if r == 5 {
                            IntCC::Equal
                        } else {
                            IntCC::NotEqual
                        };
                        b.ins().icmp_imm_s(cc, x, 0)
                    }
                    _ => {
                        let cc = match r {
                            1 => IntCC::Equal,
                            2 => IntCC::SignedLessThan,
                            3 => IntCC::UnsignedLessThan,
                            9 => IntCC::NotEqual,
                            10 => IntCC::SignedGreaterThanOrEqual,
                            _ => IntCC::UnsignedGreaterThanOrEqual,
                        };
                        b.ins().icmp(cc, vs, vt)
                    }
                }
            }
            Cond::Bit(a, bit, set) => {
                let v = self.get(b, a);
                let x = b.ins().band_imm_s(v, 1i64 << bit);
                let cc = if set { IntCC::NotEqual } else { IntCC::Equal };
                b.ins().icmp_imm_s(cc, x, 0)
            }
            Cond::Bool(bit, set) => {
                let br = b.ins().load(types::I32, trusted(), self.cpu, OFF_BR);
                let x = b.ins().band_imm_s(br, 1i64 << bit);
                let cc = if set { IntCC::NotEqual } else { IntCC::Equal };
                b.ins().icmp_imm_s(cc, x, 0)
            }
        }
    }

    fn test(&self, b: &mut FunctionBuilder, v: Value, test: Test) -> Value {
        let cc = match test {
            Test::Eqz => IntCC::Equal,
            Test::Nez => IntCC::NotEqual,
            Test::Ltz => IntCC::SignedLessThan,
            Test::Gez => IntCC::SignedGreaterThanOrEqual,
        };
        b.ins().icmp_imm_s(cc, v, 0)
    }

    fn bin(&mut self, b: &mut FunctionBuilder, op: Bin, x: Value, y: Value) -> Value {
        match op {
            Bin::Add => {
                if let Some(&k) = self.consts.get(&y) {
                    return self.plus(b, x, k as i32);
                }
                if let Some(&k) = self.consts.get(&x) {
                    return self.plus(b, y, k as i32);
                }
                b.ins().iadd(x, y)
            }
            Bin::AddX(n) => {
                let x = b.ins().ishl_imm_s(x, n as i64);
                b.ins().iadd(x, y)
            }
            Bin::Sub => b.ins().isub(x, y),
            Bin::SubX(n) => {
                let x = b.ins().ishl_imm_s(x, n as i64);
                b.ins().isub(x, y)
            }
            Bin::And => b.ins().band(x, y),
            // MOV is OR with itself.
            Bin::Or if x == y => x,
            Bin::Or => b.ins().bor(x, y),
            Bin::Xor => b.ins().bxor(x, y),
            Bin::Mull => b.ins().imul(x, y),
            Bin::Muluh => b.ins().umulhi(x, y),
            Bin::Mulsh => b.ins().smulhi(x, y),
            Bin::Mul16u => {
                let x = b.ins().band_imm_s(x, 0xFFFF);
                let y = b.ins().band_imm_s(y, 0xFFFF);
                b.ins().imul(x, y)
            }
            Bin::Mul16s => {
                let x = b.ins().ireduce(types::I16, x);
                let x = b.ins().sextend(types::I32, x);
                let y = b.ins().ireduce(types::I16, y);
                let y = b.ins().sextend(types::I32, y);
                b.ins().imul(x, y)
            }
            Bin::Min => b.ins().smin(x, y),
            Bin::Max => b.ins().smax(x, y),
            Bin::Minu => b.ins().umin(x, y),
            Bin::Maxu => b.ins().umax(x, y),
            Bin::Salt => {
                let c = b.ins().icmp(IntCC::SignedLessThan, x, y);
                b.ins().uextend(types::I32, c)
            }
            Bin::Saltu => {
                let c = b.ins().icmp(IntCC::UnsignedLessThan, x, y);
                b.ins().uextend(types::I32, c)
            }
            Bin::Src => {
                let hi = b.ins().uextend(types::I64, x);
                let hi = b.ins().ishl_imm_s(hi, 32);
                let lo = b.ins().uextend(types::I64, y);
                let cat = b.ins().bor(hi, lo);
                let sa = self.sar(b);
                let v = b.ins().ushr(cat, sa);
                b.ins().ireduce(types::I32, v)
            }
        }
    }

    fn un(&mut self, b: &mut FunctionBuilder, op: Un, x: Value) -> Value {
        match op {
            Un::Neg => b.ins().ineg(x),
            Un::Abs => b.ins().iabs(x),
            Un::Nsa => {
                let neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0);
                let inv = b.ins().bnot(x);
                let v = b.ins().select(neg, inv, x);
                let clz = b.ins().clz(v);
                let zero = b.ins().icmp_imm_s(IntCC::Equal, v, 0);
                let k31 = b.ins().iconst(types::I32, 31);
                b.ins().select(zero, k31, clz)
            }
            Un::Nsau => b.ins().clz(x),
            Un::Sext(bits) => {
                let shift = 32 - bits as i64;
                let v = b.ins().ishl_imm_s(x, shift);
                b.ins().sshr_imm_s(v, shift)
            }
            Un::Clamps(bits) => {
                let hi = b.ins().iconst(types::I32, (1i64 << bits) - 1);
                let lo = b.ins().iconst(types::I32, (-(1i64 << bits)) as u32 as i64);
                let v = b.ins().smin(x, hi);
                b.ins().smax(v, lo)
            }
            Un::Sll => match self.st.sar {
                SarState::Left(sa) => b.ins().ishl(x, sa),
                SarState::Const(k @ 1..=32) => b.ins().ishl_imm_u(x, 32 - k as i64),
                _ => {
                    let v = b.ins().uextend(types::I64, x);
                    let v = b.ins().ishl_imm_s(v, 32);
                    let sa = self.sar(b);
                    let v = b.ins().ushr(v, sa);
                    b.ins().ireduce(types::I32, v)
                }
            },
            Un::Srl => match self.st.sar {
                SarState::Right(sa) => b.ins().ushr(x, sa),
                SarState::Const(k @ 0..=31) => b.ins().ushr_imm_u(x, k as i64),
                _ => {
                    let v = b.ins().uextend(types::I64, x);
                    let sa = self.sar(b);
                    let v = b.ins().ushr(v, sa);
                    b.ins().ireduce(types::I32, v)
                }
            },
            Un::Sra => match self.st.sar {
                SarState::Right(sa) => b.ins().sshr(x, sa),
                SarState::Const(k @ 0..=31) => b.ins().sshr_imm_u(x, k as i64),
                _ => {
                    let v = b.ins().sextend(types::I64, x);
                    let sa = self.sar(b);
                    let v = b.ins().sshr(v, sa);
                    b.ins().ireduce(types::I32, v)
                }
            },
        }
    }

    /// The link register's value after a call of size `n` returning to
    /// `next`.
    fn link_value(n: u8, next: u32) -> u32 {
        if n == 0 {
            next
        } else {
            ((n as u32) << 30) | (next & 0x3FFF_FFFF)
        }
    }

    fn insn(&mut self, b: &mut FunctionBuilder, i: usize) {
        self.at = i;
        let insn = self.insns[i];
        let last = i + 1 == self.insns.len();
        let entry = matches!(insn.op, Op::Entry(..));
        let need = match insn.op {
            Op::Entry(s, _) => {
                if self.st.callinc != Some(insn.size) {
                    self.guard_callinc(b, i);
                }
                (insn.size).max(s >> 2)
            }
            _ => insn.need,
        };
        self.check_window(b, i, need as i32, entry);
        self.check_unchecked(b, i);

        match insn.op {
            Op::Nop => {}
            Op::Bin(op, d, x, y) => {
                let x = self.get(b, x);
                let y = self.get(b, y);
                let v = self.bin(b, op, x, y);
                self.set(b, d, v);
            }
            Op::Un(op, d, x) => {
                let x = self.get(b, x);
                let v = self.un(b, op, x);
                self.set(b, d, v);
            }
            Op::Div(op, d, x, y) => {
                let x = self.get(b, x);
                let y = self.get(b, y);
                let zero = b.ins().icmp_imm_s(IntCC::Equal, y, 0);
                self.exit_if(b, zero, |e, b| e.exit_before(b, i, LEAVE_SLOW));
                let v = match op {
                    Div::Quou => b.ins().udiv(x, y),
                    Div::Remu => b.ins().urem(x, y),
                    Div::Quos | Div::Rems => {
                        // i32::MIN / -1 wraps (and its remainder is 0)
                        // rather than trapping.
                        let min = b.ins().icmp_imm_s(IntCC::Equal, x, i32::MIN as i64);
                        let neg1 = b.ins().icmp_imm_s(IntCC::Equal, y, -1);
                        let ovf = b.ins().band(min, neg1);
                        let one = b.ins().iconst(types::I32, 1);
                        let y = b.ins().select(ovf, one, y);
                        if op == Div::Quos {
                            b.ins().sdiv(x, y)
                        } else {
                            b.ins().srem(x, y)
                        }
                    }
                };
                self.set(b, d, v);
            }
            Op::AddImm(d, x, imm) => {
                let x = self.get(b, x);
                let v = self.plus(b, x, imm as i32);
                self.set(b, d, v);
            }
            Op::Const(d, v) => {
                let v = self.k32(b, v);
                self.set(b, d, v);
            }
            Op::Slli(d, x, sa) => {
                let x = self.get(b, x);
                let v = b.ins().ishl_imm_s(x, sa as i64);
                self.set(b, d, v);
            }
            Op::Srli(d, x, sa) => {
                let x = self.get(b, x);
                let v = b.ins().ushr_imm_s(x, sa as i64);
                self.set(b, d, v);
            }
            Op::Srai(d, x, sa) => {
                let x = self.get(b, x);
                let v = b.ins().sshr_imm_s(x, sa as i64);
                self.set(b, d, v);
            }
            Op::Extui(d, x, shift, mask) => {
                let mut v = self.get(b, x);
                if shift > 0 {
                    v = b.ins().ushr_imm_s(v, shift as i64);
                }
                if mask.leading_zeros() > shift as u32 {
                    v = b.ins().band_imm_s(v, mask as i64);
                }
                self.set(b, d, v);
            }
            Op::SetSar(op, x) => {
                let x = self.get(b, x);
                let sar = match op {
                    Sar::Ssr => SarState::Right(x),
                    Sar::Ssl => SarState::Left(x),
                    Sar::Ssa8l | Sar::Ssa8b => {
                        let v = b.ins().ishl_imm_s(x, 3);
                        let v = b.ins().band_imm_s(v, 24);
                        if op == Sar::Ssa8l {
                            SarState::Right(v)
                        } else {
                            SarState::Left(v)
                        }
                    }
                };
                self.set_sar(sar);
            }
            Op::SetSarImm(v) => self.set_sar(SarState::Const(v)),
            Op::MovIf(d, x, t, test) => {
                let tv = self.get(b, t);
                let c = self.test(b, tv, test);
                let x = self.get(b, x);
                let old = self.get(b, d);
                let v = b.ins().select(c, x, old);
                self.set(b, d, v);
            }
            Op::MovIfBool(d, x, bit, set) => {
                let c = self.cond(b, Cond::Bool(bit, set));
                let x = self.get(b, x);
                let old = self.get(b, d);
                let v = b.ins().select(c, x, old);
                self.set(b, d, v);
            }
            _ if self.direct(i) => self.device(b, i),
            Op::Load(d, ..) if insn.reach == Reach::Device => self.helper(b, i, Some(Some(d))),
            Op::Store(..) if insn.reach == Reach::Device => self.helper(b, i, Some(None)),
            Op::S32c1i(d, ..) if insn.reach == Reach::Device => {
                self.helper(b, i, Some(Some(d)));
            }
            Op::Load(d, base, off, size, signed) => {
                let base = self.get(b, base);
                let v = self.load(b, i, base, off, size, signed);
                self.set(b, d, v);
            }
            // Only what could not be read when compiling is still a load.
            Op::LoadLit(d, _) => self.helper(b, i, Some(Some(d))),
            Op::Store(v, base, off, size) => {
                let base = self.get(b, base);
                let v = self.get(b, v);
                self.store(b, i, base, off, v, size);
            }
            Op::S32c1i(v, base, off) => self.s32c1i(b, i, v, base, off),

            Op::Rsr(d, src) => {
                let v = self.rsr(b, i, src);
                self.set(b, d, v);
            }
            Op::Rsil(d, level) => {
                let old = self.ps(b);
                self.set(b, d, old);
                self.st.ps.intlevel = Some(level & 0xF);
                self.st.ps.dirty |= PsState::ALL;
                self.irq_check(b, i);
            }
            Op::Wsr(s, SrTarget::Field(off, bits)) => {
                let mut v = self.get(b, s);
                if bits != u32::MAX {
                    v = b.ins().band_imm_u(v, bits as i64);
                }
                b.ins().store(trusted(), v, self.cpu, off as i32);
                if off as i32 == OFF_SCOMPARE1 {
                    self.st.scompare1 = Some(v);
                }
            }
            Op::Wsr(s, SrTarget::Ps) => self.wsr_ps(b, i, s),
            Op::Wsr(s, SrTarget::Sar) => {
                let v = self.get(b, s);
                let v = b.ins().band_imm_u(v, 63);
                self.set_sar(SarState::Value(v));
            }
            Op::Wsr(s, SrTarget::Loop(off)) => {
                let active = b.ins().load(types::I32, trusted(), self.cpu, OFF_LCOUNT);
                self.exit_if(b, active, |e, b| e.exit_before(b, i, LEAVE_SLOW));
                let v = self.get(b, s);
                b.ins().store(trusted(), v, self.cpu, off as i32);
                self.st.lend = None;
                self.st.lbeg = None;
            }
            Op::Wsr(s, SrTarget::Lcount) => {
                let v = self.get(b, s);
                self.exit_if(b, v, |e, b| e.exit_before(b, i, LEAVE_SLOW));
                b.ins().store(trusted(), v, self.cpu, OFF_LCOUNT);
            }
            Op::Rotw(n) => self.rotw(b, i, n),

            // ----- Transfers -----
            Op::Branch(c, _) => {
                let known = self.known(c);
                if last && let Some(taken) = known {
                    self.exit_link(b, i, taken);
                    return;
                }
                if known == Some(insn.into.is_some()) {
                    return;
                }
                let taken = self.cond(b, c);
                if last {
                    let side = b.create_block();
                    let fall = b.create_block();
                    b.ins().brif(taken, side, &[], fall, &[]);

                    b.switch_to_block(side);
                    self.apart(|e| e.exit_link(b, i, true));
                    b.switch_to_block(fall);
                    self.exit_link(b, i, false);
                } else if insn.into.is_some() {
                    // On through the branch: not taken, a side exit.
                    let side = b.create_block();
                    let on = b.create_block();
                    b.set_cold_block(side);
                    b.ins().brif(taken, on, &[], side, &[]);

                    b.switch_to_block(side);
                    self.apart(|e| e.exit_link(b, i, false));
                    b.switch_to_block(on);
                } else {
                    self.exit_if(b, taken, |e, b| e.exit_link(b, i, true));
                }
                return;
            }
            Op::Jump(_) => {
                if last {
                    self.exit_link(b, i, true);
                }
            }
            Op::JumpReg(s) => {
                let pc = self.get(b, s);
                self.go_to(b, i, pc);
            }
            Op::Call(n, _) => {
                if n > 0 {
                    self.set_callinc(n);
                }
                let link = self.k32(b, Self::link_value(n, insn.fall()));
                self.set(b, n * 4, link);
                if last {
                    self.exit_link(b, i, true);
                }
            }
            Op::CallReg(n, s) => {
                let pc = self.get(b, s);
                if n > 0 {
                    self.set_callinc(n);
                }
                let link = self.k32(b, Self::link_value(n, insn.fall()));
                self.set(b, n * 4, link);
                self.go_to(b, i, pc);
            }
            Op::Retw => {
                self.guard_live(b, i);
                self.retw(b, i);
            }
            Op::Rfe => self.rfe(b, i),
            Op::Loop(s, skip, end) => {
                self.start_loop(b, i, s, skip, end);
                return;
            }
            Op::Entry(s, frame) => self.entry(b, i, s, frame),
            Op::Native(stub) => self.native(b, i, stub),
            Op::Helper(_) => self.helper(b, i, None),
        }

        if let Some(lbeg) = insn.lbeg {
            self.end_loop(b, i, lbeg);
            return;
        }
        if last && !insn.op.ends_block() && !self.insns[i].calls_out() {
            self.exit_link(b, i, false);
        }
    }

    /// A loop instruction, which goes on to its loop or skips it.
    fn start_loop(&mut self, b: &mut FunctionBuilder, i: usize, s: u8, skip: Skip, end: u32) {
        let t = trusted();
        let insn = self.insns[i];
        let count = self.get(b, s);
        let skips = match skip {
            Skip::Never => b.ins().iconst(types::I8, 0),
            Skip::Zero => b.ins().icmp_imm_s(IntCC::Equal, count, 0),
            Skip::NotPositive => b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, count, 0),
        };
        let lend = b.ins().iconst(types::I32, end as i64);
        let lbeg = b.ins().iconst(types::I32, insn.fall() as i64);
        b.ins().store(t, lend, self.cpu, OFF_LEND);
        b.ins().store(t, lbeg, self.cpu, OFF_LBEG);
        self.st.lend = Some(end);
        self.st.lbeg = Some(insn.fall());

        let begin = |e: &mut Self, b: &mut FunctionBuilder| {
            let left = b.ins().iadd_imm_s(count, -1);
            b.ins().store(t, left, e.cpu, OFF_LCOUNT);
            let past = b.ins().iadd_imm_s(e.ccount0, -1);
            b.ins().store(t, past, e.cpu, CTX_LIMIT);
        };
        if insn.into.is_some() {
            let runs = b.ins().icmp_imm_u(IntCC::Equal, skips, 0);
            self.exit_if(b, runs, |e, b| {
                begin(e, b);
                e.exit_link(b, i, false);
            });
            return;
        }
        if skip != Skip::Never {
            self.exit_if(b, skips, |e, b| e.exit_link(b, i, true));
        }
        begin(self, b);
        if i + 1 == self.insns.len() {
            self.exit_link(b, i, false);
        }
    }

    /// After instruction `i`, where a loop that begins at `lbeg` ends if one
    /// is active: back round it, or on.
    fn end_loop(&mut self, b: &mut FunctionBuilder, i: usize, lbeg: u32) {
        let t = trusted();
        let insn = self.insns[i];
        let lcount = b.ins().load(types::I32, t, self.cpu, OFF_LCOUNT);
        let mut active = b.ins().icmp_imm_u(IntCC::NotEqual, lcount, 0);
        if self.st.lend != Some(insn.fall()) {
            let lend = b.ins().load(types::I32, t, self.cpu, OFF_LEND);
            let here = b.ins().icmp_imm_u(IntCC::Equal, lend, insn.fall() as i64);
            active = b.ins().band(active, here);
        }

        let back = |e: &mut Self, b: &mut FunctionBuilder| {
            let left = b.ins().iadd_imm_s(lcount, -1);
            b.ins().store(t, left, e.cpu, OFF_LCOUNT);
            if e.st.lbeg != Some(lbeg) {
                let at = b.ins().load(types::I32, t, e.cpu, OFF_LBEG);
                let other = b.ins().icmp_imm_u(IntCC::NotEqual, at, lbeg as i64);
                e.exit_if(b, other, |e, b| e.exit_dynamic(b, i, at));
            }
            e.st.lend = Some(insn.fall());
            e.st.lbeg = Some(lbeg);
        };
        if insn.into.is_some() {
            let done = b.ins().icmp_imm_u(IntCC::Equal, active, 0);
            self.exit_if(b, done, |e, b| e.exit_link(b, i, false));
            back(self, b);
            return;
        }
        if i + 1 < self.insns.len() {
            self.exit_if(b, active, |e, b| {
                back(e, b);
                e.exit_link(b, i, true);
            });
            return;
        }
        let again = b.create_block();
        let on = b.create_block();
        b.ins().brif(active, again, &[], on, &[]);
        b.switch_to_block(again);
        self.apart(|e| {
            back(e, b);
            e.exit_link(b, i, true);
        });
        b.switch_to_block(on);
        self.exit_link(b, i, false);
    }

    /// ROTW, where windows are checked: the interpreter's elsewhere.
    fn rotw(&mut self, b: &mut FunctionBuilder, i: usize, n: i32) {
        let dist = self.dist(b);
        let unchecked = b.ins().icmp_imm_s(
            IntCC::SignedGreaterThan,
            dist,
            2 * window::FARTHEST as i64 + 1,
        );
        self.exit_if(b, unchecked, |e, b| e.exit_before(b, i, LEAVE_SLOW));

        self.st.w += n;
        self.flush_all(b);
        let regs = self.regs(b);
        let f = window::rotated as *const () as i64;
        let f = b.ins().iconst(self.ptr, f);
        let call = b
            .ins()
            .call_indirect(self.sigs.rotated, f, &[self.cpu, regs]);
        let dist = b.inst_results(call)[0];
        self.new_distance(b, dist, |e, b| e.exit_before(b, i + 1, 0));

        // [`window::rotated`] knows of no other distance.
        self.st.vectored = true;
        self.st.checked = true;
    }

    /// Take `dist` for how far the next live window is, unless it is
    /// [`window::NOWHERE`]: then `exit`.
    fn new_distance(
        &mut self,
        b: &mut FunctionBuilder,
        dist: Value,
        exit: impl FnOnce(&mut Self, &mut FunctionBuilder),
    ) {
        let nowhere = b
            .ins()
            .icmp_imm_s(IntCC::Equal, dist, window::NOWHERE as i64);
        self.exit_if(b, nowhere, exit);
        self.st.dist = b.ins().iadd_imm_s(dist, self.st.w as i64);
        self.st.reach = i32::MIN;
        self.st.vectored = false;
        self.st.checked = false;
    }

    /// Look afresh how far the next live window is, after a change to PS.
    /// `exit` leaves, for where only the interpreter can go on.
    fn look_ahead(
        &mut self,
        b: &mut FunctionBuilder,
        exit: impl FnOnce(&mut Self, &mut FunctionBuilder),
    ) {
        self.flush_all(b);
        let f = b
            .ins()
            .iconst(self.ptr, window::distance as *const () as i64);
        let args = [self.cpu];
        let call = b.ins().call_indirect(self.sigs.distance, f, &args);
        let dist = b.inst_results(call)[0];
        self.new_distance(b, dist, exit);
        self.st.live |= window_bit(self.st.w);
    }

    /// RFE: PS.EXCM off, an interrupt check, and on to EPC1.
    fn rfe(&mut self, b: &mut FunctionBuilder, i: usize) {
        let ps = self.ps(b);
        let ps = b.ins().band_imm_u(ps, !ps::EXCM as i64);
        self.st.ps = PsState {
            base: Some(ps),
            dirty: PsState::ALL,
            ..PsState::default()
        };
        let pc = b.ins().load(types::I32, trusted(), self.cpu, OFF_EPC1);
        self.irq_check_to(b, i, pc);
        self.look_ahead(b, |e, b| e.exit_to(b, i, pc));
        self.exit_dynamic(b, i, pc);
    }

    /// [`Self::irq_check`] after instruction `i`, a transfer to `pc`.
    fn irq_check_to(&mut self, b: &mut FunctionBuilder, i: usize, pc: Value) {
        self.exit_if_due(b, |e, b| {
            let yes = b.ins().iconst(types::I8, 1);
            b.ins().store(trusted(), yes, e.cpu, OFF_IRQ_CHECK);
            e.exit_to(b, i, pc);
        });
    }

    /// Transfer to `pc`: on through the trace if that is where it went, else
    /// (or at its end) through the dynamic link table.
    fn go_to(&mut self, b: &mut FunctionBuilder, i: usize, pc: Value) {
        let Some(into) = self.insns[i].into else {
            self.exit_dynamic(b, i, pc);
            return;
        };
        if self.consts.get(&pc) == Some(&into) {
            return;
        }
        let other = b.ins().icmp_imm_u(IntCC::NotEqual, pc, into as i64);
        self.exit_if(b, other, |e, b| e.exit_dynamic(b, i, pc));
    }

    fn rsr(&mut self, b: &mut FunctionBuilder, i: usize, src: SrSource) -> Value {
        match src {
            SrSource::Ccount => self.ccount(b, i),
            SrSource::Field(off) => match off as i32 {
                OFF_PS => self.ps(b),
                off => {
                    if matches!(off, OFF_SAR | OFF_WINDOWBASE | OFF_WINDOWSTART) {
                        self.flush_all(b);
                    }
                    b.ins().load(types::I32, trusted(), self.cpu, off)
                }
            },
        }
    }

    /// WSR.PS. The interpreter asks for an interrupt check. A write that
    /// changed whether windows are checked when recorded has the trace look
    /// again; any other that does leaves it, for Rust to.
    fn wsr_ps(&mut self, b: &mut FunctionBuilder, i: usize, s: u8) {
        let new = self.get(b, s);
        if self.insns[i].size == 1 {
            self.st.ps = PsState {
                base: Some(new),
                dirty: PsState::ALL,
                ..PsState::default()
            };
            self.st.callinc = None;
            self.irq_check(b, i);
            self.look_ahead(b, |e, b| e.exit_before(b, i + 1, 0));
            self.ps_values.clear();
            self.ps_values.insert(new);
            return;
        }
        if !self.ps_values.contains(&new) {
            let old = self.ps(b);
            let changed = b.ins().bxor(old, new);
            let changed = b.ins().band_imm_u(changed, PS_CHECKED as i64);
            self.exit_if(b, changed, |e, b| {
                e.st.ps = PsState {
                    base: Some(new),
                    dirty: PsState::ALL,
                    ..PsState::default()
                };
                e.exit_for_irq(b, i);
            });
            self.ps_values.insert(new);
        }
        self.st.ps = PsState {
            base: Some(new),
            dirty: PsState::ALL,
            ..PsState::default()
        };
        self.st.callinc = None;
        self.irq_check(b, i);
    }

    /// Leave before instruction `i` unless PS.CALLINC is as it was when
    /// recorded.
    fn guard_callinc(&mut self, b: &mut FunctionBuilder, i: usize) {
        let size = self.insns[i].size;
        let known = self.st.ps;
        if matches!(self.insns[i].op, Op::Entry(..)) && known.base.is_none() && known.dirty == 0 {
            // Where windows are not checked it leaves in any case. A call
            // stored this byte alone just before.
            let field = b.ins().load(types::I8, trusted(), self.cpu, OFF_PS_CALLINC);
            let other = b
                .ins()
                .icmp_imm_u(IntCC::NotEqual, field, callinc_byte(size));
            self.exit_if(b, other, |e, b| e.exit_before(b, i, LEAVE_SLOW));
            self.st.callinc = Some(size);
            return;
        }

        let ps = self.ps(b);
        let field = b.ins().band_imm_u(ps, 3 << ps::CALLINC_SHIFT);
        let other = b
            .ins()
            .icmp_imm_u(IntCC::NotEqual, field, (size as i64) << ps::CALLINC_SHIFT);
        self.exit_if(b, other, |e, b| e.exit_before(b, i, LEAVE_SLOW));
        self.st.callinc = Some(size);
    }

    /// ENTRY where windows are checked, overflows vectored and no window in
    /// its reach live ([`Self::check_window`]): the callee's SP, the
    /// rotation, WINDOWSTART, the call size and PS.OWB.
    fn entry(&mut self, b: &mut FunctionBuilder, i: usize, s: u8, frame: u32) {
        let n = self.insns[i].size as i32;
        let sp = self.get(b, s);
        let sp = self.plus(b, sp, -(frame as i32));
        self.st.ps.owb = Some(self.st.w);
        self.st.ps.dirty |= PsState::OWB;
        self.st.w += n;
        self.set(b, s & 3, sp);

        let bit = window_bit(self.st.w);
        self.st.live |= bit;
        self.st.ws_set |= bit;
        self.st.ws_clear &= !bit;
        let size = b.ins().iconst(types::I8, n as i64);
        let off = CALLSIZE as i32 + self.st.w * ROW as i32;
        b.ins().store(trusted(), size, self.regs, off);
    }

    /// RETW. With a0 the link the trace's own call left, everything is
    /// known; else a0 is checked against the one recorded, and the caller's
    /// window must be live with none between. What does not fit, and a RETW
    /// at the trace's end, goes by the stub.
    fn retw(&mut self, b: &mut FunctionBuilder, i: usize) {
        let insn = self.insns[i];
        let Some(into) = insn.into else {
            self.exit_retw(b, i);
            return;
        };
        let a0 = self.get(b, 0);
        let want = ((insn.size as u32) << 30) | (into & 0x3FFF_FFFF);
        if self.consts.get(&a0) != Some(&want) {
            let other = b.ins().icmp_imm_u(IntCC::NotEqual, a0, want as i64);
            self.exit_if(b, other, |e, b| e.return_elsewhere(b, i, a0));
        }
        self.unwind(b, i);
    }

    /// RETW at `i` to a caller other than the one recorded, by the same call
    /// size if possible: all but where to is then known.
    fn return_elsewhere(&mut self, b: &mut FunctionBuilder, i: usize, a0: Value) {
        let insn = self.insns[i];
        let size = b.ins().ushr_imm_u(a0, 30);
        let other = b.ins().icmp_imm_u(IntCC::NotEqual, size, insn.size as i64);
        self.exit_if(b, other, |e, b| e.exit_retw(b, i));
        self.unwind(b, i);
        let pc = b.ins().band_imm_u(a0, 0x3FFF_FFFF);
        let pc = b.ins().bor_imm_u(pc, (insn.fall() & 0xC000_0000) as i64);
        self.exit_dynamic(b, i, pc);
    }

    /// Return to the caller's window, for the RETW at `i`: it must be live
    /// with none between, or the stub sees to it.
    fn unwind(&mut self, b: &mut FunctionBuilder, i: usize) {
        if !self.st.checked {
            // Returning turns the ring only where windows are checked.
            let unchecked = b.ins().icmp_imm_s(
                IntCC::SignedGreaterThan,
                self.st.dist,
                2 * window::FARTHEST as i64 + 1,
            );
            self.exit_if(b, unchecked, |e, b| e.exit_retw(b, i));
            self.st.checked = true;
        }

        let from = self.st.w;
        let to = from - self.insns[i].size as i32;
        let bit = window_bit(to);
        if self.st.live & bit == 0 {
            let between = (to..from).map(window_bit).fold(0, |m, bit| m | bit);
            let ws = self.windowstart(b);
            let wb0 = self.window(b, 0);
            let around = windows_from(b, ws, wb0);
            // One returned from in the trace is not live, if the returns have
            // come right round to it.
            let around = b
                .ins()
                .band_imm_u(around, (between & !self.st.ws_clear) as i64);
            let other = b.ins().icmp_imm_u(IntCC::NotEqual, around, bit as i64);
            self.exit_if(b, other, |e, b| e.exit_retw(b, i));
            self.st.live |= bit;
            self.st.ws_had |= bit;
        }

        let mine = window_bit(from);
        self.st.live &= !mine;
        self.st.ws_set &= !mine;
        self.st.ws_clear |= mine & self.st.ws_had;
        self.st.w = to;
    }

    /// A hook as its dispatch runs it, then on to the caller: arguments and
    /// the result in the registers PS.CALLINC places, the return address
    /// from there too (as the hook's `ret`).
    fn native(&mut self, b: &mut FunctionBuilder, i: usize, stub: NativeStub) {
        let size = self.insns[i].size;
        if self.st.callinc != Some(size) {
            self.guard_callinc(b, i);
        }
        let first = size * 4;
        match stub {
            NativeStub::SetIntlevel => {
                let old = self.ps(b);
                let level = self.get(b, first + 2);
                self.set(b, first + 2, old);
                let level = b.ins().band_imm_u(level, 0xF);
                // The return clears PS.CALLINC.
                let clear = ps::INTLEVEL_MASK | 3 << ps::CALLINC_SHIFT;
                let new = b.ins().band_imm_u(old, !clear as i64);
                let new = b.ins().bor(new, level);
                self.ps_values.insert(new);
                self.st.ps = PsState {
                    base: Some(new),
                    dirty: PsState::ALL,
                    ..PsState::default()
                };
                self.st.callinc = Some(0);
            }
        }

        // Its return goes first: the interrupt check is after it.
        let link = self.get(b, first);
        let to = match self.consts.get(&link) {
            Some(&k) => self.k32(b, (k & 0x3FFF_FFFF) | 0x4000_0000),
            None => {
                let to = b.ins().band_imm_u(link, 0x3FFF_FFFF);
                b.ins().bor_imm_u(to, 0x4000_0000)
            }
        };
        self.irq_check_to(b, i, to);
        self.go_to(b, i, to);
    }

    /// S32C1I: store `v` if the word equals SCOMPARE1; `v` gets the old word.
    /// A miss on a spinlock the other core holds is a handoff, which ends the
    /// chain, as it ends the interpreter's batch.
    fn s32c1i(&mut self, b: &mut FunctionBuilder, i: usize, v: u8, base: u8, off: u32) {
        let t = trusted();
        let base = self.get(b, base);
        let new = self.get(b, v);
        let (host, at) = self.host(b, i, base, off, 4, true);
        let old = b.ins().load(types::I32, guest(), host, at);
        let expect = match self.st.scompare1 {
            Some(v) => v,
            None => b.ins().load(types::I32, t, self.cpu, OFF_SCOMPARE1),
        };
        self.st.scompare1 = Some(expect);

        let hit = b.ins().icmp(IntCC::Equal, old, expect);
        let write = b.create_block();
        let miss = b.create_block();
        b.set_cold_block(miss);
        let join = b.create_block();
        b.ins().brif(hit, write, &[], miss, &[]);

        b.switch_to_block(write);
        b.ins().store(guest(), new, host, at);
        b.ins().jump(join, &[]);

        b.switch_to_block(miss);
        let free = b
            .ins()
            .icmp_imm_s(IntCC::Equal, expect, SPINLOCK_FREE as i64);
        let core = b.ins().load(types::I32, t, self.cpu, OFF_CORE_ID);
        let core = b.ins().band_imm_s(core, 1);
        let pro = b.ins().iconst(types::I32, SPINLOCK_OWNER[0] as i64);
        let app = b.ins().iconst(types::I32, SPINLOCK_OWNER[1] as i64);
        // The other core's owner word.
        let other = b.ins().select(core, pro, app);
        let held = b.ins().icmp(IntCC::Equal, old, other);
        let handoff = b.ins().band(free, held);
        let side = b.create_block();
        b.set_cold_block(side);
        b.ins().brif(handoff, side, &[], join, &[]);

        b.switch_to_block(side);
        self.apart(|e| {
            let yes = b.ins().iconst(types::I8, 1);
            b.ins().store(t, yes, e.cpu, OFF_CORE_HANDOFF);
            e.set(b, v, old);
            e.exit_before(b, i + 1, 0);
        });

        b.switch_to_block(join);
        self.set(b, v, old);
    }
}

/// The bit of the window at offset `w` in [`State::live`] and the like.
fn window_bit(w: i32) -> u16 {
    1 << (w & 15)
}

/// A guest memory access.
fn guest() -> MemFlagsData {
    MemFlagsData::new().with_notrap()
}
