//! Cranelift code generation for a decoded block.
//!
//! A block function runs its instructions and returns how many it executed,
//! k. Every one but the last is fully retired (CCOUNT included); the last is
//! left for the caller's `finish_dispatch`, as the interpreter would do after
//! executing it. At exit the CPU holds the PC after the last instruction,
//! PREV_PC, PC_WRITTEN and the registers it wrote. A memory access the fast
//! path cannot make ends the block before its instruction, for the
//! interpreter to run; if that is the first, the block returns 0 having
//! changed nothing.
//!
//! Chaining: an exit whose target is fixed has a [`Link`] slot. Once the JIT
//! has linked it, and if the next dispatch and the target block would run
//! exactly as the wrapper would run them, the exit retires its last
//! instruction itself, adds the block's count to [`Ctx::done`], and
//! tail-calls the target. The chain's last block returns as above.

use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlagsData, SigRef, Signature, Type, Value, types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_codegen::{Context, settings, settings::Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::JitConfig;
use super::decode::{
    Bin, Cond, Div, Insn, LinkExit, NEED_DYNAMIC, Op, Sar, SrSource, SrTarget, Test, Un, link_exits,
};
use super::helpers;
use super::memory::PackedMemory;
use crate::bus::Bus;
use crate::cpu::{Cpu, ps};
use crate::interp::NativeStub;
use crate::mem::CODE_LINE_SHIFT;

/// What generated code needs beyond the CPU: guest memory and the bus, and
/// the chain's bookkeeping.
#[repr(C)]
pub struct Ctx {
    /// For each guest page, the host address of its guest address 0, or -1
    /// if unmapped (`Memory::raw_views`).
    pub host_table: *const i64,
    /// Nonzero for a line of host addresses holding translated code,
    /// indexed by host address >> `CODE_LINE_SHIFT`.
    pub code_lines: *const u8,
    pub bus: *mut Bus,
    /// The core's device link has changes to apply (`CoreLink::dirty`).
    pub link_dirty: *const bool,
    /// An exit found its slot unlinked: the JIT may link it.
    pub miss: *mut Link,
    /// The JIT's table of dynamic links ([`DYN_LINKS`] for each PS.CALLINC
    /// an exit may set, then none).
    pub dyn_links: *mut Link,
    /// Instructions the chain's earlier blocks ran, all retired.
    pub done: u32,
    /// Instructions the whole chain may run (the batch's room).
    pub room: u32,
    /// CCOUNT when the chain began.
    pub ccount_base: u32,
    /// Instructions the chain may run before the batch ends or the next
    /// timer event: the room, or less.
    pub budget: u32,
    /// Nonzero when a zero-overhead loop is active or window accesses are
    /// checked: chaining then makes the full check ([`chain_ok`]).
    pub guard: u8,
    /// Nonzero when the window overflow vectors are in place
    /// (`vectors_ready` for WindowOverflow4), so ENTRY raises an overflow
    /// rather than spilling for itself. Only VECBASE or the memory map
    /// changes it: set on entry, and after a helper's instruction.
    pub vectors: u8,
    /// A block leaves before its instruction of this index, a multiple of
    /// [`CHECKPOINT`], so it ends before a nearby timer event or the end of
    /// the batch rather than not running at all. 0: no stop.
    pub stop: u32,
    /// Why the chain returned ([`ChainEnd`]), for the profile.
    pub why: u8,
    /// The wrapper's hooks, for [`helpers::trap`], which is monomorphised
    /// for their type and called through `trap`.
    pub hooks: *mut u8,
    pub trap: usize,
    /// When a dispatch observer is set: the state the chain's unreported
    /// instructions began from, and how many instructions are reported.
    /// A trap reports the chain so far before its own dispatches.
    pub before: *mut Option<Cpu>,
    pub seen: u32,
    /// Of `done`, the instructions window traps ran as dispatches, which
    /// counted their own cycles; and the traps.
    pub dispatched: u32,
    pub traps: u32,
}

/// Why a chain returned to the wrapper, as its last exit stores it in
/// [`Ctx::why`]. Counted only when profiling.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChainEnd {
    /// No exit stored a reason: a helper or an access stopped the block,
    /// or the block ran nothing.
    Other,
    /// A static exit with no link slot (a side exit, or one after a
    /// checkpoint, RSIL or WSR.PS).
    NoLink,
    /// A static exit whose slot is not linked yet.
    Unlinked,
    /// A static exit whose target does not fit in the budget.
    Budget,
    /// A static exit that the full check refused.
    Guard,
    /// A dynamic exit whose table entry is for another PC, or unlinked.
    DynMiss,
    /// A dynamic exit to a target the JIT will not link.
    DynNever,
    /// A dynamic exit whose target does not fit in the budget.
    DynBudget,
    /// A dynamic exit that the full check refused.
    DynGuard,
    /// A window trap that could not run in the chain (the wrapper runs it).
    TrapRefused,
    /// A window trap ran in the chain, which could not go on after it.
    Trap,
}

impl ChainEnd {
    pub const ALL: [ChainEnd; 11] = [
        ChainEnd::Other,
        ChainEnd::NoLink,
        ChainEnd::Unlinked,
        ChainEnd::Budget,
        ChainEnd::Guard,
        ChainEnd::DynMiss,
        ChainEnd::DynNever,
        ChainEnd::DynBudget,
        ChainEnd::DynGuard,
        ChainEnd::TrapRefused,
        ChainEnd::Trap,
    ];
}

/// Return `k`, having stored why the chain ends if profiling.
fn end_chain(b: &mut FunctionBuilder, profile: bool, cx: Value, k: Value, why: ChainEnd) {
    if profile {
        let v = b.ins().iconst(types::I8, why as i64);
        b.ins().store(MemFlagsData::trusted(), v, cx, CTX_WHY);
    }
    b.ins().return_(&[k]);
}

/// A block for a chain end of its own when profiling. Otherwise none: the
/// exit shares the plain leave, so the code is as without the profile.
fn end_block(b: &mut FunctionBuilder, profile: bool) -> Option<Block> {
    profile.then(|| b.create_block())
}

impl Ctx {
    /// Set the budget and guard for the state as it stands.
    pub fn refresh(&mut self, cpu: &Cpu) {
        let to_event = (cpu.next_timer_event as u64).saturating_sub(self.ccount_base as u64);
        self.budget = to_event.min(self.room as u64) as u32;
        let checked = cpu.window_hazard != 0 && ps::woe(cpu.ps) && !ps::excm(cpu.ps);
        self.guard = (cpu.lcount != 0 || checked) as u8;
    }
}

/// A link slot: where an exit goes next, and what the target needs to run
/// as the wrapper would run it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Link {
    /// The target's code, or 0 if unlinked.
    pub code: usize,
    /// The target's instruction count.
    pub len: u32,
    /// PCs after the target's inner instructions (all but its last): a
    /// zero-overhead loop ending there would cut it. Empty if lo > hi.
    pub lend_lo: u32,
    pub lend_hi: u32,
    /// Bit h: the whole target runs without a window-overflow fault at
    /// window hazard h.
    pub safe: u8,
    /// The JIT will not link it (a hook at the target).
    pub never: bool,
    /// Waiting for the target's code.
    pub queued: bool,
    /// The target's PC (a dynamic exit's link is for that PC only).
    pub pc: u32,
}

const LINK_CODE: i32 = offset_of!(Link, code) as i32;
const LINK_LEN: i32 = offset_of!(Link, len) as i32;
const LINK_NEVER: i32 = offset_of!(Link, never) as i32;
const LINK_PC: i32 = offset_of!(Link, pc) as i32;
const LINK_SAFE: i32 = offset_of!(Link, safe) as i32;
const LINK_LEND_LO: i32 = offset_of!(Link, lend_lo) as i32;
const LINK_LEND_HI: i32 = offset_of!(Link, lend_hi) as i32;

/// A translated block's code: `(cpu, ctx) -> instructions executed`, in the
/// tail-call convention, so entered through [`Enter`].
pub type BlockFn = *const u8;

/// Calls a block from Rust: `(block, cpu, ctx) -> instructions executed`.
pub type EnterFn = unsafe extern "C" fn(BlockFn, *mut Cpu, *mut Ctx) -> u32;

pub struct Compiler {
    module: JITModule,
    ctx: Context,
    fctx: FunctionBuilderContext,
    /// The platform's convention, for helpers.
    call_conv: CallConv,
    frontend: TargetFrontendConfig,
    ptr: Type,
    /// Print the IR of the block at this PC (`REFLEXE_JIT_DUMP`, in hex).
    dump: Option<u32>,
    /// Store why chains end, for `REFLEXE_JIT_PROFILE`.
    profile: bool,
    /// Blocks compiled, to name each uniquely.
    count: u64,
    /// This module's [`build_dyn_exit`] stub.
    dyn_exit: usize,
    /// This module's [`build_trap_exit`] stub.
    trap_exit: usize,
}

const OFF_AR: i32 = offset_of!(Cpu, ar) as i32;
const OFF_AR_WRAP: i32 = offset_of!(Cpu, ar_wrap) as i32;
const _: () = assert!(OFF_AR_WRAP == OFF_AR + 64 * 4, "ar_wrap must follow ar");
const OFF_PC: i32 = offset_of!(Cpu, pc) as i32;
const OFF_PREV_PC: i32 = offset_of!(Cpu, prev_pc) as i32;
const OFF_PC_WRITTEN: i32 = offset_of!(Cpu, pc_written) as i32;
const OFF_CCOUNT: i32 = offset_of!(Cpu, ccount) as i32;
const OFF_WINDOWBASE: i32 = offset_of!(Cpu, windowbase) as i32;
const OFF_PS: i32 = offset_of!(Cpu, ps) as i32;
const OFF_SAR: i32 = offset_of!(Cpu, sar) as i32;
const OFF_BR: i32 = offset_of!(Cpu, br) as i32;
const OFF_INTERRUPT: i32 = offset_of!(Cpu, interrupt) as i32;
const OFF_INTENABLE: i32 = offset_of!(Cpu, intenable) as i32;
const OFF_IRQ_CHECK: i32 = offset_of!(Cpu, irq_check) as i32;
const OFF_SCOMPARE1: i32 = offset_of!(Cpu, scompare1) as i32;
const OFF_CORE_ID: i32 = offset_of!(Cpu, core_id) as i32;
const OFF_CORE_HANDOFF: i32 = offset_of!(Cpu, core_handoff) as i32;
const OFF_WINDOWSTART: i32 = offset_of!(Cpu, windowstart) as i32;
const OFF_WINDOW_HAZARD: i32 = offset_of!(Cpu, window_hazard) as i32;
const OFF_LCOUNT: i32 = offset_of!(Cpu, lcount) as i32;
const OFF_LEND: i32 = offset_of!(Cpu, lend) as i32;
const OFF_REAL_WINDOW_VECTORS: i32 = offset_of!(Cpu, real_window_vectors) as i32;
const OFF_WINDOW_CALLSIZE: i32 = offset_of!(Cpu, window_callsize) as i32;
const OFF_SEED_ENTRY_LINK: i32 = offset_of!(Cpu, seed_entry_link) as i32;

/// ESP-IDF's free spinlock word, and each core's owner word (its PRID), as
/// S32C1I's handoff check in the interpreter knows them.
const SPINLOCK_FREE: u32 = 0xB33F_FFFF;
const SPINLOCK_OWNER: [u32; 2] = [crate::cpu::PRID_PRO, crate::cpu::PRID_APP];

const CTX_HOST_TABLE: i32 = offset_of!(Ctx, host_table) as i32;
const CTX_CODE_LINES: i32 = offset_of!(Ctx, code_lines) as i32;
const CTX_MISS: i32 = offset_of!(Ctx, miss) as i32;
const CTX_DYN_LINKS: i32 = offset_of!(Ctx, dyn_links) as i32;
const CTX_LINK_DIRTY: i32 = offset_of!(Ctx, link_dirty) as i32;

/// Entries in each part of the dynamic link table: exits to a PC from a
/// register (JX, CALLX, RET, RETW) find their target's link there, by PC,
/// in the part for the PS.CALLINC they set (CALLX4/8/12) or none (part 0).
/// Each part is set-associative: a target's link may be in either of the
/// [`DYN_WAYS`] entries of its set, so two hot targets that share a set do
/// not keep evicting each other.
pub const DYN_LINKS: usize = 2048;
pub const DYN_WAYS: usize = 2;

/// The first entry of target `pc`'s set in its part of the dynamic link
/// table, as generated code finds it.
#[cfg(test)]
pub fn dyn_set(pc: u32) -> usize {
    ((pc >> 1) ^ (pc >> 12)) as usize & (DYN_LINKS - DYN_WAYS)
}
const CTX_DONE: i32 = offset_of!(Ctx, done) as i32;
const CTX_BUDGET: i32 = offset_of!(Ctx, budget) as i32;
const CTX_GUARD: i32 = offset_of!(Ctx, guard) as i32;
const CTX_STOP: i32 = offset_of!(Ctx, stop) as i32;
const CTX_VECTORS: i32 = offset_of!(Ctx, vectors) as i32;
const CTX_WHY: i32 = offset_of!(Ctx, why) as i32;
const CTX_TRAP: i32 = offset_of!(Ctx, trap) as i32;

/// Blocks may stop before every this many instructions ([`Ctx::stop`]).
pub const CHECKPOINT: usize = 8;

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

/// A block's signature: `(cpu, ctx) -> u32`, tail-callable.
fn block_signature(ptr: Type) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.extend([AbiParam::new(ptr), AbiParam::new(ptr)]);
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

/// The dynamic exit stub's signature: `(cpu, ctx, k, pc, prev_pc, part)
/// -> u32`, tail-callable, and tail-calling blocks.
fn dyn_exit_signature(ptr: Type) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params
        .extend([ptr, ptr, types::I32, types::I32, types::I32, ptr].map(AbiParam::new));
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

/// The rest of every exit to a PC from a register, shared by the blocks of
/// a module so that one copy of it stays in the instruction cache. A block
/// stores its registers and CCOUNT (k instructions run, the last not yet
/// retired), then tail-calls it with the target PC, PREV_PC and the part of
/// the table of dynamic links for the PS.CALLINC it set. It stores the PC,
/// then goes on to the target's block if its link in the table is for that
/// PC and it may run next; otherwise it returns k.
fn build_dyn_exit(module: &mut JITModule, profile: bool) -> Result<usize, String> {
    let ptr = module.isa().pointer_type();
    let sig = dyn_exit_signature(ptr);
    let mut ctx = module.make_context();
    ctx.func.signature = sig.clone();
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
    let block_sig = b.import_signature(block_signature(ptr));
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let p = b.block_params(entry).to_vec();
    let (cpu, cx, k, pc, prev_pc, part) = (p[0], p[1], p[2], p[3], p[4], p[5]);

    let t = MemFlagsData::trusted();
    b.ins().store(t, pc, cpu, OFF_PC);
    let yes = b.ins().iconst(types::I8, 1);
    b.ins().store(t, yes, cpu, OFF_PC_WRITTEN);
    b.ins().store(t, prev_pc, cpu, OFF_PREV_PC);

    // The cheap refusals here. A set with no link for the PC, or one not
    // linked yet, is a miss for the JIT to relink; one it will not link
    // leaves.
    let leave = b.create_block();
    let own_over = end_block(&mut b, profile);
    let own_refused = end_block(&mut b, profile);
    let over_budget = own_over.unwrap_or(leave);
    let refused = own_refused.unwrap_or(leave);
    let mine = b.create_block();
    let unlinked = b.create_block();
    let hit = b.create_block();
    let miss = b.create_block();
    let go = b.create_block();
    b.set_cold_block(miss);
    let link = b.append_block_param(mine, ptr);
    let set = probe_dyn(&mut b, ptr, cx, pc, part, mine, miss);

    b.switch_to_block(mine);
    let code = b.ins().load(ptr, t, link, LINK_CODE);
    b.ins().brif(code, hit, &[], unlinked, &[]);

    b.switch_to_block(unlinked);
    let never = b.ins().uload8(types::I32, t, link, LINK_NEVER);
    b.ins().brif(never, leave, &[], miss, &[]);

    b.switch_to_block(miss);
    b.ins().store(t, set, cx, CTX_MISS);
    end_chain(&mut b, profile, cx, k, ChainEnd::DynMiss);

    b.switch_to_block(leave);
    end_chain(&mut b, profile, cx, k, ChainEnd::DynNever);

    if let Some(block) = own_over {
        b.switch_to_block(block);
        end_chain(&mut b, profile, cx, k, ChainEnd::DynBudget);
    }
    if let Some(block) = own_refused {
        b.switch_to_block(block);
        end_chain(&mut b, profile, cx, k, ChainEnd::DynGuard);
    }

    // As a static exit chains. The guard is up to date: RETW, which moves
    // the window, stores it, as ENTRY does, and the native block that can
    // raise an interrupt check sets it then, for the full check.
    b.switch_to_block(hit);
    let done = b.ins().load(types::I32, t, cx, CTX_DONE);
    let total = b.ins().iadd(done, k);
    let guard = b.ins().uload8(types::I32, t, cx, CTX_GUARD);

    let fast = b.create_block();
    let slow = b.create_block();
    b.set_cold_block(slow);
    b.ins().brif(guard, slow, &[], fast, &[]);

    b.switch_to_block(fast);
    let n = b.ins().load(types::I32, t, link, LINK_LEN);
    let want = b.ins().iadd(total, n);
    let budget = b.ins().load(types::I32, t, cx, CTX_BUDGET);
    let over = b.ins().icmp(IntCC::UnsignedGreaterThan, want, budget);
    b.ins().brif(over, over_budget, &[], go, &[]);

    b.switch_to_block(slow);
    let ok = chain_ok(&mut b, ptr, cpu, cx, link, total);
    b.ins().brif(ok, go, &[], refused, &[]);

    // Retire the exit's last instruction, and on to the target.
    b.switch_to_block(go);
    let ccount = b.ins().load(types::I32, t, cpu, OFF_CCOUNT);
    let next = b.ins().iadd_imm_s(ccount, 1);
    b.ins().store(t, next, cpu, OFF_CCOUNT);
    b.ins().store(t, total, cx, CTX_DONE);
    b.ins().return_call_indirect(block_sig, code, &[cpu, cx]);
    b.seal_all_blocks();
    b.finalize(module.isa().frontend_config());

    let id = module
        .declare_function("dyn_exit", Linkage::Local, &sig)
        .map_err(|e| e.to_string())?;
    module
        .define_function(id, &mut ctx)
        .map_err(|e| format!("{e:?}"))?;
    module.finalize_definitions().map_err(|e| e.to_string())?;
    Ok(module.get_finalized_function(id) as usize)
}

/// Find `pc`'s link in its set of the dynamic table, in the part at byte
/// offset `part`: to `mine` with the link, or to `miss`. Returns the set.
fn probe_dyn(
    b: &mut FunctionBuilder,
    ptr: Type,
    cx: Value,
    pc: Value,
    part: Value,
    mine: Block,
    miss: Block,
) -> Value {
    let t = MemFlagsData::trusted();

    // The set: two links, at (pc >> 1 ^ pc >> 12) & mask with its low bit
    // clear, and the one after.
    let table = b.ins().load(ptr, t, cx, CTX_DYN_LINKS);
    let a = b.ins().ushr_imm_u(pc, 1);
    let c = b.ins().ushr_imm_u(pc, 12);
    let h = b.ins().bxor(a, c);
    let h = b.ins().band_imm_u(h, (DYN_LINKS - DYN_WAYS) as i64);
    let h = b.ins().uextend(ptr, h);
    let size = std::mem::size_of::<Link>() as i64;
    let off = b.ins().imul_imm_u(h, size);
    let off = b.ins().iadd(off, part);
    let set = b.ins().iadd(table, off);

    let second = b.create_block();
    let cached = b.ins().load(types::I32, t, set, LINK_PC);
    let same = b.ins().icmp(IntCC::Equal, cached, pc);
    b.ins().brif(same, mine, &[set.into()], second, &[]);

    b.switch_to_block(second);
    let other = b.ins().iadd_imm_s(set, size);
    let cached = b.ins().load(types::I32, t, other, LINK_PC);
    let same = b.ins().icmp(IntCC::Equal, cached, pc);
    b.ins().brif(same, mine, &[other.into()], miss, &[]);
    set
}

/// The window trap stub's signature: `(cpu, ctx, k) -> u32`, tail-callable,
/// and tail-calling blocks.
fn trap_exit_signature(ptr: Type) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.extend([ptr, ptr, types::I32].map(AbiParam::new));
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

/// Where a block would leave for a window trap: the access that faults
/// into an overflow vector, or a RETW the block leaves to the interpreter
/// (an underflow). The block has stored its state, `k` instructions run
/// and the last not retired (k = 0: none, as left by the chain).
/// [`helpers::trap`] runs the trap as the wrapper's dispatches would, if
/// the wrapper would come straight back to it; then the chain goes on at
/// the PC the vector returned to, through the dynamic table, if it can.
fn build_trap_exit(module: &mut JITModule, profile: bool) -> Result<usize, String> {
    let ptr = module.isa().pointer_type();
    let sig = trap_exit_signature(ptr);
    let mut ctx = module.make_context();
    ctx.func.signature = sig.clone();
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
    let block_sig = b.import_signature(block_signature(ptr));
    let mut helper_sig = Signature::new(module.isa().default_call_conv());
    helper_sig
        .params
        .extend([ptr, ptr, types::I32].map(AbiParam::new));
    helper_sig.returns.push(AbiParam::new(types::I32));
    let helper_sig = b.import_signature(helper_sig);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let p = b.block_params(entry).to_vec();
    let (cpu, cx, k) = (p[0], p[1], p[2]);
    let t = MemFlagsData::trusted();

    let helper = b.ins().load(ptr, t, cx, CTX_TRAP);
    let call = b.ins().call_indirect(helper_sig, helper, &[cx, cpu, k]);
    let r = b.inst_results(call)[0];
    let zero = b.ins().iconst(types::I32, 0);
    let ran = b.create_block();
    let refused = b.create_block();
    let stopped = b.create_block();
    let on = b.create_block();
    b.set_cold_block(refused);
    b.ins().brif(r, ran, &[], refused, &[]);

    b.switch_to_block(refused);
    end_chain(&mut b, profile, cx, k, ChainEnd::TrapRefused);

    b.switch_to_block(ran);
    let go_on = b.ins().icmp_imm_u(IntCC::Equal, r, 2);
    b.ins().brif(go_on, on, &[], stopped, &[]);

    // Everything ran is retired now.
    b.switch_to_block(stopped);
    end_chain(&mut b, profile, cx, zero, ChainEnd::Trap);

    // On at the PC the vector returned to, as a dynamic exit would chain,
    // with nothing left to retire.
    b.switch_to_block(on);
    let pc = b.ins().load(types::I32, t, cpu, OFF_PC);
    let leave = b.create_block();
    let own_over = end_block(&mut b, profile);
    let own_guard = end_block(&mut b, profile);
    let over_budget = own_over.unwrap_or(leave);
    let refuse = own_guard.unwrap_or(leave);
    let mine = b.create_block();
    let unlinked = b.create_block();
    let hit = b.create_block();
    let miss = b.create_block();
    let go = b.create_block();
    b.set_cold_block(miss);
    let link = b.append_block_param(mine, ptr);
    let part = b.ins().iconst(ptr, 0);
    let set = probe_dyn(&mut b, ptr, cx, pc, part, mine, miss);

    b.switch_to_block(mine);
    let code = b.ins().load(ptr, t, link, LINK_CODE);
    b.ins().brif(code, hit, &[], unlinked, &[]);

    b.switch_to_block(unlinked);
    let never = b.ins().uload8(types::I32, t, link, LINK_NEVER);
    b.ins().brif(never, leave, &[], miss, &[]);

    b.switch_to_block(miss);
    b.ins().store(t, set, cx, CTX_MISS);
    end_chain(&mut b, profile, cx, zero, ChainEnd::DynMiss);

    b.switch_to_block(leave);
    end_chain(&mut b, profile, cx, zero, ChainEnd::DynNever);

    if let Some(block) = own_over {
        b.switch_to_block(block);
        end_chain(&mut b, profile, cx, zero, ChainEnd::DynBudget);
    }
    if let Some(block) = own_guard {
        b.switch_to_block(block);
        end_chain(&mut b, profile, cx, zero, ChainEnd::DynGuard);
    }

    b.switch_to_block(hit);
    let done = b.ins().load(types::I32, t, cx, CTX_DONE);
    let guard = b.ins().uload8(types::I32, t, cx, CTX_GUARD);
    let fast = b.create_block();
    let slow = b.create_block();
    b.set_cold_block(slow);
    b.ins().brif(guard, slow, &[], fast, &[]);

    b.switch_to_block(fast);
    let n = b.ins().load(types::I32, t, link, LINK_LEN);
    let want = b.ins().iadd(done, n);
    let budget = b.ins().load(types::I32, t, cx, CTX_BUDGET);
    let over = b.ins().icmp(IntCC::UnsignedGreaterThan, want, budget);
    b.ins().brif(over, over_budget, &[], go, &[]);

    b.switch_to_block(slow);
    let ok = chain_ok(&mut b, ptr, cpu, cx, link, done);
    b.ins().brif(ok, go, &[], refuse, &[]);

    b.switch_to_block(go);
    b.ins().return_call_indirect(block_sig, code, &[cpu, cx]);
    b.seal_all_blocks();
    b.finalize(module.isa().frontend_config());

    let id = module
        .declare_function("trap_exit", Linkage::Local, &sig)
        .map_err(|e| e.to_string())?;
    module
        .define_function(id, &mut ctx)
        .map_err(|e| format!("{e:?}"))?;
    module.finalize_definitions().map_err(|e| e.to_string())?;
    Ok(module.get_finalized_function(id) as usize)
}

/// Whether an exit may retire its last instruction and go on to `link`'s
/// block, when the quick test cannot say (a loop active or window accesses
/// checked), with `total` instructions in the chain so far and the exit's
/// state stored. In line: a call would keep values alive across it, in
/// registers every block would then save.
fn chain_ok(
    b: &mut FunctionBuilder,
    ptr: Type,
    cpu: Value,
    cx: Value,
    link: Value,
    total: Value,
) -> Value {
    let t = MemFlagsData::trusted();
    let i32t = types::I32;
    let zero = b.ins().iconst(i32t, 0);

    let irq = b.ins().uload8(i32t, t, cpu, OFF_IRQ_CHECK);
    let dirty = b.ins().load(ptr, t, cx, CTX_LINK_DIRTY);
    let dirty = b.ins().uload8(i32t, t, dirty, 0);
    let mut bad = b.ins().bor(irq, dirty);

    // At a loop end the interpreter would loop back first.
    let lcount = b.ins().load(i32t, t, cpu, OFF_LCOUNT);
    let looping = b.ins().icmp_imm_u(IntCC::NotEqual, lcount, 0);
    let lend = b.ins().load(i32t, t, cpu, OFF_LEND);
    let pc = b.ins().load(i32t, t, cpu, OFF_PC);
    let at_end = b.ins().icmp(IntCC::Equal, pc, lend);
    let written = b.ins().uload8(i32t, t, cpu, OFF_PC_WRITTEN);
    let unwritten = b.ins().icmp_imm_u(IntCC::Equal, written, 0);
    let back = b.ins().band(at_end, unwritten);
    let back = b.ins().band(back, looping);
    let back = b.ins().uextend(i32t, back);
    bad = b.ins().bor(bad, back);

    // A loop end inside the target would cut it.
    let lo = b.ins().load(i32t, t, link, LINK_LEND_LO);
    let hi = b.ins().load(i32t, t, link, LINK_LEND_HI);
    let above = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lo, lend);
    let below = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lend, hi);
    let inside = b.ins().band(above, below);
    let inside = b.ins().band(inside, looping);
    let inside = b.ins().uextend(i32t, inside);
    bad = b.ins().bor(bad, inside);

    let n = b.ins().load(i32t, t, link, LINK_LEN);
    let want = b.ins().iadd(total, n);
    let budget = b.ins().load(i32t, t, cx, CTX_BUDGET);
    let over = b.ins().icmp(IntCC::UnsignedGreaterThan, want, budget);
    let over = b.ins().uextend(i32t, over);
    bad = b.ins().bor(bad, over);

    // A window access in the target would fault.
    let hazard = b.ins().uload8(i32t, t, cpu, OFF_WINDOW_HAZARD);
    let ps = b.ins().load(i32t, t, cpu, OFF_PS);
    let woe = b.ins().ushr_imm_u(ps, 18);
    let excm = b.ins().ushr_imm_u(ps, 4);
    let checked = b.ins().band_not(woe, excm);
    let checked = b.ins().band_imm_u(checked, 1);
    let checked = b.ins().select(hazard, checked, zero);
    let safe = b.ins().uload8(i32t, t, link, LINK_SAFE);
    let safe = b.ins().ushr(safe, hazard);
    let unsafe_ = b.ins().band_not(checked, safe);
    let unsafe_ = b.ins().band_imm_u(unsafe_, 1);
    bad = b.ins().bor(bad, unsafe_);

    b.ins().icmp_imm_u(IntCC::Equal, bad, 0)
}

/// The trampoline from Rust into blocks, and the module holding it.
pub struct Enter {
    _module: JITModule,
    pub f: EnterFn,
}

impl Enter {
    pub fn new() -> Result<Enter, String> {
        let mut module = new_module(&JitConfig::default())?;
        let ptr = module.isa().pointer_type();
        let mut sig = Signature::new(module.isa().default_call_conv());
        sig.params.extend([ptr, ptr, ptr].map(AbiParam::new));
        sig.returns.push(AbiParam::new(types::I32));

        let mut ctx = module.make_context();
        ctx.func.signature = sig.clone();
        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block_sig = b.import_signature(block_signature(ptr));
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let [f, cpu, cx] = [0, 1, 2].map(|i| b.block_params(entry)[i]);
        let call = b.ins().call_indirect(block_sig, f, &[cpu, cx]);
        let k = b.inst_results(call)[0];
        b.ins().return_(&[k]);
        b.seal_all_blocks();
        b.finalize(module.isa().frontend_config());

        let id = module
            .declare_anonymous_function(&sig)
            .map_err(|e| e.to_string())?;
        module
            .define_function(id, &mut ctx)
            .map_err(|e| format!("{e:?}"))?;
        module.finalize_definitions().map_err(|e| e.to_string())?;
        let code = module.get_finalized_function(id);
        // SAFETY: built with EnterFn's signature in the platform convention.
        let f = unsafe { std::mem::transmute::<*const u8, EnterFn>(code) };
        Ok(Enter { _module: module, f })
    }
}

impl Compiler {
    pub fn new(config: &JitConfig) -> Result<Compiler, String> {
        let mut module = new_module(config)?;
        let dyn_exit = build_dyn_exit(&mut module, config.profile)?;
        let trap_exit = build_trap_exit(&mut module, config.profile)?;
        let call_conv = module.isa().default_call_conv();
        let frontend = module.isa().frontend_config();
        let ptr = module.isa().pointer_type();
        Ok(Compiler {
            ctx: module.make_context(),
            module,
            fctx: FunctionBuilderContext::new(),
            call_conv,
            frontend,
            ptr,
            dump: config.dump,
            profile: config.profile,
            count: 0,
            dyn_exit,
            trap_exit,
        })
    }

    fn signature(&self, params: &[Type], ret: Option<Type>) -> Signature {
        let mut sig = Signature::new(self.call_conv);
        sig.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        sig.returns.extend(ret.map(AbiParam::new));
        sig
    }

    /// Compile a block. It addresses its registers from
    /// `ar[WINDOWBASE * 4]`, through [`Cpu::ar_wrap`] where the window wraps
    /// past the end of the register file, so it runs at any WINDOWBASE.
    /// Its instructions must have been decoded together, with only the last
    /// ending the block. `links` is the address of its link slots, one for
    /// each of [`link_exits`] in order.
    pub fn compile(&mut self, insns: &[Insn], links: usize) -> Result<BlockFn, String> {
        let ptr = self.ptr;
        let sig = block_signature(ptr);
        self.ctx.func.signature = sig.clone();

        let exec_sig = self.signature(&[ptr, ptr, types::I32, types::I32], None);
        let step_sig = self.signature(&[ptr, ptr, types::I32, types::I32, ptr], Some(types::I32));

        let mut b = FunctionBuilder::new(&mut self.ctx.func, &mut self.fctx);
        let exec_sig = b.import_signature(exec_sig);
        let step_sig = b.import_signature(step_sig);
        let block_sig = b.import_signature(block_signature(ptr));
        let dyn_exit_sig = b.import_signature(dyn_exit_signature(ptr));
        let trap_exit_sig = b.import_signature(trap_exit_signature(ptr));

        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let cpu = b.block_params(entry)[0];
        let ctx = b.block_params(entry)[1];

        let mut e = Emitter {
            ptr,
            cpu,
            ctx,
            host_table: Value::from_u32(0),
            code_lines: Value::from_u32(0),
            ccount0: Value::from_u32(0),
            stop: Value::from_u32(0),
            regs: [Variable::from_u32(0); 16],
            reg_base: Variable::from_u32(0),
            used: 0,
            reg_off: std::array::from_fn(|r| OFF_AR + 4 * r as i32),
            wrap: Variable::from_u32(0),
            written: 0,
            exit_block: Block::from_u32(0),
            dyn_exit: None,
            exec_sig,
            step_sig,
            block_sig,
            dyn_exit_sig,
            dyn_exit_fn: self.dyn_exit,
            trap_exit_sig,
            trap_exit_fn: self.trap_exit,
            profile: self.profile,
            links,
            exits: link_exits(insns),
        };
        e.prologue(&mut b, insns);

        for (i, insn) in insns.iter().enumerate() {
            if i > 0 && i % CHECKPOINT == 0 {
                e.checkpoint(&mut b, insns, i);
            }
            e.insn(&mut b, insns, i, insn);
        }
        e.exit_block(&mut b);
        e.dyn_exit_block(&mut b);

        b.seal_all_blocks();
        b.finalize(self.frontend);
        if self.dump == Some(insns[0].pc) {
            for i in insns {
                eprintln!("; {:#010x} {:?}", i.pc, i.op);
            }
            eprintln!("{}", self.ctx.func.display());
        }

        // Named for the guest code, which profilers then show: the PC,
        // the length and a serial number.
        self.count += 1;
        let name = format!("x{:08x}_{}_{}", insns[0].pc, insns.len(), self.count);
        let id = self
            .module
            .declare_function(&name, Linkage::Local, &sig)
            .map_err(|e| e.to_string())?;
        self.module
            .define_function(id, &mut self.ctx)
            .map_err(|e| format!("{e:?}"))?;
        if self.dump == Some(insns[0].pc)
            && let Some(compiled) = self.ctx.compiled_code()
        {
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
        let code = self.module.get_finalized_function(id);

        Ok(code)
    }
}

struct Emitter {
    ptr: Type,
    /// Store why chains end ([`Ctx::why`]), for `REFLEXE_JIT_PROFILE`.
    profile: bool,
    cpu: Value,
    ctx: Value,
    host_table: Value,
    code_lines: Value,
    ccount0: Value,
    /// [`Ctx::stop`], for blocks with a checkpoint.
    stop: Value,
    regs: [Variable; 16],
    /// The window's first register slot, `ar[WINDOWBASE * 4]`, which a
    /// helper (ENTRY) may move.
    reg_base: Variable,
    /// Registers the block reads or writes, loaded on entry and after a
    /// helper.
    used: u16,
    /// Offset from `reg_base` of each logical register's slot.
    reg_off: [i32; 16],
    /// Nonzero when the window wraps, so the registers live in
    /// `ar_wrap` between loading and storing.
    wrap: Variable,
    /// Registers the block writes, all stored at every exit. Each is loaded
    /// on entry, so an exit before its write stores it back unchanged.
    written: u16,
    /// The shared exit: (k, pc, pc_written, prev_pc, link slot or 0).
    exit_block: Block,
    /// The exit for a PC from a register: (k, pc, prev_pc, link slot).
    dyn_exit: Option<Block>,
    exec_sig: SigRef,
    step_sig: SigRef,
    block_sig: SigRef,
    dyn_exit_sig: SigRef,
    /// The module's [`build_dyn_exit`] stub.
    dyn_exit_fn: usize,
    trap_exit_sig: SigRef,
    /// The module's [`build_trap_exit`] stub.
    trap_exit_fn: usize,
    /// The block's link slots, and the exits they stand for.
    links: usize,
    exits: Vec<LinkExit>,
}

fn written(op: &Op) -> Option<u8> {
    match *op {
        Op::Bin(_, d, _, _)
        | Op::Un(_, d, _)
        | Op::Div(_, d, _, _)
        | Op::AddImm(d, _, _)
        | Op::Const(d, _)
        | Op::Slli(d, _, _)
        | Op::Srli(d, _, _)
        | Op::Srai(d, _, _)
        | Op::Extui(d, _, _, _)
        | Op::MovIf(d, _, _, _)
        | Op::MovIfBool(d, _, _, _)
        | Op::Load(d, _, _, _, _)
        | Op::LoadLit(d, _)
        | Op::Rsr(d, _)
        | Op::Rsil(d, _)
        | Op::S32c1i(d, _, _) => Some(d),
        Op::Call(n, _) | Op::CallReg(n, _) => Some(n * 4),
        _ => None,
    }
}

impl Emitter {
    fn trusted() -> MemFlagsData {
        MemFlagsData::trusted()
    }

    fn guest() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }

    fn prologue(&mut self, b: &mut FunctionBuilder, insns: &[Insn]) {
        let ptr = self.ptr;
        let t = Self::trusted();
        let memory = insns.iter().any(|i| {
            matches!(
                i.op,
                Op::Load(..) | Op::LoadLit(..) | Op::Store(..) | Op::S32c1i(..)
            )
        });
        let stores = insns
            .iter()
            .any(|i| matches!(i.op, Op::Store(..) | Op::S32c1i(..)));
        if memory {
            self.host_table = b.ins().load(ptr, t, self.ctx, CTX_HOST_TABLE);
        }
        if stores {
            self.code_lines = b.ins().load(ptr, t, self.ctx, CTX_CODE_LINES);
        }
        self.ccount0 = b.ins().load(types::I32, t, self.cpu, OFF_CCOUNT);
        if insns.len() > CHECKPOINT {
            self.stop = b.ins().load(types::I32, t, self.ctx, CTX_STOP);
        }

        let mut used = 0u16;
        for insn in insns {
            used |= insn.op.reads();
            if let Some(d) = written(&insn.op) {
                self.written |= 1 << d;
            }
        }
        used |= self.written;
        self.used = used;

        for var in &mut self.regs {
            *var = b.declare_var(types::I32);
        }
        self.reg_base = b.declare_var(ptr);
        self.wrap = b.declare_var(types::I8);
        // A first ENTRY moves the window: the registers load after it.
        if !matches!(insns[0].op, Op::Entry(..)) {
            self.load_registers(b);
        }

        self.exit_block = b.create_block();
        for _ in 0..4 {
            b.append_block_param(self.exit_block, types::I32);
        }
        b.append_block_param(self.exit_block, ptr);
    }

    /// Load the registers the block uses, from the window as it stands.
    /// A window that wraps past `ar[63]` (WINDOWBASE 13..15, if the block
    /// uses a register past the end) is first copied in order: `ar[0..16]`
    /// to `ar_wrap`.
    fn load_registers(&mut self, b: &mut FunctionBuilder) {
        let t = Self::trusted();
        if self.used == 0 {
            b.def_var(self.reg_base, self.cpu);
            let no = b.ins().iconst(types::I8, 0);
            b.def_var(self.wrap, no);
            return;
        }

        let wb = b.ins().load(types::I32, t, self.cpu, OFF_WINDOWBASE);
        let wb64 = b.ins().uextend(self.ptr, wb);
        let off = b.ins().ishl_imm_s(wb64, 4);
        let base = b.ins().iadd(self.cpu, off);
        b.def_var(self.reg_base, base);
        // The highest register used wraps when WINDOWBASE * 4 + r >= 64.
        let hi = 15 - self.used.leading_zeros() as i64;
        let wrap = b
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, wb, (64 - hi + 3) / 4);
        b.def_var(self.wrap, wrap);
        let copy = b.create_block();
        let on = b.create_block();
        b.set_cold_block(copy);
        b.ins().brif(wrap, copy, &[], on, &[]);

        b.switch_to_block(copy);
        self.copy_words(b, OFF_AR, OFF_AR_WRAP);
        b.ins().jump(on, &[]);

        b.switch_to_block(on);
        for r in 0..16u8 {
            if self.used & (1 << r) != 0 {
                let v = b.ins().load(types::I32, t, base, self.reg_off[r as usize]);
                b.def_var(self.regs[r as usize], v);
            }
        }
    }

    /// The shared exit: store what the block wrote and where it got to,
    /// then go on to a linked block if everything allows it.
    fn exit_block(&mut self, b: &mut FunctionBuilder) {
        let t = Self::trusted();
        b.switch_to_block(self.exit_block);
        let params = b.block_params(self.exit_block).to_vec();
        let (k, pc, pc_written, prev_pc, link) =
            (params[0], params[1], params[2], params[3], params[4]);
        let ccount = self.store_exit(b, k, pc, pc_written, prev_pc);
        let profile = self.profile;
        if self.exits.iter().all(|e| e.dynamic) {
            end_chain(b, profile, self.ctx, k, ChainEnd::NoLink);
            return;
        }

        let leave = b.create_block();
        let own_over = end_block(b, profile);
        let own_refused = end_block(b, profile);
        let over_budget = own_over.unwrap_or(leave);
        let refused = own_refused.unwrap_or(leave);
        let linked = b.create_block();
        let check = b.create_block();
        let miss = b.create_block();
        let go = b.create_block();
        b.set_cold_block(miss);
        b.ins().brif(link, linked, &[], leave, &[]);

        b.switch_to_block(leave);
        end_chain(b, profile, self.ctx, k, ChainEnd::NoLink);

        if let Some(block) = own_over {
            b.switch_to_block(block);
            end_chain(b, profile, self.ctx, k, ChainEnd::Budget);
        }
        if let Some(block) = own_refused {
            b.switch_to_block(block);
            end_chain(b, profile, self.ctx, k, ChainEnd::Guard);
        }

        b.switch_to_block(linked);
        let code = b.ins().load(self.ptr, t, link, LINK_CODE);
        b.ins().brif(code, check, &[], miss, &[]);

        b.switch_to_block(miss);
        b.ins().store(t, link, self.ctx, CTX_MISS);
        end_chain(b, profile, self.ctx, k, ChainEnd::Unlinked);

        // Within a chain only a helper changes what the checks look at,
        // so the wrapper (or the helper) sums them up: a budget of
        // instructions before the batch ends or a timer event falls due,
        // and a guard for loops and window checks, which a call settles.
        b.switch_to_block(check);
        let done = b.ins().load(types::I32, t, self.ctx, CTX_DONE);
        let total = b.ins().iadd(done, k);
        let guard = b.ins().uload8(types::I32, t, self.ctx, CTX_GUARD);
        let fast = b.create_block();
        let slow = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(guard, slow, &[], fast, &[]);

        b.switch_to_block(fast);
        let n = b.ins().load(types::I32, t, link, LINK_LEN);
        let want = b.ins().iadd(total, n);
        let budget = b.ins().load(types::I32, t, self.ctx, CTX_BUDGET);
        let over = b.ins().icmp(IntCC::UnsignedGreaterThan, want, budget);
        b.ins().brif(over, over_budget, &[], go, &[]);

        b.switch_to_block(slow);
        let ok = chain_ok(b, self.ptr, self.cpu, self.ctx, link, total);
        b.ins().brif(ok, go, &[], refused, &[]);

        // Retire the last instruction (cycle_count is the wrapper's), and
        // on to the target.
        b.switch_to_block(go);
        let next = b.ins().iadd_imm_s(ccount, 1);
        b.ins().store(t, next, self.cpu, OFF_CCOUNT);
        b.ins().store(t, total, self.ctx, CTX_DONE);
        b.ins()
            .return_call_indirect(self.block_sig, code, &[self.cpu, self.ctx]);
    }

    /// Store what the block wrote and where it got to; CCOUNT as stored.
    fn store_exit(
        &self,
        b: &mut FunctionBuilder,
        k: Value,
        pc: Value,
        pc_written: Value,
        prev_pc: Value,
    ) -> Value {
        let t = Self::trusted();
        self.store_written(b);
        b.ins().store(t, pc, self.cpu, OFF_PC);
        b.ins().istore8(t, pc_written, self.cpu, OFF_PC_WRITTEN);
        b.ins().store(t, prev_pc, self.cpu, OFF_PREV_PC);
        let ccount = b.ins().iadd(self.ccount0, k);
        let ccount = b.ins().iadd_imm_s(ccount, -1);
        b.ins().store(t, ccount, self.cpu, OFF_CCOUNT);
        ccount
    }

    /// The exit to a PC from a register: make the registers whole and
    /// store CCOUNT, then on to the module's shared [`build_dyn_exit`].
    fn dyn_exit_block(&mut self, b: &mut FunctionBuilder) {
        let Some(block) = self.dyn_exit else {
            return;
        };
        let t = Self::trusted();
        b.switch_to_block(block);
        let params = b.block_params(block).to_vec();
        let (k, pc, prev_pc, part) = (params[0], params[1], params[2], params[3]);
        self.store_written(b);
        let ccount = b.ins().iadd(self.ccount0, k);
        let ccount = b.ins().iadd_imm_s(ccount, -1);
        b.ins().store(t, ccount, self.cpu, OFF_CCOUNT);
        let stub = b.ins().iconst(self.ptr, self.dyn_exit_fn as i64);
        b.ins().return_call_indirect(
            self.dyn_exit_sig,
            stub,
            &[self.cpu, self.ctx, k, pc, prev_pc, part],
        );
    }

    /// Leave for a PC from a register, by instruction `i`'s dynamic slot.
    fn exit_dynamic(&mut self, b: &mut FunctionBuilder, i: usize, pc: Value, prev_pc: u32) {
        let block = *self.dyn_exit.get_or_insert_with(|| {
            let block = b.create_block();
            for _ in 0..3 {
                b.append_block_param(block, types::I32);
            }
            b.append_block_param(block, self.ptr);
            block
        });
        let k = b.ins().iconst(types::I32, (i + 1) as i64);
        let prev = b.ins().iconst(types::I32, prev_pc as i64);
        let exit = self
            .exits
            .iter()
            .find(|e| e.insn == i && e.taken)
            .expect("dynamic exits are link exits");
        let part = exit.callinc.unwrap_or(0) as usize * DYN_LINKS * std::mem::size_of::<Link>();
        let part = b.ins().iconst(self.ptr, part as i64);
        b.ins()
            .jump(block, &[k.into(), pc.into(), prev.into(), part.into()]);
    }

    /// Leave before instruction `k` for a window trap there (see
    /// [`build_trap_exit`]): as [`Self::exit_before`] stores the state,
    /// then on to the module's trap stub. At k = 0 the chain left the state.
    fn exit_trap(&self, b: &mut FunctionBuilder, insns: &[Insn], k: usize) {
        let t = Self::trusted();
        if k > 0 {
            let last = &insns[k - 1];
            self.store_written(b);
            let pc = b.ins().iconst(types::I32, last.next() as i64);
            b.ins().store(t, pc, self.cpu, OFF_PC);
            let written = b.ins().iconst(types::I8, last.jumps_inside() as i64);
            b.ins().store(t, written, self.cpu, OFF_PC_WRITTEN);
            let prev = b.ins().iconst(types::I32, last.pc as i64);
            b.ins().store(t, prev, self.cpu, OFF_PREV_PC);
            let ccount = b.ins().iadd_imm_s(self.ccount0, k as i64 - 1);
            b.ins().store(t, ccount, self.cpu, OFF_CCOUNT);
        }
        let stub = b.ins().iconst(self.ptr, self.trap_exit_fn as i64);
        let k = b.ins().iconst(types::I32, k as i64);
        b.ins()
            .return_call_indirect(self.trap_exit_sig, stub, &[self.cpu, self.ctx, k]);
    }

    /// The link slot for exit (`insn`, `taken`), if it has one.
    fn link_for(&self, insn: usize, taken: bool) -> Option<usize> {
        self.exits
            .iter()
            .position(|e| e.insn == insn && e.taken == taken)
            .map(|i| self.links + i * std::mem::size_of::<Link>())
    }

    fn get(&self, b: &mut FunctionBuilder, r: u8) -> Value {
        b.use_var(self.regs[r as usize])
    }

    /// Write a register, through to the CPU: an exit then has nothing to
    /// store, so no register value lives on into it.
    fn set(&mut self, b: &mut FunctionBuilder, r: u8, v: Value) {
        b.def_var(self.regs[r as usize], v);
        let base = b.use_var(self.reg_base);
        b.ins()
            .store(Self::trusted(), v, base, self.reg_off[r as usize]);
    }

    /// Make the registers the block wrote whole in `ar`: where the window
    /// wraps, they went to `ar_wrap` in part, which then goes back to
    /// `ar[0..16]`. (Each write went through to the CPU already.)
    fn store_written(&self, b: &mut FunctionBuilder) {
        if self.written == 0 {
            return;
        }

        let wrap = b.use_var(self.wrap);
        let copy = b.create_block();
        let on = b.create_block();
        b.set_cold_block(copy);
        b.ins().brif(wrap, copy, &[], on, &[]);

        b.switch_to_block(copy);
        self.copy_words(b, OFF_AR_WRAP, OFF_AR);
        b.ins().jump(on, &[]);

        b.switch_to_block(on);
    }

    /// Copy 16 register words within the CPU, from offset `from` to `to`.
    fn copy_words(&self, b: &mut FunctionBuilder, from: i32, to: i32) {
        let t = Self::trusted();
        for i in 0..8 {
            let v = b.ins().load(types::I64, t, self.cpu, from + 8 * i);
            b.ins().store(t, v, self.cpu, to + 8 * i);
        }
    }

    /// CCOUNT as it stands during instruction `i` (0-based).
    fn ccount_at(&self, b: &mut FunctionBuilder, i: usize) -> Value {
        b.ins().iadd_imm_s(self.ccount0, i as i64)
    }

    /// Leave having executed `k` instructions, the last left unretired,
    /// through link slot `link` if it has one.
    fn exit(
        &self,
        b: &mut FunctionBuilder,
        k: usize,
        pc: Value,
        pc_written: Value,
        prev_pc: u32,
        link: Option<usize>,
    ) {
        let pc_written = if b.func.dfg.value_type(pc_written) == types::I8 {
            b.ins().uextend(types::I32, pc_written)
        } else {
            pc_written
        };
        let prev = b.ins().iconst(types::I32, prev_pc as i64);
        let k = b.ins().iconst(types::I32, k as i64);
        let link = b.ins().iconst(self.ptr, link.unwrap_or(0) as i64);
        b.ins().jump(
            self.exit_block,
            &[
                k.into(),
                pc.into(),
                pc_written.into(),
                prev.into(),
                link.into(),
            ],
        );
    }

    /// Leave after instruction `i`, which fell through or (a
    /// [`Op::Goto`]) jumped, without chaining.
    fn exit_after(&self, b: &mut FunctionBuilder, insns: &[Insn], i: usize) {
        let pc = b.ins().iconst(types::I32, insns[i].next() as i64);
        let jumped = insns[i].jumps_inside();
        let written = b.ins().iconst(types::I32, jumped as i64);
        self.exit(b, i + 1, pc, written, insns[i].pc, None);
    }

    /// Leave by a taken branch, jump or call from instruction `i`.
    fn exit_taken(&self, b: &mut FunctionBuilder, i: usize, insn: &Insn, target: u32) {
        let pc = b.ins().iconst(types::I32, target as i64);
        let yes = b.ins().iconst(types::I32, 1);
        self.exit(b, i + 1, pc, yes, insn.pc, self.link_for(i, true));
    }

    /// Leave along the fall-through after the block's last instruction.
    fn exit_fall(&self, b: &mut FunctionBuilder, i: usize, insn: &Insn) {
        let pc = b.ins().iconst(types::I32, insn.next() as i64);
        let no = b.ins().iconst(types::I32, 0);
        self.exit(b, i + 1, pc, no, insn.pc, self.link_for(i, false));
    }

    /// Leave before instruction `i` if it is where the block must stop.
    fn checkpoint(&self, b: &mut FunctionBuilder, insns: &[Insn], i: usize) {
        let stop = b.ins().icmp_imm_u(IntCC::Equal, self.stop, i as i64);
        let leave = b.create_block();
        let on = b.create_block();
        b.set_cold_block(leave);
        b.ins().brif(stop, leave, &[], on, &[]);

        b.switch_to_block(leave);
        self.exit_before(b, insns, i);

        b.switch_to_block(on);
    }

    /// Leave before instruction `i` (> 0), which the interpreter runs next.
    fn exit_before(&self, b: &mut FunctionBuilder, insns: &[Insn], i: usize) {
        self.exit_after(b, insns, i - 1);
    }

    fn helper_ptr(&self, b: &mut FunctionBuilder, f: usize) -> Value {
        b.ins().iconst(self.ptr, f as i64)
    }

    /// The host address of guest address 0 as `addr`'s page maps it, and
    /// whether the page is unmapped.
    fn page_entry(&self, b: &mut FunctionBuilder, addr: Value) -> (Value, Value) {
        let page = b.ins().ushr_imm_u(addr, 12);
        let page = b.ins().uextend(self.ptr, page);
        let off = b.ins().ishl_imm_u(page, 3);
        let slot = b.ins().iadd(self.host_table, off);
        let entry = b.ins().load(types::I64, Self::trusted(), slot, 0);
        let unmapped = b.ins().icmp_imm_s(IntCC::SignedLessThan, entry, 0);
        (entry, unmapped)
    }

    /// The host address of mapped `addr` with page entry `entry`.
    fn host(&self, b: &mut FunctionBuilder, entry: Value, addr: Value) -> Value {
        let a = b.ins().uextend(self.ptr, addr);
        b.ins().iadd(entry, a)
    }

    /// Leave before instruction `i`, for the interpreter to run it: a memory
    /// access the fast path cannot make. Before the first instruction that
    /// is a return of 0, having changed nothing.
    fn slow_exit(&self, b: &mut FunctionBuilder, insns: &[Insn], i: usize) {
        if i == 0 {
            let zero = b.ins().iconst(types::I32, 0);
            b.ins().return_(&[zero]);
        } else {
            self.exit_before(b, insns, i);
        }
    }

    /// A load during instruction `i` from RAM; anything else (MMIO,
    /// unmapped) leaves the block before the instruction.
    fn load(
        &mut self,
        b: &mut FunctionBuilder,
        insns: &[Insn],
        i: usize,
        addr: Value,
        size: u8,
        signed: bool,
    ) -> Value {
        let (entry, unmapped) = self.page_entry(b, addr);
        let fast = b.create_block();
        let slow = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(unmapped, slow, &[], fast, &[]);

        b.switch_to_block(slow);
        self.slow_exit(b, insns, i);

        b.switch_to_block(fast);
        let host = self.host(b, entry, addr);
        let g = Self::guest();
        match (size, signed) {
            (1, _) => b.ins().uload8(types::I32, g, host, 0),
            (2, false) => b.ins().uload16(types::I32, g, host, 0),
            (2, true) => b.ins().sload16(types::I32, g, host, 0),
            _ => b.ins().load(types::I32, g, host, 0),
        }
    }

    /// A store during instruction `i` to RAM holding no translated code;
    /// anything else leaves the block before the instruction.
    fn store(
        &mut self,
        b: &mut FunctionBuilder,
        insns: &[Insn],
        i: usize,
        addr: Value,
        v: Value,
        size: u8,
    ) {
        let (entry, unmapped) = self.page_entry(b, addr);
        let check = b.create_block();
        let fast = b.create_block();
        let slow = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(unmapped, slow, &[], check, &[]);

        b.switch_to_block(check);
        let host = self.host(b, entry, addr);
        let t = Self::trusted();
        let first = b.ins().ushr_imm_u(host, CODE_LINE_SHIFT as i64);
        let first = b.ins().iadd(self.code_lines, first);
        let mut code = b.ins().uload8(types::I32, t, first, 0);
        if size > 1 {
            let end = b.ins().iadd_imm_s(host, size as i64 - 1);
            let last = b.ins().ushr_imm_u(end, CODE_LINE_SHIFT as i64);
            let last = b.ins().iadd(self.code_lines, last);
            let c = b.ins().uload8(types::I32, t, last, 0);
            code = b.ins().bor(code, c);
        }
        b.ins().brif(code, slow, &[], fast, &[]);

        b.switch_to_block(slow);
        self.slow_exit(b, insns, i);

        b.switch_to_block(fast);
        let g = Self::guest();
        match size {
            1 => b.ins().istore8(g, v, host, 0),
            2 => b.ins().istore16(g, v, host, 0),
            _ => b.ins().store(g, v, host, 0),
        };
    }

    fn cond(&self, b: &mut FunctionBuilder, c: Cond) -> Value {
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
                let br = b.ins().load(types::I32, Self::trusted(), self.cpu, OFF_BR);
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

    fn sar(&self, b: &mut FunctionBuilder) -> Value {
        let sar = b.ins().load(types::I32, Self::trusted(), self.cpu, OFF_SAR);
        let sar = b.ins().band_imm_s(sar, 63);
        b.ins().uextend(types::I64, sar)
    }

    fn bin(&self, b: &mut FunctionBuilder, op: Bin, x: Value, y: Value) -> Value {
        match op {
            Bin::Add => b.ins().iadd(x, y),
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

    fn un(&self, b: &mut FunctionBuilder, op: Un, x: Value) -> Value {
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
            Un::Sll => {
                let v = b.ins().uextend(types::I64, x);
                let v = b.ins().ishl_imm_s(v, 32);
                let sa = self.sar(b);
                let v = b.ins().ushr(v, sa);
                b.ins().ireduce(types::I32, v)
            }
            Un::Srl => {
                let v = b.ins().uextend(types::I64, x);
                let sa = self.sar(b);
                let v = b.ins().ushr(v, sa);
                b.ins().ireduce(types::I32, v)
            }
            Un::Sra => {
                let v = b.ins().sextend(types::I64, x);
                let sa = self.sar(b);
                let v = b.ins().sshr(v, sa);
                b.ins().ireduce(types::I32, v)
            }
        }
    }

    fn set_callinc(&self, b: &mut FunctionBuilder, n: u8) {
        let t = Self::trusted();
        let ps_v = b.ins().load(types::I32, t, self.cpu, OFF_PS);
        let ps_v = b.ins().band_imm_s(ps_v, !(3i64 << ps::CALLINC_SHIFT));
        let ps_v = b.ins().bor_imm_s(ps_v, (n as i64) << ps::CALLINC_SHIFT);
        b.ins().store(t, ps_v, self.cpu, OFF_PS);
    }

    fn link_value(n: u8, next: u32) -> u32 {
        if n == 0 {
            next
        } else {
            ((n as u32) << 30) | (next & 0x3FFF_FFFF)
        }
    }

    fn insn(&mut self, b: &mut FunctionBuilder, insns: &[Insn], i: usize, insn: &Insn) {
        let next = insn.next();
        let k32 = |b: &mut FunctionBuilder, v: u32| b.ins().iconst(types::I32, v as i64);

        match insn.op {
            Op::Nop | Op::Goto(_) => {}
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
                let side = b.create_block();
                let go = b.create_block();
                b.set_cold_block(side);
                b.ins().brif(zero, side, &[], go, &[]);

                b.switch_to_block(side);
                self.exit_before(b, insns, i);

                b.switch_to_block(go);
                let v = match op {
                    Div::Quou => b.ins().udiv(x, y),
                    Div::Remu => b.ins().urem(x, y),
                    Div::Quos | Div::Rems => {
                        // i32::MIN / -1 wraps (and its remainder is 0)
                        // rather than trapping.
                        let min = b.ins().icmp_imm_s(IntCC::Equal, x, i32::MIN as i64);
                        let neg1 = b.ins().icmp_imm_s(IntCC::Equal, y, -1);
                        let ovf = b.ins().band(min, neg1);
                        let one = k32(b, 1);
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
                let v = b.ins().iadd_imm_s(x, imm as i32 as i64);
                self.set(b, d, v);
            }
            Op::Const(d, v) => {
                let v = k32(b, v);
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
                let x = self.get(b, x);
                let v = b.ins().ushr_imm_s(x, shift as i64);
                let v = b.ins().band_imm_s(v, mask as i64);
                self.set(b, d, v);
            }
            Op::SetSar(op, x) => {
                let x = self.get(b, x);
                let v = match op {
                    Sar::Ssr => b.ins().band_imm_s(x, 0x1F),
                    Sar::Ssl => {
                        let v = b.ins().band_imm_s(x, 0x1F);
                        let k = k32(b, 32);
                        b.ins().isub(k, v)
                    }
                    Sar::Ssa8l => {
                        let v = b.ins().band_imm_s(x, 3);
                        b.ins().ishl_imm_s(v, 3)
                    }
                    Sar::Ssa8b => {
                        let v = b.ins().band_imm_s(x, 3);
                        let v = b.ins().ishl_imm_s(v, 3);
                        let k = k32(b, 32);
                        b.ins().isub(k, v)
                    }
                };
                b.ins().store(Self::trusted(), v, self.cpu, OFF_SAR);
            }
            Op::SetSarImm(v) => {
                let v = k32(b, v);
                b.ins().store(Self::trusted(), v, self.cpu, OFF_SAR);
            }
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
            Op::Load(d, base, off, size, signed) => {
                let base = self.get(b, base);
                let addr = b.ins().iadd_imm_s(base, off as i64);
                let v = self.load(b, insns, i, addr, size, signed);
                self.set(b, d, v);
            }
            Op::LoadLit(d, addr) => {
                let addr = k32(b, addr);
                let v = self.load(b, insns, i, addr, 4, false);
                self.set(b, d, v);
            }
            Op::Store(v, base, off, size) => {
                let base = self.get(b, base);
                let addr = b.ins().iadd_imm_s(base, off as i64);
                let v = self.get(b, v);
                self.store(b, insns, i, addr, v, size);
            }

            Op::Rsr(d, src) => {
                let v = match src {
                    SrSource::Ccount => self.ccount_at(b, i),
                    SrSource::Field(off) => {
                        b.ins()
                            .load(types::I32, Self::trusted(), self.cpu, off as i32)
                    }
                };
                self.set(b, d, v);
            }
            Op::Rsil(d, level) => {
                // PS.INTLEVEL changes, so the interpreter asks for an
                // interrupt check. That does something only with an
                // enabled interrupt pending: then the block ends here, for
                // the dispatch's own check.
                let t = Self::trusted();
                let old = b.ins().load(types::I32, t, self.cpu, OFF_PS);
                self.set(b, d, old);
                let new = b.ins().band_imm_s(old, !0xF);
                let new = b.ins().bor_imm_s(new, (level & 0xF) as i64);
                b.ins().store(t, new, self.cpu, OFF_PS);

                let pending = b.ins().load(types::I32, t, self.cpu, OFF_INTERRUPT);
                let enabled = b.ins().load(types::I32, t, self.cpu, OFF_INTENABLE);
                let due = b.ins().band(pending, enabled);
                let side = b.create_block();
                let cont = b.create_block();
                b.set_cold_block(side);
                b.ins().brif(due, side, &[], cont, &[]);

                b.switch_to_block(side);
                let yes = b.ins().iconst(types::I8, 1);
                b.ins().store(t, yes, self.cpu, OFF_IRQ_CHECK);
                self.exit_after(b, insns, i);

                b.switch_to_block(cont);
            }
            Op::Wsr(s, SrTarget::Field(off)) => {
                let v = self.get(b, s);
                b.ins().store(Self::trusted(), v, self.cpu, off as i32);
            }
            Op::Wsr(s, SrTarget::Ps) => {
                // The interpreter asks for an interrupt check, which does
                // something only with an enabled interrupt pending. Bits
                // other than INTLEVEL (WOE, EXCM, CALLINC, OWB) change the
                // window checks and the chain guard. Either way the block
                // ends here, for the dispatch to look again.
                let t = Self::trusted();
                let new = self.get(b, s);
                let old = b.ins().load(types::I32, t, self.cpu, OFF_PS);
                b.ins().store(t, new, self.cpu, OFF_PS);

                let changed = b.ins().bxor(old, new);
                let changed = b.ins().band_imm_s(changed, !0xF);
                let pending = b.ins().load(types::I32, t, self.cpu, OFF_INTERRUPT);
                let enabled = b.ins().load(types::I32, t, self.cpu, OFF_INTENABLE);
                let due = b.ins().band(pending, enabled);
                let leave = b.ins().bor(changed, due);
                let side = b.create_block();
                let cont = b.create_block();
                b.set_cold_block(side);
                b.ins().brif(leave, side, &[], cont, &[]);

                b.switch_to_block(side);
                let yes = b.ins().iconst(types::I8, 1);
                b.ins().store(t, yes, self.cpu, OFF_IRQ_CHECK);
                self.exit_after(b, insns, i);

                b.switch_to_block(cont);
            }
            Op::S32c1i(v, base, off) => self.s32c1i(b, insns, i, v, base, off),

            // ----- Terminators -----
            Op::Branch(c, target) if i + 1 == insns.len() => {
                let taken = self.cond(b, c);
                let side = b.create_block();
                let fall = b.create_block();
                b.ins().brif(taken, side, &[], fall, &[]);

                b.switch_to_block(side);
                self.exit_taken(b, i, insn, target);

                b.switch_to_block(fall);
                self.exit_fall(b, i, insn);
                return;
            }
            Op::Branch(c, target) => {
                // Taken: a side exit. Not taken: on through the block.
                let taken = self.cond(b, c);
                let side = b.create_block();
                let cont = b.create_block();
                b.set_cold_block(side);
                b.ins().brif(taken, side, &[], cont, &[]);

                b.switch_to_block(side);
                self.exit_taken(b, i, insn, target);

                b.switch_to_block(cont);
            }
            Op::Jump(target) => self.exit_taken(b, i, insn, target),
            Op::JumpReg(s) => {
                let pc = self.get(b, s);
                self.exit_dynamic(b, i, pc, insn.pc);
            }
            Op::Retw => self.retw(b, insns, i),
            Op::Call(n, target) => {
                if n > 0 {
                    self.set_callinc(b, n);
                }
                let link = k32(b, Self::link_value(n, next));
                self.set(b, n * 4, link);
                self.exit_taken(b, i, insn, target);
            }
            Op::CallReg(n, s) => {
                let pc = self.get(b, s);
                if n > 0 {
                    self.set_callinc(b, n);
                }
                let link = k32(b, Self::link_value(n, next));
                self.set(b, n * 4, link);
                self.exit_dynamic(b, i, pc, insn.pc);
            }
            Op::Entry(s, frame) => {
                debug_assert_eq!(i, 0, "ENTRY only starts a block");
                self.entry(b, insns, s, frame);
            }
            Op::Native(stub) => {
                debug_assert_eq!(insns.len(), 1, "a native stub is a block of its own");
                self.native(b, i, insn, stub);
            }
            Op::Helper(false) if i + 1 < insns.len() => {
                self.helper_step(b, insns, i);
            }
            Op::Helper(_) => {
                // As a dispatch would: PC past the instruction, then the
                // interpreter's own execute.
                let t = Self::trusted();
                self.store_written(b);
                let pc = k32(b, next);
                b.ins().store(t, pc, self.cpu, OFF_PC);
                let no = k32(b, 0);
                b.ins().istore8(t, no, self.cpu, OFF_PC_WRITTEN);
                let prev = k32(b, insn.pc);
                b.ins().store(t, prev, self.cpu, OFF_PREV_PC);
                let ccount = self.ccount_at(b, i);
                b.ins().store(t, ccount, self.cpu, OFF_CCOUNT);
                let raw = k32(b, insn.raw);
                let len = k32(b, insn.len);
                let callee = self.helper_ptr(b, helpers::execute as *const () as usize);
                b.ins()
                    .call_indirect(self.exec_sig, callee, &[self.ctx, self.cpu, raw, len]);
                let k = k32(b, (i + 1) as u32);
                b.ins().return_(&[k]);
            }
        }

        // A block cut short (by its length or a variant's limit) falls
        // through after its last instruction. A helper there has returned.
        if i + 1 == insns.len() && !insn.op.ends_block() && !matches!(insn.op, Op::Helper(_)) {
            self.exit_fall(b, i, insn);
        }
    }

    /// ENTRY as the interpreter runs it when no window in its reach is live
    /// and it is not a core's first frame: the callee's SP, the rotation,
    /// WINDOWSTART, the window hazard, the call size and PS.OWB. Otherwise
    /// (an overflow to raise or spill) the block runs nothing, for the
    /// interpreter. Then the registers load from the new window, and if
    /// the rest of the block would fault on a live window, it leaves after
    /// ENTRY.
    fn entry(&mut self, b: &mut FunctionBuilder, insns: &[Insn], s: u8, frame: u32) {
        let t = Self::trusted();
        let i32t = types::I32;
        let ps = b.ins().load(i32t, t, self.cpu, OFF_PS);
        let ws = b.ins().load(i32t, t, self.cpu, OFF_WINDOWSTART);
        let wb = b.ins().load(i32t, t, self.cpu, OFF_WINDOWBASE);
        let real = b.ins().uload8(i32t, t, self.cpu, OFF_REAL_WINDOW_VECTORS);
        let seed = b.ins().uload8(i32t, t, self.cpu, OFF_SEED_ENTRY_LINK);
        let vectors = b.ins().uload8(i32t, t, self.ctx, CTX_VECTORS);
        let callinc = b.ins().ushr_imm_u(ps, ps::CALLINC_SHIFT as i64);
        let callinc = b.ins().band_imm_u(callinc, 3);

        // Vectored (an overflow exception) when the vectors are real and
        // ready, WOE is set and EXCM clear: the reach is CALLINC windows.
        // Otherwise ENTRY spills for itself, over CALLINC + 3.
        let woe = b.ins().ushr_imm_u(ps, 18);
        let excm = b.ins().ushr_imm_u(ps, 4);
        let not_excm = b.ins().bnot(excm);
        let vectored = b.ins().band(woe, not_excm);
        let vectored = b.ins().band(vectored, real);
        let vectored = b.ins().band(vectored, vectors);
        let vectored = b.ins().band_imm_u(vectored, 1);
        let extra = b.ins().imul_imm_u(vectored, -3i64);
        let reach = b.ins().iadd_imm_s(callinc, 3);
        let reach = b.ins().iadd(reach, extra);
        let one = b.ins().iconst(i32t, 1);
        let mask = b.ins().ishl(one, reach);
        let mask = b.ins().iadd_imm_s(mask, -1);
        let ws2 = b.ins().ishl_imm_u(ws, 16);
        let ws2 = b.ins().bor(ws, ws2);
        let shift = b.ins().iadd_imm_s(wb, 1);
        let ahead = b.ins().ushr(ws2, shift);
        let live = b.ins().band(ahead, mask);
        let refuse = b.ins().bor(live, seed);
        let slow = b.create_block();
        let go = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(refuse, slow, &[], go, &[]);

        b.switch_to_block(slow);
        let zero = b.ins().iconst(i32t, 0);
        b.ins().return_(&[zero]);

        // The callee's SP: as = the caller's as less the frame, written to
        // logical register CALLINC * 4 + (s & 3), all in the old window.
        b.switch_to_block(go);
        let phys = |b: &mut FunctionBuilder, logical: Value| {
            let base = b.ins().ishl_imm_u(wb, 2);
            let p = b.ins().iadd(base, logical);
            let p = b.ins().band_imm_u(p, 63);
            let p = b.ins().uextend(types::I64, p);
            let p = b.ins().ishl_imm_u(p, 2);
            b.ins().iadd(self.cpu, p)
        };
        let s_reg = b.ins().iconst(i32t, s as i64);
        let from = phys(b, s_reg);
        let sp = b.ins().load(i32t, t, from, OFF_AR);
        let new_sp = b.ins().iadd_imm_s(sp, -(frame as i64));
        let d = b.ins().ishl_imm_u(callinc, 2);
        let d = b.ins().bor_imm_u(d, (s & 3) as i64);
        let to = phys(b, d);
        b.ins().store(t, new_sp, to, OFF_AR);

        // Rotate, and the bookkeeping that follows.
        let nwb = b.ins().iadd(wb, callinc);
        let nwb = b.ins().band_imm_u(nwb, 15);
        b.ins().store(t, nwb, self.cpu, OFF_WINDOWBASE);
        let bit = b.ins().ishl(one, nwb);
        let ws = b.ins().bor(ws, bit);
        b.ins().store(t, ws, self.cpu, OFF_WINDOWSTART);
        let ws2 = b.ins().ishl_imm_u(ws, 16);
        let ws2 = b.ins().bor(ws, ws2);
        let shift = b.ins().iadd_imm_s(nwb, 1);
        let shift = b.ins().band_imm_u(shift, 15);
        let hazard = b.ins().ushr(ws2, shift);
        let hazard = b.ins().band_imm_u(hazard, 7);
        let none = b.ins().iconst(i32t, 0);
        let hazard = b.ins().select(real, hazard, none);
        b.ins().istore8(t, hazard, self.cpu, OFF_WINDOW_HAZARD);
        let size_at = b.ins().uextend(types::I64, nwb);
        let size_at = b.ins().iadd(self.cpu, size_at);
        b.ins().istore8(t, callinc, size_at, OFF_WINDOW_CALLSIZE);
        let ps = b.ins().band_imm_u(ps, !(0xFi64 << ps::OWB_SHIFT));
        let owb = b.ins().ishl_imm_u(wb, ps::OWB_SHIFT as i64);
        let ps = b.ins().bor(ps, owb);
        b.ins().store(t, ps, self.cpu, OFF_PS);

        // The chain's guard for the new hazard, as a helper's refresh sets
        // it.
        let woe = b.ins().band_imm_u(woe, 1);
        let not_excm = b.ins().band_imm_u(not_excm, 1);
        let checked = b.ins().band(woe, not_excm);
        let checked = b.ins().select(hazard, checked, none);
        let lcount = b.ins().load(i32t, t, self.cpu, OFF_LCOUNT);
        let looping = b.ins().icmp_imm_u(IntCC::NotEqual, lcount, 0);
        let looping = b.ins().uextend(i32t, looping);
        let guard = b.ins().bor(looping, checked);
        b.ins().istore8(t, guard, self.ctx, CTX_GUARD);

        self.load_registers(b);

        // The rest of the block against the new window: a register in a
        // live window would fault there (the interpreter's access check).
        let need = insns[1..].iter().map(|r| r.need).max().unwrap_or(0);
        if need != 0 {
            let hits = b.ins().band_imm_u(hazard, (1i64 << need) - 1);
            let fault = b.ins().select(hits, checked, none);
            let leave = b.create_block();
            let on = b.create_block();
            b.set_cold_block(leave);
            b.ins().brif(fault, leave, &[], on, &[]);

            // The next instruction faults: a window trap, run in the
            // chain. A later one: the interpreter runs on to it.
            b.switch_to_block(leave);
            let first = insns[1].need;
            if first != 0 {
                let hits = b.ins().band_imm_u(hazard, (1i64 << first) - 1);
                let trap = b.ins().select(hits, checked, none);
                let at_trap = b.create_block();
                let later = b.create_block();
                b.set_cold_block(at_trap);
                b.set_cold_block(later);
                b.ins().brif(trap, at_trap, &[], later, &[]);

                b.switch_to_block(at_trap);
                self.exit_trap(b, insns, 1);

                b.switch_to_block(later);
            }
            self.exit_after(b, insns, 0);

            b.switch_to_block(on);
        }
    }

    /// A hook as its dispatch runs it, then on to the caller: arguments and
    /// the result in the registers PS.CALLINC places, the return address
    /// from the window's a0 (as the hook's `ret`). The PC stays written.
    fn native(&mut self, b: &mut FunctionBuilder, i: usize, insn: &Insn, stub: NativeStub) {
        let t = Self::trusted();
        let i32t = types::I32;
        let ps = b.ins().load(i32t, t, self.cpu, OFF_PS);
        let wb = b.ins().load(i32t, t, self.cpu, OFF_WINDOWBASE);
        let callinc = b.ins().ushr_imm_u(ps, ps::CALLINC_SHIFT as i64);
        let callinc = b.ins().band_imm_u(callinc, 3);
        let first = b.ins().ishl_imm_u(callinc, 2);
        let reg = |b: &mut FunctionBuilder, logical: Value| {
            let base = b.ins().ishl_imm_u(wb, 2);
            let p = b.ins().iadd(base, logical);
            let p = b.ins().band_imm_u(p, 63);
            let p = b.ins().uextend(types::I64, p);
            let p = b.ins().ishl_imm_u(p, 2);
            b.ins().iadd(self.cpu, p)
        };

        match stub {
            NativeStub::SetIntlevel => {
                let arg = b.ins().iadd_imm_s(first, 2);
                let arg = reg(b, arg);
                let level = b.ins().load(i32t, t, arg, OFF_AR);
                b.ins().store(t, ps, arg, OFF_AR);
                let level = b.ins().band_imm_u(level, 0xF);
                let new = b.ins().band_imm_s(ps, !0xF);
                let new = b.ins().bor(new, level);
                // The return clears PS.CALLINC (already clear when 0).
                let new = b.ins().band_imm_s(new, !(3i64 << ps::CALLINC_SHIFT));
                b.ins().store(t, new, self.cpu, OFF_PS);

                // The interrupt check does something only with an enabled
                // interrupt pending: then it is the dispatch's to make.
                let pending = b.ins().load(i32t, t, self.cpu, OFF_INTERRUPT);
                let enabled = b.ins().load(i32t, t, self.cpu, OFF_INTENABLE);
                let due = b.ins().band(pending, enabled);
                let side = b.create_block();
                let cont = b.create_block();
                b.set_cold_block(side);
                b.ins().brif(due, side, &[], cont, &[]);

                b.switch_to_block(side);
                let yes = b.ins().iconst(types::I8, 1);
                b.ins().store(t, yes, self.cpu, OFF_IRQ_CHECK);
                b.ins().store(t, yes, self.ctx, CTX_GUARD);
                b.ins().jump(cont, &[]);

                b.switch_to_block(cont);
            }
        }

        let link = reg(b, first);
        let link = b.ins().load(i32t, t, link, OFF_AR);
        let to = b.ins().band_imm_u(link, 0x3FFF_FFFF);
        let to = b.ins().bor_imm_u(to, 0x4000_0000);
        self.exit_dynamic(b, i, to, insn.pc);
    }

    /// RETW when the caller's window is live and a0 holds the call size;
    /// otherwise (an underflow, or a frame from before the window ABI) the
    /// block ends before it, for the interpreter.
    fn retw(&mut self, b: &mut FunctionBuilder, insns: &[Insn], i: usize) {
        let t = Self::trusted();
        let insn = insns[i];
        let a0 = self.get(b, 0);
        let n = b.ins().ushr_imm_s(a0, 30);
        let wb = b.ins().load(types::I32, t, self.cpu, OFF_WINDOWBASE);
        let ret_wb = b.ins().isub(wb, n);
        let ret_wb = b.ins().band_imm_s(ret_wb, 0xF);
        let ws = b.ins().load(types::I32, t, self.cpu, OFF_WINDOWSTART);
        let live = b.ins().ushr(ws, ret_wb);
        let live = b.ins().band_imm_s(live, 1);
        let sized = b.ins().icmp_imm_s(IntCC::NotEqual, n, 0);
        let live = b.ins().icmp_imm_s(IntCC::NotEqual, live, 0);
        let fast = b.ins().band(sized, live);
        let go = b.create_block();
        let slow = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(fast, go, &[], slow, &[]);

        // The interpreter runs the RETW: an underflow (or an exception),
        // as a window trap.
        b.switch_to_block(slow);
        self.exit_trap(b, insns, i);

        b.switch_to_block(go);
        let one = b.ins().iconst(types::I32, 1);
        let mine = b.ins().ishl(one, wb);
        let ws = b.ins().band_not(ws, mine);
        b.ins().store(t, ws, self.cpu, OFF_WINDOWSTART);
        b.ins().store(t, ret_wb, self.cpu, OFF_WINDOWBASE);

        // window_hazard_refresh: WINDOWSTART bits for the three windows
        // after the new base, with real window vectors.
        let ws2 = b.ins().ishl_imm_s(ws, 16);
        let ws2 = b.ins().bor(ws, ws2);
        let shift = b.ins().iadd_imm_s(ret_wb, 1);
        let shift = b.ins().band_imm_s(shift, 0xF);
        let hazard = b.ins().ushr(ws2, shift);
        let hazard = b.ins().band_imm_s(hazard, 7);
        let real = b
            .ins()
            .uload8(types::I32, t, self.cpu, OFF_REAL_WINDOW_VECTORS);
        let zero = b.ins().iconst(types::I32, 0);
        let hazard = b.ins().select(real, hazard, zero);
        b.ins().istore8(t, hazard, self.cpu, OFF_WINDOW_HAZARD);

        // The chain's guard for the new hazard, as ENTRY sets it.
        let ps = b.ins().load(types::I32, t, self.cpu, OFF_PS);
        let woe = b.ins().ushr_imm_u(ps, 18);
        let excm = b.ins().ushr_imm_u(ps, 4);
        let checked = b.ins().band_not(woe, excm);
        let checked = b.ins().band_imm_u(checked, 1);
        let checked = b.ins().select(hazard, checked, zero);
        let lcount = b.ins().load(types::I32, t, self.cpu, OFF_LCOUNT);
        let looping = b.ins().icmp_imm_u(IntCC::NotEqual, lcount, 0);
        let looping = b.ins().uextend(types::I32, looping);
        let guard = b.ins().bor(looping, checked);
        b.ins().istore8(t, guard, self.ctx, CTX_GUARD);

        let pc = b.ins().band_imm_s(a0, 0x3FFF_FFFF);
        let pc = b.ins().bor_imm_s(pc, (insn.next() & 0xC000_0000) as i64);
        self.exit_dynamic(b, i, pc, insn.pc);
    }

    /// S32C1I: store `v` if the word equals SCOMPARE1; `v` gets the old word.
    /// A miss on a spinlock the other core holds is a handoff, which ends the
    /// block, as it ends the interpreter's batch.
    fn s32c1i(
        &mut self,
        b: &mut FunctionBuilder,
        insns: &[Insn],
        i: usize,
        v: u8,
        base: u8,
        off: u32,
    ) {
        let t = Self::trusted();
        let base_v = self.get(b, base);
        let addr = b.ins().iadd_imm_s(base_v, off as i64);
        let old = self.load(b, insns, i, addr, 4, false);
        let expect = b.ins().load(types::I32, t, self.cpu, OFF_SCOMPARE1);
        let new = self.get(b, v);

        let hit = b.ins().icmp(IntCC::Equal, old, expect);
        let write = b.create_block();
        let miss = b.create_block();
        let join = b.create_block();
        b.ins().brif(hit, write, &[], miss, &[]);

        b.switch_to_block(write);
        self.store(b, insns, i, addr, new, 4);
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
        let yes = b.ins().iconst(types::I8, 1);
        b.ins().store(t, yes, self.cpu, OFF_CORE_HANDOFF);
        self.set(b, v, old);
        self.exit_after(b, insns, i);

        b.switch_to_block(join);
        self.set(b, v, old);
    }

    /// A helper the block may carry on after: the interpreter runs it, and
    /// [`helpers::step`] says whether the machine can still run the rest of
    /// the block. If not, the block returns, as after its last instruction.
    fn helper_step(&mut self, b: &mut FunctionBuilder, insns: &[Insn], i: usize) {
        let t = Self::trusted();
        let insn = &insns[i];
        self.store_written(b);
        let pc = b.ins().iconst(types::I32, insn.next() as i64);
        b.ins().store(t, pc, self.cpu, OFF_PC);
        let no = b.ins().iconst(types::I8, 0);
        b.ins().store(t, no, self.cpu, OFF_PC_WRITTEN);
        let prev = b.ins().iconst(types::I32, insn.pc as i64);
        b.ins().store(t, prev, self.cpu, OFF_PREV_PC);
        let ccount = self.ccount_at(b, i);
        b.ins().store(t, ccount, self.cpu, OFF_CCOUNT);

        let rest = &insns[i + 1..];
        let inner = &rest[..rest.len() - 1];
        let cont = Box::leak(Box::new(helpers::Cont {
            next: insn.next(),
            rest: rest.len() as u32,
            need: rest
                .iter()
                .map(|r| {
                    debug_assert!(r.need != NEED_DYNAMIC, "ENTRY only starts a block");
                    r.need as u32
                })
                .max()
                .unwrap_or(0),
            lend_lo: inner.iter().filter_map(Insn::loop_end).min().unwrap_or(1),
            lend_hi: inner.iter().filter_map(Insn::loop_end).max().unwrap_or(0),
        }));
        let raw = b.ins().iconst(types::I32, insn.raw as i64);
        let len = b.ins().iconst(types::I32, insn.len as i64);
        let cont = b
            .ins()
            .iconst(self.ptr, cont as *const helpers::Cont as i64);
        let callee = self.helper_ptr(b, helpers::step as *const () as usize);
        let call =
            b.ins()
                .call_indirect(self.step_sig, callee, &[self.ctx, self.cpu, raw, len, cont]);
        let go = b.inst_results(call)[0];

        let leave = b.create_block();
        let on = b.create_block();
        b.set_cold_block(leave);
        b.ins().brif(go, on, &[], leave, &[]);

        b.switch_to_block(leave);
        let k = b.ins().iconst(types::I32, (i + 1) as i64);
        b.ins().return_(&[k]);

        b.switch_to_block(on);
        self.load_registers(b);
    }
}
