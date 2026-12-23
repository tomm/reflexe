# Cranelift: a tail convention without callee-saved registers

Created: 2026-12-17. Not applied: reflexe uses stock `cranelift-codegen`.

## The cost

Blocks chain by tail calls, and only `CallConv::Tail` may make them. On
x86-64, `Tail` keeps SysV's callee-saved registers, so every block that the
register allocator lets touch `rbx` or `r12`–`r15` saves them in its
prologue and restores them before every `ret` and every tail call. Nearly
every block does: a lone RETW block saved all five, and a 19-instruction
block carried five copies of the five restores. Nothing needs them
preserved: the only caller that is not a block is the `Enter` trampoline.

## The patch

`cranelift-tail-no-callee-saves.diff`, against `cranelift-codegen` 0.138.1,
`src/isa/x64/abi.rs`:

- `compute_frame_layout`: `Tail` functions save no registers, as `Winch`.
- `get_regs_clobbered_by_call`: a (non-exception) call to a `Tail` function
  clobbers every register. Cranelift counts a call's clobbers among the
  caller's, so `Enter` (SysV) then saves `rbx` and `r12`–`r15` itself, once
  per entry from Rust, instead of every block saving them.

Helpers that blocks call are SysV, so they still preserve those registers
for the block. Use it with `[patch.crates-io]` and a copy of the crate:

```toml
[patch.crates-io]
cranelift-codegen = { path = "vendor/cranelift-codegen" }
```

Rust warns that the old `CallConv::Tail` arm of the `match` in
`compute_frame_layout` is now unreachable.

## Measured

On top of packed code memory (PLAN.md, M7 "Per-block overhead"), idle
steady state, `REFLEXE_JIT_SYNC=1`, two rounds each:

| | idle | busy | code |
|-|------|------|------|
| stock | 3.79 | 3.73 | 1541 bytes a block |
| patched | 3.63 | 3.58 | 1405 bytes a block |

Gcycles per emulated second: idle −4.5%, busy −3.5%, code −9%. Before
packing, with layout noise, it measured about −3% on both.

## Why it is not applied

It means carrying a patched copy of `cranelift-codegen` and redoing the
patch at every Cranelift upgrade. An upstream option for a tail convention
without callee-saves would remove the need.

## What is done instead (2026-12-23)

Stock Cranelift has a convention like the patched one: `CallConv::Winch`
saves no registers, as long as every argument and the result are in
registers. Traces and stubs use it in x86-64 release builds (`CHAIN_CONV` in
`src/jit/emit.rs`), with `Enter` keeping the callee-saved registers for Rust.

Officially, only `Tail` functions may make tail calls. In 0.138.1 just the
verifier and a debug assertion say so, and release builds have neither, so
this rests on behaviour that Cranelift does not promise:

- After a Cranelift upgrade, run the whole suite in release before trusting
  it. If it breaks, set `CHAIN_CONV` to `Tail`: all works the same, slower.
- Debug builds and other architectures use `Tail`.
