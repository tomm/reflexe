# reflexe initial plan

Created: 2026-12-11

Goal (see `specification.md`): a Rust partial port of flexe with an LX6 core,
a Cranelift JIT, and only the ESP32 peripherals/features the Agon VDP firmware
uses, with a harness that runs `agon-vdp/.pio/build/esp32dev/firmware.bin`.

## Decisions

- **Equivalence target: instruction-level lockstep** with flexe's interpreter.
  This requires matching its batch scheduling and dual-core timing exactly
  (see "Reference usage" below).
- **Trace tooling** lives in `tools/flexe-trace/`, a C harness built against
  the existing `flexe-agon-emulator/build/flexe-core/libxtensa-emu-lib.a`.
  `flexe-agon-emulator` (a symlink to another repo) is never modified.
- **JIT dependency:** Cranelift (`cranelift-codegen`, `cranelift-frontend`,
  `cranelift-jit`, `cranelift-module`, `cranelift-native`).

## Reference usage (from `flexe-agon-emulator/adapter/flexe_vdp.c`)

- Session config: `bin_path` and `native_freertos=1`, with no ROM ELF. The
  firmware runs its own FreeRTOS, and ESP32 ROM functions are handled by
  flexe's C ROM stubs (`rom_stubs.c`). Only the stubs Agon actually calls need
  porting.
- Run loop: `run_core(0, 10000)` then `post_batch(10000)`, plus an extra core-1
  batch first whenever RTC interrupt bit 5 is set at `0x3ff48044`. Both cores
  share the CCOUNT timeline.
- Peripherals Agon depends on:
  - UART2: link to the eZ80 (RX injection, TX callback).
  - UART0: debug log, plus ASCII key injection.
  - I2S1 DMA: VGA scanout, decoded from the H/V sync bits.
  - I2S0 DMA: 16-bit mono audio.
  - RTC/ULP and RTC GPIO pads: PS/2 keyboard on GPIO32/33, mouse on GPIO26/27.
- Other hooks:
  - ISYNC hook for IRAM code coherence (`0x40070000`, length `0x50000`).
  - Counters reported in `stats.json`.
- `adapter/ulp.c` and `adapter/ps2.c` are Agon-specific (ULP FSM execution and
  the PS/2 device models) and are ported too.
- Out of scope: Wi-Fi, BT, display/touch stubs, SD, crypto stubs, S3/other
  targets, savestates and AOT.

## Milestones

### M0 – Measure exactly what Agon uses (`tools/flexe-trace/`)

- Build a C harness linked against `libxtensa-emu-lib.a`, using the same
  session config and batch loop as `flexe_vdp.c` but with the interpreter.
- It wraps the per-page MMIO handler table (`mem->mmio`), `cpu->pc_hook` and
  `xtensa_step()` to record:
  - which MMIO registers are read or written (address, width, counts);
  - which ROM stubs are hit;
  - an opcode histogram;
  - optionally, a compact binary per-instruction trace (core, pc, insn,
    changed registers, CCOUNT), in a format reflexe will also write.
- Run it to fixed checkpoints: boot, the first video frame, and a VDU general
  poll answer.
- Commit the coverage report. Those lists define the porting scope.

#### M0 results (2026-12-11)

Tooling is in `tools/flexe-trace/`:

- `build.sh` copies the reference's patched `build/flexe-source`, applies
  `trace-hook.patch` (one opt-in per-instruction observer) and builds
  `target/flexe-trace/flexe-trace`.
- `run-coverage.sh` runs the `scenario.py` workload and refreshes
  `coverage/`. The workload is a boot general poll, text, modes 1/0/3/8/1,
  line and circle drawing, a sound note, a bell, a key press and a final poll.
- `dump_trace.py` prints a binary trace as text.

Findings:

- **The reference is deterministic.** Repeated runs produce byte-identical
  output.
- **Poll-spin changes timing.** flexe's poll-spin collapse (fast path only)
  shifts timing slightly: the firmware's log timestamp moves by 2 ms, though
  VDP output and frames are unchanged. Its cached dispatch is exactly
  equivalent. **The lockstep reference is therefore the flexe interpreter
  with poll-spin disabled**, which is also the only mode that can be traced
  per instruction. reflexe does not implement poll-spin. It may later add an
  equivalent fast path, as long as lockstep traces are unaffected.
- **Peripheral blocks touched** (`coverage/mmio-blocks.tsv`): DPORT
  (including the cache MMU table), UART0, UART2, SPI0, SPI1 (flash), SPI2
  (2 accesses), GPIO, IO_MUX, RTC_CNTL, RTCIO, SENS, I2S0, I2S1, EFUSE,
  TIMG0, TIMG1, SYSCON and RNG. There are no unhandled MMIO accesses and no
  unmapped accesses.
- **Stubs hit** (`coverage/romstubs.tsv`): 49 PC hooks, with no unregistered
  ROM calls and no real ROM code executed. They fall into these groups:
  - ets/cache/efuse/rtc helpers;
  - `intr_matrix_set` and `gpio_matrix_in`/`gpio_matrix_out`;
  - `rom_i2c_*` (APLL/regi2c);
  - libgcc 64-bit integer and soft-double routines;
  - crc32/md5;
  - `_xtos_set_intlevel`;
  - window overflow/underflow 4/8 vector hooks;
  - firmware-address hooks found by flexe's firmware scan: `newlib_memcmp`,
    `cpu_hal_set_watchpoint` and `esp_timer_get_time`.
- **Instructions** (`coverage/opcodes.tsv`, `coverage/sregs.tsv`): 136 core
  mnemonics, covering:
  - windowed ABI;
  - loops;
  - MUL32, MUL16 and DIV32;
  - S32C1I;
  - MAC16, but only through context save/restore;
  - a handful of single-precision FP ops;
  - L32E/S32E, RFE/RFI/RFWO/RFWU, WAITI and WITLB/WDTLB.
  Special registers in use include PRID, PS, SCOMPARE1, EPC/EPS/EXCSAVE 1–2,
  CPENABLE, INTENABLE/INTSET/INTCLEAR, loop registers, ACC/MR, BR, SAR,
  CCOUNT/CCOMPARE0, DBREAKA1/DBREAKC1, MEMCTL, VECBASE and user registers
  231/234/235/236.
- **Speed:** interpreted reference throughput is about 36 MIPS (fast path) and
  about 20 MIPS when observed.
- **Trace size:** with `--hash-every 4096`, traces are about 1 byte per
  instruction compressed. A full boot to the last poll is about 430M
  instructions.

### M1 – Crate skeleton and API shape

One crate to start, with modules that mirror flexe:

- `mem`: IRAM/DRAM/RTC memory, the flash cache MMU set up from the image
  header, and an MMIO page table of trait objects.
- `loader`: ESP image and segment parsing.
- `cpu`: an `XtensaCpu` state struct. The register file, PC, PS, SAR, loop
  registers, `windowbase`/`windowstart` and similar fields are `#[repr(C)]` at
  fixed offsets, so JIT code can address them directly.
- `session`: `Session::new(Config)`, `cpu(core)`, `mem()`, `periph()`,
  `run_core(core, max)` and `post_batch(n)`, roughly matching flexe's names
  and meaning.

**Status: done, except `run_core` and `post_batch`.** These need the
interpreter and peripherals, so they arrive with M2 and M3.

- The modules are `target`, `mem`, `bus`, `periph` (registry plus the DPORT
  flash MMU tables), `loader`, `rom` and `cpu`. `bus` adds the RAM → MMIO →
  unmapped access path.
- Guest memory is one arena, and the page table holds arena offsets.
- Peripherals are dispatched per 4 KiB page through `periph::Device`. Masked
  and plain writes keep flexe's argument conventions.
- `rom` holds the guest-memory effects of flexe's ROM-stub construction:
  `g_ticks_per_us_pro` and the PHY ROM function table at 0x50001900.
- Checked against flexe: `flexe-trace --dump-initial F` describes the machine
  just before its first instruction. That means SHA-256 of each backing, the
  page map as runs, and both cores' reset state.
  `tests/golden/flexe-initial-state.txt` stores that output.
  `tests/initial_state.rs` requires reflexe to reproduce it exactly, and it
  does.

### M2 – Interpreter (reference engine and the JIT's fallback)

- Port the decoder and interpreter from `xtensa.c`, covering only the opcodes
  M0 finds. Expected areas:
  - core ALU and branches;
  - windowed calls, with real window overflow/underflow vectors;
  - zero-overhead loops;
  - MUL/DIV and S32C1I;
  - special registers;
  - exceptions and interrupt levels;
  - CCOMPARE timers and WAITI;
  - FP, if M0 shows it is used.
- Unit tests for each instruction group.
- A trace-diff tool comparing reflexe with the M0 traces. It reports the first
  divergence with context.

**Status: done.** reflexe's interpreter follows flexe instruction for
instruction through 3 emulated seconds of the Agon firmware: 177.9M dispatches
on both cores, including boot, the console enable and 152 VGA frames.

- `interp` is a port of `xtensa.c`. It covers the decoder and
  `xtensa_step_impl`, the accelerated `xtensa_run`, timers and interrupts.
  Window handling is complete in both modes: the guest's own vectors with the
  per-instruction live-window check, and the synthesized spill/fill that runs
  before VECBASE moves. FP and MAC16 are in.
- flexe's behaviour is kept exactly where it departs from the ISA. NSA returns
  the clz of the sign-normalized value. Float-to-int overflow gives x86
  results. RFI deliberately skips the interrupt re-check.
- `interp::fast_window_vector` ports flexe's native run of the six canonical
  window vectors. It is the first ROM-stub-layer piece; M3 adds the rest.
- `trace` reads flexe-trace's version 2 format, and `replay` drives reflexe
  from a full-state trace. Until M3, the trace stands in for the parts not
  modelled yet:
  - MMIO reads return the recorded values, and MMIO writes are checked
    against the trace.
  - ROM stubs take flexe's results: the RAM words they wrote (journalled
    with flexe's write journal) and the whole CPU state afterwards. Canonical
    window vectors are the exception; reflexe runs them itself.
  - Interrupt-line changes and ULP writes to RTC memory are applied when
    they happened. Interrupts raised during a core's own instruction are taken
    at its retire; changes made from outside wait for that core's next
    instruction, as in flexe.
  - Clock syncs at batch boundaries and WAITI wakes use flexe's
    `xtensa_advance_idle_cycles`.
- The trace format gained three records for this: IRQ, RAMW and HOOKST (the
  state after a stub). The harness also invalidates predecoded IRAM on ISYNC,
  as the adapter does.
- Tools: `trace-diff FIRMWARE TRACE[.zst] [N]` prints the first divergence,
  the state words that differ and the recent dispatches. `tests/lockstep.rs`
  records 40M cycles and replays them, in about 10 s. Unit tests for each
  instruction group are in `src/interp/tests.rs`, from toolchain-assembled
  programs.

### M3 – Peripherals and ROM stubs (only those on M0's list)

Likely set:

- DPORT: interrupt matrix, APP CPU release, cache/MMU control.
- UART0 and UART2.
- GPIO and IO_MUX.
- RTC_CNTL, RTCIO and SENS (used by the ULP).
- TIMG0/1 (including watchdogs) and the FRC timer.
- I2S0 and I2S1, with their DMA descriptor chains and APLL/clock rates.
- EFUSE and the SPI flash controller (reads, and NVS writes if used).
- The ROM stubs in M0's hit list.
- The `ulp.c` and `ps2.c` ports.

Done when the firmware boots and the lockstep trace diff passes past the first
full VGA frame.

Status (in progress):

- The replay is now hybrid. reflexe runs every ROM stub the firmware hits
  itself (`src/stubs/`) and checks its result, the state it leaves and the
  RAM it writes against the trace. The ported device models are shadowed: each
  of their reads is checked against flexe's recorded value, which the replay
  still uses until every model is ported. Interrupt lines still come from the
  trace.
- Devices live in one `Peripherals` value, as in flexe. They reach the cores
  through `CoreLink`: each core publishes its CCOUNT at every dispatch, and
  takes the interrupt lines and device events the models set. Ported so far:
  the interrupt matrix, DPORT and TIMG0/1 (timers, watchdog registers, RTC
  calibration, LACT), plus `esp_timer_get_time` over LACT.
- Trace format v4. HOOK records carry the batch room. BATCH records carry
  both cores' CCOUNT, which flexe advances in idle batches without
  dispatching, and both LACT counters. The replay idles cores to those values
  (firing timers only at events, as `run_halted` does) and checks LACT at
  every boundary.
- I2S0/1 are ported, with lldesc DMA and descriptor completions as device
  events. flexe's continuous LEDC and MCPWM event passes are reproduced as
  kick-only sources, because their kicks recompute the other core's next
  event (BUGS.md 14).
- Every MMIO page the firmware touches is now modelled:
  - UART0/1/2: an instant TX, a 128-byte RX FIFO, and the RX timeout as a
    deferred event (flexe's DEFERRED source).
  - GPIO and the GPIO matrix, and IO_MUX.
  - The RTC page: RTC_CNTL, RTCIO (sharing pads with GPIO), SENS and RTC_I2C.
  - EFUSE, SYSCON, the WDEV RNG.
  - SPI0/1: NOR flash read, program and erase into both flash backings, and
    quad PSRAM.
  - SPI2/3: the register file only; nothing is attached to them.
  The pages left unported are ones the firmware never touches (`UNPORTED` in
  `periph/mod.rs`).
- Trace format v5 adds GPIOIN and ULPWAKE. The harness's PS/2 and ULP
  models change pad levels and RTC interrupts through calls rather than MMIO.
  The harness compiles them with those calls redirected through recording
  wrappers. The replay applies them, along with the ULP's and harness's MMIO
  writes, and checks their MMIO reads against the models.
- Three traces replay without divergence:
  - 100M cycles;
  - 400M cycles with UART2 input (`target/m3/uart.bin.zst`);
  - 720M cycles: 177.9M dispatches, 152 VGA frames and 375k stub calls, all
    run natively.
- Interrupts now come from the models. The replay checks the device lines
  of every IRQ record against them. A core in WAITI wakes on its own pending
  interrupt, which must come at the CCOUNT where flexe woke it.
- The ULP coprocessor (`periph/ulp.rs`) and the Agon's PS/2 ports
  (`agon/ps2.rs`) are ported from the adapter's `ulp.c` and `ps2.c`. The
  replay runs them after each batch, as flexe-trace does. Everything they do
  is checked against the trace, in order: their MMIO accesses, pad levels,
  ULP wakes and RTC slow memory writes.
- `trace-diff --trace-driven` keeps the old mode for debugging, taking
  interrupts and the ULP's and PS/2 devices' effects from the trace.

**Status: done.** All three traces replay without divergence with
everything from reflexe's own models:
- 100M cycles;
- 400M cycles with UART2 input: 1.75M ULP instructions, and the PS/2
  keyboard's reset handshake with the firmware;
- 720M cycles: 152 VGA frames, 3.6M ULP instructions.
The trace now supplies only the MMIO values that the models must match.
The models' own values would be identical, so a free-running engine (M4)
can use them.

### M4 – Harness (`reflexe-agon` binary)

- Headless runner with the same environment/CLI options as the adapter:
  firmware path, `SECONDS`, `DONE`, `KEYS`, `MOUSE` and an artifacts directory.
- It writes the same artifacts as the reference: `vdp-to-mos.bin`,
  `esp32-uart0.log`, `final.ppm`, `audio.raw` and `stats.json`. Each run can
  then be compared byte for byte with a reference run.
- Later: a `cdylib` exporting Fab's VDP ABI (`vdp_setup`, `vdp_loop`,
  `z80_send_to_vdp`, `copyVgaFramebuffer`, …) so reflexe can replace
  `flexe-vdp.so` in the real emulator.

**Status: done.** `reflexe-agon` runs the firmware free, with no trace,
and its artifacts match flexe's byte for byte.

- `Session::run_core` and `Session::post_batch` are the batch loop of
  `flexe_session.c` in native-FreeRTOS mode. The loop releases and starts the
  APP CPU, runs it for up to the PRO CPU's lead, and then shares the later
  `cycle_count`. Sleep and reset requests stop the run with an error; the
  Agon firmware makes neither.
- `agon::vdp::Vdp` is the adapter's `vdp_loop`, run as flexe-trace runs it:
  - no eZ80; MOS's UART2 bytes come from a file;
  - the same console-mode hack at 300M cycles (VDU 23,0,&FE,1, now
    opt-in: `Options::serial_console`, off as on hardware), and UART2
    admission from 302.4M;
  - the APP CPU's RTC service runs first;
  - key and mouse scripts, then the ULP and PS/2.
  `agon::vga` decodes I2S1's pixel stream into frames, as `capture_vga`
  does.
- Options are flexe-trace's flags, falling back to the adapter's
  `AGON_FLEXE_*` variables (plus `AGON_FLEXE_UART2_IN`). The artifacts are
  `vdp-to-mos.bin`, `mos-to-vdp.bin`, `esp32-uart0.log`, `audio.raw`,
  `final.ppm`, and `stats.json` in the adapter's format. `isync` and
  `code_invalidations` are 0, as there is no code cache yet. `keys` counts
  host key events, of which a headless run has none.
- flexe-trace gained `--mouse` and `audio.raw`. Trace format v6 records
  scripted keys and mouse events (KEY, MOUSE, MOUSEON), and the replay feeds
  them to its PS/2 devices before the board runs.
- `reflexe-agon --check-trace TRACE` checks a free run against a flexe-trace
  full-state trace. It compares every dispatch's state, plus both cores'
  cycles, CCOUNT and LACT at every batch boundary. This found the two bugs
  the replay could not show, because the replay idles cores to recorded
  times:
  - a halted core missed interrupt lines raised while it slept;
  - CCOUNT idled in WAITI was not published to the devices.
- Results against `flexe-trace --no-poll-spin`:
  - The M0 scenario (text, five modes, drawing, sound, a key press, mouse
    movement, final poll; 632.9M cycles, 122 frames, 272M instructions)
    produces identical VDP output, UART0 log, audio and final frame, and
    the same cycles and frames.
  - The 400M-cycle UART2 run matches its trace dispatch for dispatch.
  `tests/agon.rs` runs the scenario on both and requires identical
  artifacts.
- A full-state trace of the scenario (`target/m4/scenario.bin.zst`) also
  replays without divergence: 266.7M dispatches, with keys, mouse and sound.
  Its sound exposed two replay-only faults, both fixed:
  - IRQ records were checked before the replay had idled a WAITI core to
    the point where flexe noted them. They are now checked once it catches
    up.
  - A native stub's interrupt-line changes were compared before they
    reached the core's state.
- Speed: the interpreter runs at about 43 MIPS; the M0 scenario takes
  8.2 s, against 7.0 s for flexe's interpreter with cached dispatch.

### M5 – Cranelift JIT

- Translation unit: a guest basic block of up to about 64 instructions (as in
  flexe), compiled once it has run often enough. Lookup is a hash keyed by PC.
- State: the block works on the `#[repr(C)]` CPU struct through a pointer. The
  register-window base is loaded once per block, and Cranelift keeps values in
  host registers within the block.
- Memory: inline fast paths for DRAM and IRAM, and a helper call for MMIO and
  flash-cache addresses.
- Timing: each block adds its instruction count to CCOUNT and `cycle_count`.
  Before a block runs, it checks the interrupt and timer deadline, matching
  flexe's `jit_chain_limit`.
- Interpreter fallback at first for rare or complex instructions: ENTRY/RETW,
  exceptions, special-register writes that change interrupt state, WAITI, and
  anything not yet translated. These then move into the JIT one at a time.
- Invalidation on ISYNC or IRAM writes, using the adapter's shadow-compare
  approach.
- Verify mode: run each block on both the JIT and the interpreter and compare
  state, like flexe's `jit_set_verify`.

Done when JIT runs produce the same artifacts as interpreter runs, and boot to
the first frame is faster than flexe's interpreter.

**Status: done.** `reflexe-agon` runs the JIT by default (`--engine
jit|interp`, or `AGON_FLEXE_ENGINE`). Its artifacts are identical to the
interpreter's and to flexe's, and it boots to the first frame in 0.20 s,
against 0.25 s for flexe's interpreter and 0.24 s for reflexe's.

- A block leaves the machine exactly as the interpreter would have. The
  block function returns how many instructions it ran, k. It retires the
  first k − 1 itself and stores PC, `prev_pc`, `pc_written`, CCOUNT and the
  registers it wrote. The interpreter's own `finish_dispatch` then retires
  the last one: the loop back-edge, timers and the interrupt check.
- A block runs only where nothing could tell the difference:
  - no hook at its entry, no breakpoints, no pending interrupt check;
  - no timer event due before its last instruction;
  - room for it in the batch.
  A window-overflow hazard or a zero-overhead loop end inside the block cuts
  it short to a variant of that length.
- Blocks are superblocks of up to 64 instructions. Conditional branches leave
  through side exits; jumps, calls, returns and helpers end a block. They are
  compiled per window class: WINDOWBASE ≤ 12 uses one contiguous register
  base, and 13–15 each get their own offsets.
- Lookup is a direct-mapped table over a hash map, keyed by PC and window
  class. Each entry counts executions until its PC is hot (1000 by default,
  `REFLEXE_JIT_THRESHOLD`).
- Compilation runs on a background thread (`REFLEXE_JIT_SYNC` compiles in
  line instead). Until the code arrives the interpreter runs the block, so
  when it arrives changes only the speed, never the run. The worker sees only
  decoded instructions, never guest memory, and the emulation itself stays
  single-threaded. Cranelift's optimiser is off by default
  (`REFLEXE_JIT_OPT`): it cost more to compile than it saved.
- Native: ALU, shifts, SAR, multiply and divide, moves, constants, loads and
  stores, branches, jumps and calls. L32R is folded into a constant. Anything
  else, including ENTRY/RETW, special registers, exceptions and WAITI, ends
  the block in a call to the interpreter's `execute`. BREAK is never
  translated.
- Memory: loads and stores go inline through the page table into the arena.
  An unmapped page (MMIO), or a store to a page holding translated code,
  leaves the block before that instruction, and the interpreter executes it.
- Coherence: memory marks the arena pages holding translated code and folded
  literals. Any write to one, whether by the CPU, DMA, a ROM stub or a flash
  program or erase, drops its blocks before the next lookup. A page-table
  remap flushes everything. This replaces the adapter's shadow compare, and
  catches every write path.
- Verification, in place of a run-time verify mode:
  - `jit::tests` runs 5000 random blocks on the JIT and the interpreter and
    compares the full CPU state and all memory. This includes random
    LCOUNT/LEND, window classes and unmapped addresses.
  - `--check-trace` with the JIT matches flexe's full-state traces: the M0
    scenario and the 400M-cycle UART2 run. The JIT reports the state before
    each block, then the instructions it ran unseen.
  - `tests/agon.rs` runs the M0 scenario on both engines against flexe.
- Speed: the M0 scenario takes 3.1 s with the JIT, against 7.0 s on
  reflexe's interpreter and 7.0 s on flexe's. The JIT runs about 87% of
  instructions. The rest are mostly FreeRTOS critical sections (RSIL,
  RSR, S32C1I, ENTRY/RETW) handled through helpers.
- The interpreter got faster along the way: a hook filter took the M0
  scenario from 8.2 s to 7.0 s.
- MAC16's MR operand index is now masked. The fuzz test found that flexe
  reads out of bounds there (BUGS.md row 29).

### M6 – Performance and polish

- Block chaining.
- Keeping hot registers in host registers across chained blocks.
- Profiling.
- The `cdylib` integration from M4.
- From M5: native RSR (PRID, CCOUNT and plain registers), RSIL and S32C1I
  mid-block, and ENTRY/RETW in line. The FreeRTOS critical sections built
  from them are now the commonest code with no block. Each block run costs
  about 60 ns in the wrapper, which chaining would remove.

**Status: done**, except hot registers across chained blocks (below). The
M0 scenario takes 2.3–2.6 s with the JIT (3.1 s at M5, 7.0 s for flexe), and
boot to the first frame 0.19 s. The JIT runs 92% of instructions.

- Chaining: a block's exit jumps straight into the next block by a Cranelift
  tail call through a link slot, while the batch has room and no timer event,
  interrupt check, window hazard or loop end is in the way. Otherwise the
  exit returns to the wrapper as before.
  - Fixed exits are linked when the target is compiled. A slot waiting on a
    queued block is filled when the block arrives.
  - Dynamic exits (JX, CALLX, RET, RETW) cache their last target, PC and
    window class, in the slot. A target that keeps changing stops being
    relinked after 16 tries.
- Native: RSR (PRID, CCOUNT and plain registers), RSIL, S32C1I with the
  core-handoff check, ENTRY at a block's start, and RETW when the caller's
  window is live. Helpers for the rest no longer end a block: the block
  carries on after the helper when nothing it could change is in the way.
- Breakpoints: no block starts at a breakpoint or runs over one. A new
  breakpoint flushes the code.
- Compilation runs on a pool of workers (`REFLEXE_JIT_WORKERS`, default 2).
- Devices: the VGA capture copies the runs between sync edges whole, and I2S
  DMA reads its buffer a page at a time into a reused buffer.
- Profiling: perf works on the JIT. `REFLEXE_JIT_PROFILE` lists the PCs left
  to the interpreter.
- The Rust API for host emulators (`agon::connector`, re-exported at the
  crate root): `reflexe::start(ReflexeConfig)` loads the firmware, starts
  the VDP on its own thread, and returns a `Reflexe` handle (`stop`,
  `join`, `status`) and a `ReflexeConnector`, following rusty-vdp's
  `HostHALConnector`.
  - The connector has VDPSerial channels with `cts()` for the link's flow
    control, a stream of complete `Frame`s, keyboard and mouse events in
    with what the firmware set on the devices out (`KeyboardState`,
    `MouseCommand`), pulled audio (`ReflexeAudio`) and DBGSerial.
  - The differences from rusty-vdp come from emulating the hardware:
    - the ESP32 runs no faster than real time, so CTS matters;
    - the emulated keyboard repeats held keys itself;
    - audio is produced in emulated time rather than when read.
  - All configuration is in `ReflexeConfig`, the JIT's in `JitConfig`. The
    library reads no environment: the binaries and the C ABI translate
    `AGON_FLEXE_*` and `REFLEXE_JIT_*` (`JitConfig::from_env`) into config.
  - `tests/connector.rs` drives it unpaced, two VDPs at once.
- The `cdylib`: `agon::abi` exports Fab's VDP ABI, all 21 symbols of
  `flexe-vdp.so`, with the adapter's `AGON_FLEXE_*` variables, as a client
  of the Rust API.
  - `tests/abi.rs` drives it in process: a general poll, a key through PS/2
    and the ULP, frames, audio and the artifacts.
  - In the real host (`flexe-agon-emulator --vdp target/release/libreflexe.so`),
    a 6-second boot to the MOS prompt sends and receives the same UART bytes
    as `flexe-vdp.so` and ends on the same frame.
  - `AGON_FLEXE_ELF` (and `reflexe-agon --elf`) stops at the panic handlers,
    found by `elf`.
- Verification:
  - The fuzz test now ends blocks in RETW as well. Directed tests cover a
    RETW chain across window classes, breakpoints in translated code, and
    the VGA capture against the pixel-by-pixel loop.
  - Mutating each new check made a test fail.
  - `--check-trace` with the JIT still matches flexe's M0 and 400M-cycle
    traces. `tests/agon.rs` passes on both engines, and the suite takes 65 s.
- Hot registers across chained blocks are not done. JIT code is now about a
  sixth of the emulation thread's time, spread over thousands of blocks.
  Most of the rest is the interpreter on cold code, the wrapper and the
  devices.
- Tried and dropped:
  - Cutting a block to fit a nearby deadline (power-of-two variants) cost
    more in compiles than it saved.
  - Lower hot thresholds lose too: more blocks, with the hot ones waiting
    longer for a worker.

## Testing (keep the suite under 15 minutes)

- Instruction unit tests take seconds.
- One or two short golden trace-diff tests (the first few million
  instructions) run in the normal suite.
- Full boot-to-frame and artifact-comparison runs are `#[ignore]` integration
  tests, run when needed.

### M7 – Faster than flexe's JIT

Created: 2026-12-12. Revised: 2026-12-17.

Goal: reflexe will run for hours at a time, so what counts is the
**steady state**: host cycles per emulated second once the hot code is
compiled. On both a busy and an idle workload, reflexe's emulation thread
must use **at most half** of the cycles flexe's JIT uses (`flexe-trace
--jit`, poll-spin on) over the same window, while every artifact stays
byte-identical with flexe's interpreter and `--check-trace` stays clean.
Boot and warm-up are not targets, but they must not get slower.

#### Why the goal changed (2026-12-17)

The first plan aimed at the M0 scenario (about 1.5 s, mostly boot and
warm-up) and a steady run of a few emulated seconds. Warm-up also dominates
that run: about 15M of its 20M interpreter dispatches are code that is
waiting to reach the compile threshold. Warm-up happens once in a long run,
so faster compiling, lower thresholds and the compile queue drop to the end
of the plan. Costs that recur every emulated second move up: generated
code, the dispatches left after warm-up, the wrapper, the devices, and
idle loops.

flexe's poll-spin collapses idle loops, though not exactly. On the idle
workload, reflexe can only match it with an exact collapse (step 2).

#### Baseline of the first plan (2026-12-12)

The tables below describe the M0 scenario, not the steady state. Step 1
produces their steady-state equivalent.

| Run | M0 scenario wall | CPU |
|-----|------------------|-----|
| flexe interpreter (poll-spin on) | 5.7 s | 5.7 s |
| flexe JIT (`flexe-trace --jit`, poll-spin on) | 2.24 s | 2.22 s |
| reflexe JIT | 2.32 s | 3.4 s (1.1 s of it compiling) |

Where the emulation thread's 2.3 s goes (perf, plus temporary counters):

| Share | Time | What |
|-------|------|------|
| 30% | 0.69 s | JIT code: 250M instructions (92%), about 2.8 ns each |
| 21% | 0.48 s | Wrapper: `run_accel`, `run_block`, `lookup`, linking. 9.3M block runs (27 instructions each); 5.6M of them chained. 16.2M failed lookups before interpreter steps |
| 24% | 0.55 s | Interpreter: 22M instructions, 16.2M dispatches, plus `helpers::step` |
| 18% | 0.42 s | Devices and batch loop: ULP + PS/2 (about 0.2 s; both PS/2 devices tick twice per ULP instruction, 3M of those), VGA capture (0.09 s), event scheduling (0.08 s) |

Why the interpreter ran instead of a block (dispatches):

| Count | Reason |
|-------|--------|
| 11.3M | PC not hot yet (threshold 1000), or mid-block |
| 1.33M | No block possible: ROM stubs, mostly `_xtos_set_intlevel` (1.14M calls) |
| 1.25M | A timer event falls inside the block |
| 1.00M | Block queued, waiting for a compiler thread |
| 0.39M | A hook may run at the PC |
| 0.32M | Not enough room left in the batch |
| 0.30M | First instruction is an MMIO access, so the block ran nothing |
| 0.20M | Window hazard cut the block to nothing |

Compiling costs about 365 µs per block (3117 blocks, 1.14 s), mostly
regalloc2. A threshold of 100 loses: 10.5k blocks, and 19.9M dispatches
waiting on the queue. The single-pass allocator halves compile time but
makes the code slower.

#### Measuring

Wall-clock time spent testing is the scarce resource. Measure with `perf`
and counters inside a single short run, never by running longer.

- **Workloads.** Each run lasts long enough to warm up and then measure,
  and no longer.
  - busy: `tools/bench/steady.py`, with enough rounds to draw through the
    whole window.
  - idle: the boot general poll and then nothing, leaving the VDP at the
    prompt with its cursor flashing.
  - scenario and first: kept only to check that boot and warm-up have not
    regressed.
- **The window.** Warm up for W emulated seconds, then measure for M. Step 1
  picks W as the point after which compiles per emulated second fall to
  nearly zero. M should be as short as gives counts that are stable to
  about 1%. Aim for a few emulated seconds of each, so that one run takes
  well under 10 s of wall time on both emulators.
- **Counting only the window.** Use perf's control FIFO: `perf record -D -1
  --control fifo:CTL,ACK ...` starts with counting disabled. A new option,
  `--perf-ctl CTL,ACK@W`, makes the harness write `enable` when core 0
  passes W emulated seconds, and the run stops at W+M (`--seconds`). Add it
  to both `reflexe-agon` and `tools/flexe-trace` (our harness, so it can be
  changed; `flexe-agon-emulator` cannot). Then one run gives both the
  emulation thread's `cycles:u` (counted by comm, as `bench.sh` already
  does) and a profile of the steady state alone (`perf report`,
  `perf annotate` on the JIT's perf map). Once, cross-check it against two
  runs to W and W+M with their difference taken.
- **`REFLEXE_JIT_STATS`, reset at W.** It reports why the interpreter ran,
  why chains end (budget, guard, unlinked, dynamic miss, helper, return to
  the interpreter), interpreted instructions by reason, compiles, and
  skipped loop iterations (step 2). The counters are plain `u64`s in the
  emulation thread and are compiled in, but they print only when asked.
- **Reporting.** Compare `cycles:u`, not wall time; wall time moves ±10%
  with the CPU governor. `bench.sh` reports busy and idle steady-state
  cycles per emulated second for both emulators and their ratio, plus the
  scenario and first-frame cycles of reflexe. Use the median of 3. While
  iterating on a step, take a single windowed run of the workload the step
  targets.
- **Time budget.** A full `bench.sh` takes at most 2 minutes, and a quick
  check at most 15 s. If a measurement would take longer, shrink the window
  or the workload rather than accept the wait.
- **Exactness of steady-state runs.** Run flexe's interpreter once per
  firmware build to make golden artifacts (frames, UART2 out,
  `stats.json`) for busy and idle at W+M, and cache them under `target/`
  keyed by the firmware's hash. Then checking reflexe costs only reflexe's
  own run. An `#[ignore]` test in `tests/agon.rs` compares them.

#### Rules for every step

- Exactness is not negotiable. Every step must keep `tests/agon.rs`
  passing on both engines, keep `--check-trace` with the JIT clean on the M0
  and 400M-cycle UART2 traces, keep the JIT fuzz test passing, and match
  the cached golden steady-state artifacts. New native paths get fuzz or
  directed coverage.
- Measure before and after with windowed `perf` and counters. Keep a step
  only if it pays for itself in the steady state, and record dropped ideas,
  as M5/M6 do.
- No test in the normal suite should take more than about 30 s. Prefer
  directed tests of a mechanism to longer traces.
- The scenario and first-frame cycles should not regress by more than
  5%. A small regression in startup is acceptable in exchange for a
  significant gain in the steady state (decided 2026-12-17); record it.

#### Step 1 – Where the steady state goes

- Build the instruments above: `--perf-ctl` in both harnesses, the busy
  and idle workloads, `REFLEXE_JIT_STATS`, the golden artifacts and the new
  `bench.sh`.
- Record the steady-state baseline for both emulators and workloads.
  Produce the equivalent of the first plan's tables for the window: the
  share of time spent in generated code, the wrapper, the interpreter and
  the devices, why the interpreter ran, and why chains end.
- Measure what share of instructions runs in loops that step 2 could
  collapse: blocks that chain to themselves with no stores, no helpers and
  no CCOUNT reads.
- Use these numbers to order steps 2–6. The order below is a first guess.

#### Step 2 – Collapse polling loops exactly

Within a batch, nothing changes guest memory except at timer events (the
budget) and through the core's own stores. That makes an exact collapse
possible.

- When a block chains to itself, and one iteration leaves every register
  and every flag as it found them, skip the iterations that fit in the
  budget. The block must also have no stores, no helpers and no CCOUNT
  reads.
- A skipped iteration still adds to CCOUNT, `cycle_count` and `insn_count`.
- A spinlock wait on the other core's lock spins to the end of the batch in
  flexe's interpreter too, so it collapses the same way.
- Extend this to idle loops that do read CCOUNT or call a helper, where
  the read value can be computed for the iteration that would leave the
  loop.
- Directed tests check each loop shape against interpreting it step by
  step. The golden idle artifacts check the whole.

#### Step 3 – Better generated code

Read the windowed perf annotations of the hottest blocks before choosing
among these:

1. **Hot registers across chained blocks** (left over from M6). Pass live
   registers as tail-call arguments, so a chained block does not load and
   store them again. Write-through (done) must stay exact at every exit.
2. **A store page table.** MMIO and code lines both read as "unmapped" in
   it, so a store needs one lookup and one compare, not two lookups.
   `mark_code` and remaps keep it current.
3. **One page lookup per unchanged base register.** This covers stack
   frames through a1 and struct accesses through one pointer.
4. **Tier 2.** Recompile the few hundred hottest blocks (about 100k runs)
   with `opt_level=speed` and larger superblocks. Swapping in the new code
   relinks incoming slots, as installing a block does. In a long run, the
   compile cost is paid once.
5. **Longer blocks.** Carry a superblock through J and CALLn to fixed
   targets that have no hook. That leaves fewer exits and fewer links.

#### Step 4 – Interpreter dispatches that recur after warm-up

- The window-vector stubs run as `fast_window_vector` inside ENTRY and RETW
  rather than through the interpreter (about 650k dispatches in the old
  steady run).
- A CALLn or CALLXn to a plain ROM stub (the libgcc and crc helpers) calls
  the stub's Rust code as a helper and carries on to the return address.
- Blocks whose first instruction is an MMIO access, and window hazards that
  cut a block to nothing, take whatever `REFLEXE_JIT_STATS` shows they cost.
- Target: after W, the interpreter runs only where no block is possible
  even in principle.

#### Step 5 – The wrapper and chain ends

- Go after the chain-end reasons that the window shows are common.
- A slimmer wrapper: keep `Ctx` alive between runs; check code writes and
  finished compiles once per batch and after helpers that can write, not on
  every run; merge `run_accel` and `run_block` into one loop.

#### Step 6 – Devices and the batch loop

These matter most on the idle workload, where the CPU does little.

- PS/2: a line does nothing when its pad state and the device's drive have
  not changed and no rise is pending. GPIO keeps a change counter for the
  device to check.
- VGA capture: decode the I2S words in place, and reuse the frame buffers
  in `publish_frame`.
- Events: `next_event` recomputes only the sources that changed, keeping
  flexe's coupling (BUGS.md 14).
- I2S audio and any other device that shows up in the window's profile.

#### Deferred – warm-up

Take these up only if the scenario or first frame regresses, or if loading
new code mid-run (a game, a BASIC program) shows a warm-up long enough to
matter:

- Faster compiling. The fixed cost is about 190 µs a block, plus about
  1.3 µs per IR value, mostly regalloc2. Reuse the Cranelift contexts and
  finalise in batches.
- A cheaper tier 1 with fewer blocks per memory access and fewer
  variables, and with it a lower threshold.
- A priority queue for compiles that drops stale requests.

#### Order and exit criteria

1. Step 1. Nothing else starts until the steady-state baseline exists.
2. Then steps 2–6, in the order step 1's numbers suggest. Remeasure after
   each one, since every gain changes the shares.

M7 is done when the busy and idle steady-state windows each take at most
half of flexe's JIT cycles, with every equivalence check above passing,
and the scenario and first frame are no slower than 5.08 and 0.40 Gcycles
(2026-12-12), allowing small startup regressions that buy significant
steady-state gains.

#### Step 1 results (2026-12-17)

Instruments, as above, with these details:

- `tools/bench/bench.sh` measures a window from 5 to 7 emulated seconds
  (`FROM`, `LEN`), with a median of 3 by default, and takes 73 s.
  `ONLY=idle` with `FLEXE=none` gives a quick check in about 10 s.
  - Boot ends at about 4.3 emulated seconds, when the VDP's main loop
    starts. Until then, an idle run costs about 0.25 s of wall time per
    emulated second. After it, the cost is 1–1.4 s on reflexe and 1.8 s on
    flexe. The first plan's steady run (120 rounds) ended at 5.6 s, so it
    was mostly boot.
  - busy is 400 rounds of `steady.py`, which draws until about 8.3 s.
- `--from S` and `--perf-ctl CTL,ACK` exist in both harnesses. perf gets
  the FIFOs as descriptors that the shell opened read-write
  (`--control fd:8,9 8<>ctl 9<>ack`), so neither side blocks when opening
  them. The window agrees with the difference of runs to 5 s and 7 s (about
  5.1 Gcycles/s both ways). Runs vary by about ±2%.
- `REFLEXE_JIT_PROFILE` (rather than a new `REFLEXE_JIT_STATS`) is reset at
  `--from` (`Jit::reset_stats`), and lists the top PCs together with their
  decline reason. Chain-end reasons are not counted yet: they need the
  code generator, so they come with step 5.
- `steady_state_matches_flexe` (`#[ignore]`, in `tests/agon.rs`) runs
  idle and busy to 7 s on the JIT, and compares the artifacts, cycles,
  frames and instruction counts with flexe's interpreter (`--no-poll-spin`).
  flexe's artifacts are cached in `target/steady-golden/`, keyed by a hash
  of the firmware and the input. With the cache in place, the test takes
  10 s.

The steady-state baseline, in Gcycles per emulated second:

| | reflexe | flexe JIT | flexe / reflexe |
|-|---------|-----------|-----------------|
| idle | 5.04 | 7.04 | 1.39 |
| busy | 4.10 | 6.11 | 1.49 |

Idle costs more than busy: with nothing to draw, the main loop polls
UART2 flat out.

Where the emulation thread goes during the window:

| | idle | busy |
|-|------|------|
| Generated code | 62% | 56% |
| Interpreter and ROM stubs | 11.5% | 10.4% |
| JIT helpers and linking (`chain_dynamic`, `step`, `link_dynamic`) | 8.2% | 6.7% |
| JIT wrapper (`run_accel`) | 6.7% | 6.7% |
| Devices (events, VGA capture, I2S, ULP) | 5.1% | 5.6% |

- In generated code, the guest time goes to the main loop's UART2 poll
  through FreeRTOS. The top functions (idle): `spinlock_acquire` 8%,
  `spinlock_release` 4.4%, `xQueueSemaphoreTake` 4.1%,
  `xQueueGenericSend` 3.8%, the VGA ISR 3.7%, `xPortEnterCriticalTimeout`
  3.6%, `strlen` 3.2%, `vPortExitCritical` 2.9%. Every one of them stores
  (S32C1I, the critical-section nesting count, queue state), so none of
  the hot loops is one that step 2 could collapse. In the busy window,
  pixel drawing (`VGA4_SETPIXEL`, the `std::function` paint lambdas) joins
  them.
- Interpreter dispatches over the 2-second window (idle / busy):
  - Deadline: 1.73M / 1.25M.
  - Hook: 1.11M / 0.57M. These are the window-overflow and underflow
    vectors, in equal numbers.
  - Empty: 0.69M / 0.50M. These are blocks that open with an MMIO access:
    UART FIFO reads, the idle hook and the VGA ISR.
  - Cut: 0.56M / 0.27M. Almost all of these are the instruction after
    `xPortEnterCriticalTimeout`'s ENTRY. flexe spills windows lazily: the
    overflow happens at the first access to a register that has not been
    spilled, so each spill costs one Cut dispatch and one Hook dispatch.
  - Cold: 0.32M / 1.53M. Room: 0.23M / 0.16M.
- A fix found on the way: a PC still warming up kept its heat only in its
  direct-mapped entry. Two such PCs that share an entry and alternate
  reset each other, and never compiled. The busy window had 5.6M Cold
  dispatches, along straight lines in `fillRow` and at return points in
  the main loop. Evicted heat now goes to a side map (`evicted_heat`).
  Busy Cold fell to 1.5M, and busy cycles fell by about 1.7%. The change
  is exact: suite, both `--check-trace` runs, and the golden steady state.
- Dropped: checkpoints every 1, 2 or 4 instructions instead of 8. They
  remove most Deadline and Room declines, but on idle and busy the extra
  checks cost as much as the dispatches saved, within the ±2% noise.
  CHECKPOINT=1 was 4% worse on idle. Interpreter dispatches cost less than
  their count suggests: generated code dominates.
- Fixed on the way: `tests/connector.rs` still imported std's
  `RecvTimeoutError` after the move to crossbeam, so the suite did not
  build.

Revised order, from these numbers:

1. Step 3, better generated code. It is 56–62% of the thread, and a 2×
   overall needs it roughly halved. Start by reading the code Cranelift
   emits for the hot spinlock, critical-section and queue blocks. The IR
   for `spinlock_acquire` (`x40093e29`, 18 instructions) shows a helper
   call for `wsr.ps` and cold paths that copy 64 bytes of window state.
2. Step 4, the window spills (the Cut and Hook pairs) and MMIO-first
   blocks, together with step 5's `chain_dynamic` and `run_accel`. Taken
   together, the interpreter, helpers and wrapper are about 26%.
3. Step 6, devices (5%).
4. Step 2 only if a later profile shows store-free polling loops.

#### Step 3 progress (2026-12-17)

`tools/bench/annotate.sh PERF_DATA GUEST_PC ARGS...` annotates one
block's host code with samples from a windowed perf record.
`REFLEXE_JIT_DUMP` now prints the block's machine code as well as its IR,
and the script matches samples to it by offset within the symbol.

What the annotations showed (idle):

- Generated code costs per block, not per instruction. 31% of its samples
  were in the first 0x20 bytes of blocks. That covers the frame and the
  saves of `rbx` and `r12`–`r15`, which the tail convention keeps
  callee-saved, plus skid from the jump into the block.
- Blocks of one or two guest instructions (a lone `retw.n`, or `movi` and
  `retw`) took 25% of generated-code time. A lone RETW block runs about
  130 host instructions. In it, the dynamic exit's call to `chain_dynamic`
  and its table probe took about a third of the block's samples.
- Weighted by time, hot blocks end in CALLn (40%), J (25%), RET/RETW (21%)
  and CALLXn (10.5%). None ends in a conditional branch, because those
  leave by side exits.

Kept, all exact (suite, both `--check-trace` runs, the golden steady
state, and directed tests that a mutation of the new path fails):

- Dynamic exits chain in line. Only the guard is recomputed, since only a
  helper changes the budget and helpers refresh it themselves.
  `irq_check` and the device link send the exit to the full check, because
  the native `_xtos_set_intlevel` block can raise an interrupt check and
  then return through a dynamic exit. The golden steady-state test caught
  that: without the check, interrupts were taken late, and the audio
  differed. `chain_dynamic` is gone. Idle −6.6%, busy −4.5%.
- The full chain check (`chain_ok`) runs in line in both kinds of exit,
  so no exit path makes a call. Busy −3%, idle within noise. Small blocks
  still save all five registers: the allocator uses them around the tail
  call's arguments.
- Blocks run on through a J (`Op::Goto`) whose target has no hook and is
  not already in the block. An exit straight after one stores the PC as
  written. Loop ends skip it (`Insn::loop_end`), since the interpreter
  never loops back after a taken jump, so `loop_cut` searches the ends
  instead of bisecting. The hook check reaches the decoder through
  `lookup`, `translate`, `variant` and `compile`. Test:
  `blocks_run_on_through_jumps`. In `dynamic_links_are_for_their_own_target`,
  each target's block now runs on into the JX, and the test requires that
  blocks ran rather than that something chained. Idle −4%, busy −3.5%.

Dropped:

- Blocks that run on through CALLn into the callee's ENTRY, with ENTRY
  allowed partway through a block after the call that set its CALLINC.
  It was exact, but 2–4% slower. Wrapper entries rose from 3.1M to 4.5M a
  window, because ENTRY's refusal and the window check after it leave by
  exits that cannot chain. It would need those exits to chain first.
- `REFLEXE_JIT_OPT=speed` for every block: 2–6% slower in the steady state
  too, not only in compile time.

After these, the steady state is idle 4.35 and busy 3.53 Gcycles per
emulated second (from 5.13 and 4.03 at the step 1 baseline).

#### Status and next steps (2026-12-17, at 3ee25c3)

`tools/bench/bench.sh 3`, in Gcycles per emulated second:

| | reflexe | flexe JIT | flexe / reflexe | target |
|-|---------|-----------|-----------------|--------|
| idle | 4.37 | 7.08 | 1.62 | ≥ 2.0 |
| busy | 3.56 | 6.06 | 1.69 | ≥ 2.0 |

To reach 2.0, reflexe must drop to about 3.54 (idle) and 3.03 (busy):
another 19% and 15%.

Regression checks: the scenario takes 4.64 Gcycles (5.09 at step 1),
better. The first frame takes **0.463 Gcycles, against 0.407 at step 1:
+14%, over the 5% rule.** It is accepted as the price of the steady-state
gain (decided 2026-12-17), and is not to be chased. It comes from blocks running on through
J. Over the boot to the first frame, the JIT's share of instructions fell
from 68.9% to 61.8%, Cold dispatches rose from 2.21M to 2.76M, and
Compiling rose from 0.16M to 0.25M. Longer blocks take longer to compile,
and the code that leads into them stays cold for longer. If it is ever
revisited: a J target reached by a Goto in some block still needs its own
heat to become a block head elsewhere.

Next, in order. Remeasure after each one, as the shares move.

1. **Per-block overhead** (step 3). Generated code is still most of the
   thread, and blocks of one or two instructions cost almost all
   overhead. Candidates:
   - Fewer saves of callee-saved registers. Every block still saves
     `rbx` and `r12`–`r15`; see what the allocator keeps in them around
     the tail call.
   - Less work on each entry and exit: the WINDOWBASE load and wrap
     check, the loads from `Ctx`, the stores of PC, `prev_pc` and
     `pc_written` on chained exits.
   - Hot registers across chained blocks (step 3.1).
2. **Memory accesses** (step 3): the store page table (step 3.2), and one
   page lookup per unchanged base register (step 3.3). The earlier stash
   tried "regions", a check off one register that covers several
   accesses, but it was never measured, and it was dropped on 2026-12-17.
3. **Making the exits around ENTRY able to chain.** ENTRY's refusal and
   the window check after it would need to chain. Then blocks through
   CALLn (dropped above) can be tried again; they are 40% of block ends.
4. **Step 4:** the window spills (idle: 0.55M Cut and 1.1M Hook dispatches
   per window, in pairs), and blocks that open with an MMIO access (0.69M
   Empty).
5. **Steps 5 and 6:** the wrapper (`run_accel` 8.8%, with chain-end
   reasons to count first) and the devices (about 5%).

Step 3.4, tier 2 with `opt_level=speed`, is unlikely to pay: `speed` made
code slower in the steady state.

#### Per-block overhead (2026-12-17)

What the counters showed (idle window, `perf stat`):

- cranelift-jit's memory providers seal a page at every
  `finalize_definitions`, and each block is finalized on its own. So every
  block began on a page of its own: 1243 of 1258 blocks started at page
  offset 0. All block entries fell in one L1i set, and each block took an
  iTLB entry. That explains the 31% of samples in the first 0x20 bytes.
- Even packed, the hot code does not fit: the hottest 50 blocks are 65 KB
  of machine code (75% of generated-code time), 100 blocks are 145 KB
  (90%), against a 32 KiB L1i. A block averaged 1.5 KB.
- Top-down: 59% retiring, 33% front-end bound (fetch bandwidth 21%,
  latency 12%). The DSB delivers only 7–13% of uops; the rest come
  through the legacy decoders. Bad speculation and the back end are small.
- The window runs 600M guest instructions on 18.5G host instructions
  and 7.7G cycles: 31 host instructions and 12.8 cycles per guest
  instruction. 62% of host instructions are in generated code, of which
  the dynamic exit is 9.4% of the total.

Kept, all exact (suite, both `--check-trace` runs, the golden steady state;
a mutation of the shared exit fails `dynamic_links_are_for_their_own_target`):

- **Packed code memory** (`src/jit/memory.rs`). Blocks are packed at
  cache-line alignment into 16 MiB chunks that stay readable, writable and
  executable: a compiler thread writes new code beside code the emulation
  thread is running, so no page's protection may change once in use.
  About −10% cycles; L1i misses 1.17G → 0.97G.
- **One dynamic exit per module** (`build_dyn_exit`). A block makes its
  registers whole, stores CCOUNT and tail-calls the shared stub, which does
  the table probe, the guard and the chain. Code −18% (1541 → 1258 bytes a
  block); L1i misses → 0.76G. Busy −4%, idle −1%.

`tools/bench/bench.sh 3` after these: idle 3.87 against flexe's 7.01
(**1.81**), busy 3.11 against 6.07 (**1.95**). The scenario takes 4.07
Gcycles and the first frame 0.406, both better than at 3ee25c3.

Dropped:

- Deferred register stores (stored at the next flush or exit, not on every
  write). Stored at every exit, they made code 8% bigger; flushed before
  every instruction that may leave, they left code the same size. Neutral
  either way.
- A store page table, with pages holding code unmapped and lines checked
  off the fast path: idle +1.8%, busy neutral.
- Biasing the CPU pointer so the hot fields take 1-byte displacements:
  neutral. Cranelift folds a constant added to `reg_base` back into each
  address, so the base had to be built through a shift.

Not applied: no callee-saved registers in the tail convention.
Cranelift's `Tail` saves `rbx` and `r12`–`r15` as SysV does, in every
block, with the restores repeated at each return and tail call. Only
`Tail` may tail-call. A two-line patch to `cranelift-codegen`
(`src/isa/x64/abi.rs`: `Tail` gets no callee-saves, and a `Tail` call
clobbers everything, so `Enter` saves them once) gave idle −4.5%, busy
−3.5% and code −9% on top of packing. It needs a patched copy of the crate
(`[patch.crates-io]`). Decided 2026-12-17: stay on stock Cranelift; the
patch and its measurements are kept in
`notes/cranelift-tail-no-callee-saves.md`.

Measuring: with packing, layout follows the order in which the two
workers finish compiles, and runs vary by ±5%. Compare builds with
`REFLEXE_JIT_SYNC=1`, which makes each binary's layout fixed (runs agree
within about 1%). A change of code size still moves every later block, so
differences under about 2% are layout as much as merit.

Next candidates:

1. Done: the dynamic exit's guard. Only RETW (and ENTRY, which already
   did) moves the window, and only the native `_xtos_set_intlevel` block
   raises an interrupt check without a helper (Rsil leaves unlinked; the
   device link changes only in helpers, which end the block then). RETW
   now stores the guard, and the native block sets it when it raises the
   check, so the stub's fast path is the static exit's. Idle −1.7%, busy
   within noise. Test: `retw_updates_the_chain_guard`; a missing guard in
   the native block fails `native_stubs_match_their_hooks` and the golden
   steady state.
2. Hot layout: blocks are position-independent (helpers, links and the
   stub are absolute constants), so the hottest blocks could be copied
   together in chain order once warm, and their links repointed.
3. Memory accesses: about 8 host instructions a load and 16 a store.
   Done in part: generated code looks pages up in a host table
   (`Memory::raw_views`): per guest page, the host address of its guest
   address 0, or -1. A load is a shift, the table load, a sign test and
   the load from entry + address, with no masking or arena base; stores
   index the code lines by host address through a pointer biased by the
   arena's line, so the arena is now aligned to a line (`Arena`). Idle
   −2.8%, busy −2.6%, code −2.4%. The interpreter engine is about 1.5%
   slower (200M cycles: 2.72 → 2.76 Gcycles), not an M7 target. A shifted
   line index fails `random_blocks_match_the_interpreter`.
4. Done: one code region for all compilers. Each worker had packed into
   chunks of its own, so the hot code lay in two regions in an order that
   changed from run to run (idle 3.51–3.84 over runs). Sharing one region,
   in compile order, gave idle 3.44–3.45 and busy 2.90–2.96 (from
   2.94–3.01), and less spread between runs.

`tools/bench/bench.sh 3` at be48c3e: idle 3.56 against flexe's 7.11
(**1.99**), busy 2.96 against 6.12 (**2.07**). Scenario 3.85 Gcycles,
first frame 0.408. Busy meets the M7 goal; idle is just short.

Dropped: caching `window_overflow_vectors_ready` in the JIT (keyed by
VECBASE and map generation): neutral.

Next, from the idle window's profile (`REFLEXE_JIT_PROFILE`): the window
spills are the largest left. Each spill and fill takes four interpreter
dispatches, about 470k times a window: a Cut at `0x40093d0f` (the access
after `xPortEnterCriticalTimeout`'s ENTRY, which faults), the overflow
vector's Hook (`0x40080080`), an Empty at a RETW whose caller was spilled
(`0x400f2edb`, `0x400f2be4`, `0x400f2e75`: underflow), and the underflow
vector's Hook (`0x400800c0`). With the wrapper, perhaps 5% of idle. In a
block, the fault and the vector's charged span move CCOUNT, which the
block's `ccount0 + i` cannot follow, so a native path would end the block
after it (a helper doing the fault and `fast_window_vector` as their
dispatches would, then returning), or start a new count. The other
declines: Deadline 1.83M, Room 0.24M, Cold 0.32M.

Window traps (kept): where a block would decline for a window fault (its
first instruction faults, or it starts with a RETW the block leaves to the
interpreter), the JIT makes the interpreter's dispatch for it and then the
window vector hook's, as `step_dispatch_in` with the real hooks, so it is
exact by construction. Hook declines 1.1M → 17k, Cut 555k → 10k, Empty
693k → 148k a window; idle −1.5 to −2%, busy −0.5 to −1%. The test
`window_traps_match_the_interpreter`; passing the batch's whole room to the
vector's dispatch fails it.

Next: an in-chain trap (a helper doing the fault and the vector without
leaving the chain) could take perhaps 4% more. Larger still: Deadline
declines, 1.83M a window, come from I2S (VGA) events every ~1400 cycles on
core 0; a block cut to the instructions left before the event (a variant,
as for window cuts) would replace up to 7 interpreter dispatches each.

`tools/bench/bench.sh 3` at aa733ba: idle 3.43 against flexe's 7.09
(**2.06**), busy 2.93 against 6.03 (**2.05**); scenario 3.84, first frame
0.404. Both steady-state workloads meet the M7 goal.

Dropped: deadline variants (the block cut to the instructions left before
the event, when that is short of the first checkpoint). Deadline declines
fell from 1.83M to 96k a window, but block runs rose from 3.06M to 3.61M
and blocks compiled from 249 to 1471, still arriving at 10 s: idle +15%
and busy +24% in the 5–7 s window, and no better at 10–12 s (7.12 against
7.06 Gcycles).

#### Review of what is left (2026-12-18, at 242270e)

`tools/bench/bench.sh 3`: idle 3.55 against flexe's 7.12 (**2.00**), busy
2.96 against 6.09 (**2.05**); scenario 4.01, first frame 0.416. The idle
rise from 3.43 is layout, not the commits since aa733ba: with
`REFLEXE_JIT_SYNC=1`, alternating binaries, aa733ba gives 3.65 and 242270e
3.67. Idle sits on the target, so a run can miss it.

Where the window goes (idle / busy): generated code 53% / 49%, interpreter
13% / 9%, wrapper (`run_accel`, linking, window traps) 10% / 9%, helpers
(`helpers::step`, `interp::execute`, `exec_qrst`, `sr_write`,
`vectors_ready`, `Ctx::refresh`) 11% / 7%, devices 7% / 7%. Interpreter
dispatches are as at aa733ba: Deadline 1.83M, Room 0.24M, Cold 0.32M,
Empty 148k.

Not in the plan until now:

1. **Native WSR.** Every WSR and XSR is a helper. The hottest guest code
   is FreeRTOS's critical sections: each spinlock acquire in
   `xPortEnterCriticalTimeout` does `wsr.scompare1` twice, and each enter
   and exit does `wsr.ps`. The firmware has 368 inlined `wsr.scompare1`
   sites. They are the only helpers in the top blocks (`x40093d2d`,
   `x40093d24`, `x40093e29`, ...); MEMW, RSYNC, RSIL and RSR.PRID are
   native already. Each call also costs the block a flush, a reload of its
   registers and a window-wrap check. SCOMPARE1 is a plain store. PS can
   follow RSIL: store it, raise the interrupt check and leave unlinked.
2. **A cheaper helper return.** `helpers::step` runs
   `window_overflow_vectors_ready` and `Ctx::refresh` after every helper
   (about 1.5%). They could be skipped for instructions that cannot write
   memory or VECBASE. Item 1 removes most of the calls anyway.
3. **Denser checkpoints only where deadlines fall.** Deadline is still the
   largest decline. Global denser checkpoints and deadline variants both
   lost; checkpoints every instruction or two, only in the few blocks whose
   heads decline for Deadline most (the VGA ISR, the critical sections),
   have not been tried. Perhaps 2–4%.

Done: item 1. WSR writes PS, SCOMPARE1, EPCn, EXCSAVEn, EXCCAUSE,
EXCVADDR, DEPC and MISCn natively (`Op::Wsr`); XSR and the rest stay
helpers. A PS write ends the block when an enabled interrupt is pending or
a bit other than INTLEVEL changes, and then requests the interrupt check.
The fuzz test already writes PS and SCOMPARE1, and fails when either
condition is dropped. With `REFLEXE_JIT_SYNC=1`, alternating: idle 3.67 →
3.18 (−13.5%), busy 3.51 → 3.25 (−7%). Exact: suite, both
`--check-trace` runs, the golden steady state. `tools/bench/bench.sh 3`:
idle 3.02 against 7.02 (**2.32**), busy 2.73 against 6.11 (**2.23**);
scenario 3.76, first frame 0.398.

Dropped: item 2. After item 1, `helpers::step` is 1.2% (idle) and 1.1%
(busy), and `vectors_ready` and `Ctx::refresh` no longer show; caching the
vectors was already neutral, and the refresh is needed because a helper
can move the next timer event. The helpers left (a temporary tally) are
FreeRTOS's context switch and interrupt paths: S32E, `wsr.intclear`, ROTW,
`wur.threadptr`, and WSR to ACCLO, ACCHI, MR0/1, BR and LBEG, each about
100k times in 7 emulated seconds. Making them all native would take at
most about 2%.

#### Step 5 progress (2026-12-18)

Chain ends are counted now: with `REFLEXE_JIT_PROFILE`, each exit that
returns to the wrapper stores why in `Ctx::why` (`ChainEnd`), and the
report lists the reasons and the top exits (last PC, target, reason). The
stores are compiled only when profiling, so the code is otherwise
unchanged. Idle window (block runs 3.02M):

- NoLink 1.32M: exits with no slot. The largest is the window check after
  `xPortEnterCriticalTimeout`'s ENTRY (`0x40093d0c`, 466k): the rest of
  the block would touch an unspilled window, so it leaves for a window
  trap. The underflow RETWs (`0x400f2be2`, `0x400f2e72`, 156k each) are
  next.
- DynMiss 695k: two hot targets, `0x40091133` and `0x40128240`, shared
  an entry of the direct-mapped dynamic table and evicted each other at
  every exit (each with one fixed caller).
- Budget 536k and DynBudget 132k: the batch's end or a timer event.
- Other 457k: helpers, and blocks that ran nothing (Empty).

Kept: **a two-way dynamic table.** Each set is two adjacent entries; the
stub probes both, and `link_dynamic` fills the entry already for the PC,
else an empty one, else each in turn. DynMiss 695k → 1.3k (idle) and
177k → 21k (busy); block runs 3.02M → 2.36M. With `REFLEXE_JIT_SYNC=1`,
alternating: idle −2.8% (four rounds), busy about −1%. Exact: suite, both
`--check-trace` runs, the golden steady state. Test:
`colliding_dynamic_targets_keep_chaining`, which fails with one way.
`tools/bench/bench.sh 3`: idle 2.90 against 7.10 (**2.44**), busy 2.66
against 6.07 (**2.28**); scenario 3.65, first frame 0.404.

What `run_accel` (8.8%) spends, annotated: about a third is three loads
that miss L1 on most passes: the `fast` entry, the block's record (or
whatever per-block data comes first), and the hook filter. The rest is
spread thinly.

Dropped:

- A dense array beside `blocks` with what a plain run needs (code, length,
  `retw_head`), 24 bytes a block. Neutral: the miss moved to its first
  load. The per-block data is evicted between passes whatever its layout.
- Chain-end stores in every build: idle 2–4% slower, from the extra return
  blocks in every block.

Kept: **window traps in the chain.** ENTRY's window check, when the
instruction after the ENTRY faults, and a RETW the block leaves to the
interpreter (also at a chained block's start) tail-call a stub per module
(`build_trap_exit`) instead of returning. It calls `helpers::trap`, which
is monomorphised for the hooks (`Ctx::hooks`, `Ctx::trap`). If the
wrapper would go straight from the exit to the trap (no stop, interrupt
check, device link, active loop or timer at the retire of the block's last
instruction, and room), the helper retires that instruction and runs the
trap's dispatches as `window_trap` does (`trap_dispatches`, shared). Then,
if the wrapper would run a block next, the stub chains on to the vector's
return PC through the dynamic table (part 0). Otherwise it returns, having
changed nothing if it refused. The dispatches count their own cycles, so
`Ctx::dispatched` keeps the wrapper from counting them again. A dispatch
observer gets the chain so far before the trap and the rest after it
(`Ctx::before`, `Ctx::seen`), so `--check-trace` checks this path too.

Block runs 2.36M → 1.39M a window (idle) and 2.11M → 1.73M (busy);
5k traps a window are refused. `run_accel` 8.8% → 6.6%. With
`REFLEXE_JIT_SYNC=1`, alternating, four rounds: idle −1.8% on average
(and steadier between runs), busy neutral. Less than the wrapper passes
suggested: the trap's own dispatches (`step_dispatch_in`,
`fast_window_vector`) remain. Exact: suite, both `--check-trace` runs, the
golden steady state. Tests: `window_traps_match_the_interpreter` now
requires traps in chains (`JitStats::chain_traps`), and
`window_traps_take_interrupts_as_interpreted` adds a CCOMPARE0 interrupt
with a handler. Skipping the retire fails the fuzz test and
`retw_chains_across_the_window_wrap`. The timer and interrupt-check
refusals and the budget's new base are guards that today's invariants
make redundant: a run or chain never lets an instruction before the trap
reach a timer; nothing sets an interrupt check without ending the chain;
the canonical vectors charge a cycle per instruction.

`tools/bench/bench.sh 3`: idle 2.87 against 7.15 (**2.49**), busy 2.67
against 6.11 (**2.28**); scenario 3.63, first frame 0.415.

Next: the trap's dispatches themselves (the fault through
`step_dispatch_in` and `access_check`, the vector through
`fast_window_vector`), Budget chain ends (670k a window, timer events),
and the rest of the wrapper (`run_accel` 6.6%).

#### Devices and Deadline declines (2026-12-18)

Device code is now about 8% (idle) and 6.6% (busy), in many small parts:
`next_event` 2.7%, `eval_events` 1.3%, VGA capture and its copies 1.5%,
`lact_sync_to` 0.6%, `recompute_next_timer` 0.5%, `link_apply`,
`fire_timers`, the ULP skip and I2S descriptors about 0.4% each. In the
idle window `next_event` runs 2.0M times for 632k event passes (MCPWM's
kick recomputes both cores' events, then `recompute_next_timer` the
core's), and every call asks I2S, LEDC and MCPWM; TIMG, LACT and the
deferred source are almost never candidates.

Kept, both exact (suite, both `--check-trace` runs, the golden steady
state):

- **`next_event` over set bits.** LEDC, PCNT and MCPWM never have an event,
  so their candidate bits are dropped together instead of each being
  asked, and the rest are visited in bit order, which is `EVENT_SOURCES`'
  order (checked at compile time). Busy about −0.7%, idle within noise.
- **Runs to the event.** Where a block declines for Deadline or Room (no
  checkpoint fits before the timer event or the batch's end), the JIT makes
  the interpreter's dispatches up to it itself (`run_to_event`) rather
  than returning, so the wrapper does not decline each PC in turn. Any
  run of the interpreter's dispatches is what the wrapper could make, so
  this is exact by construction; the batch's room is what must be right.
  It shares one step (`dispatch_on`) with the window traps, whose tests
  fail when a dispatch gets the whole room. `run_accel` now also stops
  after a run that ends in BREAK. With `REFLEXE_JIT_SYNC=1`, alternating:
  busy −4%, idle neutral (four rounds).

`tools/bench/bench.sh 3`: idle 2.82 against 7.02 (**2.48**), busy 2.63
against 6.10 (**2.31**); scenario 3.62, first frame 0.407.

Not done: VGA capture without the intermediate pixel buffer (perhaps
0.5%), and the rest of the device list, each under 1%.

#### Looking for the biggest remaining win (2026-12-18, at b916aa8)

The profile is flat: JIT code about 45% of the emulation thread (guest
work, the VGA interrupt handler's block alone 4.8%), `run_accel` 5%,
`step_dispatch_in` 4.8%, devices about 8% in pieces under 2.1%,
`fast_window_vector` 2.1%. In the idle window the interpreter runs 1.82M
instructions for Deadline (the tails after a block's last checkpoint
before about 520k timer events), 252k for Room and 340k Cold.

Tried and dropped, all exact:

- **Loads and stores that miss RAM run by the interpreter inside the
  block** (`helpers::step` on the cold side, instead of leaving before the
  instruction). The VGA handler's I2S register accesses each ended a
  chain and then ran as an empty block and a dispatch. On every access the
  cold side made the hot code slower (one block went from 78 to 134 IR
  blocks): idle +12%, busy +18%, compile time +60%. Done only for the PCs
  that keep leaving (16 times; their blocks retranslated with the access
  as a helper): block runs −11%, but neutral, since in the steady state
  those accesses are only about 50k a second.
- **Closer checkpoints.** Every 4 instructions instead of 8: idle −0.8%
  over five rounds, busy neutral; every 2: neutral. Within noise.

What is left that is measured to pay is the Cranelift patch above (no
callee-saved registers in `Tail`: idle −4.5%, busy −3.5%), which needs a
patched crate.

Order from here: step 5 (the wrapper; `run_accel` alone is
8.5% / 7.8%, the largest Rust symbol), then step 6 (devices, about 7%:
`next_event` 2.3%, `eval_events` 1.3%). Still open from earlier lists: the
in-chain window trap (perhaps 4%), exits around ENTRY that chain (then
blocks through CALLn again), hot layout, and steps 3.1 and 3.3, which the
neutral results for deferred stores and the store page table suggest are
small.

#### Recorded traces (2026-12-22)

New goal: both steady-state windows at 3x flexe, on stock Cranelift. The
profile was flat, but generated code spent about 11 host instructions per
guest instruction, front-end bound. In a hot function's block, most were
not the guest's work: saves and restores, ENTRY's window bookkeeping, exit
and link checks. So the translator was rewritten around the path the guest
takes rather than the code as it lies.

- **Traces** (`src/jit/record.rs`). When a PC gets hot (300 arrivals), the
  JIT makes the interpreter's dispatches from there and notes the path: at
  most 64 instructions, through branches, jumps, calls, ENTRY, RETW and
  native hooks. It is exact by construction. An instruction that faults
  into a window vector is noted once, when it runs. A recording cut short
  by an interrupt or the batch's end is dropped, up to 4 times.
- **Straight-line code** (`src/jit/emit.rs`). Registers are SSA values by
  physical slot, whichever window they belong to, written through as
  before. PS, SAR, WINDOWBASE and WINDOWSTART are tracked and stored only
  at exits, so a call and its return inside a trace cost almost nothing. A
  RETW whose a0 came from the trace's own CALL needs no check.
- **One window check** where the trace first reaches further ahead: the
  distance to the next live window is passed from trace to trace. Blocks
  cut for a window hazard, their variants and `Cpu::ar_wrap` are gone.
- **Time left** is one register, compared at the head, every 8 instructions
  and after a helper. CCOUNT is passed on in a register too.
- **Memory**: `Memory::near_read` and `near_write` hold a page's mapping
  only if the pages either side continue it (and, for stores, none of the
  three has held translated code). One lookup then serves every access off
  a pointer. Constant addresses in the data SRAM need none. An access
  recorded as a device's is a helper in the trace.
- **Leaving**: a chain returns to `run_block` for anything slow, which runs
  the interpreter's dispatch there. This replaces the in-chain window trap
  (`build_trap_exit`, `helpers::trap`).
- Fat LTO with one codegen unit: idle −7%, busy −7%, first frame −10%, for
  a release build of 2 to 4 minutes. `CARGO_PROFILE_RELEASE_LTO=off
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` builds quickly for iterating.
- Up to three compiler threads, as a trace takes longer to compile than a
  block did (about 1.4 ms against 0.5 ms). With two, the first frame was
  0.54 against 0.44 (without LTO).

`tools/bench/bench.sh 3`, before and after:

| Gcycles | before | after | flexe | flexe / reflexe |
|-|-|-|-|-|
| Idle, per emulated second | 2.81 | 1.64 | 7.37 | **4.49** |
| Busy, per emulated second | 2.65 | 1.62 | 6.26 | **3.85** |
| Scenario | 3.49 | 3.04 | | |
| First frame | 0.408 | 0.393 | | |

Exact: suite, golden steady state, and both `--check-trace` runs (the M0
scenario, and 1.32G cycles of the 60-frame steady workload in place of the
lost M3 input). Tests: `random_programs_match_the_interpreter` runs random
programs of functions calling each other through every window size, with
loops, critical sections, devices, function pointers and timer interrupts.
It was added after `--check-trace` found a WINDOWSTART bug the random-block
test could not. Twenty deliberately broken versions each fail a test.

Tried: traces of 128 instructions (no faster, first frame 0.62 against
0.54) and 40 (idle +6%); thresholds of 100 and 50 (steady state no better,
first frame +27% and more); the single-pass register allocator (busy +65%).

What is left, from `REFLEXE_JIT_PROFILE`: loads and stores that leave for
the interpreter every time (0x40093d0f, about 470k an idle window), exits
for zero-overhead loops (0x40090b2c, and memset's), whose back-edges could
be native, and about 1.9M interpreter dispatches before timer events.

#### Staying in the chain (2026-12-23)

New goal: both steady-state windows at 6x flexe, still on stock Cranelift.
With recorded traces, about half of the time was outside them: chains ended
for things that could be done without leaving, and event passes that did
nothing.

- **Idle event passes** (`skip_idle_passes`, `foresee_idle_passes` in
  `src/interp/mod.rs`). A device deadline is on a clock that follows the
  core that is ahead, so the core behind makes pass after pass that finds
  nothing due and sets the next. Those are now passed over, from the start
  of a batch too; `Cpu::flexe_event` still says where flexe's next one is.
  Any change to a device, a line or a compare goes back to flexe's passes.
- **Window faults** (`src/jit/window.rs`): the fault and its canonical
  vector run as one call, and the chain goes on.
- **More native instructions**: zero-overhead loops and their back-edges,
  ROTW, RFE, L32E and S32E, RUR and WUR, most special registers.
- **Masked interrupts** no longer end a chain, and a helper applies what a
  device did to the interrupt lines itself.
- **Resuming**: the rest of a trace cut short by an event or the batch's
  end becomes a trace of its own.
- **Huge pages** for generated code (`madvise`, Linux only; the `libc`
  crate is a new direct dependency).
- **Devices**: a DMA buffer goes to the VGA capture without a copy, one
  without sync edges is stored whole, and the ULP's idle pass is found
  where it was left.

`tools/bench/bench.sh`, before (median of 3) and after (median of 5):

| Gcycles | before | after | flexe | flexe / reflexe |
|-|-|-|-|-|
| Idle, per emulated second | 1.64 | 0.93 | 7.02 | **7.57** |
| Busy, per emulated second | 1.62 | 0.96 | 6.10 | **6.35** |
| Scenario | 3.04 | 2.12 | | |
| First frame | 0.393 | 0.410 | | |

Exact: suite, golden steady state, and both `--check-trace` runs. These did
not find everything. `foresee_idle_passes` could raise a device's interrupt
early if the other core's batch had ended on a window fault just as an
event fell due; `skipped_event_passes_change_nothing` found that, and
`CoreLink::overdue` fixes it. So a change to event passes needs that test,
not only the traces.

About fifty deliberately broken versions each fail a test, but two, which
drop checks that are only cautious: `Compiled::native_start`, and `guard_live`
after a ROTW. The mutations also showed that
`retw_updates_the_chain_guard` no longer reached the RETW stub, as traces
now run on through RETW; it does again.

Tried: traces of 96 (idle +3%) and 40 (idle +9%, busy +5%); checkpoints
every 12 (no better); a threshold of 100 (busy -1.5%, idle +4%); wider
blocks in the VGA sync scan (slower, 3% to 7%).

What is left: ROM hooks (`__fixdfsi`, `__floatsidf`) end a chain about 44k
times a busy window, and `Tail` traces save and restore all callee-saved
registers (about 4%), which stock Cranelift gives no way round.

#### Other platforms (2026-12-23)

macOS on Apple Silicon shows each thread its JIT memory as either writable
or executable, and nothing switched it: `src/jit/memory.rs` now does. The
ABI takes any absolute firmware path, not only one starting with `/`.

- **Windows x64**, under Wine: the unit, ABI, connector and initial-state
  tests pass, and the scenario, idle and busy runs match flexe's artifacts.
- **ARM64**, a Linux build under QEMU: every test passes, and idle and busy
  match flexe's artifacts. QEMU does not show missing cache maintenance.
- **macOS** and **Windows ARM64**: `cargo check` only. The Apple Silicon fix
  has not run on a Mac.
- Speed was measured on Linux x64 only. On Windows the ABI cannot ask the
  host to shut down when a scripted run ends (it sends SIGTERM).

#### Orbits: idle at 10x (2026-12-23)

Step 2's collapse of polling loops, in a general form (`src/jit/orbit.rs`).
Idle, core 0 goes round the firmware's `processLoop`, 2,982 cycles a turn,
and each turn ends in exactly the state it began in.

- The interpreter runs a turn while it is logged: each step's cycles, the
  registers it changes and the words it reads and writes. If the CPU and all
  those words come round to where they were, it is an orbit.
- Later, at any step of an orbit, with every register and word as the orbit
  has it and no interrupt waiting, the machine moves along to the last step
  before the next event or the end of the batch. The state there is known.
- What is not an orbit: a turn that reads CCOUNT or a device, runs a helper,
  or spills windows without vectors (PS.WOE clear).
- A step whose dispatch does not look at the timers, a window fault, makes an
  event pass due just then late. A move stops before such a pass
  (`count_unchecked`).
- Words that change now and then (the tick count, the frame counter) and
  registers that calls only save and restore are inputs. What comes of them is
  kept as formulas, with guards for the branches they decide, and is worked
  out again when they have changed.
- A task may come back from a context switch in another window, so each core
  keeps up to 24 orbits.

| Gcycles per emulated second | before | after | flexe | flexe / after |
|-|-|-|-|-|
| Idle | 0.926 | 0.666 | 7.241 | 10.87 |
| Busy | 0.957 | 0.982 | 6.083 | 6.19 |

(Scenario 2.15 to 2.16, first frame 0.41 to 0.45. Runs differ by up to about
5%, so whether busy and the first frame are really slower is not known.)

Learned:

- Most of the work was in what a turn carries about without using: EXCSAVE1,
  the windows' call sizes, uninitialised stack words that a bit-field store
  half fills. Without inputs for these, each tick needed a new recording, and
  idle was at 4 to 5 Gcycles.
- `orbits_match_the_interpreter` found an older bug in traces: a chain of
  RETWs all the way round the 16 windows took the one it began in, already
  returned from, for live. Traces have been wrong there since 0.2.0. Neither
  the suite nor `--check-trace` had shown it.
- Mutations: of 16 planted faults the suite caught 11. (This said 12 of 13 at
  first, which was wrong.) Not caught: RETW without a call size, which
  `target` already keeps out of recordings; keeping orbits that store to
  translated lines; not publishing CCOUNT to the devices in `follow`; no
  check that the stack pointer is in plain memory in the vector flow; and no
  `stored_lines` check.

#### Busy at 10x (2026-12-23)

| Gcycles per emulated second | before | after | flexe | flexe / after |
|-|-|-|-|-|
| Idle, 5 s to 7 s | 0.666 | 0.565 | 7.064 | 12.50 |
| Busy, 5 s to 7 s | 0.982 | 0.595 | 6.077 | 10.21 |
| Idle, 8 s to 10 s | | 0.565 | 7.079 | 12.52 |
| Busy, 8 s to 10 s | | 0.596 | 6.878 | 11.54 |

(Medians of 15 runs for the first window, 9 for the second. Scenario 2.16 to
1.74, first frame 0.45 to 0.44.) Both targets are met, busy by 2%. Single
busy runs go from 0.58 to 0.73, so `bench.sh 3` can say less than 10: it gave
9.90 (0.615 to 6.092) for the same build.

What is new, by what it saves:

- **Registers.** The register file is a ring (`src/regfile.rs`): a trace has
  its window's registers at one address, and a call moves that. Stores wait
  until a trace leaves. Calls and ENTRYs store single bytes of PS, so
  states with its reserved bits set are the interpreter's.
- **Chains.** Traces may end in RETWs to other callers, hooks and window
  faults without going back to Rust. They keep nothing in callee-saved
  registers (`notes/cranelift-tail-no-callee-saves.md`).
- **Stops.** A trace that events often stop (32 times, `STOPS`) gets a second,
  stepping version, which can begin and end at any instruction. Cold
  straight-line code runs in the JIT's own loop.
- **Memory.** Accesses near a base register known to be in data SRAM or
  external RAM check just the region. Aligned words of devices are read and
  written from the trace.
- **Devices.** Event passes gather their kicks and work out the next event
  once. The LACT timer waits, uncounted, until its alarm can be near. The
  interrupt matrix is bit masks, I2S remembers descriptors' times, and the
  VGA capture makes one pass over the data.

Tried and dropped: event passes inside the chain, the time limit in memory
only, other values for `STOPS`, and `panic=abort`. Profile-guided
optimisation gains about 2.7% more, and is not used.

Checked:

- The suite, the golden steady states and both `--check-trace` runs.
- ARM64 Linux under QEMU and Windows x64 under Wine: the unit tests, before
  the last tests were added. macOS and Windows ARM64: `cargo check` only.
  Speed is measured on Linux x64 only.
- Mutations: 33 planted faults. The suite as it was caught 15. New tests
  catch 16 more, and `--check-trace` one (core 1's passes not kicking core
  0). The last, going on in a trace with a loop active, only costs time.

Learned:

- A directed test can pass without coming to what it is for. Two did, for
  four reasons: no window vectors, a link never made, stops only just after
  the state was put right, and a stepping version seldom compiled. Only
  planted faults showed it. Where a test can count the cases it is for, have
  it assert that there were some.

#### Working notes for a new session

- Build with `cargo build --release`. The benchmark and the golden test
  need `tools/flexe-trace/build.sh`, which builds `flexe-trace` with
  `--from` and `--perf-ctl`.
- To check exactness after a change to the JIT:
  - `cargo test --release`, about 100 s once built;
  - `cargo test --release --test agon steady -- --ignored`, about 10 s
    once `target/steady-golden/` exists;
  - both `--check-trace` runs, about 50 s and 15 s:
    `target/release/reflexe-agon --firmware FW --uart2-in target/m4/uart2-in.bin --keys target/m4/keys.txt --mouse target/m4/mouse.txt --done 0x42:0.5 --check-trace target/m4/scenario.bin.zst --out DIR`
    and
    `target/release/reflexe-agon --firmware FW --uart2-in target/m3/uart2-in.bin --seconds 5.5 --check-trace target/m3/uart.bin.zst --out DIR`,
    each with `--serial-console --flexe-batches --flexe-regions`.
    A clean run prints no error. `target/` holds the traces; to make them
    again, `scenario.py target/m4`, the mouse script
    `2500 10 5 0 0`, `2600 -3 -2 1 1`, `2700 0 0 0 0` (a line each) and
    `steady.py target/m3 60` give the inputs, and `flexe-trace` with the
    same inputs and `--trace FILE --trace-full` records them, without
    `--no-poll-spin`.
  - For a new native path, add a directed test in `src/jit/tests.rs`,
    then check that a deliberately broken version of the path fails it.
- For a quick measurement, run `ONLY=idle FLEXE=none tools/bench/bench.sh 3`
  (or `ONLY=busy`). Against the target, run `tools/bench/bench.sh 15`, about
  5 minutes, with nothing else running. Compare builds by alternating two binaries
  (`REFLEXE=path`) over two rounds, with `REFLEXE_JIT_SYNC=1` for a fixed
  code layout (see "Per-block overhead").
- For the base binary, build in a `git worktree`
  (`CARGO_TARGET_DIR` elsewhere), not with `git stash`.
- `cp` is aliased to `cp -i` in this shell. Copying over an existing
  binary then fails silently, so use `command cp -f`.
- perf names threads after the binary. For a copied binary such as
  `rnew`, give `--comm rnew` to `perf report`, because `bench.sh`'s count
  and `annotate.sh` match on the name.
- Under `perf record`, Cranelift writes `/tmp/perf-PID.map`. A reused PID
  appends to an old map and garbles block names, so delete old maps
  (`find /tmp -maxdepth 1 -name 'perf-*.map' -user $USER -delete`).
- A windowed profile:
  `perf record -D -1 --control fd:8,9 -e cycles:u -c 100003 -o OUT target/release/reflexe-agon --firmware FW --uart2-in IN --seconds 7 --from 5 --perf-ctl CTL,ACK 8<>CTL 9<>ACK`,
  with CTL and ACK made by `mkfifo`. The idle input is the 4 bytes
  `17 00 80 01`; busy is `python3 tools/bench/steady.py DIR 400`.
- `REFLEXE_JIT_PROFILE=1` with `--from 5` gives what the window's orbits did,
  its interpreter dispatches by reason, and the top PCs with their reasons.
- Guest symbols: `agon-vdp/.pio/build/esp32dev/firmware.elf`, with
  `~/.platformio/packages/toolchain-xtensa-esp32/bin/xtensa-esp32-elf-addr2line -f -C`
  (and `objdump -d` from the same place). A block's perf symbol is
  `x<pc>_<length>_<serial>`.

#### Progress (2026-12-12)

Step numbers in this log refer to the first plan: 1.x interpret less, 2.x
leave generated code less, 5.x devices and the batch loop.

The benchmark is `tools/bench/bench.sh` (with `steady.py` for the steady
workload). Wall time on this machine moves ±10% between identical runs
(powersave governor), so `CYCLES=1` adds the emulation thread's user-mode
cycles from `perf`. Those are the numbers to compare.

| | reflexe | flexe JIT | flexe / reflexe |
|-|---------|-----------|-----------------|
| Scenario, wall | 1.53 s | 2.42 s | 1.58 |
| Scenario, Gcycles | 5.08 | 8.22 | 1.61 |
| First frame, Gcycles | 0.40 | 0.76 | 1.91 |
| Steady, Gcycles | 9.84 | 16.58 | 1.68 |

Done, all exact (tests, both `--check-trace` runs, JIT fuzz, plus directed
tests for each new native path):

- 1.1: lookups at block heads only. The straight line after a head that is
  still warming up or still compiling is cold too. Compiled blocks fell from
  3116 to about 1200.
- 1.4: blocks stop at checkpoints every 8 instructions, before a timer
  event. The gain was small (about 2% of instructions).
- 1.5, partly: ENTRY at a block's start runs in generated code when no
  window in its reach is live and it is not the core's first frame. About
  6% of the emulation thread.
- 2.1, in a different form:
  - Window classes are gone. Blocks address registers from WINDOWBASE, and
    `Cpu::ar_wrap` mirrors a0..a15 for windows that wrap.
  - Dynamic exits (JX, CALLX, RET, RETW) chain through a shared
    direct-mapped table of links, keyed by target PC and call size.
- Code is tracked in 64-byte lines rather than pages. IRAM heap shares a
  page with the last code, so its writes kept dropping hot blocks. A sync
  now keeps the warming counts.
- 5.1: an idle PS/2 port skips its tick.
- 5.2: VGA capture swaps words in bulk, skips 8 pixels at a time when
  looking for edges, and converts colours through a table.
- 5.3, partly: on the PRO CPU, LEDC's end-of-pass kick sets its candidate
  bits only, because MCPWM's kick recomputes the same events straight
  after. That saves 2.8M of 6.7M `next_event` calls on the steady run.
- 1.5, partly: a hook can have a native form (`PcHook::native`).
  - `_xtos_set_intlevel` becomes a one-instruction block of its own at the
    hook's PC, for calls only, kept apart from any block decoded there.
  - Static and dynamic exits link to it; it returns through a dynamic exit.
  - 1.3M interpreter dispatches go, and about 3.5% of cycles.
- Generated code writes each guest register through to the CPU as it sets
  it. No register value lives on into an exit, so exits store nothing and
  carry 6 values, not 18. That saves 2–3% of cycles, and the IR is 20%
  smaller.
- The default threshold is now 300.
- 5.1, the ULP: its idle passes are skipped exactly (`agon::ulp_idle`).
  - One pass of the PS/2 program is recorded, with the state before each
    step.
  - The pass must read only RTC slow memory and two registers that change
    only by the CPU's or the board's doing, rewrite only values already
    there, and not wake the CPU.
  - Later, from any of its steps, while what it read still reads the same
    and both PS/2 devices are quiet, the ULP jumps to the step it would
    reach by the end of the batch or by the next key repeat. Its clocks and
    instructions are counted.
  - Never when the board's events are logged (replays).
  - ULP and PS/2 fell from about 6.6% of the emulation thread to 4.4%.
- 5.2: a published frame keeps its 6-bit colours, and is made into RGB
  only when asked for. Before, every frame was converted, but only the host
  link and `final.ppm` use one.

Learned:

- Thresholds:
  - After the head-only fix and register write-through, 300 is best on the
    scenario and the first frame, and within 2% of 100 on steady.
  - With one compiler thread, 100 loses: the waits for the queue cost more
    than warming up.
  - Compiling costs about 1.5M cycles a block, mostly regalloc2, even at
    `opt_level=none`. It is the limit on a lower threshold.
- Stores must keep checking both the first and the last byte's code line,
  because the interpreter allows unaligned accesses.

Where the steady run's emulation thread goes now:

- 36% generated code.
- About 25% interpreter: about 20M dispatches at roughly 100 cycles each.
  15M of them are warm-up, meaning 1000 runs × the length of each new
  block.
- About 15% devices: ULP, PS/2, VGA capture, event scheduling.

Next, as of 2026-12-12. The 2026-12-17 revision supersedes this list: the
compile items are deferred, and the window-vector hooks and base-register
lookups are now steps 4 and 3.3.

- Compiling faster, so that a lower threshold pays.
  - The fixed cost is about 190 µs even for a 2-instruction block, and
    about 1.3 µs per IR value on top.
  - Dropped: one shared exit trampoline per compiler, tail-called by every
    block. It cut compile time by a third, but generated code got 3–5%
    slower.
- The window-vector hooks: 650k dispatches, each with an ENTRY or RETW
  that leaves the block first.
- One page lookup for memory accesses through the same unchanged base
  register (stack frames through a1).
- A loop in the JIT wrapper for cold straight-line code was not worth it:
  a cold decline is already an early return, before any lookup.
- Dropped: treating the line after a Deadline decline as cold. Device
  events often leave the PC alone, and cold interpretation rose by half.
- The interpreter is bound by latency, not instruction count. Fetching an
  instruction in one read cut its instructions by 6.5% but not its
  cycles; it stays, for simplicity.
