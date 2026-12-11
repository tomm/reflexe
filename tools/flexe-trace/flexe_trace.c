/* flexe-trace: deterministic, headless run of the Agon VDP firmware on the
 * reference flexe engine (interpreter), recording what the firmware uses.
 *
 * The run loop mirrors flexe-agon-emulator/adapter/flexe_vdp.c vdp_loop()
 * without threads, wall-clock pacing or a live eZ80: the same batch size,
 * APP-CPU RTC servicing, console-enable injection at 300M cycles, UART2
 * admission at 302.4M cycles, scripted keys and ULP/PS2 stepping. Frame
 * detection, packet parsing and key scripts follow that adapter (MIT,
 * Copyright 2026 Brandon Gates).
 *
 * Outputs (in --out DIR):
 *   mmio.tsv        every MMIO word touched: reads, writes, first instruction
 *   mmio-blocks.tsv the same, summed per peripheral block
 *   romstubs.tsv    ROM/firmware stubs that ran, with call counts
 *   unhandled.tsv   MMIO accesses flexe itself does not model
 *   opcodes.tsv     (--coverage) instruction mnemonics: dynamic/static counts
 *   sregs.tsv       (--coverage) special/user registers used by RSR/WSR/XSR/RUR/WUR
 *   uart0.log, vdp-to-mos.bin, audio.raw, final.ppm, stats.json
 *   (audio.raw: the high byte of each I2S0 sample, as the adapter writes it)
 *
 * --trace FILE writes a binary event trace (see TRACE FORMAT below), which
 * reflexe reproduces for lockstep comparison. A name ending in .zst is
 * compressed through zstd.
 *
 * Per-instruction observation (--coverage, --trace, --slow) uses flexe's
 * diagnostic slow path, which disables its cached-dispatch and poll-spin
 * accelerations. Cached dispatch is exactly equivalent; poll-spin shifts
 * timing slightly (see --no-poll-spin). The lockstep reference is therefore
 * the interpreter without poll-spin.
 */
#define _POSIX_C_SOURCE 200809L
#include "flexe_session.h"
#include "flexe_log.h"
#include "memory.h"
#include "peripherals.h"
#include "rom_stubs.h"
#include "target.h"
#include "xtensa.h"
#include "ulp.h"
#include "ps2.h"
#include <getopt.h>
#include <openssl/evp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* trace-hook.patch */
extern void (*g_flexe_trace_insn)(xtensa_cpu_t *cpu);
extern int g_dbg_step_trace;

/* Required by flexe's touch stubs; the adapter defines it too. */
volatile int emu_app_running = 1;

#define BATCH 10000
#define CPU_HZ 240000000ull

/* ===== TRACE FORMAT (version 6, little-endian) =====
 * Header: "RFXTRACE", u32 version, u32 flags (bit 0: full register records).
 * Records, each starting with a tag byte:
 *  0x01 INSNH   u8 core, u32 pc, u32 ccount, u64 chain_hash
 *  0x07 INSN    u8 core, u32 pc, u32 ccount
 *  0x11 INSNF   u8 core, u32 state[STATE_WORDS]
 *  0x02 MMIO_R  u8 who, u32 addr, u32 value
 *  0x03 MMIO_W  u8 who, u32 addr, u32 value, u32 mask   (plain write: mask 0)
 *  0x04 HOOK    u8 core, u32 pc, i32 result, u32 span_room   (PC hook dispatch,
 *               e.g. ROM stub; span_room is the batch room flexe offered it)
 *  0x05 BATCH   u8 kind, u64 core0 cycle_count, u64 core1 cycle_count,
 *                u32 core0 ccount, u32 core1 ccount,
 *                u64 TIMG0 LACT, u64 TIMG1 LACT (as core 0 reads them)
 *               kind: 0 core1 RTC run, 1 core0 run, 2 post_batch
 *  0x06 INJECT  u8 uart, u8 len, u8 bytes[len]
 *  0x08 IRQ     u8 core, u32 interrupt   (the core's INTERRUPT register changed)
 *  0x09 RAMW    u32 addr, u32 value      (RAM word written by the ULP, or by a
 *                                         hook, recorded after its HOOK)
 *  0x0A HOOKST  u8 core, u32 words[HOOK_STATE_WORDS]   (the core after a hook
 *               that ran, other than a window vector; recorded after its HOOK
 *               and RAMW records; see hook_state_words for the order)
 *  0x0B GPIOIN  u8 pin, u8 level         (the PS/2 model set a pad's input level)
 *  0x0C ULPWAKE                          (the ULP executed WAKE)
 *  0x0D KEY     u16 code, u8 down        (a scripted key reached the keyboard)
 *  0x0E MOUSE   i32 dx, i32 dy, i32 dz, u8 buttons   (a scripted mouse event)
 *  0x0F MOUSEON                          (a mouse is connected; written before
 *                                         the PS/2 devices start)
 * who: 0/1 CPU core, 2 ULP/PS2 model, 3 harness itself.
 *
 * One instruction record per non-halted interpreter dispatch, recorded before
 * the instruction (or the PC hook at its address) runs. Instruction indices
 * count these records over both cores. Recording covers indices
 * [--trace-from, --trace-from + --trace-count); other records are written
 * while that window is open.
 *
 * State words, in order: pc, ccount, ps, sar, windowbase, windowstart, lbeg,
 * lend, lcount, a0..a15 (current window). chain_hash is FNV-1a 64 over the
 * little-endian bytes of the state words of every recorded instruction so
 * far, in order, the current one included, starting from the FNV offset
 * basis at the first recorded instruction.
 *
 * IRQ records carry changes made outside the cores' own instructions
 * (peripherals, stubs, the harness), so a replay can reproduce interrupt
 * delivery. They are written after the MMIO access or hook call that made the
 * change, and otherwise before the next instruction record or at a batch
 * boundary, whichever comes first.
 *
 * With --hash-every K, every Kth
 * recorded instruction (counting from the first, which is one) is an INSNH
 * and the rest are INSN; the chain still covers them all. */
#define STATE_WORDS 25

static const char *out_dir;

static FILE *trace;
static bool trace_is_pipe, trace_full, trace_active;
static uint64_t trace_from, trace_count = UINT64_MAX;
static uint64_t hash_every = 1, recorded;
static uint64_t chain = 0xcbf29ce484222325ull;

static bool coverage;
static uint64_t insn_index;
static int who = 3;

static flexe_session_t *session;
static xtensa_mem_t *mem;

static void die(const char *msg) {
    fprintf(stderr, "flexe-trace: %s\n", msg);
    exit(2);
}

static FILE *out_open(const char *name, const char *mode) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s", out_dir, name) >= (int)sizeof path)
        die("path too long");

    FILE *f = fopen(path, mode);
    if (!f) {
        perror(path);
        exit(2);
    }
    return f;
}

/* ===== Trace encoding ===== */

static inline void put8(uint8_t v) { fputc(v, trace); }

static inline void put16(uint16_t v) {
    put8((uint8_t)v);
    put8((uint8_t)(v >> 8));
}

static inline void put32(uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    fwrite(b, 1, 4, trace);
}

static inline void put64(uint64_t v) {
    put32((uint32_t)v);
    put32((uint32_t)(v >> 32));
}

static void state_words(const xtensa_cpu_t *c, uint32_t w[STATE_WORDS]) {
    w[0] = c->pc;
    w[1] = c->ccount;
    w[2] = c->ps;
    w[3] = c->sar;
    w[4] = c->windowbase;
    w[5] = c->windowstart;
    w[6] = c->lbeg;
    w[7] = c->lend;
    w[8] = c->lcount;

    for (unsigned i = 0; i < 16; i++)
        w[9 + i] = c->ar[(c->windowbase * 4u + i) & 63u];
}

static uint64_t fnv1a(uint64_t h, const uint32_t *w, unsigned n) {
    for (unsigned i = 0; i < n; i++) {
        for (unsigned b = 0; b < 4; b++) {
            h ^= (w[i] >> (8 * b)) & 0xffu;
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

/* ===== Interrupt-line changes ===== */

static uint32_t last_interrupt[2];

static void note_interrupts(void) {
    if (!trace_active) return;

    for (int k = 0; k < 2; k++) {
        const xtensa_cpu_t *c = flexe_session_cpu(session, k);
        if (c->interrupt == last_interrupt[k]) continue;

        last_interrupt[k] = c->interrupt;
        put8(0x08);
        put8((uint8_t)k);
        put32(c->interrupt);
    }
}

/* ===== Per-instruction observer ===== */

static uint64_t *pc_counts;          /* indexed by pc - PREDECODE_BASE */
static uint64_t pc_outside;          /* dispatches outside the predecode range */
static uint64_t insns_per_core[2];

static void trace_insn(const xtensa_cpu_t *cpu) {
    uint32_t w[STATE_WORDS];
    state_words(cpu, w);

    if (trace_full) {
        put8(0x11);
        put8((uint8_t)cpu->core_id);
        for (unsigned i = 0; i < STATE_WORDS; i++) put32(w[i]);
        return;
    }

    chain = fnv1a(chain, w, STATE_WORDS);
    bool with_hash = ++recorded % hash_every == 1 % hash_every;

    put8(with_hash ? 0x01 : 0x07);
    put8((uint8_t)cpu->core_id);
    put32(w[0]);
    put32(w[1]);
    if (with_hash) put64(chain);
}

static void on_insn(xtensa_cpu_t *cpu) {
    if (cpu->halted) return;  /* the halted path is idle time, not a dispatch */

    who = cpu->core_id;
    insns_per_core[cpu->core_id & 1]++;

    if (coverage) {
        uint32_t off = cpu->pc - PREDECODE_BASE;
        if (off < PREDECODE_SIZE) pc_counts[off]++;
        else pc_outside++;
    }

    if (trace) {
        trace_active = insn_index >= trace_from && insn_index - trace_from < trace_count;
        if (trace_active) {
            note_interrupts();
            trace_insn(cpu);
        }
    }

    insn_index++;
}

/* ===== MMIO observation ===== */

typedef struct { mmio_handler_t orig; } mmio_wrap_t;
typedef struct { uint64_t reads, writes, first; uint32_t who_mask, last_write; } mmio_stat_t;

static mmio_wrap_t *wraps;
static mmio_stat_t *mstats;
static uint32_t mmio_base, mmio_words;

static mmio_stat_t *mstat(uint32_t addr) {
    uint32_t i = (addr - mmio_base) / 4u;
    if (i >= mmio_words) return NULL;

    mmio_stat_t *s = &mstats[i];
    if (!s->reads && !s->writes) s->first = insn_index;
    s->who_mask |= 1u << who;
    return s;
}

static uint32_t wrap_read(void *ctx, uint32_t addr) {
    mmio_wrap_t *w = ctx;
    uint32_t v = w->orig.read(w->orig.ctx, addr);

    mmio_stat_t *s = mstat(addr);
    if (s) s->reads++;

    if (trace_active) {
        put8(0x02);
        put8((uint8_t)who);
        put32(addr);
        put32(v);
        note_interrupts();
    }
    return v;
}

static void note_write(uint32_t addr, uint32_t val, uint32_t mask) {
    mmio_stat_t *s = mstat(addr);
    if (s) {
        s->writes++;
        s->last_write = val;
    }

    if (trace_active) {
        put8(0x03);
        put8((uint8_t)who);
        put32(addr);
        put32(val);
        put32(mask);
    }
}

static void wrap_write(void *ctx, uint32_t addr, uint32_t val) {
    mmio_wrap_t *w = ctx;
    note_write(addr, val, 0);
    w->orig.write(w->orig.ctx, addr, val);
    note_interrupts();
}

static void wrap_mwrite(void *ctx, uint32_t addr, uint32_t val, uint32_t mask) {
    mmio_wrap_t *w = ctx;
    note_write(addr, val, mask);
    w->orig.masked_write(w->orig.ctx, addr, val, mask);
    note_interrupts();
}

/* Interpose on every registered MMIO page. Idempotent, so it can be repeated
 * after a software reset re-registers handlers. */
static void wrap_mmio(void) {
    mmio_base = mem_target(mem)->peripheral_start;
    mmio_words = mem->mmio_page_count * 1024u;

    if (!wraps) {
        wraps = calloc(mem->mmio_page_count, sizeof *wraps);
        mstats = calloc(mmio_words, sizeof *mstats);
        if (!wraps || !mstats) die("out of memory");
    }

    for (uint32_t i = 0; i < mem->mmio_page_count; i++) {
        mmio_handler_t *h = &mem->mmio[i];
        if (!h->read && !h->write && !h->masked_write) continue;
        if (h->ctx == &wraps[i]) continue;

        wraps[i].orig = *h;
        h->ctx = &wraps[i];
        h->read = wraps[i].orig.read ? wrap_read : NULL;
        h->write = wraps[i].orig.write ? wrap_write : NULL;
        h->masked_write = wraps[i].orig.masked_write ? wrap_mwrite : NULL;
    }
}

/* ===== PC hook observation (ROM and firmware stubs) =====
 * flexe's ROM-stub log callback is not used: setting it changes stub
 * behaviour (stub_idf_heap_lock_wrapper declines when it is set). */

static xtensa_pc_hook_fn orig_hook;
static void *orig_hook_ctx;

/* The canonical window-vector hooks decline overflows while flexe's write
 * journal is on, and a replay runs them itself, so they are not journalled. */
static bool is_window_vector(const xtensa_cpu_t *cpu, uint32_t pc) {
    uint32_t off = pc - cpu->vecbase;
    return off <= 0x140u && off % 0x40u == 0u &&
           xtensa_window_vectors_are_canonical(cpu->mem, cpu->vecbase);
}

static uint64_t hooks_journal_overflow;

/* ar[64], pc, ccount, windowbase, windowstart, ps, sar, lbeg, lend, lcount,
 * intenable, br, vecbase, exccause, excvaddr, epc[7], eps[7], excsave[7],
 * depc, ccompare[3], scompare1, misc[4], cpenable, acclo, acchi, mr[4],
 * threadptr, fcr, fsr, fr[16] (bits), halted, irq_check. */
#define HOOK_STATE_WORDS 136

static void hook_state(const xtensa_cpu_t *cpu) {
    uint32_t w[HOOK_STATE_WORDS];
    unsigned n = 0;
#define W(x) (w[n++] = (uint32_t)(x))
    for (int i = 0; i < 64; i++) W(cpu->ar[i]);
    W(cpu->pc); W(cpu->ccount); W(cpu->windowbase); W(cpu->windowstart); W(cpu->ps);
    W(cpu->sar); W(cpu->lbeg); W(cpu->lend); W(cpu->lcount); W(cpu->intenable); W(cpu->br);
    W(cpu->vecbase); W(cpu->exccause); W(cpu->excvaddr);
    for (int i = 0; i < 7; i++) W(cpu->epc[i]);
    for (int i = 0; i < 7; i++) W(cpu->eps[i]);
    for (int i = 0; i < 7; i++) W(cpu->excsave[i]);
    W(cpu->depc);
    for (int i = 0; i < 3; i++) W(cpu->ccompare[i]);
    W(cpu->scompare1);
    for (int i = 0; i < 4; i++) W(cpu->misc[i]);
    W(cpu->cpenable); W(cpu->acclo); W(cpu->acchi);
    for (int i = 0; i < 4; i++) W(cpu->mr[i]);
    W(cpu->threadptr); W(cpu->fcr); W(cpu->fsr);
    for (int i = 0; i < 16; i++) {
        uint32_t bits;
        memcpy(&bits, &cpu->fr[i], 4);
        W(bits);
    }
    W(cpu->halted);
    W(cpu->irq_check);
#undef W
    if (n != HOOK_STATE_WORDS) die("hook state size");

    put8(0x0A);
    put8((uint8_t)cpu->core_id);
    for (unsigned i = 0; i < n; i++) put32(w[i]);
}

static int wrap_hook(xtensa_cpu_t *cpu, uint32_t pc, void *ctx) {
    (void)ctx;
    uint32_t span_room = cpu->native_span_room;
    bool journal = trace_active && !is_window_vector(cpu, pc);
    if (journal) mem_journal_begin();

    int r = orig_hook(cpu, pc, orig_hook_ctx);

    if (journal) mem_journal_pause();
    if (trace_active) {
        put8(0x04);
        put8((uint8_t)cpu->core_id);
        put32(pc);
        put32((uint32_t)r);
        put32(span_room);
        note_interrupts();
    }

    /* The words the hook wrote, with their final values. */
    if (journal) {
        if (g_mem_journal_count >= MEM_JOURNAL_MAX) hooks_journal_overflow++;
        for (int i = 0; i < g_mem_journal_count; i++) {
            uint32_t addr = g_mem_journal[i].addr;
            bool seen = false;
            for (int j = 0; j < i && !seen; j++) seen = g_mem_journal[j].addr == addr;
            if (seen) continue;

            put8(0x09);
            put32(addr);
            put32(mem_read32(mem, addr));
        }
        mem_journal_end();
        if (trace_active && r != 0) hook_state(cpu);
    }
    return r;
}

static void wrap_pc_hooks(void) {
    xtensa_cpu_t *cpu = flexe_session_cpu(session, 0);
    orig_hook = cpu->pc_hook;
    orig_hook_ctx = cpu->pc_hook_ctx;
    if (!orig_hook) return;

    for (int k = 0; k < 2; k++) {
        xtensa_cpu_t *c = flexe_session_cpu(session, k);
        if (c->pc_hook != orig_hook || c->pc_hook_ctx != orig_hook_ctx)
            die("cores have different PC hooks");
        c->pc_hook = wrap_hook;
        c->pc_hook_ctx = NULL;
    }
}

/* ===== Instruction coherence (after adapter/flexe_vdp.c) =====
 * flexe predecodes instructions. ISYNC re-reads executable SRAM, which the
 * guest may have written, and invalidates the predecode if it changed. */

#define IRAM_START 0x40070000u
#define IRAM_LENGTH 0x00050000u

static uint8_t *iram_shadow;

static void instruction_sync(xtensa_cpu_t *cpu, void *unused) {
    (void)unused;
    const uint8_t *current = mem_get_ptr(cpu->mem, IRAM_START);
    if (!current || !memcmp(current, iram_shadow, IRAM_LENGTH)) return;

    memcpy(iram_shadow, current, IRAM_LENGTH);
    xtensa_invalidate_code(cpu, IRAM_START, IRAM_LENGTH);
}

static void install_instruction_sync(void) {
    iram_shadow = malloc(IRAM_LENGTH);
    if (!iram_shadow) die("out of memory");
    memcpy(iram_shadow, mem_get_ptr(mem, IRAM_START), IRAM_LENGTH);

    for (int k = 0; k < 2; k++) {
        flexe_session_cpu(session, k)->instruction_sync = instruction_sync;
        flexe_session_cpu(session, k)->instruction_sync_ctx = NULL;
    }
}

/* ===== VGA / UART capture (after adapter/flexe_vdp.c) ===== */

#define RASTER_COLUMNS 1408u
#define RASTER_ROWS 1200u

static uint8_t raster[RASTER_ROWS][RASTER_COLUMNS];
static uint8_t rgb[1024 * 768 * 3];
static unsigned scan_x, scan_y, scan_columns, scan_rows;
static uint8_t previous_pixel;
static bool scan_started;

static unsigned screen_width = 640, screen_height = 480;
static unsigned crop_left = 144, crop_top = 34, scan_repeat = 1;
static unsigned expected_columns = 800, expected_rows = 525;
static unsigned output_width = 640, output_height = 480;

static uint64_t frames, vga_skipped, audio_samples, uart2_tx, uart0_tx;
static uint32_t audio_rate, pixel_rate;
static FILE *uart0_log, *uart2_out, *audio_out;

static unsigned packet_state, packet_code, packet_length, packet_used;
static uint8_t packet[256];
static int done_byte = -1;
static uint64_t done_settle_cycles, done_at_cycles;

static uint64_t current_cycles(void) { return flexe_session_cpu(session, 0)->cycle_count; }

/* Timings are the modelines of Agon VDP's standard modes. */
static void select_geometry(unsigned width, unsigned height) {
    struct timing {unsigned w,h,ht,hs,vt,vs,repeat;};
    static const struct timing modes[] = {
        {640,480,800,656,525,490,1}, {640,240,800,656,262,245,2},
        {320,240,400,328,262,245,2}, {320,200,400,328,224,206,2},
        {512,384,672,524,403,385,2}, {640,512,844,664,533,513,2},
        {640,256,844,664,267,257,4}, {800,600,1056,840,628,601,1},
        {1024,768,1344,1048,806,771,1}
    };

    for (unsigned i = 0; i < sizeof modes / sizeof modes[0]; ++i) {
        const struct timing *t = &modes[i];
        if (width != t->w || height != t->h) continue;

        screen_width = width;
        screen_height = height;
        crop_left = t->ht - t->hs;
        crop_top = (t->vt - t->vs) * t->repeat - 1u;
        scan_repeat = t->repeat;
        expected_columns = t->ht;
        expected_rows = t->vt * t->repeat;
        return;
    }
    fprintf(stderr, "flexe-trace: unsupported visible geometry %ux%u\n", width, height);
}

/* Watch VDP-to-MOS packets for general poll answers and mode information. */
static void parse_packet(uint8_t byte) {
    if (packet_state == 0) {
        if (byte < 0x80u) return;
        packet_code = byte;
        packet_state = 1;
    } else if (packet_state == 1) {
        packet_length = byte;
        packet_used = 0;
        packet_state = packet_length ? 2 : 0;
    } else {
        packet[packet_used++] = byte;
        if (packet_used != packet_length) return;

        if (packet_code == 0x80u && packet_length == 1u && packet[0] == done_byte && !done_at_cycles)
            done_at_cycles = current_cycles() + done_settle_cycles;
        if (packet_code == 0x86u && packet_length == 8u)
            select_geometry(packet[0] | ((unsigned)packet[1] << 8), packet[2] | ((unsigned)packet[3] << 8));
        packet_state = 0;
    }
}

static void uart2_output(void *unused, uint8_t byte) {
    (void)unused;
    fputc(byte, uart2_out);
    uart2_tx++;
    parse_packet(byte);
}

static void uart0_output(void *unused, uint8_t byte) {
    (void)unused;
    fputc(byte, uart0_log);
    uart0_tx++;
}

static void publish_frame(void) {
    if (scan_columns != expected_columns || scan_rows != expected_rows ||
        crop_left + screen_width > RASTER_COLUMNS ||
        crop_top + (screen_height - 1u) * scan_repeat >= RASTER_ROWS) return;

    for (unsigned y = 0; y < screen_height; ++y) {
        const uint8_t *line = raster[crop_top + y * scan_repeat] + crop_left;
        for (unsigned x = 0; x < screen_width; ++x) {
            uint8_t c = line[x];
            size_t o = ((size_t)y * screen_width + x) * 3u;
            rgb[o] = (c & 3u) * 85u;
            rgb[o + 1u] = ((c >> 2) & 3u) * 85u;
            rgb[o + 2u] = ((c >> 4) & 3u) * 85u;
        }
    }

    output_width = screen_width;
    output_height = screen_height;
    frames++;
}

/* Decode the raster from the VSync (bit 7) and HSync (bit 6) pixel bits. */
static void capture_vga(void *unused, int port, const uint8_t *data, size_t length,
                        uint32_t rate, uint8_t bits, uint8_t channels) {
    (void)unused; (void)port;
    if (bits != 8u || channels != 1u || (length & 3u)) {
        vga_skipped++;
        return;
    }
    pixel_rate = rate;

    for (size_t i = 0; i < length; ++i) {
        uint8_t c = data[i ^ 2u];

        if (!(c & 0x80u) && (previous_pixel & 0x80u)) {
            if (scan_started && scan_y < RASTER_ROWS) {
                scan_rows = scan_y + 1u;
                publish_frame();
            }
            scan_started = true;
            scan_y = UINT32_MAX;
        }

        if (!(c & 0x40u) && (previous_pixel & 0x40u)) {
            if (scan_x) scan_columns = scan_x;
            scan_x = 0;
            scan_y++;
        }

        if (scan_started && scan_y < RASTER_ROWS && scan_x < RASTER_COLUMNS)
            raster[scan_y][scan_x] = c;
        scan_x++;
        previous_pixel = c;
    }
}

static void capture_audio(void *unused, int port, const uint8_t *data, size_t length,
                          uint32_t rate, uint8_t bits, uint8_t channels) {
    (void)unused; (void)port;
    if (bits != 16u || channels != 1u || (length & 3u)) die("unsupported audio DMA format");
    audio_rate = rate;
    audio_samples += length / 2u;
    for (size_t i = 0; i < length; i += 2u) fputc(data[(i ^ 2u) + 1u], audio_out);
}

/* ===== Inputs ===== */

static uint8_t *uart2_in;
static size_t uart2_in_len, uart2_in_pos;

static struct {uint64_t ms; uint16_t code; uint8_t down;} keys[1024];
static unsigned keys_len, keys_next;

/* Key script: <emulated ms> <PS/2 set-2 code in hex> d|u, '#' comments. */
static void load_keys(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        exit(2);
    }

    char line[256];
    unsigned n = 0;
    while (fgets(line, sizeof line, f)) {
        ++n;
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;

        unsigned long long ms;
        unsigned code;
        char dir;
        int got = sscanf(line, "%llu %x %c", &ms, &code, &dir);
        if (got <= 0) continue;
        if (got != 3 || (dir != 'd' && dir != 'u') || keys_len == sizeof keys / sizeof keys[0] ||
            (keys_len && ms < keys[keys_len - 1].ms)) {
            fprintf(stderr, "flexe-trace: keys line %u: bad or out of order\n", n);
            exit(2);
        }

        keys[keys_len].ms = ms;
        keys[keys_len].code = (uint16_t)code;
        keys[keys_len++].down = dir == 'd';
    }
    fclose(f);
}

/* Mouse script (the adapter's AGON_FLEXE_MOUSE): "connected" for a mouse
 * with no script, else <emulated ms> <dx> <dy> <dz> <buttons> per line. */
static struct {uint64_t ms; int dx, dy, dz; unsigned buttons;} mouse_script[1024];
static unsigned mouse_len, mouse_next;
static bool mouse_connected;

static void load_mouse(const char *path) {
    mouse_connected = true;
    if (!strcmp(path, "connected")) return;

    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        exit(2);
    }

    char line[256];
    unsigned n = 0;
    while (fgets(line, sizeof line, f)) {
        ++n;
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;

        unsigned long long ms;
        int dx, dy, dz;
        unsigned buttons;
        int got = sscanf(line, "%llu %d %d %d %u", &ms, &dx, &dy, &dz, &buttons);
        if (got <= 0) continue;
        if (got != 5 || mouse_len == sizeof mouse_script / sizeof mouse_script[0] ||
            (mouse_len && ms < mouse_script[mouse_len - 1].ms)) {
            fprintf(stderr, "flexe-trace: mouse line %u: bad or out of order\n", n);
            exit(2);
        }

        mouse_script[mouse_len].ms = ms;
        mouse_script[mouse_len].dx = dx;
        mouse_script[mouse_len].dy = dy;
        mouse_script[mouse_len].dz = dz;
        mouse_script[mouse_len++].buttons = buttons;
    }
    fclose(f);
}

static void load_uart2_in(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(2);
    }

    size_t cap = 0;
    for (;;) {
        if (uart2_in_len == cap) {
            cap = cap ? cap * 2 : 65536;
            uart2_in = realloc(uart2_in, cap);
            if (!uart2_in) die("out of memory");
        }

        size_t n = fread(uart2_in + uart2_in_len, 1, cap - uart2_in_len, f);
        if (!n) break;
        uart2_in_len += n;
    }
    fclose(f);
}

static void inject(esp32_periph_t *p, int uart, const uint8_t *bytes, size_t n) {
    if (!n) return;
    size_t got = periph_uart_rx_inject_num(p, uart, bytes, n);

    if (trace_active) {
        put8(0x06);
        put8((uint8_t)uart);
        put8((uint8_t)got);
        fwrite(bytes, 1, got, trace);
    }

    if (got != n) die("UART input rejected");
}

/* ulp.c and ps2.c are compiled with their calls to these two redirected
 * here (see build.sh), so the trace sees every pad level and ULP wake. */
void trace_gpio_set_input(esp32_periph_t *p, int pin, int level) {
    if (trace_active) {
        put8(0x0B);
        put8((uint8_t)pin);
        put8(level ? 1u : 0u);
    }
    periph_gpio_set_input(p, pin, level);
}

void trace_ulp_wake(esp32_periph_t *p) {
    if (trace_active) put8(0x0C);
    periph_ulp_wake(p);
}

static void batch_record(uint8_t kind) {
    if (!trace_active) return;
    note_interrupts();
    put8(0x05);
    put8(kind);
    put64(flexe_session_cpu(session, 0)->cycle_count);
    put64(flexe_session_cpu(session, 1)->cycle_count);
    put32(flexe_session_cpu(session, 0)->ccount);
    put32(flexe_session_cpu(session, 1)->ccount);
    for (int group = 0; group < 2; group++) {
        uint64_t lact = 0;
        periph_lact_counter_at_ccount(flexe_session_periph(session),
                                      flexe_session_cpu(session, 0), group, 0, &lact);
        put64(lact);
    }
}

/* ===== Reports ===== */

static const char *block_name(uint32_t a) {
    static const struct {uint32_t base, size; const char *name;} blocks[] = {
        {0x3FF00000,0x1000,"DPORT"},{0x3FF01000,0x1000,"AES"},{0x3FF02000,0x1000,"RSA"},
        {0x3FF03000,0x1000,"SHA"},{0x3FF10000,0x4000,"DPORT_MMU"},{0x3FF1F000,0x1000,"PID"},
        {0x3FF40000,0x1000,"UART0"},{0x3FF42000,0x1000,"SPI1"},{0x3FF43000,0x1000,"SPI0"},
        {0x3FF44000,0xF00,"GPIO"},{0x3FF44F00,0x100,"GPIO_SD"},{0x3FF45000,0x1000,"FE2"},
        {0x3FF46000,0x1000,"FE"},{0x3FF47000,0x1000,"FRC_TIMER"},{0x3FF48000,0x400,"RTC_CNTL"},
        {0x3FF48400,0x400,"RTCIO"},{0x3FF48800,0x400,"SENS"},{0x3FF48C00,0x400,"RTC_I2C"},
        {0x3FF49000,0x1000,"IO_MUX"},{0x3FF4B000,0x1000,"HINF"},{0x3FF4C000,0x1000,"UHCI1"},
        {0x3FF4F000,0x1000,"I2S0"},{0x3FF50000,0x1000,"UART1"},{0x3FF53000,0x1000,"I2C0"},
        {0x3FF54000,0x1000,"UHCI0"},{0x3FF55000,0x1000,"SLCHOST"},{0x3FF56000,0x1000,"RMT"},
        {0x3FF57000,0x1000,"PCNT"},{0x3FF58000,0x1000,"SLC"},{0x3FF59000,0x1000,"LEDC"},
        {0x3FF5A000,0x1000,"EFUSE"},{0x3FF5B000,0x1000,"FLASH_ENCRYPT"},{0x3FF5E000,0x1000,"PWM0"},
        {0x3FF5F000,0x1000,"TIMG0"},{0x3FF60000,0x1000,"TIMG1"},{0x3FF64000,0x1000,"SPI2"},
        {0x3FF65000,0x1000,"SPI3"},{0x3FF66000,0x1000,"SYSCON"},{0x3FF67000,0x1000,"I2C1"},
        {0x3FF68000,0x1000,"SDMMC"},{0x3FF69000,0x2000,"EMAC"},{0x3FF6B000,0x1000,"TWAI"},
        {0x3FF6C000,0x1000,"PWM1"},{0x3FF6D000,0x1000,"I2S1"},{0x3FF6E000,0x1000,"UART2"},
        {0x3FF6F000,0x1000,"PWM2"},{0x3FF70000,0x1000,"PWM3"},{0x3FF75000,0x1000,"RNG/WDEV"},
    };

    for (unsigned i = 0; i < sizeof blocks / sizeof blocks[0]; i++)
        if (a - blocks[i].base < blocks[i].size) return blocks[i].name;
    return "?";
}

static void write_mmio_reports(void) {
    struct {const char *name; uint64_t reads, writes, words, first;} blk[128];
    unsigned nblk = 0;

    FILE *f = out_open("mmio.tsv", "w");
    fprintf(f, "addr\tblock\treads\twrites\tfirst_insn\twho\tlast_write\n");
    for (uint32_t i = 0; i < mmio_words; i++) {
        mmio_stat_t *s = &mstats[i];
        if (!s->reads && !s->writes) continue;

        uint32_t a = mmio_base + i * 4u;
        const char *name = block_name(a);
        char whos[8] = "";
        unsigned k = 0;
        for (unsigned w = 0; w < 4; w++)
            if (s->who_mask & (1u << w)) whos[k++] = "01UH"[w];
        fprintf(f, "%08x\t%s\t%llu\t%llu\t%llu\t%s\t%08x\n", a, name, (unsigned long long)s->reads,
                (unsigned long long)s->writes, (unsigned long long)s->first, whos, s->last_write);

        unsigned b = 0;
        while (b < nblk && strcmp(blk[b].name, name)) b++;
        if (b == nblk) {
            if (nblk == 128) continue;
            blk[nblk].name = name;
            blk[nblk].reads = blk[nblk].writes = blk[nblk].words = 0;
            blk[nblk].first = s->first;
            nblk++;
        }
        blk[b].reads += s->reads;
        blk[b].writes += s->writes;
        blk[b].words++;
        if (s->first < blk[b].first) blk[b].first = s->first;
    }
    fclose(f);

    f = out_open("mmio-blocks.tsv", "w");
    fprintf(f, "block\twords\treads\twrites\tfirst_insn\n");
    for (unsigned b = 0; b < nblk; b++)
        fprintf(f, "%s\t%llu\t%llu\t%llu\t%llu\n", blk[b].name, (unsigned long long)blk[b].words,
                (unsigned long long)blk[b].reads, (unsigned long long)blk[b].writes,
                (unsigned long long)blk[b].first);
    fclose(f);

    esp32_periph_t *p = flexe_session_periph(session);
    f = out_open("unhandled.tsv", "w");
    fprintf(f, "addr\tblock\twrite\tcount\tfirst_value\tpc\tcore\n");
    size_t n = periph_unhandled_audit_count(p);
    for (size_t i = 0; i < n; i++) {
        periph_unhandled_site_t site;
        if (!periph_unhandled_audit_get(p, i, &site)) continue;
        fprintf(f, "%08x\t%s\t%d\t%llu\t%08x\t%08x\t%u\n", site.address, block_name(site.address),
                site.write, (unsigned long long)site.count, site.first_value, site.pc, site.core);
    }
    fclose(f);
}

static void write_stub_report(void) {
    esp32_rom_stubs_t *rom = flexe_session_rom(session);

    FILE *f = out_open("romstubs.tsv", "w");
    fprintf(f, "addr\tname\tcalls\n");
    int n = rom_stubs_stub_count(rom);
    for (int i = 0; i < n; i++) {
        const char *name;
        uint32_t addr, count;
        if (rom_stubs_get_stats(rom, i, &name, &addr, &count) || !count) continue;
        fprintf(f, "%08x\t%s\t%u\n", addr, name ? name : "?", count);
    }
    fprintf(f, "-\tUNREGISTERED\t%d\n", rom_stubs_unregistered_count(rom));
    fclose(f);
}

typedef struct { char key[48]; uint64_t dynamic, statics; } tally_t;

static int tally_cmp(const void *a, const void *b) {
    const tally_t *x = a, *y = b;
    if (x->dynamic != y->dynamic) return x->dynamic < y->dynamic ? 1 : -1;
    return strcmp(x->key, y->key);
}

static void tally_add(tally_t *t, unsigned *n, unsigned cap, const char *key, uint64_t count) {
    for (unsigned i = 0; i < *n; i++) {
        if (!strcmp(t[i].key, key)) {
            t[i].dynamic += count;
            t[i].statics++;
            return;
        }
    }

    if (*n == cap) return;
    snprintf(t[*n].key, sizeof t[*n].key, "%s", key);
    t[*n].dynamic = count;
    t[*n].statics = 1;
    (*n)++;
}

static bool is_sr_access(const char *mnem) {
    static const char *const names[] = {"rsr", "wsr", "xsr", "rur", "wur"};
    for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strncmp(mnem, names[i], 3) && (mnem[3] == 0 || mnem[3] == '.')) return true;
    return false;
}

static void write_tally(const char *name, const char *header, tally_t *t, unsigned n) {
    qsort(t, n, sizeof t[0], tally_cmp);
    FILE *f = out_open(name, "w");
    fprintf(f, "%s\tdynamic\tstatic\n", header);
    for (unsigned i = 0; i < n; i++)
        fprintf(f, "%s\t%llu\t%llu\n", t[i].key, (unsigned long long)t[i].dynamic,
                (unsigned long long)t[i].statics);
    fclose(f);
}

/* Disassemble each executed PC once (from memory as it is at the end of the
 * run) and aggregate by mnemonic, and by register for special-register
 * accesses. ROM-region PCs are PC-hook (stub) dispatch sites: ROM bytes are
 * not loaded, so they disassemble as "ill". */
static void write_coverage(void) {
    enum { CAP = 2048 };
    static tally_t ops[CAP], srs[CAP];
    unsigned nops = 0, nsrs = 0;
    uint64_t rom_static = 0, rom_dynamic = 0;
    xtensa_cpu_t *cpu = flexe_session_cpu(session, 0);

    for (uint32_t off = 0; off < PREDECODE_SIZE; off++) {
        if (!pc_counts[off]) continue;

        uint32_t pc = PREDECODE_BASE + off;
        if (pc < ESP32_FIRMWARE_INSN_ADDR_LOW) {
            rom_static++;
            rom_dynamic += pc_counts[off];
        }

        char text[128], mnem[48];
        xtensa_disasm(cpu, pc, text, sizeof text);
        if (sscanf(text, "%47s", mnem) != 1) snprintf(mnem, sizeof mnem, "?");
        tally_add(ops, &nops, CAP, mnem, pc_counts[off]);

        if (is_sr_access(mnem)) {
            const char *comma = strrchr(text, ',');
            const char *sp = strchr(text, ' ');
            const char *opnd = comma ? comma + 1 : (sp ? sp + 1 : "");
            while (*opnd == ' ') opnd++;

            char key[48];
            snprintf(key, sizeof key, "%.8s %.30s", mnem, strchr(mnem, '.') ? "" : opnd);
            tally_add(srs, &nsrs, CAP, key, pc_counts[off]);
        }
    }

    write_tally("opcodes.tsv", "mnemonic", ops, nops);
    FILE *f = out_open("opcodes.tsv", "a");
    fprintf(f, "#outside-predecode\t%llu\t-\n#rom-region\t%llu\t%llu\n", (unsigned long long)pc_outside,
            (unsigned long long)rom_dynamic, (unsigned long long)rom_static);
    fclose(f);

    write_tally("sregs.tsv", "insn", srs, nsrs);
}

static void write_frame(void) {
    FILE *f = out_open("final.ppm", "wb");
    fprintf(f, "P6\n%u %u\n255\n", output_width, output_height);
    fwrite(rgb, 3, (size_t)output_width * output_height, f);
    fclose(f);
}

/* ===== Initial machine state (--dump-initial) =====
 * A text description of the machine just before its first instruction, which
 * reflexe reproduces in its own tests: a SHA-256 per memory backing, the page
 * table as runs of pages mapped contiguously into one backing, and each core's
 * reset state. Raw backings are written alongside as FILE.<backing>.bin. */

static const char *const backing_names[FLEXE_MEM_BACKING_COUNT] = {
    "sram", "rom", "flash_data", "flash_insn", "rtc_fast", "rtc_slow", "psram",
};

/* Which backing, and where in it, a host page pointer refers to. */
static bool locate_page(const uint8_t *page, unsigned *backing, uint32_t *offset) {
    for (unsigned b = 0; b < FLEXE_MEM_BACKING_COUNT; b++) {
        const uint8_t *base = mem_backing_ptr(mem, (flexe_mem_backing_t)b);
        uint32_t size = mem_backing_size(mem, (flexe_mem_backing_t)b);
        if (base && page >= base && page < base + size) {
            *backing = b;
            *offset = (uint32_t)(page - base);
            return true;
        }
    }
    return false;
}

static void dump_cpu(FILE *f, const xtensa_cpu_t *c) {
    int k = c->core_id;
    fprintf(f, "cpu%d.pc %08x\n", k, c->pc);
    fprintf(f, "cpu%d.ps %08x\n", k, c->ps);
    fprintf(f, "cpu%d.windowbase %u\n", k, c->windowbase);
    fprintf(f, "cpu%d.windowstart %08x\n", k, c->windowstart);
    fprintf(f, "cpu%d.vecbase %08x\n", k, c->vecbase);
    fprintf(f, "cpu%d.prid %08x\n", k, c->prid);
    fprintf(f, "cpu%d.atomctl %08x\n", k, c->atomctl);
    fprintf(f, "cpu%d.configid0 %08x\n", k, c->configid0);
    fprintf(f, "cpu%d.configid1 %08x\n", k, c->configid1);
    fprintf(f, "cpu%d.ccount %08x\n", k, c->ccount);
    fprintf(f, "cpu%d.next_timer_event %08x\n", k, c->next_timer_event);
    fprintf(f, "cpu%d.running %d\n", k, c->running);
    fprintf(f, "cpu%d.seed_entry_link %d\n", k, c->seed_entry_link);
    fprintf(f, "cpu%d.pc_written %d\n", k, c->_pc_written != 0);
    fprintf(f, "cpu%d.cycle_count %llu\n", k, (unsigned long long)c->cycle_count);
    for (unsigned i = 0; i < 64; i++)
        if (c->ar[i]) fprintf(f, "cpu%d.ar%u %08x\n", k, i, c->ar[i]);
    fprintf(f, "cpu%d.int_level", k);
    for (unsigned i = 0; i < 32; i++) fprintf(f, " %u", c->int_level[i]);
    fprintf(f, "\n");
}

int main(int argc, char **argv);

static void dump_initial(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) {
        perror(path);
        exit(2);
    }

    for (unsigned b = 0; b < FLEXE_MEM_BACKING_COUNT; b++) {
        const uint8_t *base = mem_backing_ptr(mem, (flexe_mem_backing_t)b);
        uint32_t size = mem_backing_size(mem, (flexe_mem_backing_t)b);
        unsigned char digest[32];
        unsigned int len = 0;
        EVP_Digest(base, size, digest, &len, EVP_sha256(), NULL);

        fprintf(f, "backing %s %08x ", backing_names[b], size);
        for (unsigned i = 0; i < len; i++) fprintf(f, "%02x", digest[i]);
        fprintf(f, "\n");

        char raw[4200];
        snprintf(raw, sizeof raw, "%s.%s.bin", path, backing_names[b]);
        FILE *r = fopen(raw, "wb");
        if (!r || fwrite(base, 1, size, r) != size) die("cannot write raw backing");
        fclose(r);
    }

    /* Runs of consecutive guest pages that are contiguous in one backing. */
    uint32_t run_start = 0, run_offset = 0;
    unsigned run_backing = 0;
    bool in_run = false;
    for (uint64_t page = 0; page <= MEM_PAGE_TABLE_SIZE; page++) {
        unsigned b = 0;
        uint32_t off = 0;
        bool mapped = page < MEM_PAGE_TABLE_SIZE && mem->page_table[page];
        if (mapped && !locate_page(mem->page_table[page], &b, &off)) die("page outside all backings");

        bool continues = in_run && mapped && b == run_backing &&
                         off == run_offset + (uint32_t)(page - run_start) * 4096u;
        if (in_run && !continues) {
            fprintf(f, "map %08x %08x %s %08x\n", run_start << 12,
                    (uint32_t)(page << 12) - 1u, backing_names[run_backing], run_offset);
            in_run = false;
        }
        if (mapped && !in_run) {
            in_run = true;
            run_start = (uint32_t)page;
            run_backing = b;
            run_offset = off;
        }
    }

    fprintf(f, "flash_usable_size %08x\n", mem_flash_usable_size(mem));
    dump_cpu(f, flexe_session_cpu(session, 0));
    dump_cpu(f, flexe_session_cpu(session, 1));

    /* Each MMIO page's handlers, as offsets from main() for addr2line. */
    for (uint32_t i = 0; i < mem->mmio_page_count; i++) {
        const mmio_handler_t *h = &mem->mmio[i];
        fprintf(f, "mmio %08x read %+lld write %+lld mwrite %+lld\n",
                mem_target(mem)->peripheral_start + i * 4096u,
                h->read ? (long long)((uintptr_t)h->read - (uintptr_t)main) : 0,
                h->write ? (long long)((uintptr_t)h->write - (uintptr_t)main) : 0,
                h->masked_write ? (long long)((uintptr_t)h->masked_write - (uintptr_t)main) : 0);
    }

    /* Every registered PC hook, in registration order. */
    esp32_rom_stubs_t *rom = flexe_session_rom(session);
    for (int i = 0, n = rom_stubs_stub_count(rom); i < n; i++) {
        const char *name;
        uint32_t addr, count;
        if (rom_stubs_get_stats(rom, i, &name, &addr, &count) == 0)
            fprintf(f, "hook %08x %s\n", addr, name ? name : "?");
    }
    fclose(f);
}

/* ===== Options and run loop ===== */

typedef struct {
    const char *firmware, *trace_path, *keys_path, *mouse_path, *uart2_path, *dump_path;
    const char *perf_ctl;
    uint64_t stop_cycles, stop_frames, from_cycles;
    bool slow, no_poll_spin, jit;
} options_t;

static void usage(void) {
    fprintf(stderr,
        "usage: flexe-trace --firmware FILE.bin --out DIR [options]\n"
        "  --cycles N         stop when core 0 reaches N cycles (240 MHz)\n"
        "  --seconds S        stop after S emulated seconds\n"
        "  --frames N         stop after N complete VGA frames\n"
        "  --done B:S         stop S seconds after the VDP answers general poll byte B\n"
        "  --uart2-in FILE    bytes for UART2 (as MOS would send), admitted like the adapter\n"
        "  --keys FILE        scripted PS/2 keys: <ms> <set-2 hex code> d|u\n"
        "  --mouse FILE|connected  a PS/2 mouse, scripted: <ms> <dx> <dy> <dz> <buttons>\n"
        "  --coverage         instruction/special-register coverage (slow path)\n"
        "  --trace FILE[.zst] binary event trace (slow path)\n"
        "  --trace-full       full register records instead of hashes\n"
        "  --hash-every K     emit the chained state hash every K instructions (default 1)\n"
        "  --trace-from N     first instruction index to record\n"
        "  --trace-count N    number of instructions to record\n"
        "  --slow             use the diagnostic slow path without recording\n"
        "  --no-poll-spin     disable only flexe's poll-spin collapse\n"
        "  --jit              run flexe's JIT, as the adapter does (no tracing)\n"
        "  --from S           start the measured window at S emulated seconds\n"
        "  --perf-ctl CTL,ACK at --from, write 'enable' to perf's control FIFO CTL\n"
        "                     and wait for its 'ack' on ACK\n"
        "  --dump-initial F   describe the machine before its first instruction to F\n"
        "                     (and raw backings to F.<backing>.bin); runs only if a\n"
        "                     stop condition is also given\n");
    exit(2);
}

static options_t parse_options(int argc, char **argv) {
    static const struct option opts[] = {
        {"firmware",1,0,'f'},{"out",1,0,'o'},{"cycles",1,0,'c'},{"seconds",1,0,'s'},
        {"frames",1,0,'F'},{"done",1,0,'d'},{"uart2-in",1,0,'u'},{"keys",1,0,'k'},{"mouse",1,0,'m'},
        {"coverage",0,0,'C'},{"trace",1,0,'t'},{"trace-full",0,0,'T'},{"trace-from",1,0,'a'},
        {"trace-count",1,0,'n'},{"slow",0,0,'S'},{"no-poll-spin",0,0,'P'},{"hash-every",1,0,'K'},
        {"dump-initial",1,0,'D'},{"jit",0,0,'J'},{"from",1,0,'W'},{"perf-ctl",1,0,'p'},{0,0,0,0}};
    options_t o = {0};

    int c;
    while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
        switch (c) {
        case 'f': o.firmware = optarg; break;
        case 'o': out_dir = optarg; break;
        case 'c': o.stop_cycles = strtoull(optarg, NULL, 0); break;
        case 's': o.stop_cycles = (uint64_t)(strtod(optarg, NULL) * (double)CPU_HZ); break;
        case 'F': o.stop_frames = strtoull(optarg, NULL, 0); break;
        case 'd': {
            char *end;
            long b = strtol(optarg, &end, 0);
            double s = -1;
            if (*end == ':') s = strtod(end + 1, &end);
            if (*end || b < 0 || b > 255 || !(s >= 0)) die("invalid --done (want <byte>:<seconds>)");
            done_byte = (int)b;
            done_settle_cycles = (uint64_t)(s * (double)CPU_HZ);
            break;
        }
        case 'u': o.uart2_path = optarg; break;
        case 'k': o.keys_path = optarg; break;
        case 'm': o.mouse_path = optarg; break;
        case 'C': coverage = true; break;
        case 't': o.trace_path = optarg; break;
        case 'T': trace_full = true; break;
        case 'a': trace_from = strtoull(optarg, NULL, 0); break;
        case 'n': trace_count = strtoull(optarg, NULL, 0); break;
        case 'S': o.slow = true; break;
        case 'P': o.no_poll_spin = true; break;
        case 'J': o.jit = true; break;
        case 'W': o.from_cycles = (uint64_t)(strtod(optarg, NULL) * (double)CPU_HZ); break;
        case 'p': o.perf_ctl = optarg; break;
        case 'D': o.dump_path = optarg; break;
        case 'K':
            hash_every = strtoull(optarg, NULL, 0);
            if (!hash_every) die("--hash-every must be positive");
            break;
        default: usage();
        }
    }

    if (!o.firmware || !out_dir || optind != argc) usage();
    if (o.jit && (coverage || o.trace_path || o.slow || o.dump_path))
        die("--jit runs untraced: no --coverage, --trace, --slow or --dump-initial");
    if (!o.stop_cycles && !o.stop_frames && done_byte < 0 && !o.dump_path)
        die("give a stop condition (--cycles/--seconds/--frames/--done)");
    if (o.perf_ctl && !o.from_cycles) die("--perf-ctl needs --from");
    return o;
}

/* Tell perf (started with -D -1 --control) to start counting, and wait
 * until it has. */
static void perf_enable(const char *ctl_ack) {
    char ctl[4096];
    const char *comma = strchr(ctl_ack, ',');
    if (!comma || (size_t)(comma - ctl_ack) >= sizeof ctl) die("invalid --perf-ctl (want CTL,ACK)");
    memcpy(ctl, ctl_ack, (size_t)(comma - ctl_ack));
    ctl[comma - ctl_ack] = 0;

    FILE *c = fopen(ctl, "w");
    if (!c) die("cannot open the perf control FIFO");
    fputs("enable\n", c);
    fclose(c);

    FILE *a = fopen(comma + 1, "r");
    if (!a) die("cannot open the perf ack FIFO");
    char line[16];
    if (!fgets(line, sizeof line, a) || strncmp(line, "ack", 3)) die("perf did not ack");
    fclose(a);
}

static void open_trace(const char *path) {
    size_t len = strlen(path);
    if (len > 4 && !strcmp(path + len - 4, ".zst")) {
        if (strchr(path, '\'')) die("trace path may not contain a quote");
        char cmd[4200];
        snprintf(cmd, sizeof cmd, "zstd -q -f -T0 -o '%s'", path);
        trace = popen(cmd, "w");
        trace_is_pipe = true;
    } else {
        trace = fopen(path, "wb");
    }
    if (!trace) die("cannot open trace");

    fwrite("RFXTRACE", 1, 8, trace);
    put32(6);
    put32(trace_full ? 1u : 0u);
    trace_active = trace_from == 0 && trace_count;
}

static agon_ulp_t ulp;
static agon_ps2_t ps2, mouse;

/* One iteration of adapter/flexe_vdp.c vdp_loop(), less host I/O. Returns
 * the stop reason, or NULL to continue; sets *faulted on a fault. */
static const char *run_batch(const options_t *o, bool *console_sent, bool *faulted) {
    esp32_periph_t *p = flexe_session_periph(session);
    xtensa_cpu_t *cpu = flexe_session_cpu(session, 0), *other = flexe_session_cpu(session, 1);

    /* The adapter services the APP CPU's RTC interrupt before the PRO CPU. */
    who = 3;
    if (mem_read32(mem, 0x3ff48044) & 32) {
        flexe_session_run_core(session, 1, BATCH);
        batch_record(0);
    }

    /* Serial console enable, then MOS bytes as UART2 FIFO space allows. */
    who = 3;
    if (!*console_sent && cpu->cycle_count >= 300000000ull) {
        static const uint8_t console[] = {23, 0, 254, 1};
        if (128u - periph_uart_rx_pending_num(p, 2) >= sizeof console) {
            inject(p, 2, console, sizeof console);
            *console_sent = true;
        }
    }
    if (*console_sent && cpu->cycle_count >= 302400000ull) {
        size_t space = 128u - periph_uart_rx_pending_num(p, 2);
        if (space > 128u) space = 128u;
        size_t n = uart2_in_len - uart2_in_pos;
        if (n > space) n = space;
        inject(p, 2, uart2_in + uart2_in_pos, n);
        uart2_in_pos += n;
    }

    if (cpu->debug_break || other->debug_break || cpu->breakpoint_hit || other->breakpoint_hit ||
        flexe_session_run_core(session, 0, BATCH) < 0) {
        fprintf(stderr, "flexe-trace: fault PCs=%08x/%08x cause=%u/%u\n",
                cpu->pc, other->pc, cpu->exccause, other->exccause);
        *faulted = true;
        return "fault";
    }
    batch_record(1);
    flexe_session_post_batch(session, BATCH);
    batch_record(2);

    who = 3;
    if (o->stop_cycles && cpu->cycle_count >= o->stop_cycles) return "cycles";
    if (o->stop_frames && frames >= o->stop_frames) return "frames";
    if (done_at_cycles && cpu->cycle_count >= done_at_cycles) return "done";

    /* Keyboard script and the 8 MHz ULP, which runs the firmware's PS/2 code. */
    who = 2;
    while (keys_next < keys_len && keys[keys_next].ms * (CPU_HZ / 1000u) <= cpu->cycle_count) {
        if (trace_active) {
            put8(0x0D);
            put16(keys[keys_next].code);
            put8(keys[keys_next].down);
        }
        agon_ps2_event(&ps2, keys[keys_next].code, keys[keys_next].down, ulp.ticks / 8);
        keys_next++;
    }
    while (mouse_next < mouse_len && mouse_script[mouse_next].ms * (CPU_HZ / 1000u) <= cpu->cycle_count) {
        unsigned i = mouse_next++;
        if (trace_active) {
            put8(0x0E);
            put32((uint32_t)mouse_script[i].dx);
            put32((uint32_t)mouse_script[i].dy);
            put32((uint32_t)mouse_script[i].dz);
            put8((uint8_t)mouse_script[i].buttons);
        }
        agon_ps2_mouse_event(&mouse, mouse_script[i].dx, mouse_script[i].dy, mouse_script[i].dz,
                             mouse_script[i].buttons);
    }
    static uint32_t rtc_slow_before[0x2000 / 4];
    const uint8_t *rtc_slow = mem_backing_ptr(mem, FLEXE_MEM_RTC_SLOW);
    if (trace_active) memcpy(rtc_slow_before, rtc_slow, sizeof rtc_slow_before);

    while (ulp.ticks < cpu->cycle_count / 30) {
        agon_ps2_tick(&ps2, p, ulp.ticks / 8);
        agon_ps2_tick(&mouse, p, ulp.ticks / 8);
        unsigned ticks = agon_ulp_step(&ulp, mem, p);
        if (!ticks || ps2.fault || mouse.fault) {
            fprintf(stderr, "flexe-trace: ULP/PS2 execution failed\n");
            *faulted = true;
            return "ulp-fault";
        }
        ulp.ticks += ticks;
    }

    if (trace_active) {
        for (uint32_t i = 0; i < 0x2000 / 4; i++) {
            uint32_t now;
            memcpy(&now, rtc_slow + i * 4, 4);
            if (now == rtc_slow_before[i]) continue;

            put8(0x09);
            put32(0x50000000u + i * 4);
            put32(now);
        }
        note_interrupts();
    }
    return NULL;
}

static void write_stats(const char *stop_reason, bool faulted) {
    esp32_periph_t *p = flexe_session_periph(session);
    xtensa_cpu_t *cpu = flexe_session_cpu(session, 0), *other = flexe_session_cpu(session, 1);

    FILE *f = out_open("stats.json", "w");
    fprintf(f, "{\"stopped\":\"%s\",\"faulted\":%s,\"cycles\":[%llu,%llu],\"insn_count\":[%llu,%llu],"
               "\"observed_dispatches\":[%llu,%llu],\"frames\":%llu,\"vga_skipped\":%llu,"
               "\"uart0_tx\":%llu,\"uart2_tx\":%llu,\"uart2_rx\":%zu,\"audio_samples\":%llu,\"audio_rate\":%u,"
               "\"pixel_rate\":%u,\"ulp_ticks\":%llu,\"ulp_instructions\":%llu,\"unhandled\":%d,"
               "\"unregistered\":%d,\"unmapped\":%llu,\"pc\":[\"%08x\",\"%08x\"]}\n",
            stop_reason, faulted ? "true" : "false",
            (unsigned long long)cpu->cycle_count, (unsigned long long)other->cycle_count,
            (unsigned long long)cpu->insn_count, (unsigned long long)other->insn_count,
            (unsigned long long)insns_per_core[0], (unsigned long long)insns_per_core[1],
            (unsigned long long)frames, (unsigned long long)vga_skipped,
            (unsigned long long)uart0_tx, (unsigned long long)uart2_tx, uart2_in_pos,
            (unsigned long long)audio_samples, audio_rate, pixel_rate,
            (unsigned long long)ulp.ticks, (unsigned long long)ulp.instructions,
            periph_unhandled_count(p), rom_stubs_unregistered_count(flexe_session_rom(session)),
            (unsigned long long)mem_unmapped_count(mem), cpu->pc, other->pc);
    fclose(f);
}

int main(int argc, char **argv) {
    options_t o = parse_options(argc, argv);
    mkdir(out_dir, 0777);
    if (o.keys_path) load_keys(o.keys_path);
    if (o.mouse_path) load_mouse(o.mouse_path);
    if (o.uart2_path) load_uart2_in(o.uart2_path);

    /* The adapter's configuration, but interpreted unless --jit, and
     * auditing unhandled MMIO (which only records). */
    flexe_set_debug_logging(false);
    flexe_session_config_t cfg = {.bin_path = o.firmware, .native_freertos = 1, .disable_jit = !o.jit,
                                  .unhandled_audit = 1, .uart_cb = uart0_output};
    uart0_log = out_open("uart0.log", "wb");
    uart2_out = out_open("vdp-to-mos.bin", "wb");
    audio_out = out_open("audio.raw", "wb");
    session = flexe_session_create(&cfg);
    if (!session) die("failed to load firmware");
    if ((flexe_session_jit(session) != 0) != o.jit) die(o.jit ? "JIT unavailable" : "JIT unexpectedly enabled");
    mem = flexe_session_mem(session);

    /* The adapter's ISYNC IRAM-coherence hook (installed below) invalidates
     * predecoded and JIT code. */
    esp32_periph_t *p = flexe_session_periph(session);
    periph_set_uart_callback_num(p, 2, uart2_output, NULL);
    periph_set_i2s_tx_callback(p, 1, capture_vga, NULL);
    periph_set_i2s_tx_callback(p, 0, capture_audio, NULL);

    if (o.dump_path) {
        dump_initial(o.dump_path);
        if (!o.stop_cycles && !o.stop_frames && done_byte < 0) {
            flexe_session_destroy(session);
            return 0;
        }
    }

    install_instruction_sync();
    wrap_mmio();
    wrap_pc_hooks();

    if (coverage) {
        pc_counts = calloc(PREDECODE_SIZE, sizeof *pc_counts);
        if (!pc_counts) die("out of memory");
    }
    if (o.trace_path) open_trace(o.trace_path);

    /* After the trace opens, so it records the PS/2 lines' idle levels. */
    agon_ps2_init(&ps2, p);
    if (mouse_connected) {
        if (trace_active) put8(0x0F);
        agon_ps2_mouse_init(&mouse, p);
    } else {
        agon_ps2_port_init(&mouse, p, 26, 27);
    }

    /* Any breakpoint disables flexe's poll-spin collapse, and nothing else
     * when it lies outside instruction space. */
    if (o.no_poll_spin)
        for (int k = 0; k < 2; k++) xtensa_set_breakpoint(flexe_session_cpu(session, k), 0xFFFFFFF0u);

    if (coverage || trace || o.slow) {
        g_flexe_trace_insn = on_insn;
        g_dbg_step_trace = 1;
        xtensa_enable_diagnostic_pc();
    }

    struct timespec t0, t1, tw = {0};
    clock_gettime(CLOCK_MONOTONIC, &t0);

    bool console_sent = false, faulted = false, in_window = false;
    uint64_t window_cycles = 0;
    unsigned resets = flexe_session_reset_count(session);
    const char *stop_reason;
    while (!(stop_reason = run_batch(&o, &console_sent, &faulted))) {
        if (o.from_cycles && !in_window && current_cycles() >= o.from_cycles) {
            in_window = true;
            window_cycles = current_cycles();
            if (o.perf_ctl) perf_enable(o.perf_ctl);
            clock_gettime(CLOCK_MONOTONIC, &tw);
        }
        if (flexe_session_reset_count(session) != resets) {
            resets = flexe_session_reset_count(session);
            wrap_mmio();
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double wall = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (in_window)
        fprintf(stderr, "flexe-trace: window from cycle %llu: %llu cycles in %.2fs wall\n",
                (unsigned long long)window_cycles,
                (unsigned long long)(current_cycles() - window_cycles),
                (double)(t1.tv_sec - tw.tv_sec) + (double)(t1.tv_nsec - tw.tv_nsec) * 1e-9);
    g_flexe_trace_insn = NULL;
    who = 3;

    write_mmio_reports();
    write_stub_report();
    if (coverage) write_coverage();
    write_frame();
    write_stats(stop_reason, faulted);

    if (trace) {
        if (trace_is_pipe) pclose(trace);
        else fclose(trace);
    }
    fclose(uart0_log);
    fclose(uart2_out);
    fclose(audio_out);

    if (hooks_journal_overflow)
        fprintf(stderr, "flexe-trace: %llu hook calls wrote more words than the journal holds\n",
                (unsigned long long)hooks_journal_overflow);
    fprintf(stderr, "flexe-trace: stopped (%s) at cycle %llu, %llu frames, %.1fs wall\n", stop_reason,
            (unsigned long long)flexe_session_cpu(session, 0)->cycle_count, (unsigned long long)frames, wall);
    flexe_session_destroy(session);
    return faulted ? 1 : 0;
}
