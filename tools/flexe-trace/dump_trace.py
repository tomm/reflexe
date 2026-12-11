#!/usr/bin/env python3
"""Print a flexe-trace binary trace (format: see flexe_trace.c) as text.

usage: dump_trace.py TRACE[.zst] [--limit N]
"""
import argparse, signal, struct, subprocess, sys

WHO = {0: 'cpu0', 1: 'cpu1', 2: 'ulp', 3: 'host'}
NAMES = ['pc', 'ccount', 'ps', 'sar', 'wb', 'ws', 'lbeg', 'lend', 'lcount'] + \
        [f'a{i}' for i in range(16)]


def open_trace(path):
    if path.endswith('.zst'):
        return subprocess.Popen(['zstd', '-dc', '--', path], stdout=subprocess.PIPE).stdout
    return open(path, 'rb')


def main():
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--limit', type=int, default=0, help='stop after N records')
    args = ap.parse_args()
    f = open_trace(args.trace)
    if f.read(8) != b'RFXTRACE':
        sys.exit('not a flexe-trace file')
    version, flags = struct.unpack('<II', f.read(8))
    print(f'# version {version} flags {flags:#x}')

    def rd(fmt):
        n = struct.calcsize(fmt)
        b = f.read(n)
        if len(b) != n:
            raise EOFError
        return struct.unpack(fmt, b)

    count = 0
    insn = 0
    out = sys.stdout
    try:
        while not args.limit or count < args.limit:
            t = f.read(1)
            if not t:
                break
            tag = t[0]
            if tag in (0x01, 0x07):
                core, pc, cc = rd('<BII')
                h = f' hash={rd("<Q")[0]:016x}' if tag == 0x01 else ''
                out.write(f'{insn:>12} I c{core} pc={pc:08x} cc={cc:08x}{h}\n')
                insn += 1
            elif tag == 0x11:
                core = rd('<B')[0]
                w = rd('<25I')
                regs = ' '.join(f'{n}={v:08x}' for n, v in zip(NAMES, w))
                out.write(f'{insn:>12} I c{core} {regs}\n')
                insn += 1
            elif tag == 0x02:
                who, addr, val = rd('<BII')
                out.write(f'{"":>12} R {WHO.get(who, who)} [{addr:08x}] -> {val:08x}\n')
            elif tag == 0x03:
                who, addr, val, mask = rd('<BIII')
                m = f' mask={mask:08x}' if mask else ''
                out.write(f'{"":>12} W {WHO.get(who, who)} [{addr:08x}] <- {val:08x}{m}\n')
            elif tag == 0x04:
                core, pc, r, room = rd('<BIiI')
                out.write(f'{"":>12} H c{core} hook pc={pc:08x} -> {r} (room {room})\n')
            elif tag == 0x05:
                kind, c0, c1, cc0, cc1, l0, l1 = rd('<BQQIIQQ')
                k = {0: 'core1-rtc', 1: 'core0', 2: 'post'}.get(kind, kind)
                out.write(f'{"":>12} B {k} cycles={c0}/{c1} ccount={cc0:08x}/{cc1:08x} lact={l0:x}/{l1:x}\n')
            elif tag == 0x06:
                uart, n = rd('<BB')
                data = f.read(n)
                out.write(f'{"":>12} X uart{uart} inject {data.hex()}\n')
            elif tag == 0x08:
                core, value = rd('<BI')
                out.write(f'{"":>12} Q c{core} interrupt={value:08x}\n')
            elif tag == 0x09:
                addr, value = rd('<II')
                out.write(f'{"":>12} M [{addr:08x}] <- {value:08x}\n')
            elif tag == 0x0A:
                core = rd('<B')[0]
                w = rd('<136I')
                out.write(f'{"":>12} S core{core} after hook: pc={w[64]:08x} ccount={w[65]:08x} '
                          f'wb={w[66]} ws={w[67]:04x} ps={w[68]:08x}\n')
            elif tag == 0x0B:
                pin, level = rd('<BB')
                out.write(f'{"":>12} G gpio{pin} input={level}\n')
            elif tag == 0x0C:
                out.write(f'{"":>12} W ulp wake\n')
            elif tag == 0x0D:
                code, down = rd('<HB')
                out.write(f'{"":>12} K key {code:04x} {"down" if down else "up"}\n')
            elif tag == 0x0E:
                dx, dy, dz, buttons = rd('<iiiB')
                out.write(f'{"":>12} K mouse {dx},{dy},{dz} buttons {buttons}\n')
            elif tag == 0x0F:
                out.write(f'{"":>12} K mouse connected\n')
            else:
                sys.exit(f'unknown tag {tag:#x} after record {count}')
            count += 1
    except EOFError:
        out.write('# truncated record at end\n')


if __name__ == '__main__':
    main()
