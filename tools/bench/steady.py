#!/usr/bin/env python3
"""Write a steady-state benchmark workload: MOS-to-VDP bytes that keep the
VDP busy drawing for several emulated seconds, so JIT warm-up does not
dominate the time.

usage: steady.py OUT_DIR [ROUNDS]   (writes OUT_DIR/uart2-in.bin)

It opens with the boot general poll, then repeats text, lines, filled
triangles and circles in mode 1, and ends with general poll &42, so a run
stops with --done 0x42:S.
"""
import struct, sys

def w(v):
    return struct.pack('<h', v)

def vdu(*parts):
    out = b''
    for p in parts:
        out += p if isinstance(p, bytes) else bytes([p])
    return out

rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 120
s = vdu(23, 0, 0x80, 0x01)
s += vdu(22, 1)
for r in range(rounds):
    s += b'Round %d of the reflexe steady-state benchmark\r\n' % r
    for i in range(16):
        s += vdu(18, 0, (r + i) % 4)
        s += vdu(25, 4, w(20 * i), w(10 * r % 800), 25, 5, w(1279 - 20 * i), w(1023 - 10 * r % 800))
    s += vdu(25, 4, w(100), w(100), 25, 4, w(600), w(150), 25, 0x55, w(300), w(700))
    s += vdu(25, 4, w(640), w(512), 25, 0x95, w(640 + 8 * (r % 40)), w(512))
s += vdu(23, 0, 0x80, 0x42)
open(f'{sys.argv[1]}/uart2-in.bin', 'wb').write(s)
