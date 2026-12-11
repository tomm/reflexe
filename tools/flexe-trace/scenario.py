#!/usr/bin/env python3
"""Write the M0 coverage scenario: MOS-to-VDP bytes and a PS/2 key script.

usage: scenario.py OUT_DIR   (writes OUT_DIR/uart2-in.bin, OUT_DIR/keys.txt)

The VDU stream exercises text, several screen modes (each with its own
modeline and I2S/APLL clock), graphics, a sound note and finally a general
poll (VDU 23,0,&80,&42) so the run can stop once everything was processed.
It opens with the general poll MOS sends at boot (byte &01).
"""
import struct, sys

def w(v):  # 16-bit little-endian VDU word
    return struct.pack('<h', v)

def vdu(*parts):
    out = b''
    for p in parts:
        out += p if isinstance(p, bytes) else bytes([p])
    return out

# The VDP ignores everything but VDU 23 until a general poll, which MOS
# sends first on boot (agon-vdp wait_eZ80()).
s = vdu(23, 0, 0x80, 0x01)
s += b'Hello from reflexe\r\n'
for mode in (1, 0, 3, 8, 1):
    s += vdu(22, mode)                                  # MODE
    s += b'Mode %d\r\n' % mode
    s += vdu(18, 0, 3)                                  # GCOL 0,3
    s += vdu(25, 4, w(100), w(100), 25, 5, w(500), w(400))   # MOVE, DRAW
    s += vdu(25, 0x95, w(300), w(300))                  # circle outline
s += vdu(23, 0, 0x85, 0, 0, 100, w(440), w(300))        # sound ch0: vol 100, 440Hz, 300ms
s += vdu(7)                                             # bell
s += b'Done\r\n'
s += vdu(23, 0, 0x80, 0x42)                              # general poll

out = sys.argv[1]
open(f'{out}/uart2-in.bin', 'wb').write(s)
# 'A' (set 2 code 1C) pressed and released after boot.
open(f'{out}/keys.txt', 'w').write('2000 1c d\n2100 1c u\n')
