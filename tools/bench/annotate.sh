#!/bin/sh
# Annotate one translated block's host code with perf samples from the
# steady-state window: where the time goes inside generated code.
#
# usage: tools/bench/annotate.sh PERF_DATA GUEST_PC [REFLEXE ARGS...]
#
# PERF_DATA is a perf record of reflexe-agon (for example from a windowed
# run, as tools/bench/bench.sh makes). GUEST_PC is the block's guest
# address in hex (the x<pc> of its symbol). The remaining arguments rerun
# reflexe-agon with REFLEXE_JIT_DUMP to get the block's IR and machine code;
# give a stop condition that reaches the block's compilation.
#
# Prints the guest instructions, then the host disassembly with the share
# of the block's samples at each instruction. Samples are matched by offset
# within the symbol, so the rerun must compile the same block (same length).
# REFLEXE overrides the binary, as for bench.sh.
set -e
cd "$(dirname "$0")/../.."
data=$1
pc=$(echo "$2" | sed 's/^0x//')
shift 2
dir=$(mktemp -d "${TMPDIR:-/tmp}/reflexe-annotate.XXXXXX")
trap 'rm -rf "$dir"' EXIT

REFLEXE_JIT_DUMP=$pc "${REFLEXE:-target/release/reflexe-agon}" "$@" > /dev/null 2> "$dir/dump.txt" || true
grep '^; 0x' "$dir/dump.txt" | head -64
code=$(grep '^; code ' "$dir/dump.txt" | head -1)
[ -n "$code" ] || { echo "block $pc was not compiled in the rerun" >&2; exit 1; }
name=$(echo "$code" | cut -d' ' -f3)
prefix=$(echo "$name" | cut -d_ -f1-2)
echo "$code" | cut -d' ' -f4 | xxd -r -p > "$dir/code.bin"

# Samples by offset in any symbol of this block's PC and length.
perf script -i "$data" -F ip,sym,symoff 2>/dev/null |
    awk -v p="$prefix" '{ split($2, a, "+"); if (index(a[1], p "_") > 0) n[a[2]]++ }
        END { for (o in n) printf "%d %d\n", strtonum(o), n[o] }' | sort -n > "$dir/samples.txt"
total=$(awk '{ t += $2 } END { print t + 0 }' "$dir/samples.txt")
echo "; $total samples in ${prefix}_*"

objdump -D -b binary -m i386:x86-64 -M intel "$dir/code.bin" | grep '^ *[0-9a-f]*:' |
    awk -v total="$total" -v samples="$dir/samples.txt" '
        BEGIN { while ((getline l < samples) > 0) { split(l, a, " "); n[a[1]] = a[2] } }
        { off = strtonum("0x" substr($1, 1, length($1) - 1)); c = n[off] + 0
          printf "%6.2f%%  %s\n", total ? 100 * c / total : 0, $0 }'
