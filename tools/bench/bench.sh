#!/bin/sh
# M7 benchmarks: reflexe's JIT against flexe's JIT (flexe-trace --jit,
# poll-spin on, as the adapter runs it), in user-mode CPU cycles of each
# emulator's emulation thread (counted by perf, so unlike wall time they do
# not move with the CPU's clock speed).
#
# usage: tools/bench/bench.sh [RUNS]   (default 3; prints the median)
#
# Steady state, the target (PLAN.md, M7). The firmware's boot ends at about
# 4.3 emulated seconds, when the VDP's main loop starts. perf counts only
# the window from FROM to FROM+LEN emulated seconds: the harness tells it
# when to start through its control FIFO (--from, --perf-ctl).
#   idle   the boot general poll, then nothing: the VDP waits at the prompt
#   busy   tools/bench/steady.py: drawing that lasts past the window
# Reported as Gcycles per emulated second, and flexe / reflexe.
#
# Regression checks (reflexe only, whole runs):
#   scenario  the M0 scenario (tools/flexe-trace/scenario.py), to its poll
#   first     boot to the first VGA frame
#
# Needs perf, a release build and tools/flexe-trace/build.sh. REFLEXE and
# FLEXE override the binaries; FLEXE=none skips flexe. FROM and LEN
# override the window (default 5 and 2). ONLY=idle (or busy, scenario,
# first) runs one workload, for quick checks while iterating.
set -e
cd "$(dirname "$0")/../.."
runs=${1:-3}
from=${FROM:-5}
len=${LEN:-2}
fw=agon-vdp/.pio/build/esp32dev/firmware.bin
reflexe=${REFLEXE:-target/release/reflexe-agon}
flexe=${FLEXE:-target/flexe-trace/flexe-trace}
dir=$(mktemp -d "${TMPDIR:-/tmp}/reflexe-bench.XXXXXX")
trap 'rm -rf "$dir"' EXIT

mkdir -p "$dir/scenario" "$dir/busy" "$dir/idle"
python3 tools/flexe-trace/scenario.py "$dir/scenario"
printf '2500 10 5 0 0\n2600 -3 -2 1 1\n2700 0 0 0 0\n' > "$dir/scenario/mouse.txt"
python3 tools/bench/steady.py "$dir/busy" 400
printf '\027\000\200\001' > "$dir/idle/uart2-in.bin"
mkfifo "$dir/ctl" "$dir/ack"
end=$(echo "$from + $len" | bc)

args() {
    case $1 in
    scenario) echo "--done 0x42:0.5 --uart2-in $dir/scenario/uart2-in.bin --keys $dir/scenario/keys.txt --mouse $dir/scenario/mouse.txt" ;;
    first) echo "--frames 1" ;;
    idle | busy) echo "--uart2-in $dir/$1/uart2-in.bin --seconds $end --from $from --perf-ctl $dir/ctl,$dir/ack" ;;
    esac
}

# The user-mode cycles of "$@"'s main thread (named after the program), in
# billions. With WINDOW set, perf starts disabled and the program enables it.
cycles_once() {
    if [ -n "$WINDOW" ]; then
        # perf gets the FIFOs as descriptors opened read-write, so neither
        # side blocks opening them.
        perf record -q -D -1 --control fd:8,9 -e cycles:u -c 1000003 -o "$dir/perf.data" \
            "$@" > /dev/null 2>&1 8<>"$dir/ctl" 9<>"$dir/ack" || { echo "failed: $*" >&2; exit 1; }
    else
        perf record -q -e cycles:u -c 1000003 -o "$dir/perf.data" "$@" > /dev/null 2>&1 ||
            { echo "failed: $*" >&2; exit 1; }
    fi
    perf report -i "$dir/perf.data" --sort comm --stdio 2>/dev/null | awk -v comm="$(basename "$1")" '
        /Event count/ { total = $NF }
        $2 == comm { sub("%", "", $1); share = $1 }
        END { printf "%.3f\n", total * share / 100 / 1e9 }'
}

# The median of $runs.
cycles() {
    i=0
    while [ $i -lt "$runs" ]; do
        cycles_once "$@"
        i=$((i + 1))
    done | sort -n | awk '{a[NR]=$1} END {printf "%.3f", a[int((NR+1)/2)]}'
}

want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

echo "steady state, window ${from}s to ${end}s, Gcycles per emulated second (median of $runs)"
printf '%-10s %10s %10s %8s\n' workload reflexe flexe ratio
for w in idle busy; do
    want $w || continue
    r=$(WINDOW=1 cycles "$reflexe" --firmware "$fw" --serial-console --flexe-batches --flexe-regions --out "$dir/r" $(args $w))
    r=$(echo "scale=3; $r / $len" | bc)
    if [ "$flexe" = none ]; then
        printf '%-10s %10s %10s %8s\n' $w "$r" - -
        continue
    fi
    f=$(WINDOW=1 cycles "$flexe" --firmware "$fw" --jit --out "$dir/f" $(args $w))
    f=$(echo "scale=3; $f / $len" | bc)
    printf '%-10s %10s %10s %8s\n' $w "$r" "$f" "$(echo "scale=2; $f / $r" | bc)"
done

if want scenario || want first; then
    echo
    echo "regression checks, reflexe Gcycles (median of $runs)"
    for w in scenario first; do
        want $w || continue
        printf '%-10s %10s\n' $w "$(cycles "$reflexe" --firmware "$fw" --serial-console --out "$dir/r" $(args $w))"
    done
fi
