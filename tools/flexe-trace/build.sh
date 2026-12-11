#!/usr/bin/env bash
# Build the flexe reference trace harness.
#
# Source: the reference emulator's already-patched flexe tree
# (flexe-agon-emulator/build/flexe-source, produced by its `make`) plus
# trace-hook.patch, which adds one opt-in per-instruction observer. The
# reference tree itself is never modified: everything is copied into
# target/flexe-trace/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
ref="$root/flexe-agon-emulator"
out="$root/target/flexe-trace"
jobs=${BUILD_JOBS:-$(nproc)}

[[ -d $ref/build/flexe-source/src ]] || {
    echo "missing $ref/build/flexe-source: run 'make' in flexe-agon-emulator first" >&2; exit 2; }

mkdir -p "$out"
# Rebuild the library only when the reference source or the patch changed.
stamp=$( (cd "$ref/build/flexe-source" && find . -type f -print0 | sort -z | xargs -0 sha256sum;
          sha256sum < "$here/trace-hook.patch") | sha256sum | cut -d' ' -f1)
if [[ ! -f $out/flexe-core/libxtensa-emu-lib.a || $(cat "$out/lib.stamp" 2>/dev/null) != "$stamp" ]]; then
    rm -rf -- "$out/flexe-source" "$out/lib.stamp"
    cp -R "$ref/build/flexe-source" "$out/flexe-source"
    patch --fuzz=0 -p1 -d "$out/flexe-source" < "$here/trace-hook.patch"
    # Same configuration as the reference build (scripts/build.sh there).
    cmake -S "$out/flexe-source" -B "$out/flexe-core" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DFLEXE_LTO=OFF -DNATIVE_ARCH=OFF \
        -DFLEXE_CCACHE=OFF >/dev/null
    cmake --build "$out/flexe-core" --target xtensa-emu-lib --parallel "$jobs" > "$out/lib-build.log" 2>&1 ||
        { tail -30 "$out/lib-build.log" >&2; exit 1; }
    echo "$stamp" > "$out/lib.stamp"
fi

# The adapter's ULP and PS/2 models change device state through two calls
# that are not MMIO; route them through flexe_trace.c, which records them.
redirect="-Dperiph_gpio_set_input=trace_gpio_set_input -Dperiph_ulp_wake=trace_ulp_wake"
for m in ulp ps2; do
    cc -std=c17 -O2 -g -Wall -Wextra -I"$ref/adapter" -I"$out/flexe-source/src" $redirect \
        -c "$ref/adapter/$m.c" -o "$out/$m.o"
done
cc -std=c17 -O2 -g -Wall -Wextra -I"$ref/adapter" -I"$out/flexe-source/src" \
    "$here/flexe_trace.c" "$out/ulp.o" "$out/ps2.o" \
    "$out/flexe-core/libxtensa-emu-lib.a" \
    -o "$out/flexe-trace" -lssl -lcrypto -lz -lm -lpthread
echo "built $out/flexe-trace"
