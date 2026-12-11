#!/usr/bin/env bash
# Regenerate tools/flexe-trace/coverage/ from the M0 scenario (scenario.py).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
firmware=${1:-$root/agon-vdp/.pio/build/esp32dev/firmware.bin}
"$here/build.sh"
work="$root/target/flexe-trace/coverage-run"
rm -rf -- "$work"; mkdir -p "$work"
python3 "$here/scenario.py" "$work"
"$root/target/flexe-trace/flexe-trace" --firmware "$firmware" --out "$work" \
    --uart2-in "$work/uart2-in.bin" --keys "$work/keys.txt" --done 0x42:0.5 --coverage
for f in mmio.tsv mmio-blocks.tsv romstubs.tsv unhandled.tsv opcodes.tsv sregs.tsv stats.json uart0.log; do
    cp "$work/$f" "$here/coverage/$f"
done
sha256sum "$firmware" | sed "s|  .*|  firmware.bin|" > "$here/coverage/firmware.sha256"
echo "coverage written to $here/coverage"
