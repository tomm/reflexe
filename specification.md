# Specification

This is a rust partial port of flexe (https://github.com/levkropp/flexe, ./flexe-agon-emulator/vendor/flexe).
It will implement LX6 CPU core, but only the ESP32 peripherals and features
that are used by Agon Platform firmware.

./flexe-agon-emulator/ provides a reference emulator so that instruction traces
and hardware accesses can be compared.

reflexe should aim to offer a rust API that roughly resembles the API
flexe offers.

You will need to build an harness so that reflexe can be run with agon firmware (./agon-vdp/.pio/build/esp32dev/firmware.bin).

Use cranelift to implement an xtensa LX6 JIT.

## Departures from flexe

Where reflexe deliberately behaves differently from flexe:

- The ROM's `software_reset` and `software_reset_cpu` set their reset bit
  in RTC_CNTL_OPTIONS0, as the real ROM does, so they reboot the firmware
  as `esp_restart` does: `software_reset` with reset cause SW_SYS (3),
  `software_reset_cpu(0)` with SW_CPU (12). The caller stops, and the
  session resets after the batch. `software_reset_cpu(1)` sets
  SW_APPCPU_RST and returns, since a reset of the APP CPU alone is not
  modelled. flexe's stub for both only stops the calling core.
- The host can reset the ESP32 as its EN pin would, which flexe offers no
  way to do: `ReflexeConnector::reset`, or `vdp_reset` in the native ABI.
  Between batches, the firmware boots again as from power-on: RAM and the
  RTC domain are cleared and the reset cause is POWERON (1). Flash keeps
  what it holds, the emulated clock runs on, the keyboard and mouse keep
  their state, and what MOS sent that the VDP had not taken is lost.
