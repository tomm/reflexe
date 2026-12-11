//! ROM services. Real ROM code is not loaded; flexe answers ROM calls with
//! host stubs (`rom_stubs.c`). The stubs themselves arrive in M3; this holds
//! the state their construction leaves in guest memory.

use crate::bus::Bus;

/// `g_ticks_per_us_pro`: CPU ticks per microsecond, which ESP-IDF reads and
/// `ets_update_cpu_frequency` writes.
pub const G_TICKS_PER_US_PRO: u32 = 0x3FFE_01E0;

/// `phy_get_romfuncs()` result: a writable copy of the ROM's
/// `g_phyFuns_instance`, which libphy patches during initialisation.
pub const ROM_PHY_FUNCS: u32 = 0x5000_1900;

/// Initial `g_phyFuns_instance` of the ESP32 rev-0 ROM (106 entries).
pub const ESP32_REV0_PHY_ROMFUNCS: [u32; 106] = [
    0x4000_2F6C,
    0x4000_2F88,
    0x4000_2FA4,
    0x4000_2FCC,
    0x4000_3000,
    0x4000_302C,
    0x4000_3044,
    0x4000_3E3C,
    0x4000_3060,
    0x4000_30B8,
    0x4000_30F8,
    0x4000_312C,
    0x4000_31A4,
    0x4000_348C,
    0x4000_351C,
    0x4000_3564,
    0x4000_3594,
    0x4000_35D0,
    0x4000_36B4,
    0x4000_3F98,
    0x4000_401C,
    0x4000_3710,
    0x4000_3734,
    0x4000_3760,
    0x4000_37F0,
    0x4000_3AC8,
    0x4000_3B70,
    0x4000_404C,
    0x4000_3BAC,
    0x4000_40B0,
    0x4000_3BDC,
    0x4000_3C2C,
    0x4000_3C78,
    0x4000_3D48,
    0x4000_3D90,
    0x4000_3DB4,
    0x4000_3DF4,
    0x4000_4110,
    0x4000_4148,
    0x4000_4168,
    0x4000_41A4,
    0x4000_41C0,
    0x4000_41FC,
    0x4000_4270,
    0x4000_4334,
    0x4000_4374,
    0x4000_43C0,
    0x4000_4414,
    0x4000_4458,
    0x4000_446C,
    0x4000_4480,
    0x4000_4508,
    0x4000_453C,
    0x4000_4590,
    0x4000_45E0,
    0x4000_4638,
    0x4000_4680,
    0x4000_46E0,
    0x4000_4740,
    0x4000_47A8,
    0x4000_47F8,
    0x4000_4880,
    0x4000_4B44,
    0x4000_4CA8,
    0x4000_4CEC,
    0x4000_4D18,
    0x4000_4D8C,
    0x4000_4DC0,
    0x4000_4DF8,
    0x4000_4E10,
    0x4000_4EA4,
    0x4000_506C,
    0x0000_0000,
    0x4000_510C,
    0x4000_5154,
    0x4000_51C0,
    0x4000_5204,
    0x4000_5290,
    0x4000_52DC,
    0x4000_538C,
    0x4000_54F0,
    0x4000_5514,
    0x4000_5590,
    0x4000_55C8,
    0x4000_5620,
    0x4000_58E4,
    0x4000_5A00,
    0x4000_5A68,
    0x4000_5B4C,
    0x4000_5BBC,
    0x4000_5CE0,
    0x4000_5D50,
    0x4000_5DEC,
    0x4000_5F64,
    0x4000_5FC8,
    0x4000_6004,
    0x0000_0000,
    0x4000_6058,
    0x4000_61CC,
    0x4000_6268,
    0x4000_6290,
    0x4000_62A8,
    0x4000_642C,
    0x4000_6564,
    0x4000_65D4,
    0x4000_662C,
];

/// Guest-visible effects of creating the ROM stubs.
pub fn init(bus: &mut Bus) {
    // Firmware must not divide by zero before it sets the CPU frequency.
    bus.write32(G_TICKS_PER_US_PRO, 160);

    for (i, &addr) in ESP32_REV0_PHY_ROMFUNCS.iter().enumerate() {
        bus.write32(ROM_PHY_FUNCS + i as u32 * 4, addr);
    }
}
