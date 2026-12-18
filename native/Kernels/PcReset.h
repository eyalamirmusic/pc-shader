#pragma once

// The machine's state at power-on, built on the host: pc_reset and the disk
// and clock fields of ingest_host_input (pc_cpu.wgsl). The EDSL port has no
// reset kernel yet, so the spike and the app's adapter upload this into the
// state buffer before the first packet (and on a reset request).

#include "PcLayout.h"

#include <cstdint>
#include <vector>

namespace PcShader
{
struct ResetConfig
{
    unsigned floppyBytes = 0;
    unsigned hddBytes = 0;
    unsigned bootDrive = 0; // 0x00 A:, 0x80 C:

    // The RTC, in plain decimal.
    unsigned year = 2000;
    unsigned month = 1; // 1..12
    unsigned day = 1;
    unsigned weekday = 6; // 0 = Sunday
    unsigned hour = 0;
    unsigned minute = 0;
    unsigned second = 0;
};

// The host's local time, for callers without a clock of their own.
ResetConfig resetConfigNow(unsigned floppyBytes, unsigned hddBytes = 0, unsigned bootDrive = 0);

// stateBytes / 4 words.
std::vector<std::uint32_t> resetState(const ResetConfig& config);
} // namespace PcShader
