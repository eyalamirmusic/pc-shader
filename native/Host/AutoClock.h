#pragma once

// The auto-paced guest clock: pc_cpu.wgsl's auto_clock() (called from
// pace_packet in cold_init), on the host.
//
// The web version picks the next packet's cycles per sample on the GPU from
// the pacing words of each first-dispatch InputPacket (Pacer::fill writes
// them), and reports it back in the 20-byte report. The EDSL kernels do not
// port pace_packet yet, so the app's kernel adapter runs this instead and
// writes the clock into the packet it uploads and into the report.
//
// Ported as-is, without the JIT (`ready`, the translation being confirmed,
// is always false here, so the ceiling is 480) and without the idle rule
// (`used * 3 < planned` needs the guest's cycle count, which only the GPU has).

#include "Layouts.h"

#include <cstdint>

namespace PcShader
{
class AutoClock
{
public:
    // The cycles per sample for the packet `packet` starts, from its pacing
    // words (audio, lowAudio, audioDrop, backlogMs, serviceMs, completions,
    // queuedMs, resetSpeed, phase).
    std::uint32_t next(const InputPacket& packet);

    std::uint32_t clock() const { return rate; }

private:
    void resetWindow();

    std::uint32_t rate = 0;
    std::uint32_t throttle = 0;
    float elapsed = 0;
    std::uint32_t completed = 0;
};
} // namespace PcShader
