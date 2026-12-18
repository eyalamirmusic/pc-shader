#include "AutoClock.h"

#include <algorithm>
#include <cmath>

namespace PcShader
{
void AutoClock::resetWindow()
{
    elapsed = 0;
    completed = 0;
}

std::uint32_t AutoClock::next(const InputPacket& packet)
{
    rate = [&]() -> std::uint32_t
    {
        auto audio = packet.audio != 0;
        auto low = packet.lowAudio != 0;
        constexpr auto ready = false; // no JIT translation yet
        auto ceiling = ready ? 800.f : 480.f;
        auto current = static_cast<float>(rate);

        if (current == 0.f || packet.resetSpeed != 0)
        {
            resetWindow();
            return autoStartCyclesPerSample;
        }

        if (packet.audioDrop != 0)
        {
            throttle = 2;
            current = std::max(20.f, std::floor(current * (ready && packet.audioDrop == 1 ? 0.9f : 0.65f)));
        }

        auto service = packet.serviceMs / static_cast<float>(std::max(1u, packet.completions));
        // Paired completions can make one packet look expensive.
        auto urgent = packet.audioDrop == 2 || packet.backlogMs > 115.f || (!ready && service > 48.f);
        auto busyPhase = packet.phase == static_cast<std::uint32_t>(TranslatorPhase::Busy);

        if (service > 30.f && audio
            && (urgent || (!ready && (low || (!busyPhase && packet.backlogMs > 35.f)))))
        {
            resetWindow();
            return std::max(20u, static_cast<std::uint32_t>(std::floor(current * std::max(0.4f, 16.666667f / service))));
        }

        elapsed += packet.serviceMs;
        completed += packet.completions;

        if (completed < 5)
            return static_cast<std::uint32_t>(current);

        auto ms = elapsed / static_cast<float>(completed);
        resetWindow();

        if (throttle > 0)
            --throttle;

        auto behind = low || packet.backlogMs > 50.f || (!audio && packet.queuedMs > 50.f);
        auto goal = behind ? (ready && !low ? 15.f : 14.f) : (ready ? 17.25f : 16.666667f);
        auto scale = goal / std::max(1.f, ms);
        auto limit = low || throttle > 0 ? 1.f : 1.2f;
        auto minimum = ready && audio ? 0.88f : (ms > 30.f ? 0.5f : 0.8f);
        auto ratio = std::clamp(behind ? scale : 1.f + 0.46f * (scale - 1.f), minimum, limit);

        if (std::abs(ratio - 1.f) <= 0.02f)
            return static_cast<std::uint32_t>(current);

        return static_cast<std::uint32_t>(
            std::clamp(std::round(current * ratio), audio ? 20.f : 32.f, ceiling));
    }();

    return rate;
}
} // namespace PcShader
