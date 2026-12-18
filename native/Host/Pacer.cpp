#include "Pacer.h"

#include <algorithm>
#include <cmath>

namespace PcShader
{
std::vector<std::uint32_t> planChunks(std::uint32_t totalSamples, std::uint32_t cyclesPerSample)
{
    if (totalSamples == 0)
        return {};

    auto cycles = std::max<std::uint64_t>(1, cyclesPerSample);
    auto totalCycles = std::uint64_t {totalSamples} * cycles;
    constexpr std::uint64_t maxCyclesPerDispatch = 800000;
    auto chunkMax = std::max<std::uint64_t>(8, maxCyclesPerDispatch / cycles);
    auto sampleLimit = totalCycles <= 1000000 ? 2048 : std::min<std::uint64_t>(2048, chunkMax);
    auto chunks = (totalSamples + sampleLimit - 1) / sampleLimit;
    auto base = static_cast<std::uint32_t>(totalSamples / chunks);

    auto sizes = std::vector<std::uint32_t> {};
    auto done = std::uint32_t {0};

    for (std::uint64_t i = 0; i < chunks; ++i)
    {
        auto n = i + 1 == chunks ? totalSamples - done : base;

        if (n == 0)
            continue;

        sizes.push_back(n);
        done += n;
    }

    return sizes;
}

Pacer::Plan Pacer::tick(double nowMs, bool playing, bool capture, bool translatorBusy, bool resetPending)
{
    auto dt = lastTime < 0 ? 0.0 : std::min(100.0, std::max(0.0, nowMs - lastTime));
    lastTime = nowMs;

    if (!autoLoop)
        return {};

    // Only build a jitter reserve when GPU work takes most of a frame.
    auto pressure = std::clamp((frameCost - 11.0) / 3.0, 0.0, 1.0);
    auto target = playing ? pressure * (translatorBusy ? 260.0 : 70.0) : 0.0;
    // A brief pause between expensive packets is not sustained headroom.
    lightMs = frameCost < 10.0 ? lightMs + dt : 0.0;
    auto drain = lightMs > 600.0 ? 0.18 : 0.025;
    reserveMs += std::max(-drain * dt, std::min(0.25 * dt, target - reserveMs));

    return pump(playing, dt, capture, resetPending);
}

Pacer::Plan Pacer::pump(bool playing, double dtMs, bool capture, bool resetPending)
{
    // Count submitted samples, including packets still in flight. Playback
    // stops consuming during an underrun, so no clock debt can accumulate.
    accumMs = playing
                  ? static_cast<double>(played + audioLeadSamples - audioSubmitted) / 48.0 + reserveMs
                  : std::min(frameMs * 8.0, accumMs + dtMs);

    auto plan = Plan {};

    while (plan.count < 2)
    {
        // Finish the partial frame when switching back from 640-sample packets.
        auto samples = playing && audioPacketSamples != packetSamples
                           ? audioPacketSamples
                           : packetSamples - offset;
        auto ms = samples / 48.0;

        if (accumMs < ms * 0.85)
            break;

        if (inFlight_ >= (playing ? maxInFlightPlaying : maxInFlight))
        {
            if (!playing)
                accumMs = std::min(accumMs, frameMs);
            break;
        }

        accumMs = std::max(-frameMs * 0.5, accumMs - ms);
        ++inFlight_;

        // stepGpuFrame: a reset starts a new 800-sample frame.
        auto reset = resetPending && plan.count == 0;
        offset = ((reset ? 0 : offset) + samples) % packetSamples;

        if (capture)
            audioSubmitted += samples;

        plan.samples[plan.count++] = samples;
    }

    return plan;
}

void Pacer::completed(double submittedMs, std::uint32_t samples, double nowMs)
{
    --inFlight_;
    ++fpsFrames;
    // Normalize service times to 800 samples when adjusting the guest clock.
    auto cost = (nowMs - std::max(submittedMs, lastCompletion))
                * (double(packetSamples) / std::max<std::uint32_t>(1, samples));
    serviceMs += cost;
    frameCost += (std::min(cost, 2.0 * frameMs) - frameCost) / 8.0;
    queuedMs = nowMs - submittedMs;
    ++completions;
    lastCompletion = nowMs;
}

void Pacer::report(const Report& r)
{
    if (!autoLoop)
        return;

    autoSlots = r.slots;
    audioPacketSamples = r.samples;

    if (speedMode == 0)
        cps = r.clock;
}

void Pacer::setSpeed(std::uint32_t newSpeed)
{
    resetSpeed = 1;
    speedMode = newSpeed;
    cps = newSpeed == 0 ? autoStartCyclesPerSample : newSpeed;
}

void Pacer::fill(InputPacket& packet, TranslatorPhase phase, bool audioEnabled)
{
    packet.cyclesPerSample = autoLoop ? speedMode : cps;
    packet.phase = autoLoop ? static_cast<std::uint32_t>(phase)
                            : static_cast<std::uint32_t>(TranslatorPhase::Manual);
    packet.audio = audioEnabled ? 1u : 0u;
    packet.lowAudio = lowAudio ? 1u : 0u;
    packet.audioDrop = audioDrop;
    packet.backlogMs = static_cast<float>(accumMs);
    packet.serviceMs = static_cast<float>(serviceMs);
    packet.completions = completions;
    packet.queuedMs = static_cast<float>(queuedMs);
    packet.resetSpeed = resetSpeed;

    if (autoLoop)
    {
        audioDrop = resetSpeed = completions = 0;
        serviceMs = 0;
    }
}

int Pacer::takeCompletedCount()
{
    auto n = fpsFrames;
    fpsFrames = 0;
    return n;
}
} // namespace PcShader
