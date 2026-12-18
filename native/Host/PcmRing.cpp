#include "PcmRing.h"

#include <algorithm>
#include <cmath>

namespace PcShader
{
void PcmRing::push(const float* samples, std::uint32_t count)
{
    auto write = writePos.load(std::memory_order_relaxed);
    auto read = readIndex.load(std::memory_order_acquire);

    // Would overflow: drop what is buffered, as the worklet does.
    if (write - read + count > capacity)
        flushTo.store(write, std::memory_order_release);

    // Only the newest `capacity` samples of an oversized packet can be kept.
    if (count > capacity)
    {
        samples += count - capacity;
        write += count - capacity;
        count = capacity;
        flushTo.store(write, std::memory_order_release);
    }

    for (std::uint32_t i = 0; i < count; ++i)
        ring[static_cast<std::uint64_t>(write + i) & mask].store(samples[i], std::memory_order_relaxed);

    writePos.store(write + count, std::memory_order_release);
}

PcmRing::Status PcmRing::status() const
{
    return {played.load(std::memory_order_acquire),
            underruns.load(std::memory_order_acquire),
            low.load(std::memory_order_acquire),
            running.load(std::memory_order_acquire)};
}

void PcmRing::render(float* out, int count, double deviceRate)
{
    running.store(true, std::memory_order_relaxed);

    if (count <= 0)
        return;

    auto step = deviceRate > 0 ? 48000.0 / deviceRate : 1.0;

    if (auto jump = flushTo.exchange(-1, std::memory_order_acq_rel); jump >= 0)
    {
        readPos = static_cast<double>(jump);
        primed = false;
    }

    auto write = writePos.load(std::memory_order_acquire);
    auto available = static_cast<double>(write) - readPos;

    if (!primed && available >= preRoll)
        primed = true;

    auto gain = muted_.load(std::memory_order_relaxed) ? 0.f : gain_.load(std::memory_order_relaxed);

    // Warn earlier when a long GPU stall eats into a larger reserve.
    peak = std::max(available, peak - count * step / 4.0);
    auto lowWater = std::max(640.0, std::min(5600.0, peak - 3200.0));

    if (primed && !lowState && available < lowWater)
    {
        lowState = true;
        low.store(true, std::memory_order_release);
    }
    else if (lowState && available >= lowWater + 640.0)
    {
        lowState = false;
        low.store(false, std::memory_order_release);
    }

    auto end = readPos + (count - 1) * step;

    if (primed && std::ceil(end) >= static_cast<double>(write))
    {
        primed = false;
        underruns.fetch_add(1, std::memory_order_acq_rel);
    }

    for (int i = 0; i < count; ++i)
    {
        if (primed)
        {
            auto index = static_cast<std::int64_t>(std::floor(readPos));
            auto a = ring[static_cast<std::uint64_t>(index) & mask].load(std::memory_order_relaxed);
            auto b = ring[static_cast<std::uint64_t>(index + 1) & mask].load(std::memory_order_relaxed);
            lastSample = a + (b - a) * static_cast<float>(readPos - static_cast<double>(index));
            readPos += step;
        }
        else
        {
            lastSample *= 0.96f;
        }

        out[i] = lastSample * gain;
    }

    readIndex.store(static_cast<std::int64_t>(std::floor(readPos)), std::memory_order_release);

    if (readPos - reported >= 256.0)
    {
        reported = readPos;
        played.store(static_cast<std::int64_t>(readPos), std::memory_order_release);
    }
}
} // namespace PcShader
