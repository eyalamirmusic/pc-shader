#pragma once

// The PC speaker's path to the audio device: audio-worklet.js's
// GpuSpeakerProcessor as a single-producer, single-consumer ring.
//
// The main thread pushes each packet's 48 kHz PCM as it is read back (push);
// the audio callback pulls (render) at the device's rate, stepping through the
// ring at 48000 / deviceRate with linear interpolation, so the guest's clock
// stays fixed when packets arrive in bursts. What the worklet posted as
// messages the main thread polls here (status): samples played, the low-water
// warning and its release, and underruns. Those drive Pacer.
//
// Semantics kept from the worklet:
// - a 16384-sample ring; a push that would overflow it drops everything still
//   buffered and starts over (the reader jumps to the write position);
// - playback starts (is "primed") once 1280 samples - two 640-sample packets -
//   are buffered, and stops on an underrun until primed again, fading the last
//   sample out (x 0.96 a sample) meanwhile;
// - "low" when the buffered samples drop below a low-water mark that follows
//   the recent peak (640..5600), "ready" once 640 above it again;
// - "played" moves in steps of at least 256 samples.

#include <array>
#include <atomic>
#include <cstdint>

namespace PcShader
{
class PcmRing
{
public:
    static constexpr std::uint32_t capacity = 16384;
    static constexpr std::uint32_t mask = capacity - 1;
    static constexpr std::uint32_t preRoll = 1280;
    static constexpr float defaultGain = 0.45f;

    struct Status
    {
        std::int64_t played = 0;  // 48 kHz samples consumed, reported in 256s
        std::uint32_t underruns = 0;
        bool low = false;
        bool running = false;     // the consumer has rendered at least once
    };

    // Producer (main thread) -------------------------------------------------
    void push(const float* samples, std::uint32_t count);
    void setGain(float gain) { gain_.store(gain, std::memory_order_relaxed); }
    void setMuted(bool muted) { muted_.store(muted, std::memory_order_relaxed); }
    bool isMuted() const { return muted_.load(std::memory_order_relaxed); }
    Status status() const;
    std::int64_t written() const { return writePos.load(std::memory_order_relaxed); }

    // Consumer (audio thread) ------------------------------------------------
    // Writes `count` samples (speaker only, gain applied) at `deviceRate`.
    void render(float* out, int count, double deviceRate);

private:
    // Atomic so the overflow path, which may rewrite slots the reader is still
    // on, is a glitch at worst rather than a data race.
    std::array<std::atomic<float>, capacity> ring {};

    std::atomic<std::int64_t> writePos {0};
    std::atomic<std::int64_t> readIndex {0};   // floor(readPos), for the producer
    std::atomic<std::int64_t> flushTo {-1};    // overflow: where the reader jumps
    std::atomic<float> gain_ {defaultGain};
    std::atomic<bool> muted_ {false};

    // Reported to the producer
    std::atomic<std::int64_t> played {0};
    std::atomic<std::uint32_t> underruns {0};
    std::atomic<bool> low {false};
    std::atomic<bool> running {false};

    // Consumer only
    double readPos = 0;
    double peak = 0;
    double reported = 0;
    float lastSample = 0;
    bool primed = false;
    bool lowState = false;
};
} // namespace PcShader
