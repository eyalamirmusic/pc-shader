#pragma once

// Emulator pacing: main.js's pump(), loop(), onGpuFrameCompleted() and the
// report handling in stepGpuFrame(), without the GPU. The host asks it what to
// submit, tells it when packets complete and what the audio output reports,
// and lets it fill the pacing words of each packet.
//
// The clock: while audio plays, the guest runs exactly as fast as the audio
// device consumes samples - a packet is submitted when the samples played
// plus a 50 ms lead (AUDIO_LEAD) exceed the samples submitted, plus a jitter
// reserve that grows only while GPU work takes most of a frame. Without
// audio it follows the wall clock. Times are milliseconds.

#include "Layouts.h"

#include <cstdint>
#include <vector>

namespace PcShader
{
// stepGpuFrame's split of a large packet: one dispatch while the packet stays
// within about a million guest cycles, otherwise chunks of at most 800k.
std::vector<std::uint32_t> planChunks(std::uint32_t totalSamples,
                                      std::uint32_t cyclesPerSample);

class Pacer
{
public:
    static constexpr double frameMs = 1000.0 / 60.0;
    static constexpr int maxInFlight = 3;
    static constexpr int maxInFlightPlaying = 2;

    // Up to two packets a pump, as main.js submits.
    struct Plan
    {
        std::uint32_t samples[2] {};
        int count = 0;
    };

    // The display callback (main.js loop): updates the jitter reserve and
    // pumps. `playing` is audio enabled and its device running; `capture`
    // whether submitted PCM goes to the audio output (audioEnabled).
    Plan tick(double nowMs, bool playing, bool capture, bool translatorBusy, bool resetPending);

    // Refill on audio consumption or a completion between display callbacks
    // (main.js pump(true, 0)).
    Plan pump(bool playing, double dtMs, bool capture, bool resetPending);

    // A packet's GPU work finished (main.js onGpuFrameCompleted).
    void completed(double submittedMs, std::uint32_t samples, double nowMs);

    // A packet's PCM never reached the output: its samples are not owed.
    void audioLost(std::uint32_t samples) { audioSubmitted -= samples; }

    // The 20-byte report from the packet, when it is current (main.js: only
    // while auto-paced and the translator epoch has not moved).
    void report(const Report& report);

    // From the audio output (audio-worklet.js messages).
    void audioPlayed(std::int64_t samples) { played = samples; }
    void audioLow() { lowAudio = true; audioDrop = 1; }
    void audioUnderrun() { lowAudio = true; audioDrop = 2; }
    void audioReady() { lowAudio = false; }

    // main.js setSpeed: 0 is auto, otherwise a fixed cycles-per-sample.
    void setSpeed(std::uint32_t cps);
    void setAutoLoop(bool shouldAutoLoop) { autoLoop = shouldAutoLoop; }
    bool isAutoLoop() const { return autoLoop; }

    // Words 43 and 55..63 of a packet; clears the per-packet accumulators.
    void fill(InputPacket& packet, TranslatorPhase phase, bool audioEnabled);

    // JIT slots for the next packet's compute pass.
    std::uint32_t slots() const { return speedMode != 0 ? jitSlots : autoSlots; }

    std::uint32_t cyclesPerSample() const { return cps; }
    double guestMHz() const { return cps * (sampleRate / 1.0e6); }
    int inFlight() const { return inFlight_; }
    double backlogMs() const { return accumMs; }
    double reserve() const { return reserveMs; }
    double lastCompletionMs() const { return lastCompletion; }
    std::int64_t submittedSamples() const { return audioSubmitted; }
    std::uint32_t packetOffset() const { return offset; }
    std::uint32_t audioPacket() const { return audioPacketSamples; }

    // Completed packets since the last call (the status line's Hz).
    int takeCompletedCount();

private:
    bool autoLoop = true;
    std::uint32_t speedMode = 0;
    std::uint32_t cps = autoStartCyclesPerSample;
    std::uint32_t autoSlots = jitSlots;
    std::uint32_t audioPacketSamples = packetSamples;
    std::uint32_t offset = 0;

    double lastTime = -1;
    double accumMs = frameMs;
    double reserveMs = 0, frameCost = 0, lightMs = 0;
    int inFlight_ = 0;
    int fpsFrames = 0;
    double lastCompletion = 0;

    double serviceMs = 0, queuedMs = 0;
    std::uint32_t completions = 0;
    std::uint32_t audioDrop = 0, resetSpeed = 0;
    bool lowAudio = false;

    std::int64_t audioSubmitted = 0;
    std::int64_t played = 0;
};
} // namespace PcShader
