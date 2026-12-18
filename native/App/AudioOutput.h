#pragma once

// The audio device: MakeASound output at 48 kHz, the PC speaker's PcmRing and
// the monitor's sound effects mixed into every channel.
//
// The callback is the ring's consumer (PcmRing::render, at the device's own
// rate when it refuses 48 kHz) and the effect mixer's owner; the main thread
// reaches the mixer only through a wait-free SPSC queue of commands.

#include <PcmRing.h>
#include <SoundEffects.h>

#include <MakeASound/Devices/DeviceManager.h>
#include <MakeASound/Realtime/SPSCQueue.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace PcShader
{
class AudioOutput
{
public:
    AudioOutput(PcmRing& ring, std::vector<Clip> effects);
    ~AudioOutput();

    // Opens the default output at 48 kHz. False (and why, in lastError) when
    // there is no device; the emulator then runs on the wall clock.
    bool start();
    void stop();

    // The callback has run: the device is consuming samples.
    bool isRunning() const;
    int deviceRate() const { return rate.load(std::memory_order_relaxed); }
    const std::string& lastError() const { return error; }
    const std::string& deviceName() const { return name; }

    // Main thread: queue a clip (an index into `effects`) at a rate multiplier.
    void play(int clip, float rateMultiplier = 1.f);
    void stopEffects();

    // Mutes the speaker and the effects alike (main.js audioMuted).
    void setMuted(bool muted);
    bool isMuted() const { return ring.isMuted(); }

private:
    void render(MakeASound::AudioCallbackInfo& info);

    PcmRing& ring;
    std::vector<Clip> clips;
    EffectMixer mixer;
    MakeASound::SPSCQueue<EffectCommand, 64> commands;
    std::unique_ptr<MakeASound::DeviceManager> devices;

    std::vector<float> scratch; // the callback's mono mix, sized at start
    std::atomic<int> rate {0};
    std::atomic<bool> effectsMuted {false};
    std::string error, name;
};
} // namespace PcShader
