#pragma once

// The monitor's sound effects (monitor.js): the degauss coil and relay, and
// the bezel buttons' press and release clicks, mixed over the PC speaker.
//
// degauss.bin is 16-bit signed PCM at 48 kHz, the coil and the relay release
// recorded back to back; it is shaped once into a 3 s clip (monitor.js
// coilSound: the coil's envelope over its first 1.5 s, the relay's from 2.9 s).
// buttons.bin is float32 clips of 4096 samples at 32 kHz, a press and a release
// for each of three materials; a press plays voice (material % 3) * 2, its
// release the next, at a rate jittered 0.97..1.03.

#include <cstdint>
#include <span>
#include <vector>

namespace PcShader
{
struct Clip
{
    std::vector<float> samples;
    double rate = 48000;
};

Clip renderDegauss(std::span<const std::uint8_t> degaussBin);
std::vector<Clip> splitButtonClips(std::span<const std::uint8_t> buttonsBin);

inline constexpr int buttonVoice(int material, bool release)
{
    return (material % 3) * 2 + (release ? 1 : 0);
}

// What the main thread asks the audio thread to play.
struct EffectCommand
{
    enum class Kind : std::uint8_t
    {
        Play,
        StopAll
    };

    Kind kind = Kind::Play;
    std::int16_t clip = 0; // index into the mixer's clips
    float rate = 1.f;      // playback-rate multiplier
};

// Audio thread only, after construction: plays clips additively, each with
// linear interpolation at clip.rate * command.rate / deviceRate. The clips
// are owned elsewhere and must outlive the mixer.
class EffectMixer
{
public:
    static constexpr int maxVoices = 8;

    explicit EffectMixer(std::span<const Clip> clipsToPlay = {}) : clips(clipsToPlay) {}

    void apply(const EffectCommand& command);
    // Adds into `out`.
    void render(float* out, int count, double deviceRate);
    int activeVoices() const;

private:
    struct Voice
    {
        const Clip* clip = nullptr;
        double position = 0;
        double rate = 1;
    };

    std::span<const Clip> clips;
    Voice voices[maxVoices] {};
};
} // namespace PcShader
