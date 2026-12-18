#include "SoundEffects.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace PcShader
{
namespace
{
float smoothstep(float edge0, float edge1, float x)
{
    auto t = std::clamp((x - edge0) / (edge1 - edge0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

float mix(float a, float b, float t)
{
    return a + (b - a) * t;
}
} // namespace

Clip renderDegauss(std::span<const std::uint8_t> bin)
{
    constexpr std::uint32_t length = 3 * 48000;
    constexpr std::uint32_t coilEnd = 72000;     // 1.5 s
    constexpr std::uint32_t relayStart = 139200; // 2.9 s

    auto clip = Clip {};
    clip.samples.assign(length, 0.f);
    clip.rate = 48000;

    auto count = bin.size() / 2;

    for (std::size_t i = 0; i < count; ++i)
    {
        // unpack2x16snorm, little-endian
        auto raw = static_cast<std::int16_t>(bin[2 * i] | (bin[2 * i + 1] << 8));
        auto pcm = std::max(-1.f, raw / 32767.f);

        if (i < coilEnd)
        {
            auto t = float(i) / 48000.f;
            auto gain = mix(0.9f, 1.6f, smoothstep(0.015f, 0.05f, t));
            clip.samples[i] = pcm * gain * smoothstep(0.f, 0.004f, t) * (1.f - smoothstep(0.32f, 1.5f, t));
        }
        else
        {
            auto j = i - coilEnd;

            if (relayStart + j >= length)
                break;

            auto t = float(j) / 48000.f;
            clip.samples[relayStart + j] =
                pcm * 0.48f * smoothstep(0.f, 0.004f, t) * (1.f - smoothstep(0.026f, 0.1f, t));
        }
    }

    return clip;
}

std::vector<Clip> splitButtonClips(std::span<const std::uint8_t> bin)
{
    constexpr std::size_t clipLength = 4096;
    auto total = bin.size() / 4;
    auto clips = std::vector<Clip> {};

    for (std::size_t start = 0; start < total; start += clipLength)
    {
        auto clip = Clip {};
        clip.rate = 32000;
        clip.samples.resize(std::min(clipLength, total - start));
        std::memcpy(clip.samples.data(), bin.data() + start * 4, clip.samples.size() * 4);
        clips.push_back(std::move(clip));
    }

    return clips;
}

void EffectMixer::apply(const EffectCommand& command)
{
    if (command.kind == EffectCommand::Kind::StopAll)
    {
        for (auto& voice: voices)
            voice.clip = nullptr;
        return;
    }

    if (command.clip < 0 || static_cast<std::size_t>(command.clip) >= clips.size())
        return;

    // A free voice, or the one furthest through its clip.
    auto* target = &voices[0];

    for (auto& voice: voices)
    {
        if (!voice.clip)
        {
            target = &voice;
            break;
        }

        if (voice.position > target->position)
            target = &voice;
    }

    target->clip = &clips[static_cast<std::size_t>(command.clip)];
    target->position = 0;
    target->rate = command.rate;
}

void EffectMixer::render(float* out, int count, double deviceRate)
{
    if (deviceRate <= 0)
        return;

    for (auto& voice: voices)
    {
        if (!voice.clip)
            continue;

        auto& samples = voice.clip->samples;
        auto step = voice.clip->rate * voice.rate / deviceRate;
        auto size = samples.size();

        for (int i = 0; i < count; ++i)
        {
            auto index = static_cast<std::size_t>(voice.position);

            if (index >= size)
            {
                voice.clip = nullptr;
                break;
            }

            auto a = samples[index];
            auto b = index + 1 < size ? samples[index + 1] : 0.f;
            out[i] += a + (b - a) * static_cast<float>(voice.position - double(index));
            voice.position += step;
        }
    }
}

int EffectMixer::activeVoices() const
{
    return static_cast<int>(std::count_if(std::begin(voices), std::end(voices),
                                          [](auto& v) { return v.clip != nullptr; }));
}
} // namespace PcShader
