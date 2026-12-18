#include "AudioOutput.h"

#include <Layouts.h>

#include <algorithm>
#include <cstring>
#include <exception>

namespace PcShader
{
namespace
{
constexpr int maxBlock = 8192;
}

AudioOutput::AudioOutput(PcmRing& ringToUse, std::vector<Clip> effects)
    : ring(ringToUse)
    , clips(std::move(effects))
    , mixer(clips)
{
    scratch.assign(maxBlock, 0.f);
}

AudioOutput::~AudioOutput()
{
    stop();
}

bool AudioOutput::start()
{
    try
    {
        devices = std::make_unique<MakeASound::DeviceManager>();
        auto device = devices->getDefaultOutputDevice();

        if (!device.isValid() || device.outputChannels <= 0)
        {
            error = "no audio output device";
            devices.reset();
            return false;
        }

        auto config = MakeASound::StreamConfig {};
        config.output = MakeASound::StreamParameters(device, false, std::min(2, device.outputChannels));
        config.sampleRate = static_cast<int>(sampleRate);
        config.maxBlockSize = 512;
        config.options = MakeASound::StreamOptions {};
        config.options->streamName = "pc-shader";

        devices->setAutoRecover(true);

        auto result = devices->start(config, [this](MakeASound::AudioCallbackInfo& info) { render(info); });

        if (result != MakeASound::Error::NoError)
        {
            error = "could not open " + device.name + ": " + MakeASound::getErrorMessage(result);
            devices.reset();
            return false;
        }

        name = device.name;
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
    }
    catch (...)
    {
        error = "could not open an audio device";
    }

    devices.reset();
    return false;
}

void AudioOutput::stop()
{
    if (devices)
    {
        try
        {
            devices->stop();
        }
        catch (...)
        {
        }

        devices.reset();
    }
}

bool AudioOutput::isRunning() const
{
    return devices && ring.status().running;
}

void AudioOutput::play(int clip, float rateMultiplier)
{
    if (effectsMuted.load(std::memory_order_relaxed))
        return;

    commands.push({EffectCommand::Kind::Play, static_cast<std::int16_t>(clip), rateMultiplier});
}

void AudioOutput::stopEffects()
{
    commands.push({EffectCommand::Kind::StopAll, 0, 1.f});
}

void AudioOutput::setMuted(bool muted)
{
    ring.setMuted(muted);
    effectsMuted.store(muted, std::memory_order_relaxed);

    if (muted)
        stopEffects();
}

void AudioOutput::render(MakeASound::AudioCallbackInfo& info)
{
    auto output = info.getOutput();
    auto channels = output.getNumChannels();
    auto n = std::min(output.getNumSamples(), maxBlock);

    if (channels <= 0 || n <= 0)
        return;

    auto deviceRate = info.sampleRate > 0 ? info.sampleRate : static_cast<int>(sampleRate);
    rate.store(deviceRate, std::memory_order_relaxed);

    auto command = EffectCommand {};

    while (commands.pop(command))
        mixer.apply(command);

    auto* mix = scratch.data();
    ring.render(mix, n, deviceRate);
    mixer.render(mix, n, deviceRate);

    for (int c = 0; c < channels; ++c)
        std::memcpy(output.getChannelPointer(c), mix, sizeof(float) * static_cast<std::size_t>(n));
}
} // namespace PcShader
