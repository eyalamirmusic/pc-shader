#include <SoundEffects.h>

#include <NanoTest/NanoTest.h>

#include <cmath>
#include <cstring>

using namespace nano;
using namespace PcShader;

auto soundeffectDegauss = test("Effects/degaussIsShapedIntoThreeSeconds") = []
{
    // A constant full-scale recording as long as degauss.bin (76800 samples).
    auto bin = std::vector<std::uint8_t>(153600);
    for (std::size_t i = 0; i < bin.size(); i += 2)
    {
        bin[i] = 0xFF;
        bin[i + 1] = 0x7F; // 32767
    }

    auto clip = renderDegauss(bin);
    check(clip.samples.size() == 144000);
    check(clip.samples[0] == 0.f);                       // attack starts at 0
    check(clip.samples[48000] > 0.f);                    // coil at 1 s
    check(std::abs(clip.samples[71999]) < 1e-3f);        // coil faded by 1.5 s
    check(clip.samples[100000] == 0.f);                  // the gap
    check(clip.samples[139200 + 100] > 0.f);             // the relay at 2.9 s
};

auto soundeffectButtons = test("Effects/buttonsSplitIntoClips") = []
{
    auto floats = std::vector<float>(6 * 4096, 0.25f);
    auto bin = std::vector<std::uint8_t>(floats.size() * 4);
    std::memcpy(bin.data(), floats.data(), bin.size());

    auto clips = splitButtonClips(bin);
    check(clips.size() == 6);
    check(clips[5].samples.size() == 4096);
    check(clips[0].rate == 32000);
    check(buttonVoice(4, false) == 2);
    check(buttonVoice(4, true) == 3);
};

auto soundeffectMixer = test("Effects/mixerAddsAndEnds") = []
{
    auto clips = std::vector<Clip> {{{1.f, 1.f, 1.f, 1.f}, 48000}};
    auto mixer = EffectMixer {clips};
    mixer.apply({EffectCommand::Kind::Play, 0, 1.f});
    check(mixer.activeVoices() == 1);

    float out[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    mixer.render(out, 8, 48000);
    check(out[0] == 1.5f);
    check(out[2] == 1.5f);
    check(out[3] == 1.5f);
    check(out[4] == 0.5f);
    check(mixer.activeVoices() == 0);

    mixer.apply({EffectCommand::Kind::Play, 5, 1.f}); // no such clip
    check(mixer.activeVoices() == 0);
};
