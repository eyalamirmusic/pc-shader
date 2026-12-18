#include <PcmRing.h>

#include <NanoTest/NanoTest.h>

#include <cmath>
#include <vector>

using namespace nano;
using namespace PcShader;

namespace
{
std::vector<float> ramp(std::uint32_t n, float start = 0.f)
{
    auto v = std::vector<float>(n);
    for (std::uint32_t i = 0; i < n; ++i)
        v[i] = start + float(i);
    return v;
}
} // namespace

auto pcmringPreRoll = test("PcmRing/silentUntilPreRoll") = []
{
    auto ring = PcmRing {};
    ring.setGain(1.f);
    auto packet = std::vector<float>(640, 0.5f);
    ring.push(packet.data(), 640);

    float out[128];
    ring.render(out, 128, 48000);
    check(out[0] == 0.f);
    check(ring.status().played == 0);

    ring.push(packet.data(), 640);
    ring.render(out, 128, 48000);
    check(out[0] == 0.5f);
    check(out[127] == 0.5f);
};

auto pcmringPlayed = test("PcmRing/reportsPlayedIn256s") = []
{
    auto ring = PcmRing {};
    auto data = ramp(4000);
    ring.push(data.data(), 4000);

    float out[128];
    ring.render(out, 128, 48000);
    check(ring.status().played == 0);
    ring.render(out, 128, 48000);
    check(ring.status().played == 256);
};

auto pcmringInterpolates = test("PcmRing/resamplesToTheDeviceRate") = []
{
    auto ring = PcmRing {};
    ring.setGain(1.f);
    auto data = ramp(2000);
    ring.push(data.data(), 2000);

    // At 96 kHz each 48 kHz sample lasts two device samples.
    float out[4];
    ring.render(out, 4, 96000);
    check(out[0] == 0.f);
    check(out[1] == 0.5f);
    check(out[2] == 1.f);
    check(out[3] == 1.5f);
};

auto pcmringUnderrun = test("PcmRing/underrunStopsAndFades") = []
{
    auto ring = PcmRing {};
    ring.setGain(1.f);
    auto data = std::vector<float>(1300, 1.f);
    ring.push(data.data(), 1300);

    float out[1024];
    ring.render(out, 1024, 48000);
    check(ring.status().underruns == 0);
    check(!ring.status().low);

    ring.render(out, 1024, 48000);
    check(ring.status().underruns == 1);
    check(ring.status().low);
    check(out[0] < 1.f);
    check(out[1023] < out[0]);

    // Primed again only after a fresh pre-roll.
    ring.push(data.data(), 1300);
    ring.render(out, 16, 48000);
    check(out[0] == 1.f);
};

auto pcmringOverflow = test("PcmRing/overflowDropsTheBacklog") = []
{
    auto ring = PcmRing {};
    ring.setGain(1.f);
    auto old = std::vector<float>(16000, 1.f);
    ring.push(old.data(), 16000);

    auto fresh = std::vector<float>(1600, 2.f);
    ring.push(fresh.data(), 1600);

    float out[8];
    ring.render(out, 8, 48000);
    check(out[0] == 2.f);
};

auto pcmringMute = test("PcmRing/muteSilencesButKeepsTheClock") = []
{
    auto ring = PcmRing {};
    ring.setMuted(true);
    auto data = std::vector<float>(2000, 1.f);
    ring.push(data.data(), 2000);

    float out[300];
    ring.render(out, 300, 48000);
    check(out[0] == 0.f);
    check(ring.status().played == 300);
};
