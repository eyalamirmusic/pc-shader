#include <FakeCore.h>
#include <InputState.h>

#include <NanoTest/NanoTest.h>

using namespace nano;
using namespace PcShader;

namespace
{
PacketResult run(FakeCore& core, const InputPacket& packet, std::uint32_t samples = 800)
{
    auto result = PacketResult {};
    auto called = 0;
    core.submit({std::span(&packet, 1), jitSlots, samples, true, true},
                [&](PacketResult&& r)
                {
                    result = std::move(r);
                    ++called;
                });
    check(called == 1);
    return result;
}
} // namespace

auto fakecoreReport = test("FakeCore/reportsAnIdleGuest") = []
{
    auto core = FakeCore {};
    auto packet = InputPacket {};
    packet.dispatchSamples = 800;

    auto result = run(core, packet);
    check(result.hasReport);
    check(result.report.clock == autoStartCyclesPerSample);
    check(result.report.samples == 800);
    check(result.pcm.size() == 800);
    check(result.pcm[400] == 0.f);
};

auto fakecoreBeep = test("FakeCore/keyPressBeeps") = []
{
    auto core = FakeCore {};
    auto input = InputState {};
    input.keyDown(300);
    auto packet = buildPacket(input, {});

    auto result = run(core, packet);
    auto loud = 0;
    for (auto s: result.pcm)
        if (s != 0.f)
            ++loud;
    check(loud > 700);
};

auto fakecoreDisk = test("FakeCore/disksRoundTrip") = []
{
    auto core = FakeCore {};
    auto bytes = std::vector<std::uint8_t> {1, 2, 3, 4};
    core.writeDisk(hddByteOffset, bytes);
    check(core.readDisk(hddByteOffset, 4) == bytes);
    check(core.readDisk(0, 2) == std::vector<std::uint8_t>(2, 0));
};

auto fakecoreScreen = test("FakeCore/drawsEveryPacket") = []
{
    auto core = FakeCore {};
    auto before = core.framebuffer()->version;
    run(core, InputPacket {});
    check(core.framebuffer()->version == before + 1);
    check(core.framebuffer()->rgba.size() == 640u * 400u * 4u);
};
