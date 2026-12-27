#include <FakeCore.h>
#include <LoadingCore.h>
#include <Machine.h>

#include <NanoTest/NanoTest.h>

#include <vector>

using namespace nano;
using namespace PcShader;

namespace
{
struct Rig
{
    double time = 0;
    FakeCore core;
    PcmRing ring;
    Machine machine {core, ring, [this] { return time; }};
};
} // namespace

auto machineBoot = test("Machine/firstFrameResetsAndRuns") = []
{
    auto rig = Rig {};
    check(!rig.machine.loadBios(std::vector<std::uint8_t>(100)));
    check(rig.machine.loadBios(std::vector<std::uint8_t>(biosBytes)));

    rig.machine.frame(false);
    check(rig.machine.packetsSubmitted() == 1);
    check(rig.core.packets() == 1);
    check(rig.ring.written() == 800);
    check(rig.machine.pacer().inFlight() == 0);
};

auto machineWallClock = test("Machine/withoutAudioRunsAt60Hz") = []
{
    auto rig = Rig {};

    for (int i = 0; i < 60; ++i)
    {
        rig.time = i * 1000.0 / 60.0;
        rig.machine.frame(false);
    }

    check(rig.machine.packetsSubmitted() >= 59);
    check(rig.machine.packetsSubmitted() <= 61);
};

auto machineAudioPaced = test("Machine/audioConsumptionPacesPackets") = []
{
    auto rig = Rig {};
    float out[480];

    // One second of 10 ms device callbacks at 48 kHz, a frame after each.
    for (int i = 0; i < 100; ++i)
    {
        rig.time = i * 10.0;
        rig.machine.frame(true);
        rig.ring.render(out, 480, 48000);
    }

    auto samples = rig.machine.packetsSubmitted() * 800;
    check(samples >= 48000);
    check(samples <= 48000 + 2400 + 1600);
    check(rig.ring.status().underruns == 0);
};

auto machineSlowPackets = test("Machine/slowPacketsNeverLeaveAPlanBehind") = []
{
    // Every packet takes 24 ms (each clock read moves time on), so the pacer
    // builds its full jitter reserve and a frame refills up to maxRefills
    // times. Every packet it plans must reach the core: with a synchronous
    // core nothing stays in flight between frames, and every planned sample
    // reaches the ring.
    auto time = 0.0;
    auto core = FakeCore {};
    auto ring = PcmRing {};
    auto machine = Machine {core, ring, [&] { return time += 24.0; }};
    float out[800];

    for (int i = 0; i < 300; ++i)
    {
        machine.frame(true);
        check(machine.pacer().inFlight() == 0);
        check(machine.pacer().submittedSamples() == ring.written());
        ring.render(out, 800, 48000);
    }

    check(machine.pacer().reserve() > 60.0);
    check(machine.packetsSubmitted() > 300);
};

auto machineAsyncAudio = test("Machine/asyncCompletionsKeepAudioFedAndCountsRight") = []
{
    // The GPU core's shape: every packet completes a refresh after it was
    // submitted (the next frame's poll). The Pacer's in-flight count is what
    // the core still holds, never above its cap, and the audio still keeps up.
    auto rig = Rig {};
    rig.core.setDeferred(true);
    float out[480];

    for (int i = 0; i < 100; ++i)
    {
        rig.time = i * 10.0;
        rig.machine.frame(true);

        auto& pacer = rig.machine.pacer();
        check(pacer.inFlight() == static_cast<int>(rig.core.held()));
        check(pacer.inFlight() <= Pacer::maxInFlightPlaying);
        check(pacer.submittedSamples() == rig.ring.written() + pacer.inFlight() * 800);

        rig.ring.render(out, 480, 48000);
    }

    auto samples = rig.machine.packetsSubmitted() * 800;
    check(samples >= 48000);
    check(samples <= 48000 + 2400 + 1600);
    check(rig.ring.status().underruns == 0);

    rig.core.waitIdle();
    check(rig.machine.pacer().inFlight() == 0);
    check(rig.machine.pacer().submittedSamples() == rig.ring.written());
};

auto machineStalled = test("Machine/aStalledCoreHoldsAtTheInFlightCap") = []
{
    // A GPU that never finishes: the Pacer stops at its cap instead of
    // queueing more, and picks up again once the completions arrive.
    auto rig = Rig {};
    rig.core.setDeferred(true);
    rig.core.setPollLimit(0);

    for (int i = 0; i < 30; ++i)
    {
        rig.time = i * 1000.0 / 60.0;
        rig.machine.frame(false);
    }

    check(rig.machine.packetsSubmitted() == static_cast<std::uint64_t>(Pacer::maxInFlight));
    check(rig.machine.pacer().inFlight() == Pacer::maxInFlight);
    check(rig.ring.written() == 0);

    rig.core.setPollLimit(static_cast<std::size_t>(-1));
    rig.time = 30 * 1000.0 / 60.0;
    rig.machine.frame(false);
    check(rig.ring.written() == 800 * Pacer::maxInFlight);
    check(rig.machine.packetsSubmitted() > static_cast<std::uint64_t>(Pacer::maxInFlight));
};

auto machineSwap = test("Machine/setCoreFinishesTheOldCoreAndResets") = []
{
    // The app's start: a LoadingCore until the GPU core is built.
    auto time = 0.0;
    auto loading = LoadingCore {};
    auto ring = PcmRing {};
    auto machine = Machine {loading, ring, [&] { return time; }};

    machine.frame(false);
    check(ring.written() == 800);

    auto next = FakeCore {};
    next.setDeferred(true);
    machine.setCore(next);
    check(&machine.core() == &next);

    time = 1000.0 / 60.0;
    machine.frame(false);
    check(next.packets() == 1);
    check(machine.pacer().inFlight() == 1);

    // And away from a core with packets still in flight.
    auto last = FakeCore {};
    machine.setCore(last);
    check(next.held() == 0);
    check(machine.pacer().inFlight() == 0);
    check(ring.written() == 1600);
};

auto machineSwapDisks = test("Machine/setCoreCarriesTheMountedDisks") = []
{
    // The default disks go in at startup; the user mounts another A: while
    // the loading screen is up; the GPU core must get the user's disk.
    auto loading = LoadingCore {};
    auto ring = PcmRing {};
    auto machine = Machine {loading, ring};

    machine.mount(std::vector<std::uint8_t>(1440 * 1024, 0x11), DriveTarget::A, "default.img");
    machine.mount(std::vector<std::uint8_t>(10 * 1024 * 1024, 0x22), DriveTarget::C, "hdd.img");
    machine.mount(std::vector<std::uint8_t>(720 * 1024, 0x33), DriveTarget::A, "mine.img");

    auto next = FakeCore {};
    machine.setCore(next);

    check(machine.diskName(Drive::A) == "mine.img");
    check(machine.diskBytes(Drive::A) == 720 * 1024);

    auto a = machine.diskContents(Drive::A);
    check(a.size() == 720 * 1024);
    check(a.front() == 0x33 && a.back() == 0x33);

    auto c = machine.diskContents(Drive::C);
    check(c.size() == 10 * 1024 * 1024);
    check(c.front() == 0x22 && c.back() == 0x22);

    // An unmounted drive is not carried over.
    machine.unmount(Drive::C);
    auto last = FakeCore {};
    machine.setCore(last);
    check(last.readDisk(hddByteOffset, 4) == std::vector<std::uint8_t>(4, 0));
    check(machine.diskContents(Drive::A).front() == 0x33);
};

auto loadingScreen = test("LoadingCore/silenceAndAProgressBar") = []
{
    auto core = LoadingCore {};
    auto packet = InputPacket {};
    auto result = PacketResult {};
    core.submit({std::span(&packet, 1), jitSlots, 800, true, true},
                [&](PacketResult&& r) { result = std::move(r); });
    check(result.pcm.size() == 800);
    check(result.pcm[400] == 0.f);

    auto* fb = core.framebuffer();
    auto version = fb->version;
    core.setProgress(0.5f);
    check(fb->version > version);

    auto lit = [&](int x) { return fb->rgba[static_cast<std::size_t>((200 * fb->width + x) * 4)] != 0; };
    check(lit(150));
    check(!lit(500));
};

auto loadingText = test("LoadingCore/drawsTextInTheBiosFont") = []
{
    auto core = LoadingCore {};
    auto* fb = core.framebuffer();
    auto litBelowTheBar = [&]
    {
        auto count = 0;

        for (auto y = 214; y < fb->height; ++y)
            for (auto x = 0; x < fb->width; ++x)
                count += fb->rgba[static_cast<std::size_t>((y * fb->width + x) * 4)] != 0;

        return count;
    };

    // Without a ROM there is no font, and the bar stands alone.
    core.setText("above", {"A"});
    check(litBelowTheBar() == 0);

    auto rom = std::vector<std::uint8_t>(65536, 0);
    std::fill_n(rom.begin() + 0xFA6E + 'A' * 8, 8, std::uint8_t {0xF0});
    core.loadBios(rom);
    core.setText("above", {"AA"});
    check(litBelowTheBar() == 2 * 32 * 4);

    core.setText({}, {});
    check(litBelowTheBar() == 0);
};

auto machineKeys = test("Machine/keysReachTheCoreAndTheSpeaker") = []
{
    auto rig = Rig {};
    rig.machine.frame(false);
    rig.machine.input().keyDown(300);
    rig.time = 1000.0 / 60.0;
    rig.machine.frame(false);
    check(rig.machine.input().queuedEvents() == 0);
    check(rig.ring.written() == 1600);
};

auto machineDisks = test("Machine/mountAndSave") = []
{
    auto rig = Rig {};
    auto image = std::vector<std::uint8_t>(1000, 9);
    rig.machine.mount(image, DriveTarget::A, "test.img");
    check(rig.machine.diskBytes(Drive::A) == 1000);
    check(rig.machine.diskName(Drive::A) == "test.img");

    auto saved = rig.machine.diskContents(Drive::A);
    check(saved.size() == 512);
    check(saved[511] == 9);
    check(rig.machine.diskContents(Drive::C).empty());
};
