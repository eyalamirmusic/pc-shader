#include <FakeCore.h>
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
