#include <AutoClock.h>

#include <NanoTest/NanoTest.h>

using namespace nano;
using namespace PcShader;

namespace
{
InputPacket paced(float serviceMs, std::uint32_t completions, bool audio = false)
{
    auto packet = InputPacket {};
    packet.isFirstDispatch = 1;
    packet.audio = audio ? 1u : 0u;
    packet.serviceMs = serviceMs;
    packet.completions = completions;
    return packet;
}
} // namespace

auto autoClockStart = test("AutoClock/startsAtTheWebStartingClock") = []
{
    auto clock = AutoClock {};
    check(clock.next(paced(0, 0)) == autoStartCyclesPerSample);

    auto reset = paced(5, 1);
    reset.resetSpeed = 1;
    check(clock.next(reset) == autoStartCyclesPerSample);
};

auto autoClockFast = test("AutoClock/speedsUpWhenPacketsAreCheap") = []
{
    auto clock = AutoClock {};
    clock.next(paced(0, 0));

    // Five cheap packets (4 ms each) close a window: at most +20%.
    for (int i = 0; i < 5; ++i)
        clock.next(paced(4, 1));

    check(clock.clock() == 96);
};

auto autoClockSlow = test("AutoClock/slowsDownWhenPacketsAreDear") = []
{
    auto clock = AutoClock {};
    clock.next(paced(0, 0));

    // 25 ms packets without audio: a damped step towards 16.7 ms
    // (1 + 0.46 * (16.7 / 25 - 1) = 0.847x).
    for (int i = 0; i < 5; ++i)
        clock.next(paced(25, 1));

    check(clock.clock() == 68);
};

auto autoClockUnderrun = test("AutoClock/anUnderrunCutsTheClockAtOnce") = []
{
    auto clock = AutoClock {};
    clock.next(paced(0, 0));

    // An underrun with audio: x0.65, then the service-time cut (16.7 / 40).
    auto packet = paced(40, 1, true);
    packet.audioDrop = 2;
    auto next = clock.next(packet);
    check(next == 21); // floor(floor(80 * 0.65) * 16.7 / 40)
};

auto autoClockFloor = test("AutoClock/neverBelowTwenty") = []
{
    auto clock = AutoClock {};
    clock.next(paced(0, 0));

    for (int i = 0; i < 50; ++i)
    {
        auto packet = paced(200, 1, true);
        packet.audioDrop = 2;
        check(clock.next(packet) >= 20);
    }
};
