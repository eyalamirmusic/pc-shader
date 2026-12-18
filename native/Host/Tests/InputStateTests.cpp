#include <InputState.h>

#include <NanoTest/NanoTest.h>

using namespace nano;
using namespace PcShader;

auto inputstateQueue = test("Input/firstDispatchTakesUpTo32Keys") = []
{
    auto input = InputState {};

    for (std::uint32_t i = 0; i < 40; ++i)
        input.pushEvent(i);

    auto first = buildPacket(input, {});
    check(first.kbdCount == 32);
    check(first.keys[0] == 0);
    check(first.keys[31] == 31);
    check(input.queuedEvents() == 8);

    auto context = DispatchContext {};
    context.isFirst = false;
    auto later = buildPacket(input, context);
    check(later.kbdCount == 0);
    check(input.queuedEvents() == 8);
};

auto inputstateRelease = test("Input/focusLossReleasesHeldKeysOnce") = []
{
    auto input = InputState {};
    input.keyDown(300);
    input.keyDown(301);
    input.keyUp(301);
    input.mouseButton(MouseButtons::left, true);
    input.mouseMoved(5, 5);
    input.releaseAll();
    input.keyUp(300); // already released: nothing more

    auto packet = buildPacket(input, {});
    check(packet.kbdCount == 4);
    check(packet.keys[0] == 300);
    check(packet.keys[1] == 301);
    check(packet.keys[2] == (301 | 512));
    check(packet.keys[3] == (300 | 512));
    check(packet.mouseButtons == 0);
    check(packet.mouseDx == 0);
};

auto inputstateMouse = test("Input/movementAccumulatesAndCarriesFractions") = []
{
    auto input = InputState {};
    input.setPointerLocked(true);
    input.mouseMoved(1.5, -2.25);
    input.mouseMoved(1.0, 0.0);

    auto packet = buildPacket(input, {});
    check(packet.mouseDx == 2);
    check(packet.mouseDy == -2);
    check(packet.mouseMode == 1);

    input.mouseMoved(0.5, -0.75);
    packet = buildPacket(input, {});
    check(packet.mouseDx == 1);
    check(packet.mouseDy == -1);
};

auto inputstateAbsolute = test("Input/absolutePositionScalesTo16Bits") = []
{
    auto input = InputState {};
    auto packet = buildPacket(input, {});
    check(packet.mouseAbsX == 32768);
    check(packet.mouseHasMove == 0);

    input.mouseAbsolute(1.5, 0.5);
    packet = buildPacket(input, {});
    check(packet.mouseAbsX == 65535);
    check(packet.mouseAbsY == 32768);
    check(packet.mouseHasMove == 1);
    check(buildPacket(input, {}).mouseHasMove == 0);
};

auto inputstateContext = test("Input/contextFillsClockAndDisks") = []
{
    auto input = InputState {};
    auto context = DispatchContext {};
    context.dispatchSamples = 640;
    context.audioOffset = 160;
    context.reset = true;
    context.bootDrive = 0x80;
    context.floppyBytes = 1474560;
    context.clock = {2026, 12, 18, 5, 13, 14, 15};

    auto packet = buildPacket(input, context);
    check(packet.dispatchSamples == 640);
    check(packet.audioOffset == 160);
    check(packet.isFirstDispatch == 1);
    check(packet.resetRequest == 1);
    check(packet.bootDrive == 0x80);
    check(packet.floppyBytes == 1474560);
    check(packet.year == 2026 && packet.month == 12 && packet.day == 18);
    check(packet.weekday == 5 && packet.hour == 13 && packet.second == 15);
};
