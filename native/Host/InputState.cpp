#include "InputState.h"
#include "KeyMap.h"

#include <algorithm>
#include <cmath>
#include <ctime>

namespace PcShader
{
WallClock WallClock::now()
{
    auto t = std::time(nullptr);
    std::tm local {};
#if defined(_WIN32)
    localtime_s(&local, &t);
#else
    localtime_r(&t, &local);
#endif
    auto clock = WallClock {};
    clock.year = static_cast<std::uint32_t>(local.tm_year + 1900);
    clock.month = static_cast<std::uint32_t>(local.tm_mon + 1);
    clock.day = static_cast<std::uint32_t>(local.tm_mday);
    clock.weekday = static_cast<std::uint32_t>(local.tm_wday);
    clock.hour = static_cast<std::uint32_t>(local.tm_hour);
    clock.minute = static_cast<std::uint32_t>(local.tm_min);
    clock.second = static_cast<std::uint32_t>(std::min(local.tm_sec, 59));
    return clock;
}

void InputState::keyDown(std::uint32_t keyId)
{
    held.insert(keyId);
    queue.push_back(Keys::event(keyId, false));
}

void InputState::keyUp(std::uint32_t keyId)
{
    if (held.erase(keyId) != 0)
        queue.push_back(Keys::event(keyId, true));
}

void InputState::releaseAll()
{
    for (auto key: held)
        queue.push_back(Keys::event(key, true));

    held.clear();
    buttons_ = 0;
    dx = dy = 0;
    hasMove = false;
}

void InputState::mouseMoved(double moveX, double moveY)
{
    dx += moveX;
    dy += moveY;
}

void InputState::mouseAbsolute(double nx, double ny)
{
    auto toWord = [](double v)
    { return static_cast<std::uint32_t>(std::lround(std::clamp(v, 0.0, 1.0) * 65535.0)); };

    absX = toWord(nx);
    absY = toWord(ny);
    hasMove = true;
}

void InputState::mouseButton(std::uint32_t button, bool down)
{
    if (down)
        buttons_ |= button;
    else
        buttons_ &= ~button;
}

void InputState::takeInto(InputPacket& packet, bool isFirstDispatch)
{
    if (!isFirstDispatch)
        return;

    auto count = std::min<std::size_t>(queue.size(), maxKeysPerPacket);
    packet.kbdCount = static_cast<std::uint32_t>(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        packet.keys[i] = queue.front();
        queue.pop_front();
    }

    // Whole counts go now; the remainder waits for the next packet.
    auto sendX = std::trunc(dx);
    auto sendY = std::trunc(dy);
    packet.mouseDx = static_cast<std::int32_t>(sendX);
    packet.mouseDy = static_cast<std::int32_t>(sendY);
    dx -= sendX;
    dy -= sendY;

    packet.mouseButtons = buttons_;
    packet.mouseAbsX = absX;
    packet.mouseAbsY = absY;
    packet.mouseMode = pointerLocked ? 1u : 0u;
    packet.mouseHasMove = hasMove ? 1u : 0u;
    hasMove = false;
}

InputPacket buildPacket(InputState& input, const DispatchContext& context)
{
    auto packet = InputPacket {};
    input.takeInto(packet, context.isFirst);

    packet.year = context.clock.year;
    packet.month = context.clock.month;
    packet.day = context.clock.day;
    packet.weekday = context.clock.weekday;
    packet.hour = context.clock.hour;
    packet.minute = context.clock.minute;
    packet.second = context.clock.second;

    packet.dispatchSamples = context.dispatchSamples;
    packet.audioOffset = context.audioOffset;
    packet.isFirstDispatch = context.isFirst ? 1u : 0u;
    packet.resetRequest = context.reset ? 1u : 0u;
    packet.bootDrive = context.bootDrive;
    packet.floppyBytes = context.floppyBytes;
    packet.hddBytes = context.hddBytes;
    return packet;
}
} // namespace PcShader
