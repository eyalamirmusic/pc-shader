#pragma once

// The host's input queues and the 256-byte packet built from them: main.js's
// kbdQueue, heldKeys, mouse accumulators, releaseInput and buildInputFrame.
// Main thread only.

#include "Layouts.h"

#include <cstdint>
#include <deque>
#include <set>

namespace PcShader
{
// The guest's real-time clock fields (main.js reads `new Date()`).
struct WallClock
{
    std::uint32_t year = 2000, month = 1, day = 1, weekday = 6;
    std::uint32_t hour = 0, minute = 0, second = 0;

    static WallClock now(); // local time
};

namespace MouseButtons
{
inline constexpr std::uint32_t left = 1, right = 2, middle = 4;
}

class InputState
{
public:
    // A physical key (Keys::idForKeyCode). Every down is queued, auto-repeat
    // included, as the browser's keydown is; an up is queued only for a key
    // that is held, so focus loss cannot release a key twice.
    void keyDown(std::uint32_t keyId);
    void keyUp(std::uint32_t keyId);
    bool isHeld(std::uint32_t keyId) const { return held.contains(keyId); }

    // Raw events: scancode bytes (< 256) or KeyEvents values.
    void pushEvent(std::uint32_t event) { queue.push_back(event); }
    void ctrlAltDel() { queue.push_back(KeyEvents::ctrlAltDel); }

    // Reset drops whatever was still queued (main.js btn-reset).
    void clearQueue() { queue.clear(); }

    // Focus or pointer lock lost: release every held key, drop the buttons
    // and any movement not yet sent (main.js releaseInput).
    void releaseAll();

    // Pointer-locked movement, in device counts (MouseEvent::rawDelta).
    void mouseMoved(double dx, double dy);
    // Unlocked, absolute position in 0..1 across the screen.
    void mouseAbsolute(double nx, double ny);
    void mouseButton(std::uint32_t button, bool down);
    void setMouseButtons(std::uint32_t buttons) { buttons_ = buttons; }
    void setPointerLocked(bool locked) { pointerLocked = locked; }
    bool isPointerLocked() const { return pointerLocked; }

    std::size_t queuedEvents() const { return queue.size(); }
    std::uint32_t buttons() const { return buttons_; }

    // The input half of buildInputFrame: on the first dispatch of a packet,
    // up to 32 queued events and the mouse, consumed; zeros otherwise.
    void takeInto(InputPacket& packet, bool isFirstDispatch);

private:
    std::deque<std::uint32_t> queue;
    std::set<std::uint32_t> held;

    // Sub-count movement carries over to the next packet.
    double dx = 0, dy = 0;
    std::uint32_t buttons_ = 0;
    std::uint32_t absX = 32768, absY = 32768;
    bool hasMove = false;
    bool pointerLocked = false;
};

// What buildInputFrame takes from the rest of the host for one dispatch.
struct DispatchContext
{
    std::uint32_t dispatchSamples = packetSamples;
    std::uint32_t audioOffset = 0;
    bool isFirst = true;
    bool reset = false;
    std::uint32_t bootDrive = 0;
    std::uint32_t floppyBytes = 0;
    std::uint32_t hddBytes = 0;
    WallClock clock;
};

// Fills everything but the pacing words (43, 55..63), which Pacer::fill adds.
InputPacket buildPacket(InputState& input, const DispatchContext& context);
} // namespace PcShader
