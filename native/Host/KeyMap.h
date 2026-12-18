#pragma once

// Keys, from the window to the emulator.
//
// The emulator takes a physical key as 256 + its index in the browser's
// KeyboardEvent.code list that main.js keeps (`keyIds`), and pc_cpu.wgsl's
// XT_KEYS turns that index into the XT set 1 make code. Both lists are in the
// same order; keyCodeNames() below is that order, and must never be resorted.
//
// eacp's KeyCode names the physical key too (macOS virtual key numbering on
// every platform), so a key maps by position whatever the user's layout.

#include "Layouts.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace PcShader::Keys
{
// main.js keyIds / pc_cpu.wgsl XT_KEYS, in order: index i is key ID 256 + i.
std::span<const std::string_view> keyCodeNames();

inline constexpr std::uint32_t physicalKeyCount = 99; // XT_KEYS has 99 entries

// 256 + index of a KeyboardEvent.code name, or nullopt when the emulator has
// no such key.
std::optional<std::uint32_t> idForCodeName(std::string_view code);

// The emulator key for an eacp Graphics::KeyCode, or nullopt for a key it
// does not take (Command, Back, Unknown, ...).
//
// eacp has no KeyCode for Insert, Num Lock or Scroll Lock. On macOS the Help
// key (virtual key 0x72) sits where Insert is and is mapped to it, and the
// keypad's Clear (KeypadClear) to Num Lock. Scroll Lock is unreachable.
std::optional<std::uint32_t> idForKeyCode(std::uint16_t keyCode);

// The macOS virtual key code eacp passes through for Help/Insert.
inline constexpr std::uint16_t macHelpKeyCode = 0x72;

// The packet event for a key going down or up.
inline constexpr std::uint32_t event(std::uint32_t keyId, bool released)
{
    return keyId | (released ? KeyEvents::releaseBit : 0u);
}
} // namespace PcShader::Keys
