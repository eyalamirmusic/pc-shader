#include "KeyMap.h"

#include <eacp/Graphics/Graphics/Keyboard.h>

#include <algorithm>
#include <array>

namespace PcShader::Keys
{
namespace
{
using namespace std::string_view_literals;

// Copied from main.js `keyIds`, in its order (= pc_cpu.wgsl XT_KEYS order).
constexpr std::array<std::string_view, physicalKeyCount> names {
    "AltLeft"sv, "AltRight"sv, "ArrowDown"sv, "ArrowLeft"sv, "ArrowRight"sv, "ArrowUp"sv, "Backquote"sv, "Backslash"sv,
    "Backspace"sv, "BracketLeft"sv, "BracketRight"sv, "CapsLock"sv, "Comma"sv, "ControlLeft"sv, "ControlRight"sv, "Delete"sv,
    "Digit0"sv, "Digit1"sv, "Digit2"sv, "Digit3"sv, "Digit4"sv, "Digit5"sv, "Digit6"sv, "Digit7"sv,
    "Digit8"sv, "Digit9"sv, "End"sv, "Enter"sv, "Equal"sv, "Escape"sv, "F1"sv, "F10"sv,
    "F11"sv, "F12"sv, "F2"sv, "F3"sv, "F4"sv, "F5"sv, "F6"sv, "F7"sv,
    "F8"sv, "F9"sv, "Home"sv, "Insert"sv, "KeyA"sv, "KeyB"sv, "KeyC"sv, "KeyD"sv,
    "KeyE"sv, "KeyF"sv, "KeyG"sv, "KeyH"sv, "KeyI"sv, "KeyJ"sv, "KeyK"sv, "KeyL"sv,
    "KeyM"sv, "KeyN"sv, "KeyO"sv, "KeyP"sv, "KeyQ"sv, "KeyR"sv, "KeyS"sv, "KeyT"sv,
    "KeyU"sv, "KeyV"sv, "KeyW"sv, "KeyX"sv, "KeyY"sv, "KeyZ"sv, "Minus"sv, "NumLock"sv,
    "Numpad0"sv, "Numpad1"sv, "Numpad2"sv, "Numpad3"sv, "Numpad4"sv, "Numpad5"sv, "Numpad6"sv, "Numpad7"sv,
    "Numpad8"sv, "Numpad9"sv, "NumpadAdd"sv, "NumpadDecimal"sv, "NumpadDivide"sv, "NumpadEnter"sv, "NumpadMultiply"sv, "NumpadSubtract"sv,
    "PageDown"sv, "PageUp"sv, "Period"sv, "Quote"sv, "ScrollLock"sv, "Semicolon"sv, "ShiftLeft"sv, "ShiftRight"sv,
    "Slash"sv, "Space"sv, "Tab"sv,
};

namespace KC = eacp::Graphics::KeyCode;

struct Mapping
{
    std::uint16_t keyCode;
    std::string_view code;
};

constexpr Mapping table[] = {
    {KC::A, "KeyA"}, {KC::B, "KeyB"}, {KC::C, "KeyC"}, {KC::D, "KeyD"},
    {KC::E, "KeyE"}, {KC::F, "KeyF"}, {KC::G, "KeyG"}, {KC::H, "KeyH"},
    {KC::I, "KeyI"}, {KC::J, "KeyJ"}, {KC::K, "KeyK"}, {KC::L, "KeyL"},
    {KC::M, "KeyM"}, {KC::N, "KeyN"}, {KC::O, "KeyO"}, {KC::P, "KeyP"},
    {KC::Q, "KeyQ"}, {KC::R, "KeyR"}, {KC::S, "KeyS"}, {KC::T, "KeyT"},
    {KC::U, "KeyU"}, {KC::V, "KeyV"}, {KC::W, "KeyW"}, {KC::X, "KeyX"},
    {KC::Y, "KeyY"}, {KC::Z, "KeyZ"},

    {KC::Num0, "Digit0"}, {KC::Num1, "Digit1"}, {KC::Num2, "Digit2"}, {KC::Num3, "Digit3"},
    {KC::Num4, "Digit4"}, {KC::Num5, "Digit5"}, {KC::Num6, "Digit6"}, {KC::Num7, "Digit7"},
    {KC::Num8, "Digit8"}, {KC::Num9, "Digit9"},

    {KC::Minus, "Minus"}, {KC::Equals, "Equal"}, {KC::LeftBracket, "BracketLeft"},
    {KC::RightBracket, "BracketRight"}, {KC::Backslash, "Backslash"}, {KC::Semicolon, "Semicolon"},
    {KC::Quote, "Quote"}, {KC::Comma, "Comma"}, {KC::Period, "Period"}, {KC::Slash, "Slash"},
    {KC::Grave, "Backquote"},

    {KC::Space, "Space"}, {KC::Return, "Enter"}, {KC::Tab, "Tab"},
    {KC::Delete, "Backspace"}, // eacp's Delete is backspace
    {KC::ForwardDelete, "Delete"}, {KC::Escape, "Escape"}, {KC::CapsLock, "CapsLock"},

    {KC::LeftArrow, "ArrowLeft"}, {KC::RightArrow, "ArrowRight"},
    {KC::UpArrow, "ArrowUp"}, {KC::DownArrow, "ArrowDown"},
    {KC::Home, "Home"}, {KC::End, "End"}, {KC::PageUp, "PageUp"}, {KC::PageDown, "PageDown"},
    {macHelpKeyCode, "Insert"},

    {KC::F1, "F1"}, {KC::F2, "F2"}, {KC::F3, "F3"}, {KC::F4, "F4"},
    {KC::F5, "F5"}, {KC::F6, "F6"}, {KC::F7, "F7"}, {KC::F8, "F8"},
    {KC::F9, "F9"}, {KC::F10, "F10"}, {KC::F11, "F11"}, {KC::F12, "F12"},

    {KC::Shift, "ShiftLeft"}, {KC::RightShift, "ShiftRight"},
    {KC::Control, "ControlLeft"}, {KC::RightControl, "ControlRight"},
    {KC::Option, "AltLeft"}, {KC::RightOption, "AltRight"},

    {KC::Keypad0, "Numpad0"}, {KC::Keypad1, "Numpad1"}, {KC::Keypad2, "Numpad2"},
    {KC::Keypad3, "Numpad3"}, {KC::Keypad4, "Numpad4"}, {KC::Keypad5, "Numpad5"},
    {KC::Keypad6, "Numpad6"}, {KC::Keypad7, "Numpad7"}, {KC::Keypad8, "Numpad8"},
    {KC::Keypad9, "Numpad9"}, {KC::KeypadDecimal, "NumpadDecimal"},
    {KC::KeypadPlus, "NumpadAdd"}, {KC::KeypadMinus, "NumpadSubtract"},
    {KC::KeypadMultiply, "NumpadMultiply"}, {KC::KeypadDivide, "NumpadDivide"},
    {KC::KeypadEnter, "NumpadEnter"},
    {KC::KeypadClear, "NumLock"}, // a Mac keypad's Clear sits where Num Lock is
};
} // namespace

std::span<const std::string_view> keyCodeNames()
{
    return names;
}

std::optional<std::uint32_t> idForCodeName(std::string_view code)
{
    auto it = std::find(names.begin(), names.end(), code);

    if (it == names.end())
        return std::nullopt;

    return KeyEvents::firstPhysicalKey + static_cast<std::uint32_t>(it - names.begin());
}

std::optional<std::uint32_t> idForKeyCode(std::uint16_t keyCode)
{
    for (auto& entry: table)
        if (entry.keyCode == keyCode)
            return idForCodeName(entry.code);

    return std::nullopt;
}
} // namespace PcShader::Keys
