#include <KeyMap.h>

#include <eacp/Graphics/Graphics/Keyboard.h>

#include <NanoTest/NanoTest.h>

#include <set>

using namespace nano;
using namespace PcShader;
namespace KC = eacp::Graphics::KeyCode;

auto keymapCount = test("KeyMap/listMatchesXtKeys") = []
{
    check(Keys::keyCodeNames().size() == Keys::physicalKeyCount);
    check(Keys::idForCodeName("AltLeft") == 256u);
    check(Keys::idForCodeName("Backspace") == 256u + 8u);
    check(Keys::idForCodeName("KeyA") == 256u + 44u);
    check(Keys::idForCodeName("Tab") == 256u + 98u);
    check(!Keys::idForCodeName("MetaLeft"));
};

auto keymapPositions = test("KeyMap/eacpKeysMapByPosition") = []
{
    check(Keys::idForKeyCode(KC::A) == Keys::idForCodeName("KeyA"));
    check(Keys::idForKeyCode(KC::Delete) == Keys::idForCodeName("Backspace"));
    check(Keys::idForKeyCode(KC::ForwardDelete) == Keys::idForCodeName("Delete"));
    check(Keys::idForKeyCode(KC::Return) == Keys::idForCodeName("Enter"));
    check(Keys::idForKeyCode(KC::KeypadEnter) == Keys::idForCodeName("NumpadEnter"));
    check(Keys::idForKeyCode(KC::Grave) == Keys::idForCodeName("Backquote"));
    check(Keys::idForKeyCode(KC::RightOption) == Keys::idForCodeName("AltRight"));
    check(Keys::idForKeyCode(Keys::macHelpKeyCode) == Keys::idForCodeName("Insert"));
    check(!Keys::idForKeyCode(KC::Command));
    check(!Keys::idForKeyCode(KC::Unknown));
};

auto keymapDistinct = test("KeyMap/noTwoKeysShareAnId") = []
{
    // Every emulator key but Scroll Lock is reachable, each from one KeyCode.
    auto ids = std::set<std::uint32_t> {};
    auto reached = 0;

    for (std::uint32_t code = 0; code < 0x200; ++code)
        if (auto id = Keys::idForKeyCode(static_cast<std::uint16_t>(code)))
        {
            check(ids.insert(*id).second);
            ++reached;
        }

    check(reached == int(Keys::physicalKeyCount) - 1);
    check(!ids.contains(*Keys::idForCodeName("ScrollLock")));
};

auto keymapEvent = test("KeyMap/releaseSetsBit512") = []
{
    check(Keys::event(300, false) == 300u);
    check(Keys::event(300, true) == 812u);
};
