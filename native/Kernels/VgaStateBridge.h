#pragma once

// The one place the hand-written kernels' state (PcLayout.h St::) meets the
// web version's PcState layout, which the generated vga_render
// (Generated/VgaRender.h) reads.
//
// vga_render reads the VGA registers (sequencer, graphics controller, CRTC,
// attribute controller, DAC mask and palette, CGA colour, frame counter) and
// the INT 33h mouse words. The VGA block, vga_misc_out .. vga_port_debug,
// holds the same fields in the same order in both layouts, only at another
// offset, so the bridge is a single buffer copy of that block into a small
// web-layout state buffer, recorded after each packet. The mouse is not
// emulated by the hand-written kernels: mouse_shown stays -1 (hidden), as
// pc_reset leaves it. VRAM needs nothing: both keep four planes interleaved,
// one byte each, a word per offset.
//
// When the CPU kernel moves to the generated pc_cpu (web layout), vga_render
// binds the state buffer itself and this header goes.

#include "PcLayout.h"
#include "Generated/VgaRender.h"

#include <cstdint>
#include <vector>

namespace PcShader::VgaStateBridge
{
using Web = Generated::VgaRender::Layout::PcState;

inline constexpr unsigned first = St::vgaMiscOut;
inline constexpr unsigned webFirst = Web::vga_misc_out;

// Each field sits at the same distance from the block's start in both.
constexpr bool sameOffset(unsigned field, unsigned webField)
{
    return field - first == webField - webFirst;
}

static_assert(sameOffset(St::vgaSr, Web::vga_sr));
static_assert(sameOffset(St::vgaGc, Web::vga_gc));
static_assert(sameOffset(St::vgaCr, Web::vga_cr));
static_assert(sameOffset(St::vgaAc, Web::vga_ac));
static_assert(sameOffset(St::vgaDacMask, Web::vga_dac_mask));
static_assert(sameOffset(St::vgaDac, Web::vga_dac));
static_assert(sameOffset(St::vgaCgaMode, Web::vga_cga_mode));
static_assert(sameOffset(St::vgaCgaColor, Web::vga_cga_color));
static_assert(sameOffset(St::vgaFrameCounter, Web::vga_frame_counter));
static_assert(sameOffset(St::vgaPortDebug, Web::vga_port_debug));

inline constexpr std::int64_t sourceOffset = std::int64_t {first} * 4;
inline constexpr std::int64_t destinationOffset = std::int64_t {webFirst} * 4;
inline constexpr std::int64_t bytes = std::int64_t {St::vgaPortDebug - first + 1} * 4;
inline constexpr std::int64_t webStateBytes = std::int64_t {Web::words} * 4;

// The web-layout state before the first copy: zeros, the mouse hidden.
inline std::vector<std::uint32_t> initialWebState()
{
    auto words = std::vector<std::uint32_t>(Web::words, 0u);
    words[Web::mouse_shown] = 0xFFFFFFFFu;
    return words;
}
} // namespace PcShader::VgaStateBridge
