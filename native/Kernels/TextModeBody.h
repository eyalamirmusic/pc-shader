#pragma once

// The text-mode branch of vga_render.wgsl's fs_main as one expression: the
// colour of pixel (px, py) of a textWidth x textHeight picture, as RGBA8
// (0xAABBGGRR). Written with free EDSL functions only (no var/ifThen), so the
// compute kernel (TextModeKernel) and the fragment program (TextModeScreen)
// record the same body.

#include "PcHelpers.h"
#include "PcLayout.h"

namespace PcShader
{
template <typename State, typename Vram>
UInt textModeRgba(State& st, Vram& vram, const UInt& px, const UInt& py)
{
    auto cr = [&](unsigned index) { return st[St::vgaCr + index]; };

    auto vEnd =
        (cr(0x12) | ((cr(0x07) & 0x02u) << 7u) | ((cr(0x07) & 0x40u) << 3u)) + 1u;
    auto columns = clampU(cr(0x01) + 1u, 40u, 80u);
    auto charHeight = clampU((cr(0x09) & 0x1Fu) + 1u, 8u, 32u);
    auto screenHeight = clampU(vEnd, 200u, 480u);
    auto startAddress = ((cr(0x0C) & 0xFFu) << 8u) | (cr(0x0D) & 0xFFu);

    // Scale the 640x400 picture onto the mode's columns and scanlines.
    auto x = min(px * columns / 80u, columns * 8u - 1u);
    auto y = min(py * screenHeight / (unsigned) textHeight, screenHeight - 1u);

    auto column = x / 8u;
    auto row = y / charHeight;
    auto glyphX = x % 8u;
    auto glyphY = y % charHeight;
    auto stride = max(cr(0x13) * 2u, columns);
    auto cellIndex = (startAddress + row * stride + column) & 0x7FFFu;
    auto cell = vram[cellIndex];
    auto character = cell & 0xFFu;
    auto attribute = (cell >> 8u) & 0xFFu;

    // Plane 2 character map select (SR 3), and the map's base in plane 2.
    auto sr3 = st[St::vgaSr + 3];
    auto mapIndex = select((attribute & 8u) != 0u,
                           ((sr3 >> 2u) & 3u) | ((sr3 & 0x20u) >> 3u),
                           (sr3 & 3u) | ((sr3 & 0x10u) >> 2u));
    auto fontBase = ((mapIndex & 3u) << 14u) | ((mapIndex & 4u) << 11u);
    auto glyphRow = (vram[(fontBase + character * 32u + glyphY) & 0xFFFFu] >> 16u) & 0xFFu;
    auto glyphBit = (glyphRow >> (7u - glyphX)) & 1u;

    auto frame = st[St::vgaFrameCounter];
    auto mode = st[St::vgaAc + 0x10];

    // Blink attribute: bit 7 blinks the glyph instead of brightening the
    // background.
    auto blinkMode = (mode & 0x08u) != 0u;
    auto blinkedOff = blinkMode && (attribute & 0x80u) != 0u && (frame & 32u) != 0u;
    auto background = select(blinkMode, (attribute >> 4u) & 0x07u, attribute >> 4u);

    // Hardware cursor
    auto position = ((cr(0x0E) & 0xFFu) << 8u) | (cr(0x0F) & 0xFFu);
    auto cursorLit = (cr(0x0A) & 0x20u) == 0u && (frame & 16u) == 0u && cellIndex == position
                     && glyphY >= (cr(0x0A) & 0x1Fu) && glyphY <= (cr(0x0B) & 0x1Fu);

    auto lit = select(cursorLit, glyphBit | 1u, select(blinkedOff, glyphBit & 0u, glyphBit));

    // Attribute controller palette, then the DAC.
    auto foreground = attribute & 0x0Fu;
    auto index4 = select(lit != 0u, foreground, background);
    auto attributePalette = st[(index4 & 0x0Fu) + St::vgaAc] & 0x3Fu;
    auto colourSelect = st[St::vgaAc + 0x14];
    auto palette = select((mode & 0x80u) != 0u,
                          (attributePalette & 0x0Fu) | ((colourSelect & 0x03u) << 4u),
                          attributePalette);
    auto dacIndex = ((palette | ((colourSelect & 0x0Cu) << 4u)) & st[St::vgaDacMask]) & 0xFFu;
    auto colour = st[dacIndex + St::vgaDac];
    auto to8 = [&](const UInt& level) { return (level & 0x3Fu) * 255u / 63u; };
    return to8(colour >> 16u) | (to8(colour >> 8u) << 8u) | (to8(colour) << 16u) | 0xFF000000u;
}
} // namespace PcShader
