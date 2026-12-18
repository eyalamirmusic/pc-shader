#include "TextModeKernel.h"

namespace PcShader
{
TextModeKernel::TextModeKernel()
{
    compile();
}

void TextModeKernel::define()
{
    auto p = threadPosition();
    auto px = p.x;
    auto py = p.y;

    auto cr = [&](unsigned index) { return st[St::vgaCr + index]; };
    auto ac = [&](const UInt& index) { return st[unsignedInteger(St::vgaAc) + index]; };

    auto vEnd =
        (cr(0x12) | ((cr(0x07) & 0x02u) << 7u) | ((cr(0x07) & 0x40u) << 3u)) + 1u;
    auto columns = clampU(cr(0x01) + 1u, 40u, 80u);
    auto charHeight = clampU((cr(0x09) & 0x1Fu) + 1u, 8u, 32u);
    auto screenHeight = clampU(vEnd, 200u, 480u);
    auto startAddress = ((cr(0x0C) & 0xFFu) << 8u) | (cr(0x0D) & 0xFFu);

    // Scale the 640x400 target onto the mode's columns and scanlines.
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
    auto lit = var(((glyphRow >> (7u - glyphX)) & 1u) != 0u);

    auto foreground = attribute & 0x0Fu;
    auto background = var(attribute >> 4u);
    auto frame = st[St::vgaFrameCounter];
    auto mode = st[St::vgaAc + 0x10];

    // Blink attribute
    ifThen((mode & 0x08u) != 0u,
           [&]
           {
               ifThen((attribute & 0x80u) != 0u && (frame & 32u) != 0u, [&] { lit = false; });
               background = background.get() & 0x07u;
           });

    // Hardware cursor
    ifThen((cr(0x0A) & 0x20u) == 0u && (frame & 16u) == 0u,
           [&]
           {
               auto position = ((cr(0x0E) & 0xFFu) << 8u) | (cr(0x0F) & 0xFFu);
               ifThen(cellIndex == position && glyphY >= (cr(0x0A) & 0x1Fu)
                          && glyphY <= (cr(0x0B) & 0x1Fu),
                      [&] { lit = true; });
           });

    // Attribute controller palette, then the DAC.
    auto index4 = select(lit.get(), foreground, background.get());
    auto attributePalette = ac(index4 & 0x0Fu) & 0x3Fu;
    auto colourSelect = st[St::vgaAc + 0x14];
    auto palette = select((mode & 0x80u) != 0u,
                          (attributePalette & 0x0Fu) | ((colourSelect & 0x03u) << 4u),
                          attributePalette);
    auto dacIndex = ((palette | ((colourSelect & 0x0Cu) << 4u)) & st[St::vgaDacMask]) & 0xFFu;
    auto colour = st[unsignedInteger(St::vgaDac) + dacIndex];
    auto to8 = [&](const UInt& level) { return (level & 0x3Fu) * 255u / 63u; };
    auto rgba = to8(colour >> 16u) | (to8(colour >> 8u) << 8u) | (to8(colour) << 16u)
                | 0xFF000000u;

    write(pixels, py * (unsigned) textWidth + px, rgba);
}
} // namespace PcShader
