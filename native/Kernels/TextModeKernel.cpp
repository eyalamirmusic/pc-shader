#include "TextModeKernel.h"
#include "TextModeBody.h"

namespace PcShader
{
TextModeKernel::TextModeKernel()
{
    compile();
}

void TextModeKernel::define()
{
    auto p = threadPosition();
    write(pixels, p.y * (unsigned) textWidth + p.x, textModeRgba(st, vram, p.x, p.y));
}

TextModeScreen::TextModeScreen()
{
    compile();
}

void TextModeScreen::define()
{
    auto position = vertexInput(&TextModeVertex::position);
    auto uv = varying(vertexInput(&TextModeVertex::uv));
    setPosition(float4(position, 0.0f, 1.0f));

    auto px = min(toUInt(uv.x() * (float) textWidth), (unsigned) textWidth - 1u);
    auto py = min(toUInt(uv.y() * (float) textHeight), (unsigned) textHeight - 1u);
    setFragment(unpackUnorm8x4(textModeRgba(st, vram, px, py)));
}
} // namespace PcShader
