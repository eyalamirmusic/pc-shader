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
} // namespace PcShader
