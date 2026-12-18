#pragma once

// VGA text mode rendered into a buffer of RGBA8 pixels (one u32 each), one
// thread per pixel: the text-mode branch of vga_render.wgsl's fs_main, as a
// compute kernel so a headless runner can read the frame back. The full port
// draws the same body in a fragment stage.

#include "PcHelpers.h"
#include "PcLayout.h"

namespace PcShader
{
struct TextModeKernel final : ComputeProgram
{
    TextModeKernel();

    void define() override;

    Uniform<UIntInputBuffer> st; // PcState words (St::)
    Uniform<UIntInputBuffer> vram; // 4 planes interleaved
    Uniform<UIntOutputBuffer> pixels; // textWidth x textHeight, 0xAABBGGRR
    EACP_SHADER(st, vram, pixels)
};
} // namespace PcShader
