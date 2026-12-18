#pragma once

// VGA text mode, the text-mode branch of vga_render.wgsl's fs_main
// (TextModeBody.h), as a compute kernel into a buffer of RGBA8 pixels (one u32
// each), one thread per pixel, so the spike runner can read the frame back.
// The app draws every mode with the generated vga_render instead
// (InterpreterKernels.cpp).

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
