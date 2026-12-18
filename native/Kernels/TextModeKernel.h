#pragma once

// VGA text mode, the text-mode branch of vga_render.wgsl's fs_main
// (TextModeBody.h), recorded twice:
//   - TextModeKernel: a compute kernel into a buffer of RGBA8 pixels (one u32
//     each), one thread per pixel, so a headless runner can read the frame back;
//   - TextModeScreen: a fragment program drawing the same picture over a quad,
//     what the app's adapter (InterpreterKernels.cpp) draws the screen with.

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

struct TextModeVertex
{
    float position[2];
    float uv[2];
};

// Two triangles over clip space, v = 0 at the top row.
inline constexpr TextModeVertex textModeQuad[] = {
    {{-1.f, -1.f}, {0.f, 1.f}},
    {{1.f, -1.f}, {1.f, 1.f}},
    {{1.f, 1.f}, {1.f, 0.f}},
    {{-1.f, -1.f}, {0.f, 1.f}},
    {{1.f, 1.f}, {1.f, 0.f}},
    {{-1.f, 1.f}, {0.f, 0.f}},
};

struct TextModeScreen final : ShaderProgram
{
    TextModeScreen();

    void define() override;

    Uniform<UIntInputBuffer> st;
    Uniform<UIntInputBuffer> vram;
    EACP_SHADER(st, vram)
};
} // namespace PcShader
