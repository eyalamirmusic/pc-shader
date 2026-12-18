#pragma once

// Draws a CPU framebuffer (FakeCore's test pattern) over the whole view: one
// texture, one quad. The GPU core draws with its own vga_render kernel
// instead (InterpreterKernels::encodeDisplay).

#include <eacp/GPU/GPU.h>

namespace PcShader
{
struct ScreenVertex
{
    float position[2];
    float uv[2];
};

namespace ScreenDetail
{
using namespace eacp::GPU;

struct ScreenShader final : ShaderProgram
{
    ScreenShader() { compile(); }

    void define() override
    {
        auto position = vertexInput(&ScreenVertex::position);
        auto uv = vertexInput(&ScreenVertex::uv);

        setPosition(float4(position, 0.0f, 1.0f));
        setFragment(sample(image, varying(uv)));
    }

    Uniform<Texture2D> image;

    EACP_SHADER(image)
};
} // namespace ScreenDetail

using ScreenDetail::ScreenShader;

// Two triangles over clip space, v = 0 at the top row.
inline constexpr ScreenVertex screenQuad[] = {
    {{-1.f, -1.f}, {0.f, 1.f}},
    {{1.f, -1.f}, {1.f, 1.f}},
    {{1.f, 1.f}, {1.f, 0.f}},
    {{-1.f, -1.f}, {0.f, 1.f}},
    {{1.f, 1.f}, {1.f, 0.f}},
    {{-1.f, 1.f}, {0.f, 0.f}},
};
} // namespace PcShader
