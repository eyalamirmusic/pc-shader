#pragma once

// The CRT scene's shaders for the case and the room, ported from the WGSL in
// monitor.js. The tube is in ScreenShader.h.
//
// The camera is two Float4 uniforms each shader declares for itself:
//   angles  cos/sin of the yaw, cos/sin of the pitch
//   bounds  left, top, width, height of the view, in case units at z = 0

#include "CrtModel.h"

#include <eacp/GPU/GPU.h>

namespace PcShader
{
// A full-screen triangle's corner.
struct CrtQuadVertex
{
    float position[2];
};

inline constexpr CrtQuadVertex crtFullScreen[] = {{{-1.f, -1.f}}, {{3.f, -1.f}}, {{-1.f, 3.f}}};

namespace CrtDetail
{
using namespace eacp::GPU;

inline Float3 rotate(const Float3& p, const Float4& a)
{
    auto z = p.z() * a.x() - p.x() * a.y();
    return float3(p.x() * a.x() + p.z() * a.y(), p.y() * a.z() + z * a.w(), z * a.z() - p.y() * a.w());
}

inline Float4 project(const Float3& p, const Float4& b)
{
    auto w = 1.f - p.z() / 3400.f;
    auto clip = (p.xy() - b.xy() * w) * 2.f / b.zw() - w;
    return float4(clip.x(), -clip.y(), (600.f - p.z()) / 1800.f, w);
}

inline TextureSampling linearClamp()
{
    return {TextureFilter::Linear, TextureAddressMode::Clamp};
}

// A vector of literals has to be anchored on the graph through constant().
struct CrtProgram : ShaderProgram
{
protected:
    Float2 vec(float x, float y) { return float2(constant(x), y); }
    Float3 vec(float x, float y, float z) { return float3(constant(x), y, z); }
};

// The case: plastic, screen printing, grime and the room's three lights.
struct CaseShader final : CrtProgram
{
    CaseShader()
    {
        panel.sampling = linearClamp();
        compile();
    }

    void define() override
    {
        // Stable in case coordinates, even on the moving key caps.
        auto fleck = function<Float(Float2)>(
            "fleck",
            [&](Float2 p)
            {
                auto a = fract(p.xyx() * vec(.1031f, .103f, .0973f));
                auto b = a + dot(a, a.yzx() + 33.33f);
                return fract((b.x() + b.y()) * b.z());
            });

        auto mottling = function<Float(Float2)>(
            "mottling",
            [&](Float2 p)
            {
                auto cell = floor(p);
                auto t = smoothstep(0.f, 1.f, fract(p));
                return mix(mix(fleck(cell), fleck(cell + vec(1.f, 0.f)), t.x()),
                           mix(fleck(cell + vec(0.f, 1.f)), fleck(cell + 1.f), t.x()),
                           t.y());
            });

        auto position = vertexInput(&CaseVertex::position);
        auto normalIn = vertexInput(&CaseVertex::normal);
        auto aoIn = vertexInput(&CaseVertex::ao);
        auto materialIn = vertexInput(&CaseVertex::material);

        auto sink = select(materialIn == pressed, buttonHeight - 3.f, 0.f);
        auto moved = float3(position.x(), position.y(), position.z() - sink);
        auto worldIn = rotate(moved, angles);
        setPosition(project(worldIn, bounds));

        auto p = varying(position);
        auto world = varying(worldIn);
        auto n = normalize(varying(rotate(normalize(normalIn), angles)));
        auto ao = varying(aoIn);
        auto kind = varying(materialIn, Interpolation::flat());

        auto eye = normalize(vec(0.f, 0.f, 3400.f) - world);
        auto light = vec(-739.f, -185.f, -148.f) - world;
        auto key = normalize(light);
        auto rim = normalize(vec(.93f, -.43f, -.42f));
        auto warm = vec(1.f, .51f, .17f) * (305000.f / (120000.f + dot(light, light)));
        auto blue = vec(.16f, .52f, 1.f) * smoothstep(-300.f, 520.f, p.x()) * (1.f - .00093f * p.y());

        // The speaker key's muted print sits 80 units below its own.
        auto print = p.xy() + float2(0.f, select(kind == 5.f, muted * 80.f, 0.f));
        auto uv = print / 1024.f + .5f;
        auto step = min(fwidth(p.xy()), 2.4f) / 4096.f;
        auto across = step * vec(1.f, -1.f);
        auto mat = .25f
                   * (sampleLevel(panel, uv - step, 0.f) + sampleLevel(panel, uv + step, 0.f)
                      + sampleLevel(panel, uv - across, 0.f) + sampleLevel(panel, uv + across, 0.f));

        auto paint = vec(.94f, .885f, .764f);
        paint = select(kind == 1.f, vec(.047f, .042f, .034f), paint);
        paint = select(kind == 2.f || kind == 3.f, vec(.245f, .245f, .225f), paint);
        paint = select(kind == 8.f, vec(1.3f, .39f, .11f), paint);
        auto ledColour = vec(.42f, 1.f, .16f) * (.9f - (p.y() + 409.f) * .081f);

        auto xy = p.xy() - n.xy() * min(p.z(), 0.f) * .64f;
        auto freckles = mottling(xy * .72f);
        auto dust = mottling(xy * .18f);
        auto stains = .55f * mottling(xy * .026f) + .28f * dust + .17f * freckles;
        auto graininess = fleck(floor(xy * 2.f)) - .5f;
        auto scratch = mottling(float2(xy.x() * .07f, xy.y() * 1.43f + xy.x() * .39f));
        auto scuff = smoothstep(.77f, .94f, .61f * scratch + .39f * dust + .08f * graininess);

        auto printed = kind == 3.f || (p.z() >= 0.f && kind != 1.f && kind != 2.f);
        auto chip = smoothstep(.69f, .9f, .66f * freckles + .34f * dust + .2f * graininess);
        auto ink = (1.f - .86f * chip) * (1.f - .78f * scuff);
        paint = select(printed, paint + (mat.xyz() - paint * mat.w()) * ink, paint);

        // Dust settles in the seam and tube reveal. Old ABS yellows unevenly.
        auto jointDust = exp(-abs(p.y() - 326.f) * .16f) + smoothstep(0.f, 18.f, -p.z());
        auto spots = smoothstep(.79f, .94f, freckles * .73f + dust * .27f + graininess * .12f);
        auto grime = .105f * smoothstep(.4f, .82f, stains) + .17f * spots + .15f * jointDust * stains;
        paint = paint * (1.f - vec(.71f, .95f, 1.26f) * grime);
        paint = paint + vec(.12f, .11f, .096f) * scuff;

        auto sky = vec(.31f, .29f, .31f) * (.48f + .52f * max(0.f, n.z()) - .19f * n.y());
        auto lamp = warm * (.29f + .8f * max(0.f, dot(n, key)));
        auto window = blue * (.18f + .79f * max(0.f, dot(n, rim)));
        auto shine = reflect(-eye, n);
        auto glint = pow(max(0.f, dot(shine, key)), 22.f) * warm + pow(max(0.f, dot(shine, rim)), 28.f) * blue;
        auto bounce = vec(.24f, .103f, .034f) * smoothstep(185.f, 495.f, p.y())
                      * (1.f - smoothstep(-490.f, 414.f, p.x())) * (.65f + max(0.f, n.y()));
        auto rgb = paint * (sky + lamp + window + bounce) + .36f * glint;
        auto joint = 1.f - .52f * exp(-abs(p.y() - 326.f) * .63f);
        auto groove = 1.f - .29f * smoothstep(0.f, .85f, -p.z() / 500.f);
        rgb = rgb * (joint * groove * ao * (1.f + graininess * .09f));
        auto led = (p.xy() - vec(439.f, -409.f)) * vec(.7f, 1.f);
        rgb = rgb + vec(.21f, .62f, .048f) * exp(-length(led) / 11.f);

        setFragment(float4(select(kind == 4.f, ledColour, rgb), 1.f));
    }

    Uniform<Float4> angles;
    Uniform<Float4> bounds;
    Uniform<Float> pressed; // the pressed key's material, or -1
    Uniform<Float> muted;
    Uniform<Texture2D> panel; // crt-panel.png, premultiplied

    EACP_SHADER(angles, bounds, pressed, muted, panel)
};

// Copies the cached, resolved case onto the view, pixel for pixel.
struct CaseBlitShader final : CrtProgram
{
    CaseBlitShader() { compile(); }

    void define() override
    {
        auto position = vertexInput(&CrtQuadVertex::position);
        setPosition(float4(position, 0.f, 1.f));
        setFragment(fetch(image, fragmentCoordinate().xy()));
    }

    Uniform<Texture2D> image;

    EACP_SHADER(image)
};

// The room behind the monitor (crt-room.jpg, placed as panel.css places
// #room) and the desk shadows under it (main::before and main::after), drawn
// behind what is already there. Black in the flat view.
struct BackdropShader final : CrtProgram
{
    BackdropShader()
    {
        room.sampling = linearClamp();
        compile();
    }

    void define() override
    {
        auto position = vertexInput(&CrtQuadVertex::position);
        setPosition(float4(position, 0.f, 1.f));

        auto pixel = fragmentCoordinate().xy() / viewSize;
        auto p = bounds.xy() + pixel * bounds.zw();
        auto rgb = sample(room, (p - roomRect.xy()) / roomRect.zw()).xyz();

        // Under the case: a wide soft shadow, then the foot's contact shadow.
        auto wide = length((p - vec(73.f, 418.f)) / vec(657.f, 143.f));
        auto inner = .949f - .337f * clamp((wide - .32f) / .28f, 0.f, 1.f);
        auto wideAlpha = select(wide < .6f, inner, .612f * clamp((1.f - wide) / .4f, 0.f, 1.f));
        rgb = mix(rgb, vec(.02f, .008f, .02f), wideAlpha);
        auto foot = length((p - vec(0.f, 487.5f)) / vec(467.f, 40.f));
        auto footAlpha = clamp((.71f - foot) / .39f, 0.f, 1.f);
        rgb = mix(rgb, vec(.027f, .012f, .008f), footAlpha);

        setFragment(float4(rgb * (1.f - flat), 1.f));
    }

    Uniform<Float4> bounds;
    Uniform<Float2> viewSize;
    Uniform<Float4> roomRect; // left, top, width, height in case units
    Uniform<Float> flat;
    Uniform<Texture2D> room;

    EACP_SHADER(bounds, viewSize, roomRect, flat, room)
};
} // namespace CrtDetail

using CrtDetail::BackdropShader;
using CrtDetail::CaseBlitShader;
using CrtDetail::CaseShader;
} // namespace PcShader
