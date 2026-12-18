#pragma once

// The CRT tube, ported from monitor.js's faceplate and phosphor stages: a
// convex faceplate tessellated 48 x 36, the guest's picture bent onto it with
// barrel distortion, beam blur and halo, scanlines that merge in pairs as the
// tube shrinks, an aperture-grille mask, the room's reflection in the glass,
// and the degauss wobble.
//
// It samples the emulator's framebuffer (CrtScene.h, CrtSource): the GPU
// core's vga_render output, whose texel (0, 0) carries the active rows / 510 in
// alpha, or FakeCore's CPU framebuffer, whose alpha is 1 (all its rows).

#include "CrtShaders.h"

namespace PcShader
{
struct TubeVertex
{
    float uv[2];
};

inline constexpr int tubeColumns = 48;
inline constexpr int tubeRows = 36;

namespace CrtDetail
{
struct TubeShader final : CrtProgram
{
    TubeShader()
    {
        source.sampling = linearClamp();
        room.sampling = linearClamp();
        compile();
    }

    void define() override
    {
        auto uv = vertexInput(&TubeVertex::uv);
        auto xyIn = (uv - .5f) * vec(924.f, 706.f);
        auto worldIn = rotate(float3(xyIn.x(), xyIn.y() - 35.f, -5.f - dot(xyIn, xyIn) * .000207f), angles);
        auto normal = rotate(normalize(float3(xyIn * .000414f, 1.f)), angles);
        auto r = reflect(normalize(worldIn - vec(0.f, 0.f, 3400.f)), normal);
        auto mid = reflect(vec(0.f, 0.f, -1.f), rotate(vec(0.f, 0.f, 1.f), angles));
        // The camera faces away from the desk, so mirror its horizontal axis.
        auto right = normalize(float3(mid.z(), 0.f, -mid.x()));
        auto slope = float2(dot(r, right), dot(r, cross(mid, right))) / dot(r, mid);
        setPosition(project(worldIn, bounds));

        auto xy = varying(xyIn);
        auto roomUV = varying(.5f + slope * vec(-.88f, 1.17f));
        auto fragment = fragmentCoordinate().xy();

        auto corner = max(abs(xy) - vec(392.f, 286.f), 0.f);
        auto alpha = 1.f - smoothstep(54.f, 58.f, length(corner));
        auto screen = xy / vec(424.f, 318.f);
        auto d = screen * (1.f + vec(.026f, .043f) * screen.yx() * screen.yx());
        auto rows = min(sourceSize.y(), round(fetch(source, vec(0.f, 0.f)).w() * 510.f));
        auto texel = 1.f / sourceSize;
        auto offset = texel * vec(.43f, 0.f);

        // A 60 Hz field beats against the 70 Hz VGA sweep. All three beams move together.
        auto t = pulse;
        auto active = select(t > 0.f, 1.f, 0.f);
        auto envelope = exp(-3.5f * t) * (1.f - smoothstep(.9f, 1.5f, t));
        auto phase = 6.283185f * ((60.f / 70.f) * .5f * d.y() - 10.f * t);
        auto field = envelope * sin(phase) * motion * active;
        auto twist = float2(-.75f * d.y(), 1.333f * d.x());
        d = d + field * (.092f * twist + vec(.034f, .009f));
        auto fringe = field * screen.x() * smoothstep(.35f, 1.2f, dot(screen, screen));
        auto purity = mix(vec(1.f, 1.f, 1.f),
                          (1.f - .12f * exp(-13.f * t)) + fringe * vec(.045f, 0.f, -.045f),
                          active);

        auto image = d * .5f + .5f;
        auto at = image * float2(1.f, rows / sourceSize.y());
        auto border = 1.f - smoothstep(.999f, 1.003f, max(abs(d.x()), abs(d.y())));
        auto beam = [&](const Float2& where) { return sampleLevel(source, where, 0.f).xyz(); };
        auto centre = beam(at);
        auto red = beam(at - offset);
        auto blue = beam(at + offset);
        auto signal = mix(centre, float3(red.x(), centre.y(), blue.z()), .46f);
        auto blur = (red + blue + beam(at + texel * vec(0.f, .76f)) + beam(at - texel * vec(0.f, .76f))) * .25f;
        auto halo = (beam(at + texel * vec(1.8f, 1.45f)) + beam(at - texel * vec(1.8f, 1.45f))) * .5f;

        // Resolve individual sweeps where possible, then merge pairs as the tube shrinks.
        auto line = image.y() * rows;
        auto pitch = fwidth(line);
        auto scan = mix(.16f * cos(line * 3.141593f), .26f * cos(line * 6.283185f), 1.f - smoothstep(.36f, .52f, pitch));
        auto sweep = 1.f - scan * (1.f - smoothstep(.76f, 1.f, pitch));
        auto column = fragment.x() - 3.f * floor(fragment.x() / 3.f);
        auto stripes = select(column < 1.f,
                              vec(.5f, -1.f, .5f),
                              select(column < 2.f, vec(-1.f, .5f, .5f), vec(.5f, .5f, -1.f)));
        auto mask = 1.f + .135f * (1.f - smoothstep(.68f, 1.16f, fwidth(image.x()) * 640.f)) * stripes;
        auto falloff = 1.f - .125f * dot(d, d);
        auto energy = (signal * 1.02f + blur * .17f + halo * .108f) * mask * sweep;
        auto rgb = energy * purity * vec(.92f, 1.f, 1.055f) * (border * falloff);

        auto edge = max(abs(screen.x()), abs(screen.y()));
        auto haze = sampleLevel(room, roomUV, 0.f).xyz();
        auto reflection = vec(.012f, .02f, .031f) + haze * (.16f + .036f * dot(screen, screen));
        auto grain = fract(52.982f * fract(dot(fragment, vec(.06711f, .005837f)))) - .5f;
        auto glass = reflection + vec(.034f, .043f, .054f) * pow(edge, 8.f) + grain * .018f;
        auto shadow = 1.f - .86f * smoothstep(.94f, 1.075f, edge);
        setFragment(float4((rgb + glass * (1.f - min(rgb, 1.f))) * shadow, 1.f) * alpha);
    }

    Uniform<Float4> angles;
    Uniform<Float4> bounds;
    Uniform<Float2> sourceSize; // the framebuffer texture's size in texels
    Uniform<Float> pulse;       // seconds into a degauss, 0 when idle
    Uniform<Float> motion;      // 0 for reduced motion
    Uniform<Texture2D> source;  // the emulator's framebuffer
    Uniform<Texture2D> room;    // crt-reflection.png

    EACP_SHADER(angles, bounds, sourceSize, pulse, motion, source, room)
};
} // namespace CrtDetail

using CrtDetail::TubeShader;
} // namespace PcShader
