#pragma once

// The monitor's case, built procedurally as monitor-model.js builds it for the
// web version: rounded-rectangle profiles swept from back to front, stamped
// blocks for the badge, LED and bezel keys, and area-weighted normals.
//
// Units are thousandths of the case width, +y down, and the front panel is at
// z = 0 with +z towards the viewer.

#include <cstdint>
#include <vector>

namespace PcShader
{
// The case's vertex: 32 bytes, as monitor.js lays it out.
struct CaseVertex
{
    float position[3];
    float normal[3];
    float ao;
    float material;
};

// Materials. The keys' materials double as their ids in the pressed uniform.
namespace CaseMaterial
{
inline constexpr int plastic = 0, recess = 1, trim = 2, badge = 3, led = 4;
inline constexpr int speaker = 5, drives = 6, full = 7, reset = 8, degauss = 9;
inline constexpr int github = 10, magazine = 11;
} // namespace CaseMaterial

// How far a key stands proud of the panel; a pressed key sinks by height - 3.
inline constexpr float buttonHeight = 18.f;

// The row of keys under the tube, left to right.
enum class CrtButton
{
    github,
    magazine,
    speaker,
    drives,
    full,
    degauss,
    reset,
};

struct CaseControl
{
    CrtButton button;
    int material;
    float x;     // centre, case units
    float width; // case units
};

inline constexpr CaseControl caseControls[] = {
    {CrtButton::github, CaseMaterial::github, -204.f, 73.f},
    {CrtButton::magazine, CaseMaterial::magazine, -108.f, 73.f},
    {CrtButton::speaker, CaseMaterial::speaker, -12.f, 73.f},
    {CrtButton::drives, CaseMaterial::drives, 84.f, 73.f},
    {CrtButton::full, CaseMaterial::full, 180.f, 73.f},
    {CrtButton::degauss, CaseMaterial::degauss, 276.f, 73.f},
    {CrtButton::reset, CaseMaterial::reset, 398.f, 71.f},
};

constexpr int materialOf(CrtButton button)
{
    for (auto& control: caseControls)
        if (control.button == button)
            return control.material;

    return -1;
}

// The keys' centre line, in case units.
inline constexpr float buttonRowY = 373.f;

struct CaseMesh
{
    std::vector<CaseVertex> vertices;
    std::vector<std::uint32_t> indices;
};

CaseMesh buildCaseMesh();
} // namespace PcShader
