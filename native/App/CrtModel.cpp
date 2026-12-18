#include "CrtModel.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <numbers>

namespace PcShader
{
namespace
{
// One rounded-rectangle section of a profile (monitor-model.js's array form).
struct Section
{
    double w, h, radius, z;
    double ao = 1, bend = 0, offset = 0;
};

// Built in doubles, as the JavaScript is, then narrowed once at the end.
struct Builder
{
    std::vector<double> v; // 8 per vertex
    std::vector<std::uint32_t> indices;

    // Sweep a profile through rounded rectangular sections, from back to front.
    void profile(int material, double cx, double cy, const std::vector<Section>& sections, int steps = 8)
    {
        auto sides = steps == 8 ? 16 : 1;
        auto count = 4 * (steps + sides);

        for (std::size_t k = 0; k < sections.size(); ++k)
        {
            auto& s = sections[k];
            auto base = static_cast<std::uint32_t>(v.size() / 8);

            for (int i = 0; i < count; ++i)
            {
                auto corner = i / (steps + sides);
                auto j = i % (steps + sides);
                auto a = (corner + std::min(double(j) / steps, 1.0)) * std::numbers::pi / 2;
                auto f = 1 - 2.0 * std::max(0, j - steps) / sides;
                const double xs[] = {f, -1, -f, 1};
                const double ys[] = {1, f, -1, -f};
                auto x = xs[corner] * (s.w / 2 - s.radius) + s.radius * std::cos(a);
                auto y = ys[corner] * (s.h / 2 - s.radius) + s.radius * std::sin(a);
                auto bx = x / 450, by = y / 340;

                for (double value: {cx + x, cy + y + s.offset, s.z - s.bend * (bx * bx + by * by), 0.0, 0.0,
                                    0.0, s.ao, double(material)})
                    v.push_back(value);

                if (k == 0)
                    continue;

                auto b = base + i;
                auto c = base + (i + 1) % count;
                auto n = static_cast<std::uint32_t>(count);

                for (auto index: {b - n, c - n, b, b, c - n, c})
                    indices.push_back(index);
            }
        }
    }

    void block(int mat, double x, double y, double z, double w, double h, double depth, double r,
               double bevel = 1, double ao = 1)
    {
        auto edge = std::vector<Section> {{w, h, r, z - depth, ao}};

        for (int i = 0; i <= 4; ++i)
        {
            auto a = std::numbers::pi * i / 8;
            auto d = bevel * (1 - std::cos(a));
            edge.push_back({w - 2 * d, h - 2 * d, std::max(.05, r - d), z - bevel * (1 - std::sin(a)), ao});
        }

        edge.push_back({0, 0, 0, z, ao});
        profile(mat, x, y, edge);
    }
};
} // namespace

CaseMesh buildCaseMesh()
{
    using namespace CaseMaterial;

    auto m = Builder {};

    // Rear shell, ventilation banks and the seam between the two moldings.
    m.profile(plastic, 0, 0,
              {{580, 590, 40, -805, .48},
               {610, 620, 45, -792, .65},
               {861, 778, 48, -320, .88},
               {973, 840, 42, -245, .95},
               {986, 852, 37, -225},
               {997, 862, 31, -108},
               {994, 860, 30, -104, .55},
               {990, 856, 29, -103, .25},
               {990, 856, 29, -99, .25},
               {996, 862, 29, -98, .72},
               {1000, 866, 28, -94},
               {1000, 866, 28, -21},
               {999, 865, 28, -15},
               {995, 861, 26, -9},
               {988, 854, 23, -4},
               {980, 846, 21, -1},
               {970, 836, 18, 0}});

    for (int i = 0; i < 10; ++i)
    {
        auto t = i / 9.0;
        auto z = -125.0 - 10 * i;
        m.profile(recess, 0, 0, {{1001 - 11 * t, 866 - 10 * t, 32, z - 3, .5}, {1001 - 11 * t, 866 - 10 * t, 32, z, .7}});
    }

    // Front fascia and deep, curved tube reveal.
    m.profile(plastic, 0, 0, {{970, 836, 18, 0}, {930, 718, 61, 0, 1, 0, -35}});
    m.profile(plastic, 0, -35,
              {{930, 718, 61, 0},
               {925, 713, 59, 0},
               {921, 709, 58, -.6},
               {918, 706, 57, -2},
               {904, 692, 54, -15, .91, 3},
               {894, 682, 51, -19, .7, 7},
               {891, 679, 50, -20, .52, 9}},
              8);
    m.profile(trim, 0, -35,
              {{891, 679, 50, -20, .57, 9},
               {886, 674, 49, -23, .76, 10},
               {883, 671, 49, -26, .55, 11},
               {880, 668, 48, -29, .38, 12},
               {878, 666, 47, -55, .2, 12}});

    // Pedestal, pivot and foot.
    m.block(trim, 0, 435, -145, 535, 76, 325, 32, 7, .41);
    m.block(plastic, 0, 463, -111, 579, 29, 414, 12, 6, .42);
    m.block(trim, 0, 480, -91, 628, 26, 464, 10, 4, .31);
    m.block(plastic, 0, 482, -76, 655, 27, 498, 11, 5, .72);
    m.block(trim, 0, 498, -81, 641, 9, 489, 4, 1, .31);

    m.block(trim, -377, -409, 1, 149, 28, 3, 4, 1);
    m.block(badge, -377, -409, 2.7, 145, 25, 2, 3, .8);
    m.block(trim, 439, -409, 1, 28, 13, 2, 6, 1);
    m.block(led, 439, -409, 3, 22, 7, 2, 3, 1);
    m.block(trim, 0, 326, 1, 976, 2.3, 2, 1, .5, .44);

    for (double x = -447; x <= -270; x += 9.5)
    {
        m.profile(plastic, x, 375, {{7, 60, 3, 0}, {5, 58, 2, 1, .68}, {4, 57, 1, 1.5, .31}}, 3);
        m.block(recess, x, 375, 1.6, 4, 57, 2, 1, .5);
    }

    for (auto& control: caseControls)
    {
        double x = control.x, w = control.width;
        m.block(trim, x, buttonRowY, 1, w + 8, 47, 2, 6, 1);
        m.block(recess, x, buttonRowY, 2, w + 5, 44, 2, 5, 1);
        m.block(control.material, x, buttonRowY, buttonHeight, w, 38, buttonHeight, 4, 2.5);
    }

    // Area-weighted vertex normals keep the stamped bevels continuous.
    auto& v = m.v;

    for (std::size_t i = 0; i < m.indices.size(); i += 3)
    {
        auto a = m.indices[i] * 8, b = m.indices[i + 1] * 8, c = m.indices[i + 2] * 8;
        auto ax = v[b] - v[a], ay = v[b + 1] - v[a + 1], az = v[b + 2] - v[a + 2];
        auto bx = v[c] - v[a], by = v[c + 1] - v[a + 1], bz = v[c + 2] - v[a + 2];

        for (auto j: {a, b, c})
        {
            v[j + 3] += ay * bz - az * by;
            v[j + 4] += az * bx - ax * bz;
            v[j + 5] += ax * by - ay * bx;
        }
    }

    auto mesh = CaseMesh {};
    mesh.vertices.resize(v.size() / 8);

    for (std::size_t i = 0; i < mesh.vertices.size(); ++i)
    {
        auto* src = &v[i * 8];
        auto& dst = mesh.vertices[i];
        dst = {{float(src[0]), float(src[1]), float(src[2])},
               {float(src[3]), float(src[4]), float(src[5])},
               float(src[6]),
               float(src[7])};
    }

    mesh.indices = std::move(m.indices);
    return mesh;
}
} // namespace PcShader
