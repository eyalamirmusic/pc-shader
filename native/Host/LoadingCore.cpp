#include "LoadingCore.h"

#include <algorithm>

namespace PcShader
{
namespace
{
constexpr int barX = 120, barY = 190, barW = 400, barH = 20;

void fill(Framebuffer& fb, int x0, int y0, int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b)
{
    for (auto y = std::max(0, y0); y < std::min(fb.height, y0 + h); ++y)
        for (auto x = std::max(0, x0); x < std::min(fb.width, x0 + w); ++x)
        {
            auto* p = &fb.rgba[static_cast<std::size_t>((y * fb.width + x) * 4)];
            p[0] = r;
            p[1] = g;
            p[2] = b;
            p[3] = 255;
        }
}
} // namespace

LoadingCore::LoadingCore()
{
    screen.width = width;
    screen.height = height;
    screen.rgba.assign(static_cast<std::size_t>(width * height * 4), 0);
    draw();
}

void LoadingCore::writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes)
{
    auto end = std::min<std::size_t>(diskBufBytes, std::size_t(byteOffset) + bytes.size());

    if (byteOffset >= end)
        return;

    if (disk.size() < end)
        disk.resize(end, 0);

    std::copy_n(bytes.begin(), end - byteOffset, disk.begin() + byteOffset);
}

std::vector<std::uint8_t> LoadingCore::readDisk(std::uint32_t byteOffset, std::uint32_t bytes)
{
    auto out = std::vector<std::uint8_t>(bytes, 0);

    if (byteOffset < disk.size())
    {
        auto n = std::min<std::size_t>(bytes, disk.size() - byteOffset);
        std::copy_n(disk.begin() + byteOffset, n, out.begin());
    }

    return out;
}

void LoadingCore::submit(const PacketRequest& request, PacketDone done)
{
    auto result = PacketResult {};

    if (request.captureAudio)
        result.pcm.assign(request.totalSamples, 0.f);

    // The band moves with the packets, so a long compile still shows life.
    ++packets;

    if (progress < 0.f && !failed)
        draw();

    done(std::move(result));
}

void LoadingCore::setProgress(float fraction)
{
    progress = std::min(fraction, 1.f);
    draw();
}

void LoadingCore::setFailed()
{
    failed = true;
    draw();
}

void LoadingCore::draw()
{
    fill(screen, 0, 0, width, height, 0, 0, 0);

    // An outline, then the fill: grey while working, red when it failed.
    fill(screen, barX - 2, barY - 2, barW + 4, barH + 4, 170, 170, 170);
    fill(screen, barX, barY, barW, barH, 0, 0, 0);

    if (failed)
        fill(screen, barX, barY, barW, barH, 170, 0, 0);
    else if (progress >= 0.f)
        fill(screen, barX, barY, static_cast<int>(barW * progress), barH, 170, 170, 170);
    else
    {
        constexpr int band = barW / 5;
        auto at = static_cast<int>((packets * 4) % (barW + band)) - band;
        fill(screen, barX + std::max(0, at), barY, std::min(band + std::min(0, at), barW - std::max(0, at)),
             barH, 170, 170, 170);
    }

    ++screen.version;
}
} // namespace PcShader
