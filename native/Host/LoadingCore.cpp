#include "LoadingCore.h"

#include <algorithm>

namespace PcShader
{
namespace
{
constexpr int barX = 120, barY = 190, barW = 400, barH = 20;

// The IBM PC's 8x8 glyphs for characters 0-127, at F000:FA6E in every BIOS.
constexpr std::size_t fontOffset = 0xFA6E, fontBytes = 128 * 8;
constexpr int textScale = 2, glyphSize = 8 * textScale, lineHeight = 28;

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

void LoadingCore::loadBios(std::span<const std::uint8_t> rom)
{
    if (rom.size() < fontOffset + fontBytes)
        return;

    auto glyphs = rom.subspan(fontOffset, fontBytes);
    font.assign(glyphs.begin(), glyphs.end());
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

void LoadingCore::setText(std::string above, std::vector<std::string> below)
{
    if (above == textAbove && below == textBelow)
        return;

    textAbove = std::move(above);
    textBelow = std::move(below);
    draw();
}

void LoadingCore::setFailed()
{
    failed = true;
    draw();
}

void LoadingCore::drawLine(const std::string& text, int y)
{
    if (font.empty())
        return;

    auto left = (width - static_cast<int>(text.size()) * glyphSize) / 2;

    for (std::size_t i = 0; i < text.size(); ++i)
    {
        auto* glyph = &font[static_cast<std::size_t>(text[i] & 0x7F) * 8];

        for (auto row = 0; row < 8; ++row)
            for (auto column = 0; column < 8; ++column)
                if (glyph[row] & (0x80 >> column))
                    fill(screen,
                         left + static_cast<int>(i) * glyphSize + column * textScale,
                         y + row * textScale,
                         textScale,
                         textScale,
                         170,
                         170,
                         170);
    }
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

    drawLine(textAbove, barY - lineHeight);

    for (std::size_t i = 0; i < textBelow.size(); ++i)
        drawLine(textBelow[i], barY + barH + 12 + static_cast<int>(i) * lineHeight);

    ++screen.version;
}
} // namespace PcShader
