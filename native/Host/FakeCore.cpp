#include "FakeCore.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace PcShader
{
FakeCore::FakeCore()
{
    screen.width = width;
    screen.height = height;
    screen.rgba.assign(std::size_t(width) * height * 4, 0);
    draw();
}

void FakeCore::loadBios(std::span<const std::uint8_t> rom)
{
    biosLoaded = rom.size() == biosBytes;
}

void FakeCore::writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes)
{
    if (disk.size() < diskBufBytes)
        disk.resize(diskBufBytes, 0);

    auto end = std::min<std::size_t>(diskBufBytes, std::size_t(byteOffset) + bytes.size());

    if (byteOffset < end)
        std::copy_n(bytes.begin(), end - byteOffset, disk.begin() + byteOffset);
}

std::vector<std::uint8_t> FakeCore::readDisk(std::uint32_t byteOffset, std::uint32_t bytes)
{
    auto out = std::vector<std::uint8_t>(bytes, 0);

    if (byteOffset < disk.size())
    {
        auto n = std::min<std::size_t>(bytes, disk.size() - byteOffset);
        std::copy_n(disk.begin() + byteOffset, n, out.begin());
    }

    return out;
}

void FakeCore::submit(const PacketRequest& request, PacketDone done)
{
    auto result = PacketResult {};
    result.pcm.assign(request.totalSamples, 0.f);

    for (auto& chunk: request.chunks)
        runChunk(chunk, result.pcm);

    ++packetCount;
    draw();

    if (request.measure)
    {
        auto& first = request.chunks.front();
        result.hasReport = true;
        result.report.request = 0;
        result.report.confirmed = 0;
        result.report.slots = jitSlots;
        // A fixed speed is echoed; auto mode settles where AUTO_START starts.
        result.report.clock = first.cyclesPerSample != 0 ? first.cyclesPerSample
                                                         : autoStartCyclesPerSample;
        result.report.samples = packetSamples;
    }

    if (!request.captureAudio)
        result.pcm.clear();

    if (deferred)
        heldCompletions.emplace_back(std::move(done), std::move(result));
    else
        done(std::move(result));
}

void FakeCore::poll()
{
    if (deferred)
        complete(std::min(heldCompletions.size(), pollLimit));
}

void FakeCore::complete(std::size_t count)
{
    // Taken off the queue before each call: a completion may submit again.
    for (std::size_t i = 0; i < count && !heldCompletions.empty(); ++i)
    {
        auto next = std::move(heldCompletions.front());
        heldCompletions.pop_front();
        next.first(std::move(next.second));
    }
}

void FakeCore::runChunk(const InputPacket& packet, std::vector<float>& pcm)
{
    if (packet.resetRequest)
    {
        mouseX = width / 2;
        mouseY = height / 2;
        beepLeft = 0;
        std::fill(std::begin(recentKeys), std::end(recentKeys), 0u);
    }

    floppyBytes = packet.floppyBytes;
    hddBytes = packet.hddBytes;
    bootDrive = packet.bootDrive;

    if (packet.isFirstDispatch)
    {
        for (std::uint32_t i = 0; i < packet.kbdCount && i < maxKeysPerPacket; ++i)
        {
            auto event = packet.keys[i];
            std::rotate(std::begin(recentKeys), std::begin(recentKeys) + 1, std::end(recentKeys));
            recentKeys[15] = event;

            if (event >= KeyEvents::firstPhysicalKey && !(event & KeyEvents::releaseBit))
            {
                frequency = 600.0 + 8.0 * (event & 255u);
                beepLeft = 2880; // 60 ms
            }
        }

        if (packet.mouseMode == 1)
        {
            mouseX = std::clamp(mouseX + packet.mouseDx, 0, width - 1);
            mouseY = std::clamp(mouseY + packet.mouseDy, 0, height - 1);
        }
        else if (packet.mouseHasMove)
        {
            mouseX = int(packet.mouseAbsX * (width - 1) / 65535u);
            mouseY = int(packet.mouseAbsY * (height - 1) / 65535u);
        }

        auto pressed = packet.mouseButtons & ~buttons;
        buttons = packet.mouseButtons;

        if (pressed)
        {
            frequency = pressed & 1u ? 440.0 : 330.0;
            beepLeft = 2880;
        }
    }

    auto begin = std::min<std::size_t>(packet.audioOffset, pcm.size());
    auto end = std::min<std::size_t>(begin + packet.dispatchSamples, pcm.size());

    for (auto i = begin; i < end; ++i)
    {
        if (beepLeft == 0)
            continue;

        --beepLeft;
        phase += frequency / sampleRate;
        phase -= std::floor(phase);
        // A softened square, like the PC speaker through its filter.
        pcm[i] = 0.2f * static_cast<float>(std::tanh(4.0 * std::sin(2.0 * std::numbers::pi * phase)));
    }
}

void FakeCore::draw()
{
    auto& px = screen.rgba;

    auto put = [&](int x, int y, std::uint8_t r, std::uint8_t g, std::uint8_t b)
    {
        if (x < 0 || y < 0 || x >= width || y >= height)
            return;

        auto* p = &px[(std::size_t(y) * width + x) * 4];
        p[0] = r;
        p[1] = g;
        p[2] = b;
        p[3] = 255;
    };

    auto rect = [&](int x0, int y0, int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b)
    {
        for (int y = y0; y < y0 + h; ++y)
            for (int x = x0; x < x0 + w; ++x)
                put(x, y, r, g, b);
    };

    // The 16 colours of the VGA text palette as bars.
    static constexpr std::uint8_t palette[16][3] = {
        {0, 0, 0}, {0, 0, 170}, {0, 170, 0}, {0, 170, 170}, {170, 0, 0}, {170, 0, 170},
        {170, 85, 0}, {170, 170, 170}, {85, 85, 85}, {85, 85, 255}, {85, 255, 85},
        {85, 255, 255}, {255, 85, 85}, {255, 85, 255}, {255, 255, 85}, {255, 255, 255},
    };

    rect(0, 0, width, height, 0, 0, 40);

    for (int i = 0; i < 16; ++i)
        rect(i * (width / 16), 0, width / 16, 160, palette[i][0], palette[i][1], palette[i][2]);

    // A band that moves one line a packet.
    auto band = int(packetCount % (height - 160)) + 160;
    rect(0, band, width, 2, 255, 255, 85);

    // Mounted disks: A: green, C: cyan, scaled to their buffers.
    rect(16, 180, int(600.0 * floppyBytes / floppyBufBytes), 12, 85, 255, 85);
    rect(16, 200, int(600.0 * hddBytes / hddBufBytes), 12, 85, 255, 255);
    rect(4, bootDrive == 0 ? 180 : 200, 8, 12, 255, 255, 255);

    // The last 16 key events: bright for a press, dim for a release.
    for (int i = 0; i < 16; ++i)
    {
        auto event = recentKeys[i];

        if (!event)
            continue;

        auto code = std::uint8_t(event * 37u);
        auto released = (event & KeyEvents::releaseBit) != 0;
        rect(16 + i * 38, 240, 32, 32, released ? 60 : 255, code, released ? 60 : 128);
    }

    // The mouse: a crosshair, red while a button is down.
    auto down = buttons != 0;

    for (int d = -8; d <= 8; ++d)
    {
        put(mouseX + d, mouseY, 255, down ? 40 : 255, down ? 40 : 255);
        put(mouseX, mouseY + d, 255, down ? 40 : 255, down ? 40 : 255);
    }

    ++screen.version;
}
} // namespace PcShader
