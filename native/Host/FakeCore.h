#pragma once

// A CPU stand-in for the emulator, so the host's paths run end to end before
// the EDSL kernels exist. It does not run x86 code. Per packet it:
//   - reports what an idle guest's cold_finish would: no translator request,
//     the JIT slot count, the auto clock and 800-sample packets;
//   - synthesizes PCM: a short beep for each key press and mouse click in the
//     packet, silence otherwise, so input -> audio latency can be heard;
//   - draws a 640x400 test pattern: colour bars, a bar per mounted disk, the
//     last keys pressed, a crosshair that follows the mouse and a band that
//     moves with the packet count.

#include "EmulatorCore.h"

namespace PcShader
{
class FakeCore final : public EmulatorCore
{
public:
    static constexpr int width = 640;
    static constexpr int height = 400;

    FakeCore();

    std::string name() const override { return "FakeCore (CPU stand-in)"; }
    void loadBios(std::span<const std::uint8_t> rom) override;
    void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) override;
    std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) override;
    void submit(const PacketRequest& request, PacketDone done) override;
    const Framebuffer* framebuffer() const override { return &screen; }

    std::uint64_t packets() const { return packetCount; }

private:
    void runChunk(const InputPacket& packet, std::vector<float>& pcm);
    void draw();

    std::vector<std::uint8_t> disk;
    std::uint32_t floppyBytes = 0, hddBytes = 0, bootDrive = 0;
    bool biosLoaded = false;

    // Mouse, as the guest's driver would track it
    int mouseX = width / 2, mouseY = height / 2;
    std::uint32_t buttons = 0;

    // Beep synthesizer
    double phase = 0, frequency = 0;
    std::uint32_t beepLeft = 0;

    std::uint32_t recentKeys[16] {};
    std::uint64_t packetCount = 0;

    Framebuffer screen;
};
} // namespace PcShader
