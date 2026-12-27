#pragma once

// The core the app runs while the GPU core's kernels are still compiling
// (App/KernelLoader.h): it runs no x86 code, answers every packet at once
// with silence, and draws a progress bar into its framebuffer, which the CRT
// scene shows on the tube like any other screen. The Machine swaps the real
// core in when it is ready (Machine::setCore).

#include "EmulatorCore.h"

namespace PcShader
{
class LoadingCore final : public EmulatorCore
{
public:
    static constexpr int width = 640;
    static constexpr int height = 400;

    LoadingCore();

    std::string name() const override { return "LoadingCore (kernels compiling)"; }
    // Keeps the ROM's 8x8 font, which setText draws with.
    void loadBios(std::span<const std::uint8_t> rom) override;
    // The disks mounted meanwhile are kept, for Machine::setCore to hand to
    // the real core.
    void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) override;
    std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) override;
    void submit(const PacketRequest& request, PacketDone done) override;
    const Framebuffer* framebuffer() const override { return &screen; }

    // 0..1, or below 0 for work whose length is unknown (a moving band).
    void setProgress(float fraction);
    // One line above the bar and any number below it, centred, at most 40
    // ASCII characters each. Empty (the default) draws the bar alone.
    void setText(std::string above, std::vector<std::string> below);
    void setFailed();

private:
    void draw();
    void drawLine(const std::string& text, int y);

    std::vector<std::uint8_t> font;
    std::string textAbove;
    std::vector<std::string> textBelow;

    float progress = -1.f;
    bool failed = false;
    std::uint64_t packets = 0;
    Framebuffer screen;
    std::vector<std::uint8_t> disk;
};
} // namespace PcShader
