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
    void loadBios(std::span<const std::uint8_t>) override {}
    // The disks mounted meanwhile are kept, for Machine::setCore to hand to
    // the real core.
    void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) override;
    std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) override;
    void submit(const PacketRequest& request, PacketDone done) override;
    const Framebuffer* framebuffer() const override { return &screen; }

    // 0..1, or below 0 for work whose length is unknown (a moving band).
    void setProgress(float fraction);
    void setFailed();

private:
    void draw();

    float progress = -1.f;
    bool failed = false;
    std::uint64_t packets = 0;
    Framebuffer screen;
    std::vector<std::uint8_t> disk;
};
} // namespace PcShader
