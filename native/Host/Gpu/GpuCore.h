#pragma once

// The emulator on the GPU: the buffer set (GpuBuffers.h) driven by the EDSL
// kernels (InterpreterKernels.h), one command buffer per dispatch chunk.
//
// For now every packet is committed and read back synchronously (commit(),
// then Buffer::read). main.js keeps up to 32 staging buffers in flight and
// delivers readbacks in order; the asynchronous version (commitAsync, a ring
// of staging buffers, completion through poll()) replaces this once the
// kernels run and the cost of the wait can be measured (plan.md Phase 1).

#include "../EmulatorCore.h"
#include "GpuBuffers.h"
#include "InterpreterKernels.h"

#include <memory>

namespace PcShader
{
class GpuCore final : public EmulatorCore
{
public:
    GpuCore(std::unique_ptr<InterpreterKernels> kernels, eacp::GPU::Device& device);

    // Prepares the kernels; false (and `error`) when they cannot run.
    bool prepare(std::string& error);

    std::string name() const override { return "GpuCore (EDSL kernels)"; }
    void loadBios(std::span<const std::uint8_t> rom) override;
    void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) override;
    std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) override;
    void submit(const PacketRequest& request, PacketDone done) override;
    std::optional<GuestStatus> guestStatus() override;

    // The guest's text-mode screen as plain text (25 rows, trailing blanks
    // trimmed), read back from VRAM at the CRTC's start address: for
    // headless runs and tests. Waits for the work already submitted.
    std::string textScreen();

    // The render uniform; written before the frame's pass opens.
    void setView(const RenderUniform& view)
    {
        gpuBuffers.writeViewUniform(view);
        kernels->setView(view);
    }

    // The format and sample count of the target drawScreen draws into.
    void setDisplayTarget(eacp::GPU::TextureFormat format, int sampleCount)
    {
        kernels->setDisplayTarget(format, sampleCount);
    }

    // Draws the guest's screen (vga_render) into an open render pass.
    void drawScreen(eacp::GPU::RenderPass& pass) { kernels->encodeDisplay(pass); }

    GpuBuffers& buffers() { return gpuBuffers; }

private:
    eacp::GPU::Device& device;
    GpuBuffers gpuBuffers;
    std::unique_ptr<InterpreterKernels> kernels;
};
} // namespace PcShader
