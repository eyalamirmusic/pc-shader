#pragma once

// The emulator on the GPU: the buffer set (GpuBuffers.h) driven by the EDSL
// kernels (InterpreterKernels.h).
//
// Packets are submitted without waiting, as main.js does with its staging
// buffers. Each packet is one command buffer from a small ring of slots; a
// slot owns:
//   - upload space: the packet's staged writes (GpuBuffers::stage - the
//     input packet of every chunk, and the report the kernels compute on the
//     host) are written into it and copied into place by the command buffer
//     itself, just before the chunk they belong to, so a host write neither
//     waits for nor races a packet still in flight;
//   - a readback buffer: the last commands recorded copy the report and the
//     PCM into it, so a later packet overwriting them cannot change what this
//     one delivers.
// poll() delivers finished packets in submission order (asked with
// CommandBuffer::isComplete, read with CommandBuffer::read, which waits for
// that buffer alone). A submit that finds every slot busy waits for the
// oldest and delivers it first. waitIdle() is the synchronous path.
//
// On the web nothing can wait (WebReadback.h): a packet is complete once its
// readback copy is mapped, and one delivered before that (a full ring,
// waitIdle) is delivered without its report and PCM.

#include "../EmulatorCore.h"
#include "GpuBuffers.h"
#include "InterpreterKernels.h"

#ifdef __EMSCRIPTEN__
#include "WebReadback.h"
#endif

#include <array>
#include <memory>
#include <optional>

namespace PcShader
{
class GpuCore final : public EmulatorCore
{
public:
    // Slots in the ring: above the Pacer's in-flight cap (3), so a submit
    // only waits when completions go undelivered (poll() not called).
    static constexpr int ringSize = 4;

    GpuCore(std::unique_ptr<InterpreterKernels> kernels, eacp::GPU::Device& device);
    ~GpuCore() override;

    // Prepares the kernels; false (and `error`) when they cannot run.
    bool prepare(std::string& error);

    std::string name() const override { return "GpuCore (EDSL kernels)"; }
    void loadBios(std::span<const std::uint8_t> rom) override;
    void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) override;
    std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) override;
    void submit(const PacketRequest& request, PacketDone done) override;
    void poll() override;
    void waitIdle() override;
    std::optional<GuestStatus> guestStatus() override;

    // Packets submitted whose completion has not been delivered yet.
    int pending() const { return pendingCount; }

    // The guest's text-mode screen as plain text (25 rows, trailing blanks
    // trimmed), read back from VRAM at the CRTC's start address: for
    // headless runs and tests. Waits for the work already submitted.
    std::string textScreen();

    // The render uniform; set before the frame's pass opens. The kernels get
    // it every frame; the ViewUniform buffer only when it changed, since that
    // write waits for the newest packet on Metal (Buffer::update), which
    // would hold the frame behind the GPU.
    void setView(const RenderUniform& view);

    // The format and sample count of the target drawScreen draws into.
    void setDisplayTarget(eacp::GPU::TextureFormat format, int sampleCount)
    {
        kernels->setDisplayTarget(format, sampleCount);
    }

    // Draws the guest's screen (vga_render) into an open render pass.
    void drawScreen(eacp::GPU::RenderPass& pass) { kernels->encodeDisplay(pass); }

    GpuBuffers& buffers() { return gpuBuffers; }
    eacp::GPU::Device& gpuDevice() { return device; }
    StateLayout stateLayout() const { return kernels->stateLayout(); }

private:
    struct Slot
    {
        std::optional<eacp::GPU::CommandBuffer> commands;
        std::vector<std::unique_ptr<eacp::GPU::Buffer>> uploads;
        std::unique_ptr<eacp::GPU::Buffer> readback;
#ifdef __EMSCRIPTEN__
        // The web reads `readback` through a map it does not wait for.
        std::unique_ptr<WebReadback> webReadback;
#endif
        std::size_t uploadIndex = 0;
        std::int64_t uploadOffset = 0;
        PacketDone done;
        bool hasReport = false;
        std::uint32_t pcmFloats = 0;
    };

    // Where in a slot's readback buffer the report and the PCM land.
    static constexpr std::int64_t readbackReport = 0;
    static constexpr std::int64_t readbackPcm = 32;

    Slot& freeSlot();
    void recordStaged(Slot& slot);
    void deliverOldest();
    bool oldestComplete() const;

    eacp::GPU::Device& device;
    GpuBuffers gpuBuffers;
    std::unique_ptr<InterpreterKernels> kernels;

    std::array<Slot, ringSize> slots;
    int oldest = 0;
    int pendingCount = 0;

    std::optional<RenderUniform> viewWritten;
};
} // namespace PcShader
