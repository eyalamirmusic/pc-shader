#pragma once

// The emulator as the host drives it: one packet in, one report and its PCM
// out. Two implementations:
//   - FakeCore (FakeCore.h): a CPU stand-in, so the audio, pacing and input
//     paths run end to end before the EDSL kernels exist;
//   - GpuCore (Gpu/GpuCore.h): the real one, on the GPU buffer set and the
//     EDSL interpreter kernels (Gpu/InterpreterKernels.h).

#include "Layouts.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace PcShader
{
struct PacketResult
{
    // False when the readback failed: no report, and the PCM never arrives
    // (main.js's mapAsync catch).
    bool ok = true;
    // Only set when the packet asked to measure (single-dispatch packets).
    bool hasReport = false;
    Report report;
    // dispatchSamples of 48 kHz PCM across all chunks, when captured.
    std::vector<float> pcm;
};

using PacketDone = std::function<void(PacketResult&&)>;

struct PacketRequest
{
    // The packet's dispatch chunks (planChunks), each a complete packet: the
    // first carries the input and isFirstDispatch, later ones audioOffset.
    std::span<const InputPacket> chunks;
    std::uint32_t slots = PcShader::jitSlots;
    std::uint32_t totalSamples = packetSamples;
    bool captureAudio = true; // read back the PCM
    bool measure = true;      // read back the report (single-chunk packets)
};

// A CPU-side picture of the guest's screen, for cores that do not draw on the
// GPU themselves. RGBA8, row-major, top row first.
struct Framebuffer
{
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgba;
    std::uint64_t version = 0; // bumped on every change
};

class EmulatorCore
{
public:
    virtual ~EmulatorCore() = default;

    virtual std::string name() const = 0;

    // The 64 KB BIOS ROM at 0xF0000 (main.js writes it before the first packet).
    virtual void loadBios(std::span<const std::uint8_t> rom) = 0;

    // The unified disk buffer: A: at 0, C: at hddByteOffset (DiskImages.h).
    virtual void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) = 0;
    virtual std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) = 0;

    // Runs one packet. `request` (and the chunks it points at) is valid only
    // during the call: an asynchronous core copies what it keeps. `done` is called on the main thread, once, possibly
    // before submit returns (a synchronous core) or later (an asynchronous
    // GPU readback); packets complete in submission order.
    virtual void submit(const PacketRequest& request, PacketDone done) = 0;

    // Called once per display refresh, so an asynchronous core can deliver
    // completed readbacks. Optional.
    virtual void poll() {}

    // nullptr for a core that draws the screen on the GPU (Gpu/GpuCore.h).
    virtual const Framebuffer* framebuffer() const { return nullptr; }
};
} // namespace PcShader
