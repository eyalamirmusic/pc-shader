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
#include <optional>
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

// What the guest CPU has done, read from the core's machine state (for the
// GPU core, at the words the kernels' own layout names: see
// Gpu/InterpreterKernels.h StateLayout). Counters are the low 32 bits.
struct GuestStatus
{
    std::uint64_t instructions = 0;
    std::uint32_t cycles = 0;
    bool halted = false;
    std::uint16_t cs = 0, ip = 0;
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

    // The translator phase the next packet carries (main.js: translator.phase
    // while the loop runs itself). Idle unless the core runs the translator.
    virtual TranslatorPhase translatorPhase() const { return TranslatorPhase::Idle; }

    // Called once per display refresh, so an asynchronous core can deliver
    // completed readbacks. Optional.
    virtual void poll() {}

    // Waits for every packet submitted so far and delivers its completion,
    // so a caller that wants the synchronous behaviour (--headless, tests)
    // gets it. Nothing to do for a synchronous core.
    virtual void waitIdle() {}

    // The guest CPU's counters, for diagnostics (--smoke, --headless). A
    // readback: it waits for the work already submitted. nullopt for a core
    // that runs no x86 code.
    virtual std::optional<GuestStatus> guestStatus() { return std::nullopt; }

    // nullptr for a core that draws the screen on the GPU (Gpu/GpuCore.h).
    virtual const Framebuffer* framebuffer() const { return nullptr; }
};
} // namespace PcShader
