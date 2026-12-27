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
//
// PCSHADER_JIT_RECORDS (opt in; native only) runs the JIT translator's
// phases and its first passes, installing nothing (JIT step 2): packets carry
// Translator::phase(), and each delivered report's request becomes a job on
// a ring slot of its own, submitted right away as translator.js queues it
// (the profile clear, the META mode word, scan + generate, a copy of the op
// table and the records). Its slot is delivered in order with the packets,
// so the readback never stalls. Each generate pass logs a line to stderr;
// a value other than "1" is a directory that also gets the dumps, as
// jit.<packet>.bin (Translator.h translateDumpWords: the layout of
// test/capture_golden.mjs --records), <packet> counting delivered packets.
//
// PCSHADER_JIT (native only; on unless it is 0, or unset with
// PCSHADER_JIT_RECORDS or PCSHADER_TRANSLATED_EMPTY set) is the JIT itself
// (step 3). The interpreter runs instead where the translator's kernels do
// not build, on Windows without DXC, and for a translated kernel that does
// not compile; the web build never runs it. The same
// translator, and each pass's answer is installed as translator.js finish()
// installs it, the translated kernel built from the records
// (Kernels/JitFastExec.h). As on the web, the compile is asynchronous: a
// worker thread builds it while packets keep running on the current kernel
// (the translator's phase stays BUSY), and the next submit() or poll() after
// it finished swaps it in at a packet boundary, unless a newer request made
// it stale. setJitSynchronous(true) builds it instead when its generate pass
// is delivered, so it runs from the next packet on (replays). A pass whose
// WGSL text would exceed the web's 512 KiB buffer installs nothing, as on the
// web. Combines with PCSHADER_JIT_RECORDS (a directory for the dumps).
//
// PCSHADER_JIT_STATS (opt in; native only) logs what the JIT did and what
// packets cost under each kernel (JitStats.h), with the JIT on or off.

#include "../EmulatorCore.h"
#include "../JitProgram.h"
#include "../Translator.h"
#include "GpuBuffers.h"
#include "InterpreterKernels.h"
#include "JitStats.h"

#ifdef __EMSCRIPTEN__
#include "WebReadback.h"
#endif

#include <array>
#include <memory>
#include <optional>
#include <span>

namespace PcShader
{
// Whether PCSHADER_JIT asks for the JIT (see above), and whether a GpuCore
// prepared now would run it: on Windows, only with DXC enabled and loaded.
// The second loads an enabled DXC, so call it on the main thread.
bool jitRequested();
bool jitAvailable();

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

    TranslatorPhase translatorPhase() const override
    {
        return translator ? translator->phase() : TranslatorPhase::Idle;
    }

    // Whether PCSHADER_JIT_RECORDS or PCSHADER_JIT is on and the translator
    // kernels built.
    bool runsTranslator() const { return translator.has_value(); }

    // PCSHADER_JIT: build each translated kernel on this thread when its
    // generate pass is delivered, installing it before the next packet, as
    // the web's golden capture holds the next packet until the compile
    // installed (test/replay_native.mjs --mode jit needs it). Off: built on
    // a worker while packets keep running, swapped in at a packet boundary.
    void setJitSynchronous(bool synchronous) { jitSynchronous = synchronous; }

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
        // The packet's report goes to the translator (main.js: autoLoop and
        // no request handled since the packet was sent).
        bool translatorFeeds = false;
        std::uint64_t translatorEpoch = 0;
        // A translator job's slot (no packet): its generate pass, if any,
        // dumps into jitDump.
        std::optional<Translator::Job> jitJob;
        std::uint64_t jitPacket = 0;
        std::unique_ptr<eacp::GPU::Buffer> jitDump;
        // For `stats` only: the kernel the packet runs, its samples and its
        // guest clock (0: auto-paced, in its report).
        JitStats::Tag statsTag;
        std::uint32_t statsSamples = 0, statsClock = 0;
    };

    // Where in a slot's readback buffer the report and the PCM land.
    static constexpr std::int64_t readbackReport = 0;
    static constexpr std::int64_t readbackPcm = 32;

    Slot& freeSlot();
    void recordStaged(Slot& slot);
    void deliverOldest();
    bool oldestComplete() const;
    void submitTranslatorJob(const Translator::Job& job, std::uint64_t packet);
    void deliverTranslatorJob(Slot& slot);
    bool startJit(const Translator::Job& job,
                  std::span<const std::uint32_t> words,
                  std::span<const std::uint32_t> outWords,
                  std::uint64_t packet);
    void serviceJit();
    // `packetsWaited`: ring slots delivered since the build began, for `stats`.
    bool activateJit(const Translator::Job& job, std::uint32_t selected, bool built, std::uint64_t packetsWaited);

    eacp::GPU::Device& device;
    GpuBuffers gpuBuffers;
    std::unique_ptr<InterpreterKernels> kernels;

    std::array<Slot, ringSize> slots;
    int oldest = 0;
    int pendingCount = 0;

    std::optional<Translator> translator;
    std::string recordsDir;
    bool jitInstalls = false; // PCSHADER_JIT
    bool jitSynchronous = false;
    std::uint64_t packetsDelivered = 0;
    // Ring slots (packets and translator jobs) submitted and delivered.
    std::uint64_t slotsSubmitted = 0, slotsDelivered = 0;

    // The build a generate pass started (translator.js finish() awaiting its
    // pipeline): its job, table slot, packet and slotsDelivered then.
    struct PendingJit
    {
        Translator::Job job;
        std::uint32_t selected = 0;
        std::uint64_t packet = 0;
        std::uint64_t delivered = 0;
    };
    std::optional<PendingJit> pendingJit;

    std::unique_ptr<JitStats> stats; // PCSHADER_JIT_STATS, else null

    std::optional<RenderUniform> viewWritten;
};
} // namespace PcShader
