// makeInterpreterKernels(): the EDSL kernels behind the app's GPU core
// (Host/Gpu/InterpreterKernels.h).
//
// What runs today is the spike's subset, not main.js's pipeline set:
//   - encodePacket dispatches PcCpuKernel once (the pure interpreter loop of
//     pc_cpu.wgsl `main`) instead of cold_init / compile_page / fast_main /
//     cold_step / cold_finish; `slots` is ignored.
//   - encodeDisplay draws VGA text mode only (TextModeScreen), stretched over
//     the CRT scene's 640 x 480 vga target (opaque, so the tube shows all its
//     rows); the tube itself is the scene's (App/CrtScene.h).
//   - PcCpuKernel has no reset kernel and no input ingest, so the adapter
//     uploads the reset state from the host (PcReset.h) before the first
//     packet and on a reset request; keys, mouse and the RTC beyond reset are
//     not delivered yet.
//   - There is no speaker kernel: the PCM is silence, and the pacing report is
//     a fixed one written once (the kernel's own report lives in PcState).
//   - The kernel's PcState layout (PcLayout.h St::) is its own, not the web
//     version's, so Layouts.h StateWords do not apply to it.

#include <Gpu/InterpreterKernels.h>

#include "PcCpuKernel.h"
#include "PcReset.h"
#include "TextModeKernel.h"

#include <cstring>

namespace PcShader
{
namespace
{
// The cycles per sample the kernel runs at when the host leaves the clock to
// the GPU (auto pacing sends 0): main.js's cold_finish picks it from the
// packet timings; until that is ported, main.js's starting clock (80, 3.84 MHz
// emulated). The interpreter alone sustains about 100 on an M4 Max
// (Spike/RESULTS.md), so a faster fixed clock falls behind real time.
constexpr std::uint32_t fixedAutoClock = autoStartCyclesPerSample;

class EdslInterpreterKernels final : public InterpreterKernels
{
public:
    bool prepare(GpuBuffers& buffersToUse, std::string& error) override
    {
        buffers = &buffersToUse;
        auto& b = *buffers;

        cpu.st = b[BufferId::State];
        cpu.mem = b[BufferId::Mem];
        cpu.vram = b[BufferId::VgaVram];
        cpu.disk = b[BufferId::Disk];
        cpu.input = b[BufferId::Input];
        cpu.prepare();

        if (!cpu.isValid())
        {
            error = "PcCpuKernel did not build";
            return false;
        }

        screen.st = b[BufferId::State];
        screen.vram = b[BufferId::VgaVram];
        screen.setVertices(textModeQuad);

        // Silence, and a report that keeps the pacer on one-chunk 800-sample
        // packets at the fixed clock.
        auto silence = std::vector<std::uint8_t>(audioBufBytes, 0);
        b.upload(BufferId::Audio, 0, silence);

        auto report = Report {};
        report.request = 0;
        report.confirmed = 0;
        report.slots = jitSlots;
        report.clock = fixedAutoClock;
        report.samples = packetSamples;
        b.upload(BufferId::IndCompFin,
                 reportOffset,
                 {reinterpret_cast<const std::uint8_t*>(&report), sizeof(report)});
        return true;
    }

    void encodePacket(eacp::GPU::ComputePass& pass, std::uint32_t) override
    {
        // The packet the host just wrote. GpuCore waits for every packet
        // already, so this readback costs no extra pipelining.
        auto packet = InputPacket {};
        auto bytes = buffers->read(BufferId::Input, 0, sizeof(packet));
        std::memcpy(&packet, bytes.data(), sizeof(packet));

        if (!booted || packet.resetRequest != 0)
        {
            auto config = ResetConfig {};
            config.floppyBytes = packet.floppyBytes;
            config.hddBytes = packet.hddBytes;
            config.bootDrive = packet.bootDrive;
            if (packet.year != 0)
            {
                config.year = packet.year;
                config.month = packet.month;
                config.day = packet.day;
                config.weekday = packet.weekday;
                config.hour = packet.hour;
                config.minute = packet.minute;
                config.second = packet.second;
            }

            // A fresh buffer's contents are unspecified on some backends:
            // conventional memory and VRAM start at zero, as the spike's do.
            if (!booted)
            {
                auto zeros = std::vector<std::uint8_t>(vgaVramBytes, 0);
                buffers->upload(BufferId::VgaVram, 0, zeros);
                zeros.assign(0xA0000, 0);
                buffers->upload(BufferId::Mem, 0, zeros);
            }

            auto state = resetState(config);
            buffers->upload(BufferId::State,
                            0,
                            {reinterpret_cast<const std::uint8_t*>(state.data()),
                             state.size() * sizeof(std::uint32_t)});
            booted = true;
        }

        if (packet.cyclesPerSample == 0)
        {
            packet.cyclesPerSample = fixedAutoClock;
            buffers->writeInput(packet);
        }

        pass.dispatch(cpu, 1);
    }

    void setDisplayTarget(eacp::GPU::TextureFormat format, int sampleCount) override
    {
        if (prepared && format == preparedFormat && sampleCount == preparedSampleCount)
            return;

        auto descriptor = eacp::GPU::RenderPipelineDescriptor {};
        descriptor.colorFormat = eacp::GPU::pixelFormatFor(format);
        descriptor.sampleCount = sampleCount;
        screen.prepare(descriptor);

        prepared = true;
        preparedFormat = format;
        preparedSampleCount = sampleCount;
    }

    void encodeDisplay(eacp::GPU::RenderPass& pass) override
    {
        if (!prepared)
            setDisplayTarget(eacp::GPU::TextureFormat::RGBA8Unorm, 1);

        pass.draw(screen);
    }

private:
    GpuBuffers* buffers = nullptr;
    PcCpuKernel cpu;
    TextModeScreen screen;
    bool prepared = false;
    eacp::GPU::TextureFormat preparedFormat = eacp::GPU::TextureFormat::RGBA8Unorm;
    int preparedSampleCount = 1;
    bool booted = false;
};
} // namespace

std::unique_ptr<InterpreterKernels> makeInterpreterKernels()
{
    return std::make_unique<EdslInterpreterKernels>();
}
} // namespace PcShader
