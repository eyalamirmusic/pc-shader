// makeInterpreterKernels(): the EDSL kernels behind the app's GPU core
// (Host/Gpu/InterpreterKernels.h).
//
// What runs today is the spike's subset, not main.js's pipeline set. Per
// dispatch chunk, encodePacket records:
//   - on a reset request, a copy of the power-on state (PcReset.h, uploaded
//     once by prepare) over the state buffer: pc_reset, done on the GPU so
//     the host never has to touch the state between packets;
//   - one compute pass of PcIngestKernel (pc_cpu.wgsl ingest_host_input:
//     RTC, disk geometry, boot drive, key events; first dispatch only) and
//     then PcCpuKernel (the pure interpreter loop of pc_cpu.wgsl `main`),
//     instead of cold_init / compile_page / fast_main / cold_step /
//     cold_finish. `slots` is ignored.
// The packet comes from the host (GpuCore passes it in), so nothing reads the
// input buffer back.
//
// Still missing:
//   - pace_packet / auto_clock run on the host (Host/AutoClock.h) from each
//     first-dispatch packet's pacing words: the clock goes into the packet
//     before upload and into the report, which the host writes;
//   - there is no speaker kernel: the PCM is silence;
//   - the mouse is not ingested (no UART, serial mouse or INT 33h yet);
//   - the mouse cursor: vga_render draws it from the INT 33h state, which the
//     hand-written kernels do not keep (it stays hidden).
// encodeDisplay draws the guest's screen with the generated vga_render
// (Generated/VgaRender.h), every VGA mode, as main.js does: drawn for the CRT
// scene (crtEffect 2) it fills the active rows of the 640 x 480 vga target and
// leaves rows / 510 in alpha, which the tube crops to. vga_render reads the
// web's PcState layout; VgaStateBridge.h copies the VGA registers into a
// buffer laid out that way after each packet.
// The state's word layout is PcLayout.h St::, reported to the host through
// stateLayout().

#include <AutoClock.h>
#include <Gpu/InterpreterKernels.h>

#include "PcCpuKernel.h"
#include "PcIngestKernel.h"
#include "PcReset.h"
#include "VgaStateBridge.h"

#include <cstddef>
#include <optional>

namespace PcShader
{
namespace
{
// The kernels' view of the packet must match the host's InputPacket.
static_assert(In::cyclesPerSample * 4 == offsetof(InputPacket, cyclesPerSample));
static_assert(In::dispatchSamples * 4 == offsetof(InputPacket, dispatchSamples));
static_assert(InWord::kbdCount * 4 == offsetof(InputPacket, kbdCount));
static_assert(InWord::keys * 4 == offsetof(InputPacket, keys));
static_assert(InWord::maxKeys == maxKeysPerPacket);
static_assert(InWord::year * 4 == offsetof(InputPacket, year));
static_assert(InWord::month * 4 == offsetof(InputPacket, month));
static_assert(InWord::day * 4 == offsetof(InputPacket, day));
static_assert(InWord::weekday * 4 == offsetof(InputPacket, weekday));
static_assert(InWord::isFirstDispatch * 4 == offsetof(InputPacket, isFirstDispatch));
static_assert(InWord::bootDrive * 4 == offsetof(InputPacket, bootDrive));
static_assert(InWord::floppyBytes * 4 == offsetof(InputPacket, floppyBytes));
static_assert(InWord::hddBytes * 4 == offsetof(InputPacket, hddBytes));
static_assert(InWord::hour * 4 == offsetof(InputPacket, hour));
static_assert(InWord::minute * 4 == offsetof(InputPacket, minute));
static_assert(InWord::second * 4 == offsetof(InputPacket, second));
static_assert(St::words * 4 <= stateBufBytes);
static_assert(St::reportWords == 5);

template <typename T>
std::span<const std::uint8_t> bytesOf(const T& value)
{
    return {reinterpret_cast<const std::uint8_t*>(&value), sizeof(value)};
}

class EdslInterpreterKernels final : public InterpreterKernels
{
public:
    bool prepare(GpuBuffers& buffersToUse, std::string& error) override
    {
        buffers = &buffersToUse;
        auto& b = *buffers;
        auto& device = b.device();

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

        // The power-on state, and the XT key table, uploaded once.
        auto reset = resetState(ResetConfig {});
        resetImage.emplace(device.makeBuffer(static_cast<std::int64_t>(stateBufBytes),
                                             eacp::GPU::BufferUsage::Storage));
        resetImage->update(reset.data(), static_cast<std::int64_t>(reset.size() * 4));

        auto& table = xtKeyTable();
        keyTable.emplace(device.makeBuffer(static_cast<std::int64_t>(table.size() * 4),
                                           eacp::GPU::BufferUsage::Storage));
        keyTable->update(table.data(), static_cast<std::int64_t>(table.size() * 4));

        ingest.st = b[BufferId::State];
        ingest.input = b[BufferId::Input];
        ingest.keyTable = *keyTable;
        ingest.prepare();

        if (!ingest.isValid())
        {
            error = "PcIngestKernel did not build";
            return false;
        }

        auto web = VgaStateBridge::initialWebState();
        vgaState.emplace(device.makeBuffer(VgaStateBridge::webStateBytes,
                                           eacp::GPU::BufferUsage::Storage));
        vgaState->update(web.data(), VgaStateBridge::webStateBytes);

        screen.st = *vgaState;
        screen.vga_vram = b[BufferId::VgaVram];
        setView(RenderUniform {static_cast<float>(textWidth), 480.f, 2u, 0u});

        // A fresh buffer's contents are unspecified on some backends:
        // conventional memory and VRAM start at zero, as the spike's do, and
        // the audio is silence.
        auto zeros = std::vector<std::uint8_t>(vgaVramBytes, 0);
        b.upload(BufferId::VgaVram, 0, zeros);
        zeros.assign(0xA0000, 0);
        b.upload(BufferId::Mem, 0, zeros);
        zeros.assign(audioBufBytes, 0);
        b.upload(BufferId::Audio, 0, zeros);

        writeReport(autoStartCyclesPerSample);
        return true;
    }

    StateLayout stateLayout() const override
    {
        auto layout = StateLayout {};
        layout.guestReport = St::report;
        layout.vgaCrtc = St::vgaCr;
        layout.words = St::words;
        return layout;
    }

    void beginPacket(InputPacket& packet) override
    {
        auto paced = packet.isFirstDispatch != 0
                     && packet.phase != static_cast<std::uint32_t>(TranslatorPhase::Manual);

        if (packet.cyclesPerSample != 0)
        {
            if (paced)
                writeReport(packet.cyclesPerSample);
            return;
        }

        // Auto pacing: cold_init's pace_packet, on the host for now.
        if (paced || clock.clock() == 0)
            writeReport(clock.next(packet));

        packet.cyclesPerSample = clock.clock();
    }

    void encodePacket(eacp::GPU::CommandBuffer& commands,
                      const InputPacket& packet,
                      std::uint32_t) override
    {
        if (packet.resetRequest != 0)
            commands.copy(*resetImage,
                          (*buffers)[BufferId::State],
                          0,
                          0,
                          static_cast<std::int64_t>(St::words * 4));

        {
            auto pass = commands.beginCompute();

            if (packet.isFirstDispatch != 0)
                pass.dispatch(ingest, 1);

            pass.dispatch(cpu, 1);
        }

        commands.copy((*buffers)[BufferId::State],
                      *vgaState,
                      VgaStateBridge::sourceOffset,
                      VgaStateBridge::destinationOffset,
                      VgaStateBridge::bytes);
    }

    void setView(const RenderUniform& view) override
    {
        screen.view_canvas_w = view.canvasW;
        screen.view_canvas_h = view.canvasH;
        screen.view_crt_effect = view.crtEffect;
        screen.view_pad0 = view.pad0;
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

        // A full-screen triangle from the vertex index, as main.js draws it.
        pass.setPipeline(screen.pipeline());
        pass.setUniforms(screen);
        screen.bindTextures(pass);
        screen.bindBuffers(pass);
        pass.draw(3);
    }

private:
    // The report cold_finish would leave: no translator request, one-chunk
    // 800-sample packets at `cyclesPerSample`. Written when the clock
    // changes; the host reads it back after each single-chunk packet.
    // Staged, so it lands in order with the packets in flight (GpuCore
    // copies it in at the start of the next one) instead of waiting for them.
    void writeReport(std::uint32_t cyclesPerSample)
    {
        if (cyclesPerSample == reportedClock)
            return;

        auto report = Report {};
        report.request = 0;
        report.confirmed = 0;
        report.slots = jitSlots;
        report.clock = cyclesPerSample;
        report.samples = packetSamples;
        buffers->stage(BufferId::IndCompFin, reportOffset, bytesOf(report));
        reportedClock = cyclesPerSample;
    }

    GpuBuffers* buffers = nullptr;
    PcCpuKernel cpu;
    PcIngestKernel ingest;
    Generated::VgaRender::VgaRender screen;
    std::optional<eacp::GPU::Buffer> resetImage, keyTable, vgaState;
    AutoClock clock;
    std::uint32_t reportedClock = 0;
    bool prepared = false;
    eacp::GPU::TextureFormat preparedFormat = eacp::GPU::TextureFormat::RGBA8Unorm;
    int preparedSampleCount = 1;
};
} // namespace

std::unique_ptr<InterpreterKernels> makeInterpreterKernels()
{
    return std::make_unique<EdslInterpreterKernels>();
}

void addInterpreterKernels(eacp::GPU::ShaderWarmUp& warmUp)
{
    // Constructed as prepare() constructs them, so the sources match.
    warmUp.addNamed<PcCpuKernel>("PcCpuKernel").addNamed<PcIngestKernel>("PcIngestKernel");
}
} // namespace PcShader
