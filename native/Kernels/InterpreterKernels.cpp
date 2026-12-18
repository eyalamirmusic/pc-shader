// makeInterpreterKernels(): the EDSL kernels behind the app's GPU core
// (Host/Gpu/InterpreterKernels.h).
//
// The kernels are the wgsl2edsl translations of the web version's shaders
// (Generated/: pc_cpu + speaker, uop_compile, fast_exec, vga_render), run
// exactly as main.js runs them, on the web's buffer set and PcState layout.
// Per dispatch chunk, encodePacket records main.js encodeJitComputePass, one
// serial compute pass:
//   cold_init     x1         (pc_reset on a reset request, ingest_host_input on
//                             the first dispatch, pace_packet / auto_clock
//                             unless the phase is 5, the packet's fs_* words,
//                             then routes the first slot)
//   `slots` x { compile_page indirect(IndCompFin, 0)
//               fast_main    indirect(IndFast, 0)    (the base fast path)
//               cold_step    indirect(IndCold, 0) }
//   cold_finish   indirect(IndCompFin, 12)
// The speaker is part of pc_cpu and fast_exec (speaker.wgsl is appended to
// both, as main.js does): the PCM lands in Audio at the chunk's audioOffset,
// and the 20-byte report (pace_packet's clock, slots, packet size) in
// IndCompFin at reportOffset. The host only uploads the packet.
//
// Not yet ported: the JIT (translate.wgsl and the translated fast_exec
// kernels). The host sends phase Idle and ignores the report's translator
// requests, so the base fast path runs, as in the web's interpreter runs.

#include <Gpu/InterpreterKernels.h>

#include "Generated/FastExec.h"
#include "Generated/PcCpu.h"
#include "Generated/UopCompile.h"
#include "Generated/VgaRender.h"

#include <eacp/Core/Platform/Platform.h>
#include <eacp/GPU/Shader/PrecompiledShaders.h>

#include <cstddef>

namespace PcShader
{
namespace
{
namespace Gen = Generated;
using ColdInit = Gen::PcCpu::PcCpuColdInit;
using ColdStep = Gen::PcCpu::PcCpuColdStep;
using ColdFinish = Gen::PcCpu::PcCpuColdFinish;
using Fast = Gen::FastExec::FastExec;
using Compile = Gen::UopCompile::UopCompile;
using State = Gen::PcCpu::Layout::PcState;
using Input = Gen::PcCpu::Layout::InputFrame;
using CompFin = Gen::PcCpu::Layout::CompFinArgs;

// The kernels' view of the packet and the report must match the host's.
static_assert(Input::words * 4 == sizeof(InputPacket));
static_assert(Input::keys * 4 == offsetof(InputPacket, keys));
static_assert(Input::mouse_dx * 4 == offsetof(InputPacket, mouseDx));
static_assert(Input::mouse_has_move * 4 == offsetof(InputPacket, mouseHasMove));
static_assert(Input::year * 4 == offsetof(InputPacket, year));
static_assert(Input::cycles_per_sample * 4 == offsetof(InputPacket, cyclesPerSample));
static_assert(Input::dispatch_samples * 4 == offsetof(InputPacket, dispatchSamples));
static_assert(Input::audio_offset * 4 == offsetof(InputPacket, audioOffset));
static_assert(Input::is_first_dispatch * 4 == offsetof(InputPacket, isFirstDispatch));
static_assert(Input::reset_request * 4 == offsetof(InputPacket, resetRequest));
static_assert(Input::boot_drive * 4 == offsetof(InputPacket, bootDrive));
static_assert(Input::hour * 4 == offsetof(InputPacket, hour));
static_assert(Input::phase * 4 == offsetof(InputPacket, phase));
static_assert(Input::backlog_ms * 4 == offsetof(InputPacket, backlogMs));
static_assert(Input::reset_speed * 4 == offsetof(InputPacket, resetSpeed));
static_assert(CompFin::words * 4 == sizeof(CompFinArgs));
static_assert(CompFin::request * 4 == reportOffset);
static_assert(CompFin::fin_x * 4 == finishArgsOffset);
static_assert(State::words * 4 <= stateBufBytes);
// vga_render, fast_exec and uop_compile read the same PcState as pc_cpu
// writes (theirs are prefixes of it).
static_assert(Gen::VgaRender::Layout::PcState::vga_cr == State::vga_cr);
static_assert(Gen::FastExec::Layout::PcState::fs_state == State::fs_state);
static_assert(Gen::UopCompile::Layout::PcStateHeader::fs_state == State::fs_state);

// What an indirect dispatch's bounds guard compares the thread index with:
// the grid is decided on the GPU, so this is a capacity that never cuts it.
constexpr int indirectGuard = 1 << 24;

class GeneratedInterpreterKernels final : public InterpreterKernels
{
public:
    bool prepare(GpuBuffers& buffersToUse, std::string& error) override
    {
        buffers = &buffersToUse;
        auto& b = *buffers;

        // Each pc_cpu entry point is its own kernel binding only the buffers
        // it uses (as WebGPU's auto layout does), which keeps every one
        // within the eight storage buffers D3D12 has.
        coldInit.st = b[BufferId::State];
        coldInit.mem = b[BufferId::Mem];
        coldInit.vga_vram = b[BufferId::VgaVram];
        coldInit.inp = b[BufferId::Input];
        coldInit.ind_cf = b[BufferId::IndCompFin];
        coldInit.ind_fast = b[BufferId::IndFast];
        coldInit.ind_cold = b[BufferId::IndCold];

        coldStep.st = b[BufferId::State];
        coldStep.mem = b[BufferId::Mem];
        coldStep.vga_vram = b[BufferId::VgaVram];
        coldStep.disk = b[BufferId::Disk];
        coldStep.audio_out = b[BufferId::Audio];
        coldStep.ind_cf = b[BufferId::IndCompFin];
        coldStep.ind_fast = b[BufferId::IndFast];

        coldFinish.st = b[BufferId::State];
        coldFinish.mem = b[BufferId::Mem];
        coldFinish.vga_vram = b[BufferId::VgaVram];
        coldFinish.disk = b[BufferId::Disk];
        coldFinish.audio_out = b[BufferId::Audio];

        compile.mem = b[BufferId::Mem];
        compile.uops = b[BufferId::Uops];
        compile.st = b[BufferId::State];
        compile.ind_fast = b[BufferId::IndFast];
        compile.ind_cold = b[BufferId::IndCold];

        fast.st = b[BufferId::State];
        fast.mem = b[BufferId::Mem];
        fast.uops = b[BufferId::Uops];
        fast.audio_out = b[BufferId::Audio];
        fast.ind_cf = b[BufferId::IndCompFin];
        fast.ind_cold = b[BufferId::IndCold];
        fast.vga_vram = b[BufferId::VgaVram];

        screen.st = b[BufferId::State];
        screen.vga_vram = b[BufferId::VgaVram];
        setView(RenderUniform {640.f, 480.f, 2u, 0u});

        struct Named
        {
            eacp::GPU::ComputeProgram* program;
            const char* name;
        };

        for (auto [program, name]: {Named {&coldInit, "cold_init"},
                                    Named {&coldStep, "cold_step"},
                                    Named {&coldFinish, "cold_finish"},
                                    Named {&compile, "compile_page"},
                                    Named {&fast, "fast_main"}})
        {
            program->prepare();

            if (!program->isValid())
            {
                error = std::string("the generated ") + name + " kernel did not build";
                return false;
            }
        }

        // WebGPU creates every buffer zeroed and the kernels rely on it (the
        // state before pc_reset, the translation table, the uop cache).
        auto commands = eacp::GPU::CommandBuffer {b.device()};

        for (std::size_t i = 0; i < bufferCount; ++i)
            commands.fill(b[static_cast<BufferId>(i)]);

        commands.commit();
        return true;
    }

    StateLayout stateLayout() const override
    {
        auto layout = StateLayout {};
        layout.cs = State::sregs + 1;
        layout.ip = State::ip;
        layout.halted = State::halted;
        layout.cyclesLo = State::cycles_lo;
        layout.instructionsLo = State::inst_count_lo;
        layout.instructionsHi = State::inst_count_hi;
        layout.vgaCrtc = State::vga_cr;
        layout.words = State::words;
        return layout;
    }

    void encodePacket(eacp::GPU::CommandBuffer& commands,
                      const InputPacket&,
                      std::uint32_t slots) override
    {
        auto& b = *buffers;
        auto& indCompFin = b[BufferId::IndCompFin];
        auto pass = commands.beginCompute();

        pass.dispatch(coldInit, 1);

        for (std::uint32_t s = 0; s < slots; ++s)
        {
            pass.dispatchIndirect(compile, indCompFin, indirectGuard, 0);
            pass.dispatchIndirect(fast, b[BufferId::IndFast], indirectGuard, 0);
            pass.dispatchIndirect(coldStep, b[BufferId::IndCold], indirectGuard, 0);
        }

        pass.dispatchIndirect(coldFinish, indCompFin, indirectGuard, finishArgsOffset);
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

    // vga_render, as main.js draws it: a full-screen triangle from the
    // vertex index, reading PcState and VRAM directly.
    void encodeDisplay(eacp::GPU::RenderPass& pass) override
    {
        if (!prepared)
            setDisplayTarget(eacp::GPU::TextureFormat::RGBA8Unorm, 1);

        pass.setPipeline(screen.pipeline());
        pass.setUniforms(screen);
        screen.bindTextures(pass);
        screen.bindBuffers(pass);
        pass.draw(3);
    }

private:
    GpuBuffers* buffers = nullptr;
    ColdInit coldInit;
    ColdStep coldStep;
    ColdFinish coldFinish;
    Compile compile {Compile::Entry::CompilePage};
    Fast fast {Fast::Entry::FastMain};
    Gen::VgaRender::VgaRender screen;
    bool prepared = false;
    eacp::GPU::TextureFormat preparedFormat = eacp::GPU::TextureFormat::RGBA8Unorm;
    int preparedSampleCount = 1;
};
} // namespace

std::unique_ptr<InterpreterKernels> makeInterpreterKernels()
{
    return std::make_unique<GeneratedInterpreterKernels>();
}

void addInterpreterKernels(eacp::GPU::ShaderWarmUp& warmUp)
{
    // Constructed as prepare() constructs them, so the sources match.
    warmUp.addNamed<ColdInit>("cold_init")
        .addNamed<ColdStep>("cold_step")
        .addNamed<ColdFinish>("cold_finish")
        .addNamed<Compile>("compile_page", Compile::Entry::CompilePage)
        .addNamed<Fast>("fast_main", Fast::Entry::FastMain);
}

bool interpreterKernelsPrecompiled()
{
    if (!eacp::Platform::isWindows() || eacp::GPU::Precompiled::embeddedCount() == 0)
        return false;

    // Constructed as prepare() constructs them, so the keys match.
    return eacp::GPU::Precompiled::hasD3D12Blobs(ColdInit {}.source())
           && eacp::GPU::Precompiled::hasD3D12Blobs(ColdStep {}.source())
           && eacp::GPU::Precompiled::hasD3D12Blobs(ColdFinish {}.source())
           && eacp::GPU::Precompiled::hasD3D12Blobs(
               Compile {Compile::Entry::CompilePage}.source())
           && eacp::GPU::Precompiled::hasD3D12Blobs(Fast {Fast::Entry::FastMain}.source());
}
} // namespace PcShader
