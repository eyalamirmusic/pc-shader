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
// Natively the JIT is on by default and uses the translator below. With
// PCSHADER_JIT=0 (Gpu/GpuCore.h), and always on the web, the host sends phase
// Idle and ignores the report's translator requests, so the base fast path
// runs, as in the web's interpreter runs.
//
// PCSHADER_TRANSLATED_EMPTY=1 in the environment (which turns the JIT off
// unless PCSHADER_JIT asks for it) dispatches the translated
// fast_exec (FastExecVariant<true, false>, 128 lanes) with no blocks in place
// of the base fast_main: validate(), the hash tables and the fall-through
// into the interpreter body run on an empty op table (ram[TRACE_TABLE] = 0,
// from the zero-filled Mem buffer; nothing native writes it yet). It is
// compiled at runtime, never precompiled (no DXIL for it on Windows).
//
// prepareTranslator/encodeTranslate (PCSHADER_JIT_RECORDS, Gpu/GpuCore.h):
// translate.wgsl's scan and generate on their own buffers, as translator.js
// binds them (ram = Mem, code = Uops, out 512 KiB, masks 128 KiB, three
// cached op tables, the micro-op records). Also runtime-compiled only.
//
// buildJit/takeJitBuild/activateJit/uninstallJit (PCSHADER_JIT): the
// translated kernels built from the records (JitFastExec.h), compiled on a
// worker thread (JitCompiler.h; on this thread when synchronous, as replays
// ask), and one cached per table slot as translator.js keeps its pipelines.
// A replaced kernel is freed once the packets that may run it completed.

#include <Gpu/InterpreterKernels.h>
#include <JitProgram.h>
#include <Translator.h>

#include "JitCompiler.h"
#include "JitFastExec.h"
#include "Generated/FastExec.h"
#include "Generated/PcCpu.h"
#include "Generated/Translate.h"
#include "Generated/UopCompile.h"
#include "Generated/VgaRender.h"

#include <eacp/Core/Platform/Platform.h>
#include <eacp/GPU/Shader/PrecompiledShaders.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace PcShader
{
namespace
{
namespace Gen = Generated;
using ColdInit = Gen::PcCpu::PcCpuColdInit;
using ColdStep = Gen::PcCpu::PcCpuColdStep;
using ColdFinish = Gen::PcCpu::PcCpuColdFinish;
using Fast = Gen::FastExec::FastExec;
// The web JIT's translated kernel, COMPACT off; with no subclass recording
// blocks at TRANSLATED_BLOCKS it has none.
using FastTranslated = Gen::FastExec::FastExecVariant<true, false>;
using Compile = Gen::UopCompile::UopCompile;
using Scan = Gen::Translate::TranslateScan;
using Generate = Gen::Translate::TranslateGenerate;
static_assert(Gen::Translate::HEAT == heatWord && Gen::Translate::META == metaWord);
static_assert(Gen::Translate::MAX_OPS == translateMaxOps);
static_assert(Gen::Translate::R_WORDS == translateRecordWords);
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

// PCSHADER_TRANSLATED_EMPTY set to anything but "" or "0".
bool useTranslatedEmpty()
{
#if defined(_MSC_VER)
#pragma warning(suppress : 4996) // getenv
#endif
    const char* value = std::getenv("PCSHADER_TRANSLATED_EMPTY");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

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

        eacp::GPU::ComputeProgram* fastMain = &fast;

        if (useTranslatedEmpty())
        {
            auto& t = fastTranslated.emplace(FastTranslated::Entry::FastMain);
            t.st = b[BufferId::State];
            t.mem = b[BufferId::Mem];
            t.uops = b[BufferId::Uops];
            t.audio_out = b[BufferId::Audio];
            t.ind_cf = b[BufferId::IndCompFin];
            t.ind_cold = b[BufferId::IndCold];
            t.vga_vram = b[BufferId::VgaVram];
            fastMain = &t;
        }

        activeFast = fastMain;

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
                                    Named {fastMain, "fast_main"}})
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

    void setPassTimings(bool on) override { passTimings = on; }

    void encodePacket(eacp::GPU::CommandBuffer& commands,
                      const InputPacket&,
                      std::uint32_t slots) override
    {
        auto& b = *buffers;
        auto& indCompFin = b[BufferId::IndCompFin];
        auto pass = commands.beginCompute(passTimings ? "packet" : "");

        pass.dispatch(coldInit, 1);

        for (std::uint32_t s = 0; s < slots; ++s)
        {
            pass.dispatchIndirect(compile, indCompFin, indirectGuard, 0);
            pass.dispatchIndirect(*activeFast, b[BufferId::IndFast], indirectGuard, 0);

            // Compact kernels leave the rest of the time slice for the base shader.
            if (compactActive)
                pass.dispatchIndirect(fast, b[BufferId::IndFast], indirectGuard, 0);

            pass.dispatchIndirect(coldStep, b[BufferId::IndCold], indirectGuard, 0);
        }

        pass.dispatchIndirect(coldFinish, indCompFin, indirectGuard, finishArgsOffset);
    }

    bool prepareTranslator(std::string& error) override
    {
        auto& b = *buffers;
        auto& device = b.device();
        auto storage = [&](std::uint32_t bytes)
        { return std::make_unique<eacp::GPU::Buffer>(device.makeBuffer(bytes, eacp::GPU::BufferUsage::Storage)); };

        out = storage(translateOutBytes);
        masks = storage(translateMaskBytes);
        tables = storage(translateTableWords * 4);
        records = storage(translateRecordWords * 4);

        for (auto* buffer: {out.get(), masks.get(), tables.get(), records.get()})
        {
            if (!buffer->isValid())
            {
                error = "could not allocate the translator's buffers";
                return false;
            }
        }

        auto& s = scan.emplace();
        s.ram = b[BufferId::Mem];
        s.masks = *masks;

        auto& g = generate.emplace();
        g.ram = b[BufferId::Mem];
        g.code = b[BufferId::Uops];
        g.out_ = *out;
        g.masks = *masks;
        g.tables = *tables;
        g.records = *records;
        g.tablesLength = translateTableWords;
        g.out_Length = translateOutBytes / 4;

        for (auto* program: {static_cast<eacp::GPU::ComputeProgram*>(&s),
                             static_cast<eacp::GPU::ComputeProgram*>(&g)})
        {
            program->prepare();

            if (!program->isValid())
            {
                error = "the generated translate kernels did not build";
                return false;
            }
        }

        // translator.js creates these zeroed; the tables stay so (nothing is
        // installed), so find_pipeline never finds a cached slot.
        auto commands = eacp::GPU::CommandBuffer {device};

        for (auto* buffer: {out.get(), masks.get(), tables.get(), records.get()})
            commands.fill(*buffer);

        commands.commit();
        return true;
    }

    void encodeTranslate(eacp::GPU::CommandBuffer& commands, eacp::GPU::Buffer& dump) override
    {
        {
            auto pass = commands.beginCompute(passTimings ? "translate" : "");
            // Work items, not groups: translator.js's 320 groups of 64.
            pass.dispatch(*scan, 320 * 64);
            pass.dispatch(*generate, 1);
        }

        commands.copy(*out, dump, 0, 4, translateOutHeaderWords * 4);
        commands.copy(*records, dump, 0, 4 + translateOutHeaderWords * 4, translateRecordWords * 4);
        commands.copy(*out, dump, 0, std::int64_t {translateDumpWords} * 4, translateOutBytes);
    }

    bool buildJit(const JitProgram& program, std::uint64_t ticket, bool synchronous, std::string& error) override
    {
        if (!out || program.ops == 0)
        {
            error = "no new table to build";
            return false;
        }

        if (synchronous)
        {
            syncBuilds.push_back(JitCompiler::record(program, ticket));
            return true;
        }

        if (!compiler)
            compiler = std::make_unique<JitCompiler>(buffers->device());

        compiler->start(program, ticket);
        return true;
    }

    std::optional<JitBuild> takeJitBuild() override
    {
        if (syncBuilds.empty() && compiler)
            for (auto& built: compiler->take())
                syncBuilds.push_back(std::move(built));

        if (syncBuilds.empty())
            return std::nullopt;

        auto built = std::move(syncBuilds.front());
        syncBuilds.erase(syncBuilds.begin());

        auto result = JitBuild {};
        result.ticket = built.ticket;
        result.error = built.error;
        result.compact = built.program.compact;
        result.ops = built.program.ops;
        result.recordMs = built.recordMs;
        result.libraryMs = built.libraryMs;
        result.pipelineMs = built.pipelineMs;
        ready.reset();

        if (!built.kernel.program)
            return result;

        result.sourceBytes = built.kernel.program->source().source.size();

        // Bound and prepared here, on the main device: a worker's compile
        // left the library in its cache and the pipeline in the system's.
        auto started = std::chrono::steady_clock::now();
        built.kernel.bind(*buffers);
        built.kernel.program->prepare();
        auto prepareMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        result.prepareMs = prepareMs;

        if (!built.kernel.program->isValid())
        {
            result.error = "the translated kernel did not build";
            return result;
        }

        std::fprintf(stderr,
                     "jit: slot %u %s: %u ops; recorded in %.0f ms, worker library %.0f ms + pipeline %.0f ms, "
                     "prepared here in %.0f ms\n",
                     built.program.selected,
                     built.program.compact ? "compact" : "full",
                     built.program.ops,
                     built.recordMs,
                     built.libraryMs,
                     built.pipelineMs,
                     prepareMs);

        ready = std::move(built);
        result.ok = true;
        return result;
    }

    bool activateJit(std::uint32_t selected, bool built, std::uint64_t submitted, bool& compact,
                     std::string& error) override
    {
        if (!out || selected == 0 || selected > jitKernels.size())
        {
            error = "no table slot selected";
            return false;
        }

        auto index = selected - 1;
        auto& b = *buffers;

        if (built)
        {
            if (!ready || ready->program.selected != selected)
            {
                error = "no build ready for the slot";
                return false;
            }

            // A packet still in flight may run the kernel this replaces.
            if (jitKernels[index])
                retiredKernels.push_back({submitted, std::move(jitKernels[index])});

            jitKernels[index] = std::move(ready->kernel.program);
            jitCompact[index] = ready->program.compact;
            ready.reset();
        }
        else if (!jitKernels[index])
        {
            error = "the selected slot holds no kernel";
            return false;
        }

        // translator.js activate(): the pass's table into its slot and the
        // slot counter (out[2]), then the slot into ram[TRACE_TABLE].
        constexpr auto header = std::int64_t {translateOutHeaderWords} * 4;
        auto commands = eacp::GPU::CommandBuffer {b.device()};

        if (built)
        {
            commands.copy(*out, *tables, 0, index * header, header);
            commands.copy(*out, *tables, 8, header * std::int64_t(jitKernels.size()), 4);
        }

        commands.copy(*tables, b[BufferId::Mem], index * header, std::int64_t {metaWord + 16} * 4, header);
        commands.commit();

        activeFast = jitKernels[index].get();
        compactActive = jitCompact[index];
        compact = compactActive;
        return true;
    }

    void releaseJit(std::uint64_t completed) override
    {
        std::erase_if(retiredKernels, [completed](const Retired& r) { return r.lastUse <= completed; });
    }

    void uninstallJit() override
    {
        activeFast = &fast;
        compactActive = false;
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
    std::optional<FastTranslated> fastTranslated;
    eacp::GPU::ComputeProgram* activeFast = &fast;
    std::optional<Scan> scan;
    std::optional<Generate> generate;
    std::unique_ptr<eacp::GPU::Buffer> out, masks, tables, records;
    // translator.js pipelines[]: a translated kernel per cached table slot.
    std::array<std::unique_ptr<eacp::GPU::ComputeProgram>, 3> jitKernels;
    std::array<bool, 3> jitCompact {};
    // Replaced kernels, kept until the packets submitted before (lastUse of
    // them) have completed.
    struct Retired
    {
        std::uint64_t lastUse = 0;
        std::unique_ptr<eacp::GPU::ComputeProgram> kernel;
    };
    std::vector<Retired> retiredKernels;
    // Builds recorded synchronously or taken from the compiler, oldest
    // first, and the one prepared and waiting for activateJit.
    std::vector<JitCompiler::Built> syncBuilds;
    std::optional<JitCompiler::Built> ready;
    // Made on the first asynchronous build; its destructor waits for the
    // kernel in flight.
    std::unique_ptr<JitCompiler> compiler;
    bool compactActive = false;
    bool passTimings = false;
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

void addTranslatorKernels(eacp::GPU::ShaderWarmUp& warmUp)
{
    warmUp.addNamed<Scan>("translate_scan").addNamed<Generate>("translate_generate");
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
