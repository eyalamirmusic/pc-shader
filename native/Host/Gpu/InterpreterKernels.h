#pragma once

// Where the EDSL kernels plug into the host.
//
// native/Kernels/ (built on another branch) defines a `pcshader-kernels`
// target. When the root CMakeLists finds it, the app links it, defines
// PCSHADER_HAS_KERNELS=1 and runs GpuCore over what makeInterpreterKernels()
// returns; otherwise the app runs FakeCore and nothing here is called.
//
// The kernels mirror the web version's pipelines (main.js):
//   cold_init   pc_cpu.wgsl      bindings Bindings::coldInit
//   compile_page uop_compile.wgsl Bindings::compile
//   fast_main   fast_exec.wgsl   Bindings::fast   (+ speaker.wgsl)
//   cold_step   pc_cpu.wgsl      Bindings::coldStep
//   cold_finish pc_cpu.wgsl      Bindings::coldFinish
//   vs_main/fs_main vga_render.wgsl Bindings::render
// Bindings are by BufferId (Layouts.h); the WGSL @binding numbers are listed
// there for reference, and an EDSL kernel binds its own members to them in
// whatever slots its Uniform<...> members get.

#include "GpuBuffers.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace PcShader
{
struct JitProgram;

// Where, in the State buffer, the words the host reads sit, as word offsets.
// The kernels own the state's layout (the web's PcState: Generated/PcCpu.h
// Layout::PcState) and fill this in from it, so the host never hard-codes an
// offset.
struct StateLayout
{
    std::uint32_t cs = 0, ip = 0, halted = 0;
    std::uint32_t cyclesLo = 0;
    std::uint32_t instructionsLo = 0, instructionsHi = 0;
    // The 32 CRTC registers (vga_cr[0..31]), one a word.
    std::uint32_t vgaCrtc = 0;
    std::uint32_t words = 0; // words in use
};

class InterpreterKernels
{
public:
    virtual ~InterpreterKernels() = default;

    // Compiles (or loads precompiled) pipelines and binds them to `buffers`,
    // which outlive this object. False with `error` set on failure; the host
    // then falls back to FakeCore.
    virtual bool prepare(GpuBuffers& buffers, std::string& error) = 0;

    // The state words the host may read (see StateLayout).
    virtual StateLayout stateLayout() const = 0;

    // One dispatch chunk's work (main.js encodeJitComputePass), recorded onto
    // `commands`, which the caller commits; the kernels open their own passes
    // (and may record copies between them). The input buffer already holds
    // `packet`, which is also passed here so the host never has to read the
    // input buffer back. The web version records:
    //   cold_init x1,
    //   `slots` x { compile_page indirect(IndCompFin, 0),
    //               fast_main   indirect(IndFast, 0),
    //               cold_step   indirect(IndCold, 0) },
    //   cold_finish indirect(IndCompFin, finishArgsOffset).
    // On return the report sits at IndCompFin + reportOffset and the chunk's
    // PCM at Audio[audioOffset .. audioOffset + dispatchSamples).
    virtual void encodePacket(eacp::GPU::CommandBuffer& commands,
                              const InputPacket& packet,
                              std::uint32_t slots) = 0;

    // Whether encodePacket and encodeTranslate label their compute pass, so
    // CommandBuffer::timings() reports its GPU time (JitStats.h). Off unless
    // asked: an unlabelled pass takes no timestamps.
    virtual void setPassTimings(bool) {}

    // The format and sample count of the target encodeDisplay draws into
    // (the CRT scene's offscreen vga target: RGBA8, one sample), which the
    // display pipeline is built for. Called before the first frame.
    virtual void setDisplayTarget(eacp::GPU::TextureFormat, int) {}

    // The RenderUniform encodeDisplay draws with (also in the ViewUniform
    // buffer), for kernels that take it as plain uniforms.
    virtual void setView(const RenderUniform&) {}

    // vga_render: the guest's screen into the pass's target, from PcState and
    // VRAM, with the RenderUniform in the ViewUniform buffer.
    virtual void encodeDisplay(eacp::GPU::RenderPass& pass) = 0;

    // The JIT translator's first passes (translate.wgsl scan and generate,
    // translator.js finish()), for PCSHADER_JIT_RECORDS (GpuCore.h). Builds
    // them and their own buffers (out, masks, tables, records); false with
    // `error` when unavailable. Called after prepare().
    virtual bool prepareTranslator(std::string& error)
    {
        error = "these kernels have no translator";
        return false;
    }

    // Records scan (320 groups) and generate (1) onto `commands`, then copies
    // out[0 .. translateOutHeaderWords) and the records into `dump` from word
    // 1 on (Translator.h translateDumpWords), and the whole out buffer (its
    // token stream, translateOutBytes) after them, from word
    // translateDumpWords on. No pass may be open.
    virtual void encodeTranslate(eacp::GPU::CommandBuffer&, eacp::GPU::Buffer&) {}

    // PCSHADER_JIT (GpuCore.h), translator.js finish(): starts building the
    // translated kernel for a generate pass that built a new table
    // (program.ops != 0), named by `ticket`. Asynchronously, on a worker
    // thread, unless `synchronous`, which builds it now on this thread. The
    // result comes out of takeJitBuild(). False, with `error`, when nothing
    // was started.
    virtual bool buildJit(const JitProgram&, std::uint64_t /*ticket*/, bool /*synchronous*/, std::string& error)
    {
        error = "these kernels have no JIT";
        return false;
    }

    struct JitBuild
    {
        std::uint64_t ticket = 0;
        bool ok = false; // ready to activate: activateJit(.., true, ..)
        std::string error;
        // What was built and what it cost (JitStats.h).
        bool compact = false;
        std::uint32_t ops = 0;
        std::size_t sourceBytes = 0;
        double recordMs = 0, libraryMs = 0, pipelineMs = 0, prepareMs = 0;
    };

    // A finished build, prepared on the main device (fast once a worker
    // compiled it), and held for activateJit; the one held before is dropped.
    virtual std::optional<JitBuild> takeJitBuild() { return std::nullopt; }

    // translator.js activate(): installs the held build (`built`) into table
    // slot `selected` (1-based) or takes the kernel cached there, copies the
    // op table into its slot of the cached tables (when built) and into
    // ram[TRACE_TABLE], and dispatches it in place of the base fast_main from
    // the next packet on (a compact one followed by the base one). The
    // kernel it replaces in the slot is freed once releaseJit(n) has seen
    // `submitted` packets complete. The caller writes META+1..3. `compact`:
    // the installed kernel's kind. False, with `error`, when nothing was
    // installed.
    virtual bool activateJit(std::uint32_t /*selected*/, bool /*built*/, std::uint64_t /*submitted*/,
                             bool& /*compact*/, std::string& error)
    {
        error = "these kernels have no JIT";
        return false;
    }

    // `completed` packets (counted as activateJit's `submitted`) have
    // finished: the kernels replaced before them can go.
    virtual void releaseJit(std::uint64_t /*completed*/) {}

    // translator.js install() with no pipeline: the base fast_main again.
    virtual void uninstallJit() {}
};

// Defined by pcshader-kernels (native/Kernels/InterpreterKernels.cpp).
std::unique_ptr<InterpreterKernels> makeInterpreterKernels();

// Adds every compute program prepare() builds to `warmUp`, as the same
// sources prepare() will ask for, so their libraries compile on the warm-up's
// worker into the device's ShaderLibraryCache and prepare() finds them there
// (App/KernelLoader.h). Also defined by pcshader-kernels.
void addInterpreterKernels(eacp::GPU::ShaderWarmUp& warmUp);

// The same for the programs prepareTranslator() builds, when the JIT runs
// (jitAvailable(), GpuCore.h).
void addTranslatorKernels(eacp::GPU::ShaderWarmUp& warmUp);

// Whether every compute kernel prepare() builds has D3D12 blobs embedded
// (Kernels/KernelShaderSet.cpp, compiled at build time on Windows) for the
// exact source it will ask for, so loading them needs no shader compiler.
// Always false off Windows. Also defined by pcshader-kernels.
bool interpreterKernelsPrecompiled();
} // namespace PcShader
