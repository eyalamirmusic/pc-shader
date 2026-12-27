#pragma once

// Brings the GPU core up without freezing the window. The kernel compile is
// long on a cold cache (the Split interpreter: ~24 s for the Metal pipeline;
// on D3D12 16-20 s of DXC and 83 s of driver compile in the pipeline state),
// so none of it runs on the main thread:
//   0. On Windows, a build that embedded every kernel's DXIL
//      (Kernels/KernelShaderSet.cpp) skips step 1: the blobs load with no
//      compiler, so only the driver's pipeline-state compile remains. The JIT
//      still needs DXC: one in the per-user cache is loaded, otherwise the
//      loading screen stays up while it downloads (DxcForJit.h).
//   1. On Windows, Dxc::enableFromOnlineResourceAsync: a DXC already in eacp's
//      per-user cache is used at once, otherwise it downloads (with progress)
//      and FXC stays in use only if that fails. FXC cannot build the full
//      interpreter in reasonable time, so the compile waits for DXC.
//   2. A ShaderWarmUp compiles the kernel libraries (addInterpreterKernels
//      and, when the JIT runs, addTranslatorKernels)
//      on its worker into the shared device's ShaderLibraryCache (the MSL,
//      SPIR-V or DXC compile; eacp keeps it in memory only, so D3D12 pays its
//      DXC compile on every launch).
//   3. Meanwhile a worker thread with a GPU::Device of its own builds the
//      pipelines too (a whole throwaway GpuCore set-up). The backend compile
//      happens when a pipeline is made, and the system's shader cache (Metal,
//      Mesa, the D3D12 driver's) then serves the main thread's identical
//      request: 7 ms on Metal, 15 ms on Asahi, ~0.4 s on D3D12.
//   4. On the main thread, GpuCore::prepare, which by now compiles nothing.
// Progress and completion arrive on the main thread.

#include "DxcForJit.h"

#include <Gpu/GpuCore.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace PcShader
{
class KernelLoader
{
public:
    struct Progress
    {
        std::string stage;
        float fraction = -1.f; // below 0: unknown
        std::string detail {};
        bool canSkip = false; // skip() ends this stage
    };

    KernelLoader();
    ~KernelLoader();

    // Called once: the core, or nullptr and why not.
    std::function<void(std::unique_ptr<GpuCore>, const std::string& error)> onDone =
        [](std::unique_ptr<GpuCore>, const std::string&) {};
    std::function<void(const Progress&)> onProgress = [](const Progress&) {};

    // Nobody is there to press the skip key (--smoke, --crt-snapshot).
    bool unattended = false;

    void start();
    void skip() { dxcForJit.skip(); }

private:
    void compile();
    void compiledOne();
    void finish();

    DxcForJit dxcForJit;

    struct Primer;
    std::shared_ptr<Primer> primer;
    std::unique_ptr<eacp::GPU::ShaderWarmUp> warmUp;
    int outstanding = 0;
    double startMs = 0, compileMs = 0;
};
} // namespace PcShader
