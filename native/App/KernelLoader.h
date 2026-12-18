#pragma once

// Brings the GPU core up without freezing the window. The kernel compile is
// long on a cold cache (the Split interpreter: ~24 s for the Metal pipeline,
// 74-102 s through DXC on D3D12), so nothing of it runs on the main thread
// until the result is cached:
//   1. On Windows, Dxc::enableFromOnlineResourceAsync: a DXC already in eacp's
//      per-user cache is used at once, otherwise it downloads (with progress)
//      and FXC stays in use only if that fails. FXC cannot build the full
//      interpreter in reasonable time, so the compile waits for DXC.
//   2. A ShaderWarmUp compiles the kernel libraries (addInterpreterKernels)
//      on its worker into the shared device's ShaderLibraryCache. On D3D12
//      that is the DXC compile, the long part.
//   3. Off Windows, a worker thread with a GPU::Device of its own also builds
//      the pipelines (a whole throwaway GpuCore set-up): on Metal the backend
//      compile happens when a pipeline is made, and the system's shader cache
//      then serves the main thread's identical request in milliseconds.
//   4. On the main thread, GpuCore::prepare, which by now compiles nothing.
// Progress and completion arrive on the main thread.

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
    };

    KernelLoader();
    ~KernelLoader();

    // Called once: the core, or nullptr and why not.
    std::function<void(std::unique_ptr<GpuCore>, const std::string& error)> onDone =
        [](std::unique_ptr<GpuCore>, const std::string&) {};
    std::function<void(const Progress&)> onProgress = [](const Progress&) {};

    void start();

private:
    void compile();
    void compiledOne();
    void finish();

    struct Primer;
    std::shared_ptr<Primer> primer;
    std::unique_ptr<eacp::GPU::ShaderWarmUp> warmUp;
    int outstanding = 0;
    double startMs = 0, compileMs = 0;
};
} // namespace PcShader
