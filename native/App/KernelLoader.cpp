#include "KernelLoader.h"

#include <eacp/Core/Platform/Platform.h>
#include <eacp/Core/Threads/EventLoop.h>
#include <eacp/GPU/Dxc/DxcResource.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace PcShader
{
using namespace eacp;

namespace
{
double nowMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
} // namespace

// Shared with the detached priming thread, so a loader destroyed mid-compile
// (the app quitting) is never called back.
struct KernelLoader::Primer
{
    std::atomic<bool> cancelled {false};
    std::function<void()> finished = [] {};
};

KernelLoader::KernelLoader() = default;

KernelLoader::~KernelLoader()
{
    if (primer)
        primer->cancelled = true;
}

void KernelLoader::start()
{
    startMs = nowMs();

    if (!Platform::isWindows())
    {
        compile();
        return;
    }

    // The build embedded DXIL for every kernel (Kernels/KernelShaderSet.cpp):
    // they load with no compiler, and only the JIT needs DXC.
    if (interpreterKernelsPrecompiled())
    {
        std::printf("pc-shader: kernels precompiled (DXIL), DXC not needed for them (%.1f s)\n",
                    (nowMs() - startMs) / 1000.0);
        std::fflush(stdout);

        if (!jitRequested())
        {
            compile();
            return;
        }

        dxcForJit.onProgress = [this](const DxcForJit::Progress& progress)
        { onProgress({progress.stage, progress.fraction, progress.detail, true}); };
        dxcForJit.onDone = [this] { compile(); };
        dxcForJit.start(unattended);
        return;
    }

    onProgress({"Loading the DirectX shader compiler", -1.f});
    auto source = DxcSource::fromEnvironment();

    GPU::Dxc::enableFromOnlineResourceAsync(
        [this](const OnlineResource::Progress& progress)
        { onProgress({"Downloading the DirectX shader compiler", progress.fraction}); },
        [this](const GPU::Dxc::Status& status)
        {
            std::printf("pc-shader: DXC %s %s%s%s (%.1f s)\n",
                        std::string(GPU::Dxc::stateName(status.state)).c_str(),
                        status.version.c_str(),
                        status.error.empty() ? "" : " - ",
                        status.error.c_str(),
                        (nowMs() - startMs) / 1000.0);
            std::fflush(stdout);
            compile();
        },
        source.info,
        source.directory);
}

void KernelLoader::compile()
{
    compileMs = nowMs();
    onProgress({"Compiling the emulator's GPU kernels", -1.f});

    // The web has one GPU device, the page's, usable on the page's thread
    // only: no warm-up worker and no priming Device. GpuCore::prepare makes
    // the pipelines there, on a later turn so the loading screen shows first;
    // the browser compiles them without blocking the page.
    if (Platform::isWeb())
    {
        primer = std::make_shared<Primer>();
        primer->finished = [this] { finish(); };

        Threads::callAsync(
            [state = primer]
            {
                if (!state->cancelled)
                    state->finished();
            });
        return;
    }

    auto jit = jitAvailable();
    warmUp = std::make_unique<GPU::ShaderWarmUp>();
    addInterpreterKernels(*warmUp);

    if (jit)
        addTranslatorKernels(*warmUp);

    ++outstanding;
    warmUp->start().then([this](const GPU::ShaderWarmUp::Result& result)
                         {
                             for (auto& failure: result.failures)
                                 std::fprintf(stderr, "pc-shader: %s did not compile\n",
                                              failure.name.c_str());
                             compiledOne();
                         });

    primer = std::make_shared<Primer>();
    primer->finished = [this] { compiledOne(); };
    ++outstanding;

    std::thread(
        [state = primer, jit]
        {
            {
                auto device = GPU::Device {};
                auto buffers = GpuBuffers {device};
                auto kernels = makeInterpreterKernels();
                auto error = std::string {};

                if (buffers.isValid() && kernels->prepare(buffers, error) && jit)
                    kernels->prepareTranslator(error);
            }

            Threads::callAsync(
                [state]
                {
                    if (!state->cancelled)
                        state->finished();
                });
        })
        .detach();
}

void KernelLoader::compiledOne()
{
    if (--outstanding == 0)
        finish();
}

void KernelLoader::finish()
{
    auto prepareMs = nowMs();
    auto core = std::make_unique<GpuCore>(makeInterpreterKernels(), GPU::Device::shared());
    auto error = std::string {};
    auto ok = core->prepare(error);

    std::printf("pc-shader: kernels %s in %.1f s (waiting %.1f s, compiling %.1f s, prepare %.0f ms)\n",
                ok ? "ready" : "FAILED",
                (nowMs() - startMs) / 1000.0,
                (compileMs - startMs) / 1000.0,
                (prepareMs - compileMs) / 1000.0,
                nowMs() - prepareMs);
    std::fflush(stdout);

    onDone(ok ? std::move(core) : nullptr, error);
}
} // namespace PcShader
