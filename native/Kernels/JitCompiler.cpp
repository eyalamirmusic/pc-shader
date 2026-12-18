#include "JitCompiler.h"

#include <chrono>

namespace PcShader
{
namespace
{
using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point from)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

// The fields a build reports; the records stay with the request.
JitProgram headerOf(const JitProgram& program)
{
    auto header = JitProgram {};
    header.request = program.request;
    header.ops = program.ops;
    header.selected = program.selected;
    header.compact = program.compact;
    return header;
}
} // namespace

JitCompiler::JitCompiler(eacp::GPU::Device& targetToUse)
    : target(targetToUse)
{
    worker = std::thread([this] { run(); });
}

JitCompiler::~JitCompiler()
{
    {
        auto lock = std::lock_guard(mutex);
        stopping = true;
        queued.reset();
    }

    wake.notify_all();
    worker.join();
}

void JitCompiler::start(const JitProgram& program, std::uint64_t ticket)
{
    // warm() stamps what it compiles with the generation the cache followed
    // last, which only the device's owning thread may read.
    eacp::GPU::ShaderLibraryCache::of(target).followBackendGeneration(target);

    {
        auto lock = std::lock_guard(mutex);
        queued = Request {program, ticket};
    }

    wake.notify_one();
}

std::vector<JitCompiler::Built> JitCompiler::take()
{
    auto lock = std::lock_guard(mutex);
    auto done = std::move(finished);
    finished.clear();
    return done;
}

JitCompiler::Built JitCompiler::record(const JitProgram& program, std::uint64_t ticket)
{
    auto built = Built {};
    built.ticket = ticket;
    built.program = headerOf(program);

    auto started = Clock::now();
    built.kernel = recordJitFastExec(program, built.error);
    built.recordMs = msSince(started);
    return built;
}

void JitCompiler::run()
{
    // Made here, so this thread owns it (Device.h).
    auto device = eacp::GPU::Device {};

    while (true)
    {
        auto request = Request {};
        {
            auto lock = std::unique_lock(mutex);
            wake.wait(lock, [this] { return stopping || queued.has_value(); });

            if (stopping)
                return;

            request = std::move(*queued);
            queued.reset();
        }

        auto built = record(request.program, request.ticket);

        if (built.kernel.program)
        {
            const auto& source = built.kernel.program->source();
            auto started = Clock::now();
            auto warmed = eacp::GPU::ShaderLibraryCache::of(target).warm(target, source);
            built.libraryMs = msSince(started);

            if (!warmed.valid)
            {
                built.error = "the translated kernel's source did not compile";
                built.kernel = {};
            }
            else if (device.isValid())
            {
                started = Clock::now();
                auto library = device.makeShaderLibrary(source);

                if (library.isValid())
                {
                    auto pipeline = device.makeComputePipeline(library);
                    static_cast<void>(pipeline);
                }

                built.pipelineMs = msSince(started);
            }
        }

        auto lock = std::lock_guard(mutex);

        if (stopping)
            return;

        finished.push_back(std::move(built));
    }
}
} // namespace PcShader
