#pragma once

// The native JIT's compile off the main thread (translator.js finish()'s
// createComputePipelineAsync, and the precompile worker it uses on Apple).
//
// A worker thread with a GPU::Device of its own, as App/KernelLoader.h
// primes the interpreter's kernels, takes each requested JitProgram and:
//   1. records its translated kernel (JitFastExec.h; no device needed);
//   2. compiles the source into the main device's ShaderLibraryCache
//      (ShaderLibraryCache::warm, which any thread may call), so the main
//      thread's prepare() finds the library;
//   3. builds the pipeline on its own device and drops it, so the backend's
//      own compile (Metal's, Mesa's, the D3D12 driver's) lands in the system
//      shader cache and the main thread's identical request is served from
//      there.
// The recorded kernel then goes back to the main thread (take()), which binds
// and prepares it; on a warm cache that costs milliseconds rather than the
// seconds the compile takes.
//
// Only the newest request matters (the translator's epoch drops the others,
// as translator.js `version !== epoch`), so a request still queued when a
// newer one arrives is dropped unbuilt. Destroying the compiler waits for the
// kernel in flight.

#include "JitFastExec.h"

#include <JitProgram.h>

#include <eacp/GPU/GPU.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace PcShader
{
class JitCompiler
{
public:
    struct Built
    {
        std::uint64_t ticket = 0;
        JitProgram program; // without its records' vectors (only the header fields)
        JitKernel kernel; // no program on failure
        std::string error;
        double recordMs = 0, libraryMs = 0, pipelineMs = 0;
    };

    // `target`: the device the main thread prepares the kernels on.
    explicit JitCompiler(eacp::GPU::Device& target);
    ~JitCompiler();

    JitCompiler(const JitCompiler&) = delete;
    JitCompiler& operator=(const JitCompiler&) = delete;

    // On the main thread.
    void start(const JitProgram& program, std::uint64_t ticket);

    // The builds finished since the last call, oldest first. Main thread.
    std::vector<Built> take();

    // Records `program`'s kernel on this thread, compiling nothing.
    static Built record(const JitProgram& program, std::uint64_t ticket);

private:
    struct Request
    {
        JitProgram program;
        std::uint64_t ticket = 0;
    };

    void run();

    eacp::GPU::Device& target;
    std::mutex mutex;
    std::condition_variable wake;
    std::optional<Request> queued;
    std::vector<Built> finished;
    bool stopping = false;
    std::thread worker;
};
} // namespace PcShader
