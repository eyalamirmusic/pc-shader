#pragma once

// PCSHADER_JIT_STATS=1 (opt in; native only): what the JIT did and what each
// packet cost, on stderr. Works with the JIT off too, as the baseline.
//
// One "jit-stats: t=<seconds>s <event>" line per translator request, table
// hit or miss, finished compile, dropped build, install and uninstall; one
// per stretch of packets that ran with the same kernel; and a summary when
// the core goes, over the whole run and over its last ten seconds.
//
// A packet is tagged with the kernel it was submitted with. Its time is the
// GPU's own (the timestamps around its compute pass) where the device has
// them; the time from submit to the completion being seen, which includes
// waiting behind earlier packets, is reported beside it as wall. The guest's
// instruction count is not read back, so packets are set against their clock
// budget instead (guest cycles per sample x samples), which the pacing report
// already carries: what the packet was given, not what it is known to have run.
//
// Only GpuCore uses this, on its own thread, and only when create() returned
// one: with the variable unset nothing here runs.

#include "../Translator.h"
#include "InterpreterKernels.h"

#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace PcShader
{
class JitStats
{
public:
    using Clock = std::chrono::steady_clock;

    enum class Kernel
    {
        None,
        Compact,
        Full,
    };

    // What a packet was submitted with.
    struct Tag
    {
        Kernel kernel = Kernel::None;
        std::uint32_t install = 0; // the install it ran under, 0 for None
        std::uint32_t phase = 0;   // the packet's TranslatorPhase
        double submitted = 0;      // seconds
    };

    // Null unless PCSHADER_JIT_STATS is set to anything but "" or "0".
    static std::unique_ptr<JitStats> create();

    // Prints the summary.
    ~JitStats();

    Tag tag(std::uint32_t phase) const;

    // A delivered packet. `gpuMs` is 0 without GPU timestamps, `budgetCycles`
    // 0 when unknown.
    void packet(const Tag& tag, double gpuMs, double budgetCycles);

    // The GPU time of a scan + generate pass.
    void translated(double gpuMs);

    void request(const Translator::Job& job, TranslatorPhase before, std::uint64_t packet);
    void hit(const Translator::Job& job, std::uint32_t slot);
    void miss(const Translator::Job& job, const JitProgram& program, std::uint32_t textBytes);
    void rejected(const Translator::Job& job, const std::string& why);

    void compiled(const InterpreterKernels::JitBuild& build);
    void superseded(std::uint64_t ticket, const char* when);

    void installed(const Translator::Job& job, bool compact, std::uint64_t packetsWaited, double activationMs);
    void uninstalled();

private:
    struct Sample
    {
        Tag tag;
        double done = 0;
        double wallMs = 0;
        double gpuMs = 0;
        double budgetCycles = 0;
    };

    struct Reason
    {
        int requests = 0, hits = 0, misses = 0, rejected = 0;
        int compiled = 0, superseded = 0, installs = 0;
        double compileMs = 0;
    };

    // A build that was started: what its generate pass described.
    struct Build
    {
        std::uint32_t request = 0;
        std::uint32_t blocks = 0, cases = 0;
        double started = 0;
    };

    // From `at` on, this kernel was installed.
    struct Change
    {
        double at = 0;
        Kernel kernel = Kernel::None;
        std::uint32_t install = 0;
    };

    JitStats();

    double now() const;
    void change(Kernel kernel, std::uint32_t install);
    void summary(double from, double to, const char* title) const;
    Reason& reason(std::uint32_t request);
    static std::string describe(const std::vector<const Sample*>& samples);

    Clock::time_point origin = Clock::now();
    std::array<Reason, 5> reasons;
    std::map<std::uint64_t, Build> builds;
    std::vector<Sample> samples;
    std::vector<Change> changes;
    std::uint32_t installs = 0;
    int uninstalls = 0;
    int translatePasses = 0;
    double translateMs = 0;
    double activationMs = 0, prepareMs = 0;
};
} // namespace PcShader
