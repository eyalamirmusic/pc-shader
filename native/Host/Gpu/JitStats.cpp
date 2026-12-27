#include "JitStats.h"

#include "../JitProgram.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>

namespace PcShader
{
namespace
{
constexpr double tailSeconds = 10.0;

const char* requestName(std::uint32_t request)
{
    constexpr const char* names[] = {"NONE", "START", "EARLY", "FULL", "REBUILD"};
    return request < std::size(names) ? names[request] : "?";
}

const char* phaseName(std::uint32_t phase)
{
    constexpr const char* names[] = {"idle", "profile", "busy", "full", "compact", "manual"};
    return phase < std::size(names) ? names[phase] : "?";
}

const char* kernelName(JitStats::Kernel kernel)
{
    switch (kernel)
    {
        case JitStats::Kernel::Compact: return "compact";
        case JitStats::Kernel::Full: return "full";
        default: return "none";
    }
}

unsigned long long number(std::uint64_t value)
{
    return value;
}

// Nearest rank; `values` need not be sorted.
double percentile(std::vector<double> values, double fraction)
{
    if (values.empty())
        return 0;

    auto rank = static_cast<std::size_t>(fraction * static_cast<double>(values.size() - 1) + 0.5);
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(rank), values.end());
    return values[rank];
}
} // namespace

std::unique_ptr<JitStats> JitStats::create()
{
#ifdef __EMSCRIPTEN__
    return nullptr;
#else
#if defined(_MSC_VER)
#pragma warning(suppress : 4996) // getenv
#endif
    const char* value = std::getenv("PCSHADER_JIT_STATS");

    if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0)
        return nullptr;

    return std::unique_ptr<JitStats>(new JitStats);
#endif
}

JitStats::JitStats()
{
    changes.push_back({});
}

JitStats::~JitStats()
{
    auto end = now();
    change(Kernel::None, 0);

    std::fprintf(stderr, "jit-stats: summary at t=%.3fs\n", end);

    for (std::uint32_t i = 1; i < reasons.size(); ++i)
    {
        auto& r = reasons[i];
        std::fprintf(stderr,
                     "jit-stats:   %-7s requests %d, hits %d, misses %d, rejected %d, compiled %d, "
                     "superseded %d, installs %d, compile %.0f ms\n",
                     requestName(i), r.requests, r.hits, r.misses, r.rejected, r.compiled,
                     r.superseded, r.installs, r.compileMs);
    }

    std::fprintf(stderr,
                 "jit-stats:   installs %u, uninstalls %d; on the main thread: prepare %.0f ms, activation %.0f ms; "
                 "translate passes %d, GPU %.1f ms\n",
                 installs, uninstalls, prepareMs, activationMs, translatePasses, translateMs);

    summary(0, end, "whole run");
    summary(std::max(0.0, end - tailSeconds), end, "last 10 s");
}

double JitStats::now() const
{
    return std::chrono::duration<double>(Clock::now() - origin).count();
}

JitStats::Reason& JitStats::reason(std::uint32_t request)
{
    return reasons[request < reasons.size() ? request : 0];
}

JitStats::Tag JitStats::tag(std::uint32_t phase) const
{
    return {changes.back().kernel, changes.back().install, phase, now()};
}

void JitStats::packet(const Tag& tag, double gpuMs, double budgetCycles)
{
    auto done = now();
    samples.push_back({tag, done, (done - tag.submitted) * 1000.0, gpuMs, budgetCycles});
}

void JitStats::translated(double gpuMs)
{
    ++translatePasses;
    translateMs += gpuMs;
}

void JitStats::request(const Translator::Job& job, TranslatorPhase before, std::uint64_t packet)
{
    ++reason(job.request).requests;
    std::fprintf(stderr, "jit-stats: t=%.3fs request %llu %s at packet %llu, from phase %s\n",
                 now(), number(job.epoch), requestName(job.request), number(packet),
                 phaseName(static_cast<std::uint32_t>(before)));
}

void JitStats::hit(const Translator::Job& job, std::uint32_t slot)
{
    ++reason(job.request).hits;
    std::fprintf(stderr, "jit-stats: t=%.3fs hit: request %llu %s reuses slot %u\n",
                 now(), number(job.epoch), requestName(job.request), slot);
}

void JitStats::miss(const Translator::Job& job, const JitProgram& program, std::uint32_t textBytes)
{
    ++reason(job.request).misses;
    auto build = Build {};
    build.request = job.request;
    build.blocks = static_cast<std::uint32_t>(program.blocks.size());
    build.cases = static_cast<std::uint32_t>(program.cases.size());
    build.started = now();
    builds[job.epoch] = build;
    std::fprintf(stderr,
                 "jit-stats: t=%.3fs miss: request %llu %s compiles slot %u %s, %u ops %u blocks %u cases, "
                 "%u bytes as WGSL\n",
                 build.started, number(job.epoch), requestName(job.request), program.selected,
                 program.compact ? "compact" : "full", program.ops, build.blocks, build.cases, textBytes);
}

void JitStats::rejected(const Translator::Job& job, const std::string& why)
{
    ++reason(job.request).rejected;
    std::fprintf(stderr, "jit-stats: t=%.3fs rejected: request %llu %s (%s)\n",
                 now(), number(job.epoch), requestName(job.request), why.c_str());
}

void JitStats::compiled(const InterpreterKernels::JitBuild& build)
{
    auto known = builds[build.ticket];
    auto total = build.recordMs + build.libraryMs + build.pipelineMs + build.prepareMs;
    auto& r = reason(known.request);
    ++r.compiled;
    r.compileMs += total;
    prepareMs += build.prepareMs;
    std::fprintf(stderr,
                 "jit-stats: t=%.3fs compiled: request %llu %s %s %s, %u ops %u blocks %u cases, %zu source bytes; "
                 "record %.0f + library %.0f + pipeline %.0f + prepare %.0f = %.0f ms, %.0f ms after the miss\n",
                 now(), number(build.ticket), requestName(known.request), build.compact ? "compact" : "full",
                 build.ok ? "ok" : "FAILED", build.ops, known.blocks, known.cases, build.sourceBytes,
                 build.recordMs, build.libraryMs, build.pipelineMs, build.prepareMs, total,
                 (now() - known.started) * 1000.0);
}

void JitStats::superseded(std::uint64_t ticket, const char* when)
{
    auto known = builds[ticket];
    ++reason(known.request).superseded;
    std::fprintf(stderr, "jit-stats: t=%.3fs superseded: request %llu %s, %s\n",
                 now(), number(ticket), requestName(known.request), when);
}

void JitStats::installed(const Translator::Job& job, bool compact, std::uint64_t packetsWaited, double ms)
{
    ++reason(job.request).installs;
    activationMs += ms;
    change(compact ? Kernel::Compact : Kernel::Full, ++installs);
    std::fprintf(stderr,
                 "jit-stats: t=%.3fs install %u: request %llu %s %s, %llu packets waited, activation %.1f ms\n",
                 now(), installs, number(job.epoch), requestName(job.request), compact ? "compact" : "full",
                 number(packetsWaited), ms);
}

void JitStats::uninstalled()
{
    if (changes.back().kernel == Kernel::None)
        return;

    ++uninstalls;
    std::fprintf(stderr, "jit-stats: t=%.3fs uninstall %u\n", now(), changes.back().install);
    change(Kernel::None, 0);
}

// Closes the stretch that ended with a line on its packets: the ones
// delivered so far, so up to a ring of them can be missing here (the
// summary has every one).
void JitStats::change(Kernel kernel, std::uint32_t install)
{
    auto last = changes.back();
    auto at = now();
    auto in = std::vector<const Sample*> {};

    for (auto sample = samples.rbegin(); sample != samples.rend(); ++sample)
    {
        if (sample->tag.submitted < last.at)
            break;

        in.push_back(&*sample);
    }

    std::fprintf(stderr, "jit-stats: t=%.3fs ran %s (install %u) for %.3f s: %s\n",
                 at, kernelName(last.kernel), last.install, at - last.at, describe(in).c_str());
    changes.push_back({at, kernel, install});
}

std::string JitStats::describe(const std::vector<const Sample*>& in)
{
    if (in.empty())
        return "no packets";

    auto gpu = std::vector<double> {}, wall = std::vector<double> {};
    auto budget = std::vector<double> {}, perCycle = std::vector<double> {};

    for (auto* sample: in)
    {
        wall.push_back(sample->wallMs);

        if (sample->gpuMs > 0)
            gpu.push_back(sample->gpuMs);

        if (sample->budgetCycles > 0)
            budget.push_back(sample->budgetCycles);

        if (sample->gpuMs > 0 && sample->budgetCycles > 0)
            perCycle.push_back(sample->gpuMs * 1e6 / sample->budgetCycles);
    }

    char text[320];
    std::snprintf(text, sizeof(text),
                  "%zu packets, GPU median %.2f p95 %.2f ms (%zu timed), wall incl. queueing median %.2f p95 %.2f ms, "
                  "budget median %.0f cycles, GPU median %.1f ns per budget cycle",
                  in.size(), percentile(gpu, 0.5), percentile(gpu, 0.95), gpu.size(),
                  percentile(wall, 0.5), percentile(wall, 0.95), percentile(budget, 0.5), percentile(perCycle, 0.5));
    return text;
}

void JitStats::summary(double from, double to, const char* title) const
{
    auto length = std::max(to - from, 1e-9);
    std::fprintf(stderr, "jit-stats: %s (%.1f s)\n", title, length);

    // Time with each kernel installed; the last change is the exit's own.
    for (auto kernel: {Kernel::None, Kernel::Compact, Kernel::Full})
    {
        auto seconds = 0.0;

        for (std::size_t i = 0; i + 1 < changes.size(); ++i)
            if (changes[i].kernel == kernel)
                seconds += std::max(0.0, std::min(to, changes[i + 1].at) - std::max(from, changes[i].at));

        auto in = std::vector<const Sample*> {};

        for (auto& sample: samples)
            if (sample.tag.kernel == kernel && sample.tag.submitted >= from)
                in.push_back(&sample);

        std::fprintf(stderr, "jit-stats:   kernel %-7s %5.1f%% of the time: %s\n",
                     kernelName(kernel), 100.0 * seconds / length, describe(in).c_str());
    }

    // The same packets by translator phase too: profiling and compiling run
    // on the base kernel, but not at its idle cost.
    auto groups = std::map<std::tuple<int, std::uint32_t>, std::vector<const Sample*>> {};

    for (auto& sample: samples)
        if (sample.tag.submitted >= from)
            groups[{static_cast<int>(sample.tag.kernel), sample.tag.phase}].push_back(&sample);

    for (auto& [key, in]: groups)
        std::fprintf(stderr, "jit-stats:   kernel %-7s phase %-7s: %s\n",
                     kernelName(static_cast<Kernel>(std::get<0>(key))), phaseName(std::get<1>(key)),
                     describe(in).c_str());
}
} // namespace PcShader
