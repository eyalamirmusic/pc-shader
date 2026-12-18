#pragma once

// translator.js's phase machine on the host.
//
// The report's translator request (pc_cpu.wgsl profile_request) goes to
// update(), which returns the GPU work to do before the next packet, in this
// order, as translator.js's update() and finish() queue it:
//   1. clearProfile: zero the HEAT counters and META (START, which also
//      uninstalls any translation, as translator.js install());
//   2. mode: write META+1 (START: 1, compact profiling; a full request: 0;
//      REBUILD: 3, which skips find_pipeline; EARLY: unchanged);
//   3. generate: translate.wgsl scan (320 groups) and generate (1), then read
//      out the op table and the records (shaders/translate_records.md).
// finished() takes the generate pass's answer back. With the native JIT
// (PCSHADER_JIT) an installed answer first goes to installed(), which sets
// the Full or Compact phase; otherwise the phase returns to Profile after
// EARLY and to Idle after the others, as the web does when a pass yields no
// pipeline.

#include "Layouts.h"

#include <cstdint>
#include <optional>

namespace PcShader
{
// translate.wgsl and translator.js constants.
inline constexpr std::uint32_t heatWord = 0xC0000u; // HEAT: per-address visits
inline constexpr std::uint32_t metaWord = 0x1C0000u; // META: visits, mode, ...
inline constexpr std::uint32_t translateMaxOps = 704;
// out[0..3] (ops, token end, selected slot, compact) and the op table.
inline constexpr std::uint32_t translateOutHeaderWords = 4 + 5 * translateMaxOps;
inline constexpr std::uint32_t translateOutBytes = 512u * 1024u;
inline constexpr std::uint32_t translateMaskBytes = 128u * 1024u;
// Three cached op tables and the next-slot counter.
inline constexpr std::uint32_t translateTableWords = 3 * translateOutHeaderWords + 1;
// R_WORDS in translate.wgsl.
inline constexpr std::uint32_t translateRecordWords =
    8 + 5 * translateMaxOps + 8 * translateMaxOps + translateMaxOps + translateMaxOps;
// What a generate pass dumps: [request, out[0 .. header), records], the
// layout of test/capture_golden.mjs --records.
inline constexpr std::uint32_t translateDumpWords = 1 + translateOutHeaderWords + translateRecordWords;

enum class TranslatorRequest : std::uint32_t
{
    None = 0,
    Start = 1,
    Early = 2,
    Full = 3,
    Rebuild = 4,
};

class Translator
{
public:
    struct Job
    {
        std::uint32_t request = 0;
        std::uint64_t epoch = 0;
        bool clearProfile = false;
        std::optional<std::uint32_t> mode; // META+1
        bool generate = false;

        bool empty() const { return !clearProfile && !mode && !generate; }
    };

    TranslatorPhase phase() const { return phase_; }
    std::uint64_t epoch() const { return epoch_; }
    bool confirmed() const { return confirmed_; }

    // A delivered report's request and ready words.
    Job update(std::uint32_t request, std::uint32_t ready);

    // The generate pass of `job` was read back.
    void finished(const Job& job);

    // translator.js activate(): `job`'s pass installed a translation (call
    // before finished(), which then changes nothing). False, and no change,
    // when `job` is no longer current().
    bool installed(const Job& job, bool compact);

    // Whether `job` is still the newest request's (translator.js `version ===
    // epoch`), so its answer may be installed.
    bool current(const Job& job) const { return job.epoch == epoch_ && phase_ == TranslatorPhase::Busy; }

private:
    TranslatorPhase phase_ = TranslatorPhase::Idle;
    std::uint64_t epoch_ = 0;
    bool confirmed_ = false;
};
} // namespace PcShader
