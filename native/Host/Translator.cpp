#include "Translator.h"

namespace PcShader
{
Translator::Job Translator::update(std::uint32_t request, std::uint32_t ready)
{
    confirmed_ = ready != 0;
    auto job = Job {};

    if (request == 0)
        return job;

    ++epoch_;
    job.request = request;
    job.epoch = epoch_;

    if (request == static_cast<std::uint32_t>(TranslatorRequest::Start))
    {
        phase_ = TranslatorPhase::Profile;
        job.clearProfile = true;
        job.mode = 1u;
        return job;
    }

    phase_ = TranslatorPhase::Busy;

    if (request != static_cast<std::uint32_t>(TranslatorRequest::Early))
        job.mode = request == static_cast<std::uint32_t>(TranslatorRequest::Rebuild) ? 3u : 0u;

    job.generate = true;
    return job;
}

bool Translator::installed(const Job& job, bool compact)
{
    if (!current(job))
        return false;

    phase_ = compact ? TranslatorPhase::Compact : TranslatorPhase::Full;
    return true;
}

void Translator::finished(const Job& job)
{
    if (job.epoch != epoch_ || phase_ != TranslatorPhase::Busy)
        return;

    phase_ = job.request == static_cast<std::uint32_t>(TranslatorRequest::Early)
                 ? TranslatorPhase::Profile
                 : TranslatorPhase::Idle;
}
} // namespace PcShader
