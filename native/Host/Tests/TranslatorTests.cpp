#include <Translator.h>

#include <NanoTest/NanoTest.h>

using namespace nano;
using namespace PcShader;

auto translatorIdle = test("Translator/noRequestDoesNothing") = []
{
    auto translator = Translator {};
    auto job = translator.update(0, 1);
    check(job.empty());
    check(translator.confirmed());
    check(translator.epoch() == 0);
    check(translator.phase() == TranslatorPhase::Idle);
};

auto translatorStart = test("Translator/startClearsTheProfile") = []
{
    auto translator = Translator {};
    auto job = translator.update(1, 0);
    check(job.clearProfile && job.mode == 1u && !job.generate);
    check(translator.phase() == TranslatorPhase::Profile);
};

auto translatorEarly = test("Translator/earlyKeepsProfiling") = []
{
    auto translator = Translator {};
    translator.update(1, 0);
    auto job = translator.update(2, 0);
    check(job.generate && !job.mode && !job.clearProfile);
    check(translator.phase() == TranslatorPhase::Busy);
    translator.finished(job);
    check(translator.phase() == TranslatorPhase::Profile);
};

auto translatorFull = test("Translator/fullAndRebuildSetTheMode") = []
{
    auto translator = Translator {};
    auto full = translator.update(3, 0);
    check(full.generate && full.mode == 0u);
    auto rebuild = translator.update(4, 0);
    check(rebuild.generate && rebuild.mode == 3u);

    // A pass overtaken by a newer request changes nothing.
    translator.finished(full);
    check(translator.phase() == TranslatorPhase::Busy);
    translator.finished(rebuild);
    check(translator.phase() == TranslatorPhase::Idle);
};

auto translatorInstalled = test("Translator/anInstallSetsTheKernelsPhase") = []
{
    auto translator = Translator {};
    translator.update(1, 0);
    auto early = translator.update(2, 0);
    check(translator.current(early));
    check(translator.installed(early, true));
    check(translator.phase() == TranslatorPhase::Compact);
    translator.finished(early);
    check(translator.phase() == TranslatorPhase::Compact);

    // A pass overtaken by a newer request installs nothing.
    auto stale = translator.update(3, 0);
    auto rebuild = translator.update(4, 0);
    check(!translator.current(stale) && !translator.installed(stale, false));
    check(translator.phase() == TranslatorPhase::Busy);
    check(translator.installed(rebuild, false));
    check(translator.phase() == TranslatorPhase::Full);
};
