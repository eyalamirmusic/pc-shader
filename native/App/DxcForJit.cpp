#include "DxcForJit.h"

#include <eacp/Core/Utils/Environment.h>

#include <chrono>
#include <cstdint>
#include <cstdio>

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

void log(const std::string& text)
{
    std::printf("pc-shader: %s\n", text.c_str());
    std::fflush(stdout);
}

std::string megabytes(std::int64_t bytes)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(bytes) / 1e6);
    return text;
}

std::string seconds(double ms)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f s", ms / 1000.0);
    return text;
}

bool load(const FilePath& release)
{
    GPU::Dxc::setOptions({.enabled = true,
                          .locateLibrary = [folder = GPU::Dxc::binaryDirectory(release)]
                          { return folder; }});

    auto status = GPU::Dxc::load();
    log("DXC for the JIT " + std::string(GPU::Dxc::stateName(status.state)) + " " + status.version
        + (status.error.empty() ? "" : " - " + status.error));
    return status.state == GPU::Dxc::State::loaded;
}
} // namespace

DxcSource DxcSource::fromEnvironment()
{
    auto source = DxcSource {GPU::Dxc::releaseInfo(), GPU::Dxc::defaultDirectory()};

    if (auto url = getEnvValue("PCSHADER_DXC_URL"); !url.empty())
        source.info.url = url;

    if (auto directory = getEnvValue("PCSHADER_DXC_DIR"); !directory.empty())
        source.directory = FilePath {directory};

    return source;
}

struct DxcForJit::Wait
{
    DxcForJit* owner = nullptr; // null once the app has stopped waiting
    double startMs = nowMs();
    double movedMs = startMs;
    std::int64_t bytes = 0;
    OnlineResource::Progress::Stage stage = OnlineResource::Progress::Stage::idle;
};

void DxcForJit::start(bool unattended)
{
    auto source = DxcSource::fromEnvironment();
    auto cached = OnlineResource {source.info, source.directory, OnlineResource::Freshness::trust};

    if (cached.isAvailable())
    {
        if (load(cached.path()))
        {
            onDone();
            return;
        }

        log("the cached DXC in " + cached.path().str() + " does not load, downloading it again");
        cached.remove();
    }

    download(source, unattended);
}

void DxcForJit::download(const DxcSource& source, bool unattended)
{
    using Stage = OnlineResource::Progress::Stage;

    log("downloading DXC for the JIT from " + source.info.url + " to " + source.directory.str());

    wait = std::make_shared<Wait>();
    wait->owner = this;
    onProgress({"Downloading shader compiler", "Connecting", -1.f});

    // Called every 100 ms, whether or not anything arrived.
    auto progressed = [state = std::weak_ptr {wait}, unattended](const OnlineResource::Progress& progress)
    {
        auto waiting = state.lock();

        if (!waiting)
            return;

        auto now = nowMs();

        if (progress.bytesReceived != waiting->bytes || progress.stage != waiting->stage)
        {
            waiting->bytes = progress.bytesReceived;
            waiting->stage = progress.stage;
            waiting->movedMs = now;
        }

        // The last call, as the result comes in: finished() has the rest.
        if (!waiting->owner || progress.stage == Stage::done)
            return;

        if (now - waiting->movedMs >= stallMs)
        {
            waiting->owner->giveUp("no progress for " + seconds(now - waiting->movedMs));
            return;
        }

        if (unattended && now - waiting->startMs >= unattendedMs)
        {
            waiting->owner->giveUp("an unattended run waits no longer than " + seconds(unattendedMs));
            return;
        }

        if (progress.stage == Stage::extracting)
            waiting->owner->onProgress({"Unpacking shader compiler", megabytes(progress.bytesReceived) + " MB", -1.f});
        else if (progress.bytesReceived == 0)
            waiting->owner->onProgress({"Downloading shader compiler", "Connecting", -1.f});
        else
            waiting->owner->onProgress(
                {"Downloading shader compiler",
                 megabytes(progress.bytesReceived)
                     + (progress.totalBytes > 0 ? " of " + megabytes(progress.totalBytes) : std::string {}) + " MB",
                 progress.fraction});
    };

    auto finished = [state = std::weak_ptr {wait}](const OnlineResource::Result& result)
    {
        auto waiting = state.lock();

        if (!waiting)
            return;

        auto took = seconds(nowMs() - waiting->startMs);

        if (result.ok)
            log("DXC downloaded, " + megabytes(waiting->bytes) + " MB in " + took + " with unpacking");
        else
            log("DXC download failed after " + took + " - " + result.error);

        if (!waiting->owner)
        {
            log(result.ok ? "the JIT runs from the next launch on" : "the next launch tries again");
            return;
        }

        if (!result.ok)
            log("starting on the interpreter, the next launch tries again");
        else if (!load(result.path))
            log("starting on the interpreter, the next launch downloads DXC again");

        waiting->owner->finish();
    };

    OnlineResource::fetchAsync({.info = source.info,
                                .directory = source.directory,
                                .freshness = OnlineResource::Freshness::trust,
                                .onProgress = std::move(progressed),
                                .onFinished = std::move(finished)});
}

void DxcForJit::skip()
{
    if (wait && wait->owner)
        giveUp("skipped");
}

void DxcForJit::giveUp(const std::string& why)
{
    log("not waiting for DXC (" + why + "), starting on the interpreter; the download goes on in the background");
    finish();
}

void DxcForJit::finish()
{
    wait->owner = nullptr;
    onDone();
}
} // namespace PcShader
