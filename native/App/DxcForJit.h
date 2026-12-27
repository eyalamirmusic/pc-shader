#pragma once

// The JIT's compiler on Windows (DXC, eacp's Dxc::releaseInfo), for a build
// whose own kernels are precompiled. A copy in the per-user cache is loaded
// at once. Otherwise the app stays on its loading screen while the release
// downloads, so the first launch has the JIT too, but never for good:
//   - an error, or `stallMs` without a byte, starts the interpreter;
//   - skip() (Esc) does the same while the download is merely slow;
//   - an unattended run (--smoke, --crt-snapshot) waits `unattendedMs` at most.
// A download given up on goes on in the background for the next launch.
//
// OnlineResource downloads to <file>.part, checks each file's CRC as it
// unpacks to <dir>.extracting, renames that into place and writes its sidecar
// last, so an interrupted download is never taken for a copy. It does not
// notice a copy damaged later: a cached copy that does not load is deleted
// here and downloaded again.
//
// Environment, for tests: PCSHADER_DXC_DIR replaces the cache directory and
// PCSHADER_DXC_URL the release's URL.

#include <eacp/GPU/Dxc/DxcResource.h>

#include <functional>
#include <memory>
#include <string>

namespace PcShader
{
struct DxcSource
{
    eacp::OnlineResource::Info info;
    eacp::FilePath directory;

    static DxcSource fromEnvironment();
};

class DxcForJit
{
public:
    static constexpr double stallMs = 15000, unattendedMs = 60000;

    struct Progress
    {
        std::string stage;
        std::string detail; // "12.3 of 45.6 MB"
        float fraction = -1.f; // below 0: unknown
    };

    // Main thread. Not called again once onDone was, which is called once,
    // from start() itself when nothing has to be downloaded.
    std::function<void(const Progress&)> onProgress = [](const Progress&) {};
    std::function<void()> onDone = [] {};

    void start(bool unattended);
    void skip();

private:
    struct Wait;

    void download(const DxcSource& source, bool unattended);
    void giveUp(const std::string& why);
    void finish();

    // The download's callbacks hold it weakly: they outlive this object when
    // the app quits first.
    std::shared_ptr<Wait> wait;
};
} // namespace PcShader
