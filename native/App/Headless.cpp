#include "Headless.h"
#include "Assets.h"

#include <FakeCore.h>
#include <KeyMap.h>
#include <Machine.h>
#include <PcmRing.h>

#if PCSHADER_HAS_KERNELS
#include "CrtScene.h"

#include <Gpu/GpuCore.h>
#include <eacp/GPU/Dxc/DxcResource.h>
#endif

#include <eacp/Core/App/App.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace PcShader
{
using namespace eacp;

namespace
{
double wallMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

bool hasArg(const char* name)
{
    auto& args = Apps::commandLineArgs();

    for (int i = 1; i < args.size(); ++i)
        if (args[i] == name)
            return true;

    return false;
}

int intArg(const char* name, int fallback)
{
    auto& args = Apps::commandLineArgs();

    for (int i = 1; i + 1 < args.size(); ++i)
        if (args[i] == name && std::atoi(args[i + 1].c_str()) > 0)
            return std::atoi(args[i + 1].c_str());

    return fallback;
}

std::string stringArg(const char* name)
{
    auto& args = Apps::commandLineArgs();

    for (int i = 1; i + 1 < args.size(); ++i)
        if (args[i] == name)
            return args[i + 1];

    return {};
}

// Presses and releases the key for each character, as a user would type it:
// letters (no Shift), digits, space, '.', '/', '\\', '-', and '\n' or '|' for
// Enter. Others are skipped.
void type(InputState& input, const std::string& text)
{
    for (auto c: text)
    {
        auto name = std::string {};

        if (c >= 'a' && c <= 'z')
            name = std::string("Key") + static_cast<char>(c - 'a' + 'A');
        else if (c >= 'A' && c <= 'Z')
            name = std::string("Key") + c;
        else if (c >= '0' && c <= '9')
            name = std::string("Digit") + c;
        else if (c == ' ')
            name = "Space";
        else if (c == '\n' || c == '|')
            name = "Enter";
        else if (c == '.')
            name = "Period";
        else if (c == '/')
            name = "Slash";
        else if (c == '\\')
            name = "Backslash";
        else if (c == '-')
            name = "Minus";

        if (auto id = Keys::idForCodeName(name))
        {
            input.keyDown(*id);
            input.keyUp(*id);
        }
    }
}

#if PCSHADER_HAS_KERNELS
// --dxc: compile through DXC on D3D12 (fetched into eacp's per-user cache,
// blocking), with --dxc-args "<args>" in place of eacp's default -O1. On
// Windows the JIT runs only with it.
void enableDxcIfAsked()
{
    if (!hasArg("--dxc"))
        return;

    auto args = stringArg("--dxc-args");
    GPU::Dxc::enableFromOnlineResource();

    if (!args.empty())
    {
        auto options = GPU::Dxc::getOptions();
        options.arguments = {};
        options.arguments.add(args);
        GPU::Dxc::setOptions(options);
    }

    auto status = GPU::Dxc::load();
    std::printf("pc-shader headless: DXC %s %s %s\n",
                std::string(GPU::Dxc::stateName(status.state)).c_str(),
                status.version.c_str(),
                status.error.c_str());
}
#endif

std::unique_ptr<EmulatorCore> makeCore()
{
#if PCSHADER_HAS_KERNELS
    enableDxcIfAsked();

    // As the app does (KernelLoader.h): the libraries compile on a warm-up
    // worker, then prepare() builds the pipelines from them here.
    auto compileStart = wallMs();
    {
        auto warmUp = GPU::ShaderWarmUp {};
        addInterpreterKernels(warmUp);

        if (jitAvailable())
            addTranslatorKernels(warmUp);

        warmUp.start();

        while (!warmUp.progress().isFinished())
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    auto prepareStart = wallMs();
    auto gpu = std::make_unique<GpuCore>(makeInterpreterKernels(), GPU::Device::shared());
    auto error = std::string {};
    auto prepared = gpu->prepare(error);

    std::printf("pc-shader headless: kernel libraries %.0f ms (worker), pipelines %.0f ms (prepare)\n",
                prepareStart - compileStart,
                wallMs() - prepareStart);
    std::fflush(stdout);

    if (prepared)
        return gpu;

    std::fprintf(stderr, "pc-shader: GPU core unavailable (%s), running FakeCore\n", error.c_str());
#endif
    return std::make_unique<FakeCore>();
}

#if PCSHADER_HAS_KERNELS
struct OffscreenView final : GPU::GPUView
{
    void render(GPU::Frame& frame) override { draw(frame); }

    std::function<void(GPU::Frame&)> draw;
};

// --vga-snapshot / --crt-snapshot: the guest's screen as vga_render draws it
// for the monitor scene (the 640 x 480 vga target, saved opaque), and the
// scene around it, rendered off-screen as PcView renders them.
bool saveSnapshots(GpuCore& gpu, const std::string& vgaPath, const std::string& crtPath)
{
    auto crt = CrtScene {1};
    auto& target = crt.vgaTarget();
    gpu.setDisplayTarget(CrtScene::vgaFormat, 1);

    auto view = OffscreenView {};
    view.setBounds({0.f, 0.f, crtPath.empty() ? 64.f : 1280.f, crtPath.empty() ? 64.f : 960.f});
    view.draw = [&](GPU::Frame& frame)
    {
        gpu.setView({float(CrtScene::vgaWidth), float(CrtScene::vgaHeight), 2u, 0u});

        {
            auto pass = frame.beginPass(target, {Graphics::Color {0.f, 0.f, 0.f}});
            gpu.drawScreen(pass);
        }

        if (crtPath.empty())
            frame.beginPass({Graphics::Color::black()});
        else
            crt.render(frame, {&target, CrtScene::vgaWidth, CrtScene::vgaHeight}, 10.0);
    };

    auto image = view.renderToImage(1.f);
    auto ok = static_cast<bool>(image);

    if (ok && !crtPath.empty())
    {
        image.save(crtPath);
        std::printf("pc-shader headless: monitor scene %dx%d -> %s\n", image.width(), image.height(),
                    crtPath.c_str());
    }

    if (ok && !vgaPath.empty())
    {
        auto pixels = Graphics::ImageData(std::size_t(CrtScene::vgaWidth) * CrtScene::vgaHeight * 4);
        target.read(pixels.data());
        auto rows = static_cast<int>(pixels[3] * 510.0 / 255.0 + 0.5);

        for (std::size_t i = 3; i < pixels.size(); i += 4)
            pixels[i] = 255;

        Graphics::Image(CrtScene::vgaWidth, CrtScene::vgaHeight, std::move(pixels)).save(vgaPath);
        std::printf("pc-shader headless: vga target %dx%d, %d active rows -> %s\n", CrtScene::vgaWidth,
                    CrtScene::vgaHeight, rows, vgaPath.c_str());
    }

    if (!ok)
        std::fprintf(stderr, "pc-shader headless: snapshot failed\n");

    return ok;
}
#endif
} // namespace

bool wantsHeadless()
{
    return hasArg("--headless");
}

int runHeadless()
{
    auto packets = static_cast<std::uint64_t>(intArg("--packets", 600));
    auto realtime = hasArg("--realtime");
    auto typed = stringArg("--type");
    auto typeAt = static_cast<std::uint64_t>(intArg("--type-at", static_cast<int>(packets / 2)));
    auto resetAt = static_cast<std::uint64_t>(intArg("--reset-at", 0));

    auto core = makeCore();
    auto ring = PcmRing {};
    // The Machine's clock is the wall clock plus the idle time skipped: the
    // Pacer sees what packets really cost (the auto clock follows that), but
    // a frame that finishes early moves on at once instead of waiting.
    auto skippedMs = 0.0;
    auto machine = Machine {*core, ring, [&] { return wallMs() + skippedMs; }};

    if (!machine.loadBios(Assets::get(Assets::bios)))
        std::fprintf(stderr, "pc-shader: bios.bin is missing or not 64 KB\n");

    if (auto floppy = Assets::get(Assets::floppy); !floppy.empty())
        machine.mount(floppy, DriveTarget::A, Assets::floppy);

    if (auto hdd = Assets::get(Assets::hdd); !hdd.empty())
        machine.mount(hdd, DriveTarget::C, Assets::hdd);

    constexpr auto stepMs = 1000.0 / 60.0;
    auto start = wallMs();
    auto steps = std::uint64_t {0};

    // The PCM is captured and pushed to a ring nobody plays: the readback
    // path runs, and the Pacer follows the (virtual) wall clock.
    while (machine.packetsSubmitted() < packets && steps < packets * 4 + 16)
    {
        auto frameStart = wallMs();

        if (resetAt > 0 && machine.packetsSubmitted() >= resetAt)
        {
            machine.reset();
            resetAt = 0;
        }

        if (!typed.empty() && machine.packetsSubmitted() >= typeAt)
        {
            type(machine.input(), typed);
            typed.clear();
        }

        machine.frame(false);
        // Synchronous, as before the GPU core went asynchronous: the frame's
        // packets complete within it, so the skipped idle time below never
        // hides GPU work from the Pacer's clock.
        core->waitIdle();
        ++steps;

        if (auto idle = stepMs - (wallMs() - frameStart); idle > 0)
        {
            if (realtime)
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(idle));
            else
                skippedMs += idle;
        }
    }

    core->waitIdle();
    auto elapsed = (wallMs() - start) / 1000.0;
    auto& pacer = machine.pacer();
    auto samples = static_cast<double>(pacer.submittedSamples());
    auto emulated = samples / sampleRate;

    std::printf("pc-shader headless: %llu packets, %.0f samples (%.2f s emulated) in %.0f ms "
                "(%.2fx real time), clock %u cycles/sample (%.2f MHz), core %s\n",
                static_cast<unsigned long long>(machine.packetsSubmitted()),
                samples,
                emulated,
                elapsed * 1000.0,
                elapsed > 0 ? emulated / elapsed : 0.0,
                pacer.cyclesPerSample(),
                pacer.guestMHz(),
                core->name().c_str());

    auto ok = machine.packetsSubmitted() >= packets;

    if (auto status = core->guestStatus())
    {
        std::printf("pc-shader headless: guest %llu instructions (%.2f MIPS), %u cycles "
                    "(%.2f MHz effective), %s at %04X:%04X\n",
                    static_cast<unsigned long long>(status->instructions),
                    elapsed > 0 ? status->instructions / elapsed / 1e6 : 0.0,
                    status->cycles,
                    elapsed > 0 ? status->cycles / elapsed / 1e6 : 0.0,
                    status->halted ? "halted" : "running",
                    status->cs,
                    status->ip);
        ok = ok && status->instructions > 0;
    }

#if PCSHADER_HAS_KERNELS
    if (auto* gpu = dynamic_cast<GpuCore*>(core.get()); gpu && hasArg("--text"))
        std::printf("%s", gpu->textScreen().c_str());

    auto vgaPath = stringArg("--vga-snapshot");
    auto crtPath = stringArg("--crt-snapshot");

    if (auto* gpu = dynamic_cast<GpuCore*>(core.get()); gpu && (!vgaPath.empty() || !crtPath.empty()))
        ok = saveSnapshots(*gpu, vgaPath, crtPath) && ok;
#endif

    std::fflush(stdout);
    return ok ? 0 : 1;
}
} // namespace PcShader
