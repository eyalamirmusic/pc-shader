#include "PcApp.h"
#include "Assets.h"

#if PCSHADER_WEB_DEBUG_HOOK
#include "Web/DebugHook.h"
#endif

#include <eacp/Core/App/App.h>
#include <eacp/Core/App/AppEnvironment.h>

#if PCSHADER_HAS_KERNELS
#include "KernelLoader.h"
#include <Gpu/GpuCore.h>
#else
namespace PcShader
{
class KernelLoader
{
};
} // namespace PcShader
#endif

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

namespace PcShader
{
using namespace eacp;

namespace
{
constexpr int degaussClip = 0;
constexpr int firstButtonClip = 1;

Graphics::WindowOptions windowOptions()
{
    auto options = Graphics::WindowOptions {};
    options.title = "pc-shader";
    options.width = 1280;
    options.height = 960;
    options.minWidth = 320;
    options.minHeight = 240;
    options.aspectRatio = Graphics::Point {4.f, 3.f};
    return options;
}

std::vector<Clip> loadEffects()
{
    auto clips = std::vector<Clip> {};
    clips.push_back(renderDegauss(Assets::get(Assets::degauss)));

    for (auto& clip: splitButtonClips(Assets::get(Assets::buttons)))
        clips.push_back(std::move(clip));

    return clips;
}

// With the EDSL kernels, the loading screen until KernelLoader brings the
// GPU core up; FakeCore otherwise.
std::unique_ptr<EmulatorCore> makeCore()
{
#if PCSHADER_HAS_KERNELS
    return std::make_unique<LoadingCore>();
#else
    return std::make_unique<FakeCore>();
#endif
}
} // namespace

Options Options::fromCommandLine()
{
    auto options = Options {};
    auto& args = Apps::commandLineArgs();

    for (int i = 1; i < args.size(); ++i)
    {
        if (args[i] == "--smoke")
        {
            options.smokeFrames = 120;

            if (i + 1 < args.size() && std::atoi(args[i + 1].c_str()) > 0)
                options.smokeFrames = std::atoi(args[++i].c_str());
        }
        else if (args[i] == "--no-audio")
        {
            options.audio = false;
        }
        else if (args[i] == "--crt-snapshot" && i + 1 < args.size())
        {
            options.snapshotPath = args[++i];

            if (i + 1 < args.size() && std::atoi(args[i + 1].c_str()) > 0)
                options.snapshotFrames = std::atoi(args[++i].c_str());
        }
    }

    return options;
}

PcApp::PcApp()
    : core(makeCore())
    , machine(*core, ring)
    , audio(options.audio ? std::make_unique<AudioOutput>(ring, loadEffects()) : nullptr)
    , view(machine, audio.get())
    , window(windowOptions())
{
    boot();

    if (audio && !audio->start())
        std::fprintf(stderr, "pc-shader: no audio (%s); pacing by the wall clock\n",
                     audio->lastError().c_str());

    machine.setAudioEnabled(audio != nullptr);

    window.setContentView(view);
    window.events.onActivationChanged = [this](bool isKey)
    {
        if (!isKey)
            view.focusLost();
    };

    view.onStatus = [this](const std::string& text) { window.setTitle(text); };

    view.onButton = [this](CrtButton button) { bezelButton(button); };
    view.onKeySound = [this](int material, bool released) { pressButton(material, released); };

    buildMenus();
    view.focus();
    startKernels();
}

PcApp::~PcApp()
{
#if PCSHADER_WEB_DEBUG_HOOK
    WebDebug::attach(nullptr, nullptr, nullptr);
#endif

    if (audio)
        audio->stop();
}

void PcApp::armTestModes()
{
    if (options.smokeFrames > 0)
        view.quitAfter(options.smokeFrames);

    if (!options.snapshotPath.empty())
        view.snapshotAfter(options.snapshotFrames, options.snapshotPath);
}

void PcApp::startKernels()
{
#if PCSHADER_HAS_KERNELS
    auto* loading = static_cast<LoadingCore*>(core.get());
    loader = std::make_unique<KernelLoader>();

    loader->onProgress = [this, loading](const KernelLoader::Progress& progress)
    {
        loading->setProgress(progress.fraction);

        // Only a stage that can be skipped, the first launch's DXC download
        // on Windows, puts text on the tube.
        if (progress.canSkip)
        {
            loading->setText(progress.stage, {progress.detail, "First launch only", "Press Esc to skip"});
            view.onSkip = [this] { loader->skip(); };
        }
        else
        {
            loading->setText({}, {});
            view.onSkip = nullptr;
        }

        view.setLoadingStatus(progress.stage + (progress.fraction >= 0.f
                                                    ? " " + std::to_string(int(progress.fraction * 100.f)) + "%"
                                                    : std::string("...")));
    };

    loader->onDone = [this](std::unique_ptr<GpuCore> gpu, const std::string& error)
    {
        view.setLoadingStatus({});

        if (!gpu)
        {
            std::fprintf(stderr, "pc-shader: GPU core unavailable (%s), running FakeCore\n", error.c_str());
            useCore(std::make_unique<FakeCore>(), nullptr);
            return;
        }

        auto* raw = gpu.get();
        useCore(std::move(gpu), raw);
    };

    loader->unattended = options.smokeFrames > 0 || !options.snapshotPath.empty();
    loader->start();
#else
    armTestModes();
#endif
}

// The new core starts from power-on: the BIOS goes in again. The disks are
// carried over by Machine::setCore, so one mounted during the loading screen
// is not replaced by the defaults.
void PcApp::useCore(std::unique_ptr<EmulatorCore> next, GpuCore* gpu)
{
    machine.setCore(*next);
#if PCSHADER_HAS_KERNELS
    view.setGpuCore(gpu);
#else
    (void) gpu;
#endif
    core = std::move(next);
    loadBios();
#if PCSHADER_WEB_DEBUG_HOOK
    WebDebug::attach(&machine, gpu, audio.get());
#endif
    armTestModes();
}

void PcApp::loadBios()
{
    if (!machine.loadBios(Assets::get(Assets::bios)))
        std::fprintf(stderr, "pc-shader: bios.bin is missing or not 64 KB\n");
}

void PcApp::boot()
{
    loadBios();

    if (auto floppy = Assets::get(Assets::floppy); !floppy.empty())
        machine.mount(floppy, DriveTarget::A, Assets::floppy);

    if (auto hdd = Assets::get(Assets::hdd); !hdd.empty())
        machine.mount(hdd, DriveTarget::C, Assets::hdd);
}

void PcApp::buildMenus()
{
    using Graphics::Menu;
    using Graphics::MenuItem;

    auto drives = Menu("Drives");
    drives.add(MenuItem::withAction("Mount Drive A...", [this] { chooseDisk(Drive::A); }));
    drives.add(MenuItem::withAction("Mount Drive C...", [this] { chooseDisk(Drive::C); }));
    drives.addSeparator();
    drives.add(MenuItem::withAction("Save Drive A...", [this] { saveDisk(Drive::A); }));
    drives.add(MenuItem::withAction("Save Drive C...", [this] { saveDisk(Drive::C); }));
    drives.addSeparator();
    drives.add(MenuItem::withCheckableAction(
        "Boot from A:", [this] { machine.setBootDrive(Drive::A); },
        [this] { return machine.bootDriveSetting() == Drive::A; }));
    drives.add(MenuItem::withCheckableAction(
        "Boot from C:", [this] { machine.setBootDrive(Drive::C); },
        [this] { return machine.bootDriveSetting() == Drive::C; }));

    auto pc = Menu("PC");
    pc.add(MenuItem::withAction("Reset",
                                [this]
                                {
                                    pressButton(0);
                                    machine.reset();
                                }));
    pc.add(MenuItem::withAction("Ctrl+Alt+Del", [this] { machine.ctrlAltDel(); }));
    pc.addSeparator();
    pc.add(MenuItem::withCheckableAction(
        "Mute",
        [this]
        {
            if (audio)
                audio->setMuted(!audio->isMuted());
        },
        [this] { return audio && audio->isMuted(); }));
    pc.add(MenuItem::withAction("Degauss", [this] { degauss(); }));
    pc.addSeparator();
    pc.add(MenuItem::withAction("Release Mouse", [this] { view.releaseMouse(); }));

    auto bar = Graphics::MenuBar {};
    bar.add(Graphics::standardApplicationMenu("pc-shader"));
    bar.add(drives);
    bar.add(pc);
    Graphics::setApplicationMenuBar(bar, window);
}

void PcApp::chooseDisk(Drive drive)
{
    view.focusLost();

    auto picker = Apps::FilePickerOptions {};
    picker.title = drive == Drive::A ? "Mount an image in drive A:" : "Mount an image in drive C:";

    for (auto& extension: imageExtensions(drive))
        picker.allowedExtensions.add(extension);

    Apps::chooseFileAsync(picker,
                          [this, drive](const std::optional<std::string>& path)
                          {
                              // A mounted disk applies on the next boot, as on the web.
                              if (path)
                                  view.mountFile(*path, drive == Drive::A ? DriveTarget::A : DriveTarget::C, false);
                          });
}

void PcApp::saveDisk(Drive drive)
{
    view.focusLost();

    auto bytes = machine.diskContents(drive);

    if (bytes.empty())
        return;

    auto save = Apps::FileSaveOptions {};
    save.suggestedName = defaultSaveName(drive);
    save.allowedExtensions.add(std::string("img"));

    // The disk is read now, so what is saved is the drive as it was when asked.
    Apps::chooseSaveFileAsync(save,
                              [bytes = std::move(bytes)](const std::optional<std::string>& path)
                              {
                                  if (path && !writeFile(*path, bytes))
                                      std::fprintf(stderr, "pc-shader: could not write %s\n", path->c_str());
                              });
}

void PcApp::pressButton(int material, bool released)
{
    if (!audio)
        return;

    static std::minstd_rand random {std::random_device {}()};
    auto rate = std::uniform_real_distribution<float>(0.97f, 1.03f)(random);
    audio->play(firstButtonClip + buttonVoice(material, released), rate);
}

// What the monitor's keys do (monitor.html's controls). Their click sounds
// were played as they went down and came up (PcView::onKeySound).
void PcApp::bezelButton(CrtButton button)
{
    switch (button)
    {
        case CrtButton::github:
            Apps::openExternalURL("https://github.com/schani/pc-shader");
            break;
        case CrtButton::magazine:
            Apps::openExternalURL("https://schani.github.io/pc-shader/magazine/index.html");
            break;
        case CrtButton::speaker:
            if (audio)
                audio->setMuted(!audio->isMuted());
            break;
        case CrtButton::drives:
            chooseDisk(Drive::A);
            break;
        case CrtButton::full:
            window.setFullScreen(!window.isFullScreen());
            break;
        case CrtButton::degauss:
            if (audio)
                audio->play(degaussClip);
            view.degauss();
            break;
        case CrtButton::reset:
            machine.reset();
            break;
    }
}

void PcApp::degauss()
{
    pressButton(1);
    bezelButton(CrtButton::degauss);
}
} // namespace PcShader
