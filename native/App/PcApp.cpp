#include "PcApp.h"
#include "Assets.h"

#include <eacp/Core/App/App.h>
#include <eacp/Core/App/AppEnvironment.h>

#if PCSHADER_HAS_KERNELS
#include <Gpu/GpuCore.h>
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

// The GPU core when the EDSL kernels are linked and come up; FakeCore otherwise.
std::unique_ptr<EmulatorCore> makeCore()
{
#if PCSHADER_HAS_KERNELS
    auto gpu = std::make_unique<GpuCore>(makeInterpreterKernels(), GPU::Device::shared());
    auto error = std::string {};

    if (gpu->prepare(error))
        return gpu;

    std::fprintf(stderr, "pc-shader: GPU core unavailable (%s), running FakeCore\n", error.c_str());
#endif
    return std::make_unique<FakeCore>();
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
    , window(windowOptions())
    , view(machine, audio.get())
{
#if PCSHADER_HAS_KERNELS
    if (auto* gpu = dynamic_cast<GpuCore*>(core.get()))
        view.setGpuCore(gpu);
#endif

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

    if (options.smokeFrames > 0)
        view.quitAfter(options.smokeFrames);

    if (!options.snapshotPath.empty())
        view.snapshotAfter(options.snapshotFrames, options.snapshotPath);

    buildMenus();
    view.focus();
}

PcApp::~PcApp()
{
    if (audio)
        audio->stop();
}

void PcApp::boot()
{
    if (!machine.loadBios(Assets::get(Assets::bios)))
        std::fprintf(stderr, "pc-shader: bios.bin is missing or not 64 KB\n");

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
