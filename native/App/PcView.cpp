#include "PcView.h"

#include <KeyMap.h>

#include <eacp/Core/App/App.h>
#include <eacp/Core/Threads/EventLoop.h>
#include <eacp/Graphics/Window/Window.h>

#include <chrono>
#include <cstdio>
#include <filesystem>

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

std::uint32_t buttonBit(Graphics::MouseButton button)
{
    switch (button)
    {
        case Graphics::MouseButton::Left:
            return MouseButtons::left;
        case Graphics::MouseButton::Right:
            return MouseButtons::right;
        case Graphics::MouseButton::Middle:
            return MouseButtons::middle;
        default:
            return 0;
    }
}
} // namespace

PcView::PcView(Machine& machineToUse, AudioOutput* audioToUse)
    : machine(machineToUse)
    , audio(audioToUse)
    , crt(sampleCount())
{
    setContinuous(true);
    setHandlesMouseEvents(true);
    setGrabsFocusOnMouseDown(true);
    setAcceptsFileDrops(true);
}

void PcView::snapshotAfter(int frames, std::string path)
{
    snapshotFrames = frames;
    snapshotPath = std::move(path);
    Threads::callAfter(Time::MS {10000}, [this] { takeSnapshot(); });
}

void PcView::takeSnapshot()
{
    if (snapshotFrames < 0)
        return;

    snapshotFrames = -1;
    auto image = renderToImage(1.f);
    auto ok = static_cast<bool>(image);

    if (ok)
        image.save(snapshotPath);

    std::printf("pc-shader crt-snapshot: %s %dx%d after %d refreshes -> %s\n", ok ? "rendered" : "FAILED",
                ok ? image.width() : 0, ok ? image.height() : 0, snapshotCount, snapshotPath.c_str());
    std::fflush(stdout);
    Apps::quit(ok ? 0 : 1);
}

void PcView::degauss()
{
    crt.degauss(nowMs() / 1000.0);
}

Graphics::Point PcView::viewSize() const
{
    auto bounds = getLocalBounds();
    return {bounds.w, bounds.h};
}

void PcView::update(Threads::FrameTime)
{
    syncModifiers();
    machine.frame(audio && audio->isRunning());

    if (allRefreshes++ == 0)
        firstRefresh = nowMs();

    reportStatus();

    if (snapshotFrames >= 0 && ++snapshotCount >= snapshotFrames)
    {
        takeSnapshot();
        return;
    }

    if (smokeFrames >= 0 && smokeStart == 0)
        smokeStart = nowMs();

    if (smokeFrames >= 0 && ++refreshes >= smokeFrames)
    {
        auto& pacer = machine.pacer();
        auto audioStatus = machine.audioStatus();
        std::printf("pc-shader smoke: %d refreshes in %.0f ms, %llu packets, %lld samples to audio, "
                    "%lld played, %u underruns, core %s, audio %s, %.1f MHz\n",
                    refreshes,
                    nowMs() - smokeStart,
                    static_cast<unsigned long long>(machine.packetsSubmitted()),
                    static_cast<long long>(pacer.submittedSamples()),
                    static_cast<long long>(audioStatus.played),
                    audioStatus.underruns,
                    machine.core().name().c_str(),
                    audio && audio->isRunning() ? "running" : "off",
                    pacer.guestMHz());

        auto before = allRefreshes - refreshes;
        auto loadingMs = smokeStart - firstRefresh;
        std::printf("pc-shader smoke: before the core: %d refreshes in %.0f ms (%.1f Hz)\n",
                    before,
                    loadingMs,
                    loadingMs > 0 ? before * 1000.0 / loadingMs : 0.0);

        if (auto status = machine.core().guestStatus())
            std::printf("pc-shader smoke: guest %llu instructions, %u cycles, %s at %04X:%04X\n",
                        static_cast<unsigned long long>(status->instructions),
                        status->cycles,
                        status->halted ? "halted" : "running",
                        status->cs,
                        status->ip);

        std::fflush(stdout);
        smokeFrames = -1;
        Apps::quit(machine.packetsSubmitted() > 0 ? 0 : 1);
    }
}

void PcView::reportStatus()
{
    auto t = nowMs();

    if (statusTime == 0)
        statusTime = t;

    if (t - statusTime < 500)
        return;

    auto packets = machine.pacer().takeCompletedCount();
    auto hz = static_cast<int>(packets * 1000.0 / (t - statusTime) + 0.5);
    statusTime = t;

    if (!loadingStatus.empty())
    {
        onStatus("pc-shader - " + loadingStatus);
        return;
    }

    char text[160];
    std::snprintf(text, sizeof(text), "pc-shader - %d Hz, %.1f MHz%s%s", hz,
                  machine.pacer().guestMHz(),
                  captured ? " - Ctrl+Alt releases the mouse" : "",
                  audio && audio->isMuted() ? " - muted" : "");
    onStatus(text);
}

void PcView::render(GPU::Frame& frame)
{
    crt.setCaptured(captured);
    crt.setMuted(!audio || audio->isMuted());

    if (auto* window = getWindow())
        crt.setFlat(window->isFullScreen());

    auto source = CrtSource {};

#if PCSHADER_HAS_KERNELS
    if (gpuCore)
    {
        // vga_render draws 640 x 480 for the scene, the active rows in alpha.
        auto& target = crt.vgaTarget();
        gpuCore->setView({float(CrtScene::vgaWidth), float(CrtScene::vgaHeight), 2u, 0u});

        {
            auto pass = frame.beginPass(target, {Graphics::Color {0.f, 0.f, 0.f}});
            gpuCore->drawScreen(pass);
        }

        source = {&target, CrtScene::vgaWidth, CrtScene::vgaHeight};
    }
    else
#endif
    {
        source = uploadFramebuffer();
    }

    crt.render(frame, source, nowMs() / 1000.0);
}

CrtSource PcView::uploadFramebuffer()
{
    auto* fb = machine.core().framebuffer();

    if (fb && fb->version != screenVersion)
    {
        if (!screen || screen->width() != fb->width || screen->height() != fb->height)
        {
            auto descriptor = GPU::TextureDescriptor {};
            descriptor.width = fb->width;
            descriptor.height = fb->height;
            screen.emplace(GPU::Device::shared().makeTexture(descriptor, fb->rgba.data()));
        }
        else
        {
            screen->update(fb->rgba.data());
        }

        screenVersion = fb->version;
    }

    if (!screen)
        return {};

    return {&*screen, screen->width(), screen->height()};
}

// ---- Keys ------------------------------------------------------------------

void PcView::keyDown(const Graphics::KeyEvent& event)
{
    if (onSkip && event.keyCode == Graphics::KeyCode::Escape)
    {
        // A copy: skipping clears onSkip.
        auto skip = onSkip;
        skip();
        return;
    }

    if (auto id = Keys::idForKeyCode(event.keyCode))
        machine.input().keyDown(*id);

    // Ctrl+Alt gives the mouse back, as a VM does. Both still reach the guest.
    if (captured && event.modifiers.control && event.modifiers.alt)
        releaseMouse();
}

void PcView::keyUp(const Graphics::KeyEvent& event)
{
    if (auto id = Keys::idForKeyCode(event.keyCode))
        machine.input().keyUp(*id);
}

// macOS reports Shift, Control and Option only as modifier state, never as key
// events (eacp Keyboard.h), so their changes become key events here; elsewhere
// they arrive as keys and this changes nothing that keyDown has not.
void PcView::syncModifiers()
{
#if defined(__APPLE__)
    auto* window = getWindow();

    if (!window)
        return;

    auto now = window->getModifiers();
    auto sync = [&](bool was, bool is, const char* code)
    {
        if (was == is)
            return;

        auto id = *Keys::idForCodeName(code);

        if (is)
            machine.input().keyDown(id);
        else
            machine.input().keyUp(id);
    };

    sync(modifiers.shift, now.shift, "ShiftLeft");
    sync(modifiers.control, now.control, "ControlLeft");
    sync(modifiers.alt, now.alt, "AltLeft");

    if (captured && now.control && now.alt && !(modifiers.control && modifiers.alt))
        releaseMouse();

    modifiers = now;
#endif
}

// ---- Mouse -----------------------------------------------------------------

void PcView::mouseDown(const Graphics::MouseEvent& event)
{
    focus();

    if (!captured)
    {
        if (event.button != Graphics::MouseButton::Left)
            return;

        // A bezel key sinks while held, and acts when released over it.
        if (auto button = crt.buttonAt(event.pos, viewSize()))
        {
            heldButton = button;
            crt.press(*button, nowMs() / 1000.0);
            onKeySound(materialOf(*button), false);
            return;
        }

        // A click on the screen captures; it is not a click in the guest (main.js).
        if (!crt.screenContains(event.pos, viewSize()))
            return;

        if (auto* window = getWindow())
        {
            window->setMouseLocked(true);
            captured = true;
            machine.input().setPointerLocked(true);
        }
        return;
    }

    machine.input().mouseButton(buttonBit(event.button), true);
}

void PcView::mouseUp(const Graphics::MouseEvent& event)
{
    if (heldButton)
    {
        auto button = *heldButton;
        heldButton.reset();
        crt.release();
        onKeySound(materialOf(button), true);

        if (crt.buttonAt(event.pos, viewSize()) == button)
            onButton(button);

        return;
    }

    machine.input().mouseButton(buttonBit(event.button), false);
}

void PcView::mouseMoved(const Graphics::MouseEvent& event)
{
    mouseMotion(event);
}

void PcView::mouseDragged(const Graphics::MouseEvent& event)
{
    mouseMotion(event);
}

void PcView::mouseMotion(const Graphics::MouseEvent& event)
{
    if (captured)
        machine.input().mouseMoved(event.rawDelta.x, event.rawDelta.y);
}

void PcView::releaseMouse()
{
    if (!captured)
        return;

    captured = false;

    if (auto* window = getWindow())
        window->setMouseLocked(false);

    machine.input().setPointerLocked(false);
    machine.input().releaseAll();
}

void PcView::focusLost()
{
    releaseMouse();
    machine.input().releaseAll();
    modifiers = {};
}

// ---- Disks -----------------------------------------------------------------

bool PcView::fileDragEnter(const Vector<std::string>& files, Graphics::Point)
{
    return !files.empty();
}

void PcView::filesDropped(const Vector<std::string>& files, Graphics::Point)
{
    if (!files.empty())
        mountFile(files[0], DriveTarget::Auto, true);
}

bool PcView::mountFile(const std::string& path, DriveTarget target, bool restart)
{
    auto bytes = readFile(path);

    if (!bytes || bytes->empty())
    {
        std::fprintf(stderr, "pc-shader: could not read %s\n", path.c_str());
        return false;
    }

    machine.mount(*bytes, target, std::filesystem::path(path).filename().string());

    if (restart)
        machine.reset();

    return true;
}
} // namespace PcShader
