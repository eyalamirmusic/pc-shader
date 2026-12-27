#pragma once

// The window's contents: the emulator's screen, and its host.
//
// update() runs the Machine once per display refresh (pacing, packets, PCM to
// the audio output); render() draws the monitor scene (CrtScene.h) around the
// guest's screen - drawn by the GPU core's vga_render kernel into the scene's
// texture when the EDSL kernels are linked, else FakeCore's CPU framebuffer
// uploaded as a texture. A click on a bezel key presses it (onButton); keys and
// the mouse go to the Machine's input: a click on the screen captures the
// mouse (pointer lock, raw device deltas), Ctrl+Alt or
// focus loss releases it, and focus loss also releases every held key. A disk
// image dropped on the view is mounted (C: when larger than a floppy) and the
// PC restarts.

#include "AudioOutput.h"
#include "CrtScene.h"

#include <Machine.h>

#if PCSHADER_HAS_KERNELS
#include <Gpu/GpuCore.h>
#endif

#include <eacp/GPU/GPU.h>

#include <functional>
#include <optional>
#include <string>

namespace PcShader
{
class PcView final : public eacp::GPU::GPUView
{
public:
    PcView(Machine& machine, AudioOutput* audio);

#if PCSHADER_HAS_KERNELS
    // Draw through the GPU core rather than a CPU framebuffer: its screen goes
    // into the CRT scene's single-sampled RGBA8 vga target, which the tube samples.
    void setGpuCore(GpuCore* core)
    {
        gpuCore = core;
        if (gpuCore)
            gpuCore->setDisplayTarget(CrtScene::vgaFormat, 1);
    }
#endif

    // Shown in the title in place of the speed while not empty (the kernel
    // compile's stage).
    void setLoadingStatus(std::string text) { loadingStatus = std::move(text); }

    void update(eacp::Threads::FrameTime) override;
    void render(eacp::GPU::Frame& frame) override;

    void keyDown(const eacp::Graphics::KeyEvent& event) override;
    void keyUp(const eacp::Graphics::KeyEvent& event) override;
    void mouseDown(const eacp::Graphics::MouseEvent& event) override;
    void mouseUp(const eacp::Graphics::MouseEvent& event) override;
    void mouseMoved(const eacp::Graphics::MouseEvent& event) override;
    void mouseDragged(const eacp::Graphics::MouseEvent& event) override;

    bool fileDragEnter(const eacp::Vector<std::string>& files, eacp::Graphics::Point position) override;
    void filesDropped(const eacp::Vector<std::string>& files, eacp::Graphics::Point position) override;

    // The window lost key focus, or the user asked for the mouse back.
    void focusLost();
    void releaseMouse();

    // Status, for the window title: packets a second and the guest's clock.
    std::function<void(const std::string&)> onStatus = [](const std::string&) {};

    // While set, Esc calls it instead of reaching the guest (the loading
    // screen's skip key).
    std::function<void()> onSkip;

    // --smoke: quit after this many refreshes, printing what ran.
    void quitAfter(int frames) { smokeFrames = frames; }

    // --crt-snapshot: after this many refreshes (or 10 seconds, where nothing
    // drives refreshes, e.g. a headless or locked session), render the view to
    // a PNG and quit.
    void snapshotAfter(int refreshes, std::string path);

    // A bezel key was clicked (pressed and released over it).
    std::function<void(CrtButton)> onButton = [](CrtButton) {};

    // A bezel key went down or came back up: its click sound (SoundEffects.h).
    std::function<void(int material, bool released)> onKeySound = [](int, bool) {};

    // The tube's degauss wobble (its sound is the app's).
    void degauss();

    // The disk-image drop and the menus both end up here.
    bool mountFile(const std::string& path, DriveTarget target, bool restart);

private:
    void syncModifiers();
    void mouseMotion(const eacp::Graphics::MouseEvent& event);
    void reportStatus();
    CrtSource uploadFramebuffer();
    void takeSnapshot();
    eacp::Graphics::Point viewSize() const;

    Machine& machine;
    AudioOutput* audio;
    std::string loadingStatus;

#if PCSHADER_HAS_KERNELS
    GpuCore* gpuCore = nullptr;
#endif

    CrtScene crt;
    std::optional<eacp::GPU::Texture> screen;
    std::optional<CrtButton> heldButton;
    std::uint64_t screenVersion = 0;

    bool captured = false;
    eacp::Graphics::ModifierKeys modifiers;

    int refreshes = 0;
    // Every refresh since the window opened, and the time of the first: the
    // loading screen's rate shows the window never froze for the compile.
    int allRefreshes = 0;
    double firstRefresh = 0;
    int smokeFrames = -1;
    double statusTime = 0;
    double smokeStart = 0;
    int snapshotFrames = -1;
    int snapshotCount = 0;
    std::string snapshotPath;
};
} // namespace PcShader
