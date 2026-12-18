#pragma once

// The window's contents: the emulator's screen, and its host.
//
// update() runs the Machine once per display refresh (pacing, packets, PCM to
// the audio output); render() draws the guest's screen - through the GPU
// core's vga_render kernel when the EDSL kernels are linked, else FakeCore's
// CPU framebuffer as a texture. Keys and the mouse go to the Machine's input:
// a click captures the mouse (pointer lock, raw device deltas), Ctrl+Alt or
// focus loss releases it, and focus loss also releases every held key. A disk
// image dropped on the view is mounted (C: when larger than a floppy) and the
// PC restarts.

#include "AudioOutput.h"
#include "ScreenShader.h"

#include <Machine.h>

#if PCSHADER_HAS_KERNELS
#include <Gpu/GpuCore.h>
#endif

#include <eacp/GPU/GPU.h>

#include <functional>
#include <optional>

namespace PcShader
{
class PcView final : public eacp::GPU::GPUView
{
public:
    PcView(Machine& machine, AudioOutput* audio);

#if PCSHADER_HAS_KERNELS
    // Draw through the GPU core rather than a CPU framebuffer.
    void setGpuCore(GpuCore* core)
    {
        gpuCore = core;
        if (gpuCore)
            gpuCore->setDisplaySampleCount(sampleCount());
    }
#endif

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

    // --smoke: quit after this many refreshes, printing what ran.
    void quitAfter(int refreshes) { smokeFrames = refreshes; }

    // The disk-image drop and the menus both end up here.
    bool mountFile(const std::string& path, DriveTarget target, bool restart);

private:
    void syncModifiers();
    void mouseMotion(const eacp::Graphics::MouseEvent& event);
    void reportStatus();
    void drawFramebuffer(eacp::GPU::Frame& frame);

    Machine& machine;
    AudioOutput* audio;

#if PCSHADER_HAS_KERNELS
    GpuCore* gpuCore = nullptr;
#endif

    ScreenShader shader;
    std::optional<eacp::GPU::Texture> screen;
    std::uint64_t screenVersion = 0;

    bool captured = false;
    eacp::Graphics::ModifierKeys modifiers;

    int refreshes = 0;
    int smokeFrames = -1;
    double statusTime = 0;
    double smokeStart = 0;
};
} // namespace PcShader
