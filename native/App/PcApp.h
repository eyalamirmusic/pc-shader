#pragma once

// The app: the window, the emulator core, the Machine around it, the audio
// output and the menus. Built by Apps::run once the event loop is up.
//
// With the EDSL kernels linked, the window opens on a LoadingCore (a progress
// bar on the tube) while KernelLoader builds the GPU core off the main
// thread; the GPU core is swapped in and boots when it is ready, or FakeCore
// if it cannot come up. --smoke and --crt-snapshot count from the swap.
//
// Command line:
//   --smoke [N]   run N display refreshes (default 120), print a line, quit
//   --no-audio    no audio device; the emulator runs on the wall clock
//   --crt-snapshot PATH [N]
//                 after N refreshes (default 60), render the monitor scene to
//                 the PNG at PATH and quit

#include "AudioOutput.h"
#include "PcView.h"

#include <EmulatorCore.h>
#include <FakeCore.h>
#include <LoadingCore.h>
#include <Machine.h>
#include <PcmRing.h>

#include <eacp/Graphics/Menu/Menu.h>
#include <eacp/Graphics/Window/Window.h>

#include <memory>
#include <string>

namespace PcShader
{
class GpuCore;
class KernelLoader;

struct Options
{
    int smokeFrames = -1;
    bool audio = true;
    std::string snapshotPath;
    int snapshotFrames = 60;

    static Options fromCommandLine();
};

class PcApp
{
public:
    PcApp();
    ~PcApp();

private:
    void boot();
    void loadBios();
    void buildMenus();
    void chooseDisk(Drive drive);
    void saveDisk(Drive drive);
    void pressButton(int material, bool released = false);
    void bezelButton(CrtButton button);
    void degauss();
    void startKernels();
    void useCore(std::unique_ptr<EmulatorCore> next, GpuCore* gpu);
    void armTestModes();

    Options options = Options::fromCommandLine();

    std::unique_ptr<EmulatorCore> core;
    std::unique_ptr<KernelLoader> loader;
    PcmRing ring;
    Machine machine;
    std::unique_ptr<AudioOutput> audio;

    // The view before the window, as in eacp's own apps: the window is torn
    // down first, while its content view still exists.
    PcView view;
    eacp::Graphics::Window window;
};
} // namespace PcShader
