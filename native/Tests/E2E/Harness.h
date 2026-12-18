#pragma once

// The end-to-end harness: the native counterpart of window.__pcDebug, which
// test/verify_gpu.mjs drives through Chrome. It runs the real GPU core (the
// EDSL kernels) under the host's Machine, with no window and no audio device,
// and gives the scenarios (Main.cpp) what the web suite reads:
//   - deterministic stepping (stepFrames): a virtual clock advanced one 60 Hz
//     frame per tick, so the Pacer submits one 800-sample packet a tick at
//     the fixed speed setSpeed() picks (verify_gpu.mjs uses 340);
//   - real-time running: the wall clock, auto pacing, and optionally a
//     simulated audio device draining the PCM ring at 48 kHz on its own
//     thread, so underruns are counted as the AudioWorklet counts them;
//   - raw scancodes, absolute mouse, the text screen, registers, VRAM, the
//     last packet's PCM, a per-packet trace of the CRTC start address
//     (startDisplayTrace), and the rendered 640 x 480 vga target.

#include <EmulatorCore.h>
#include <Machine.h>
#include <PcmRing.h>

#include <Gpu/GpuCore.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace PcShader::E2E
{
double wallMs();

std::vector<std::uint8_t> readFile(const std::string& path);

// verify_gpu.mjs textToScancodes: XT set 1 make + break per character, ':'
// as Shift + ';'.
std::vector<std::uint32_t> textToScancodes(std::string_view text);

struct TraceEntry
{
    double time = 0;        // wall ms when the packet completed
    std::uint32_t page = 0; // CRTC start address (cr 0x0C << 8 | cr 0x0D)
    std::uint64_t seq = 0;  // packet sequence number
};

// AX CX DX BX SP BP SI DI, the first eight PcState words in both the web and
// the native layouts (main.js readState), plus the guest report.
struct Registers
{
    std::uint32_t ax = 0, cx = 0, dx = 0, bx = 0, sp = 0, bp = 0, si = 0, di = 0;
    GuestStatus status;
};

class Harness
{
public:
    Harness();
    ~Harness();

    struct Options
    {
        // Replaces disks/freedos.img on A: (a raw image, e.g. a boot sector).
        std::vector<std::uint8_t> floppy;
        bool mountFloppy = true;
        bool mountHdd = true;
    };

    // The GPU core, the BIOS and the disks. False (and `error`) when the GPU
    // core cannot come up: the suite needs the real kernels.
    bool start(const Options& options, std::string& error);

    // ---- __pcDebug --------------------------------------------------------
    void setSpeed(std::uint32_t cps) { machine->pacer().setSpeed(cps); }
    void pushScancodes(const std::vector<std::uint32_t>& codes);
    void setMouseAbs(double nx, double ny, std::uint32_t buttons);

    // Deterministic: `count` packets, one per virtual 60 Hz tick, each
    // delivered before the next tick (__pcDebug.stepFrames).
    void stepFrames(int count);

    // verify_gpu.mjs typeLine: four scancodes, then two frames.
    void typeLine(std::string_view text);

    // verify_gpu.mjs waitForText: up to maxSteps of framesPerStep frames,
    // reading the text screen after each. The screen, or nullopt on timeout.
    std::optional<std::string> waitForText(const std::function<bool(const std::string&)>& predicate,
                                           int maxSteps,
                                           int framesPerStep);

    std::string textScreen();
    Registers registers();
    std::vector<std::uint32_t> readVram();
    const std::vector<float>& lastPcm() const { return pcm; }

    // The guest's screen as vga_render draws it for the monitor: 640 x 480
    // RGBA8, `rows` active rows from the top (the alpha of the first pixel).
    std::vector<std::uint8_t> renderScreen(int& rows);

    // renderScreen saved as an opaque PNG (verify_gpu.mjs saveShot).
    void saveShot(const std::string& path);

    // ---- Real time --------------------------------------------------------
    // Starts the simulated audio device (48 kHz, 480-sample callbacks).
    void startAudio();
    bool audioRunning() const { return audioThread.joinable(); }
    std::uint32_t audioUnderruns() const { return ring.status().underruns; }

    // Runs display refreshes at 60 Hz of wall time for `ms`, or until `stop`
    // returns true (checked after each refresh). True when `stop` fired.
    bool runRealtime(double ms, const std::function<bool()>& stop = {});

    void startDisplayTrace();
    std::vector<TraceEntry> stopDisplayTrace();

    Machine& machineRef() { return *machine; }
    std::uint64_t packets() const { return machine ? machine->packetsSubmitted() : 0; }

private:
    class TracingCore;

    void settle();
    void useWallClock();

    std::unique_ptr<GpuCore> gpu;
    std::unique_ptr<TracingCore> core;
    PcmRing ring;
    std::unique_ptr<Machine> machine;
    StateLayout layout;

    bool realtime = false;
    double virtualMs = 0;
    double wallBias = 0;

    std::vector<float> pcm;
    bool tracing = false;
    std::vector<TraceEntry> trace;

    std::atomic<bool> audioStop {false};
    std::thread audioThread;

    struct Display;
    std::unique_ptr<Display> display;
};
} // namespace PcShader::E2E
