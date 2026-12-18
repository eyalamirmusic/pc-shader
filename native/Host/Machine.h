#pragma once

// The host's main loop around an EmulatorCore: main.js's stepGpuFrame, pump
// and loop wired together. Once per display refresh (frame) it reads the audio
// output's status into the Pacer, submits what the Pacer asks for - each
// packet split into dispatch chunks, each chunk's InputPacket built from the
// input queues, the disks and the pacing state - and on completion hands the
// PCM to the ring and the report back to the Pacer. Main thread only.

#include "DiskImages.h"
#include "EmulatorCore.h"
#include "InputState.h"
#include "Pacer.h"
#include "PcmRing.h"

#include <functional>
#include <string>

namespace PcShader
{
class Machine
{
public:
    using Clock = std::function<double()>; // milliseconds, monotonic

    Machine(EmulatorCore& core, PcmRing& ring, Clock clock = {});

    // The BIOS ROM and the default disks (main.js before its first frame).
    bool loadBios(std::span<const std::uint8_t> rom);
    void mount(std::span<const std::uint8_t> raw, DriveTarget target, std::string name);
    void unmount(Drive drive);

    // Runs on `core` from now on (the GPU core replacing the LoadingCore once
    // its kernels are built). The old core's packets in flight are completed
    // first, so the Pacer's count stays right. The mounted disks are copied
    // across from the old core (including any mounted while the loading
    // screen was up); the new core starts from power-on, so the caller loads
    // the BIOS again.
    void setCore(EmulatorCore& core);

    // One display refresh. `audioRunning` is the output device playing.
    void frame(bool audioRunning);

    // One packet of `samples` outside the pacer, as main.js's __pcDebug
    // stepFrames runs stepGpuFrame (tests, with setAutoLoop(false) and a
    // fixed setSpeed). The pacer neither counts nor times it; its PCM is
    // always read back (on the web the readback is the completion) and goes
    // to the output only while audio is enabled.
    void step(std::uint32_t samples) { submit(samples, audioEnabled, false); }

    // Whether submitted PCM goes to the audio output (main.js audioEnabled).
    void setAudioEnabled(bool enabled) { audioEnabled = enabled; }
    bool isAudioEnabled() const { return audioEnabled; }

    void reset();
    void ctrlAltDel() { input_.ctrlAltDel(); }
    void setBootDrive(Drive drive) { bootDrive = drive == Drive::A ? 0x00u : 0x80u; }
    Drive bootDriveSetting() const { return bootDrive == 0 ? Drive::A : Drive::C; }

    // Whole sectors of a drive, read back from the core, for saving.
    std::vector<std::uint8_t> diskContents(Drive drive);
    const std::string& diskName(Drive drive) const { return drive == Drive::A ? floppyName : hddName; }
    std::uint32_t diskBytes(Drive drive) const { return drive == Drive::A ? floppyBytes : hddBytes; }

    InputState& input() { return input_; }
    Pacer& pacer() { return pacer_; }
    EmulatorCore& core() { return *core_; }

    std::uint64_t packetsSubmitted() const { return submitted; }
    PcmRing::Status audioStatus() const { return ring.status(); }
    std::int64_t ringWritten() const { return ring.written(); }

    // Pumps a frame runs at most: the display callback's, then refills on
    // completions while audio plays.
    static constexpr int maxRefills = 4;

private:
    void readAudioStatus(bool playing);
    void submit(std::uint32_t samples, bool capture, bool paced = true);

    EmulatorCore* core_;
    PcmRing& ring;
    Clock now;

    InputState input_;
    Pacer pacer_;

    bool audioEnabled = true;
    bool resetPending = true;
    std::uint32_t bootDrive = 0x00;
    std::uint32_t floppyBytes = 0, hddBytes = 0;
    std::string floppyName, hddName;

    std::uint32_t seenUnderruns = 0;
    bool seenLow = false;
    int completedSincePump = 0;
    std::uint64_t submitted = 0;
};
} // namespace PcShader
