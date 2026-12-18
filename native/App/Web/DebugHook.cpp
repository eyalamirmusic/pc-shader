#include "DebugHook.h"

#ifdef __EMSCRIPTEN__

#include "../AudioOutput.h"

#include <Gpu/GpuCore.h>
#include <Gpu/WebReadback.h>
#include <Machine.h>

#include <emscripten/emscripten.h>

#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace PcShader::WebDebug
{
namespace
{
struct Hook
{
    Machine* machine = nullptr;
    GpuCore* gpu = nullptr;
    AudioOutput* audio = nullptr;

    // Bytes from the page for loadFloppyBytes.
    std::vector<std::uint8_t> disk;

    // The one buffer read in flight (the page serialises them).
    std::unique_ptr<WebReadback> read;
    std::vector<std::uint8_t> readData;
    std::uint32_t readBytes = 0;
    int readStatus = -1; // 0 pending, 1 done, -1 failed or none
};

Hook& hook()
{
    static Hook instance;
    return instance;
}

bool ready()
{
    return hook().machine != nullptr && hook().gpu != nullptr;
}
} // namespace

void attach(Machine* machine, GpuCore* gpu, AudioOutput* audio)
{
    auto& h = hook();
    h.machine = machine;
    h.gpu = gpu;
    h.audio = audio;
    h.read.reset();
    h.readStatus = -1;
}
} // namespace PcShader::WebDebug

using namespace PcShader;
using WebDebug::hook;

extern "C" {

EMSCRIPTEN_KEEPALIVE int pcdbg_ready()
{
    return WebDebug::ready() ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE void pcdbg_set_auto_loop(int on)
{
    if (hook().machine)
        hook().machine->pacer().setAutoLoop(on != 0);
}

// main.js setSpeed: 0 is auto, otherwise fixed cycles per sample.
EMSCRIPTEN_KEEPALIVE void pcdbg_set_speed(std::uint32_t cyclesPerSample)
{
    if (hook().machine)
        hook().machine->pacer().setSpeed(cyclesPerSample);
}

// One packet of `samples` (main.js stepGpuFrame); 0 when it was not sent.
// The page keeps fewer than GpuCore::ringSize in flight (pcdbg_pending), since
// on the web a packet pushed out of a full ring loses its readback.
EMSCRIPTEN_KEEPALIVE int pcdbg_step(std::uint32_t samples)
{
    if (!WebDebug::ready() || samples < 1 || samples > audioBufFloats)
        return 0;

    hook().machine->step(samples);
    return 1;
}

EMSCRIPTEN_KEEPALIVE int pcdbg_pending()
{
    return hook().gpu ? hook().gpu->pending() : 0;
}

EMSCRIPTEN_KEEPALIVE int pcdbg_ring_size()
{
    return GpuCore::ringSize;
}

// A scancode byte for the guest keyboard (main.js kbdQueue).
EMSCRIPTEN_KEEPALIVE void pcdbg_push_event(std::uint32_t event)
{
    if (hook().machine)
        hook().machine->input().pushEvent(event);
}

EMSCRIPTEN_KEEPALIVE void pcdbg_set_mouse(double dx, double dy, std::uint32_t buttons)
{
    if (!hook().machine)
        return;

    hook().machine->input().mouseMoved(dx, dy);
    hook().machine->input().setMouseButtons(buttons);
}

EMSCRIPTEN_KEEPALIVE void pcdbg_set_mouse_abs(double nx, double ny, std::uint32_t buttons)
{
    if (!hook().machine)
        return;

    hook().machine->input().mouseAbsolute(nx, ny);
    hook().machine->input().setMouseButtons(buttons);
}

// Space for a floppy image the page copies in, then pcdbg_load_floppy.
EMSCRIPTEN_KEEPALIVE std::uint8_t* pcdbg_disk_buffer(std::uint32_t bytes)
{
    hook().disk.assign(bytes, 0);
    return hook().disk.data();
}

// Mounts the copied image in A: and resets (main.js loadFloppyBytes).
EMSCRIPTEN_KEEPALIVE int pcdbg_load_floppy()
{
    auto& h = hook();

    if (!WebDebug::ready() || h.disk.empty())
        return 0;

    h.machine->mount(h.disk, DriveTarget::A, "debug.img");
    h.machine->reset();
    h.disk = {};
    return 1;
}

// Starts reading `bytes` at `offset` of a GPU buffer (BufferId: 0 State,
// 1 Mem, 2 VgaVram, 4 Audio), behind every packet already submitted.
// 1 when started; then poll pcdbg_read_status and take pcdbg_read_data.
EMSCRIPTEN_KEEPALIVE int pcdbg_read(int buffer, std::uint32_t offset, std::uint32_t bytes)
{
    auto& h = hook();
    h.readStatus = -1;
    h.readData.clear();

    if (!WebDebug::ready() || bytes == 0 || (offset & 3u) != 0)
        return 0;

    if (buffer != int(BufferId::State) && buffer != int(BufferId::Mem)
        && buffer != int(BufferId::VgaVram) && buffer != int(BufferId::Audio))
        return 0;

    auto& source = h.gpu->buffers()[static_cast<BufferId>(buffer)];
    auto words = (std::int64_t {bytes} + 3) & ~std::int64_t {3};

    if (std::int64_t {offset} + words > source.size())
        return 0;

    h.read = std::make_unique<WebReadback>(h.gpu->gpuDevice(), words);
    h.readBytes = bytes;
    h.readStatus = 0;
    h.read->request(source, words, offset);
    return 1;
}

EMSCRIPTEN_KEEPALIVE int pcdbg_read_status()
{
    auto& h = hook();

    if (h.readStatus != 0 || !h.read || !h.read->ready())
        return h.readStatus;

    h.readData.assign(h.readBytes, 0);
    h.readStatus = h.read->read(h.readData.data(), h.readBytes, 0) ? 1 : -1;
    h.read->release();
    return h.readStatus;
}

EMSCRIPTEN_KEEPALIVE const std::uint8_t* pcdbg_read_data()
{
    return hook().readData.data();
}

// The PcState word holding: 0 cs, 1 ip, 2 halted, 3 cycles (low),
// 4 instructions (low), 5 instructions (high), 6 the CRTC registers.
EMSCRIPTEN_KEEPALIVE int pcdbg_state_index(int which)
{
    if (!hook().gpu)
        return -1;

    auto layout = hook().gpu->stateLayout();
    std::uint32_t words[] = {layout.cs, layout.ip, layout.halted, layout.cyclesLo,
                             layout.instructionsLo, layout.instructionsHi, layout.vgaCrtc};
    return which >= 0 && which < int(std::size(words)) ? int(words[which]) : -1;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t pcdbg_audio_underruns()
{
    return hook().machine ? hook().machine->audioStatus().underruns : 0;
}

EMSCRIPTEN_KEEPALIVE int pcdbg_audio_running()
{
    return hook().machine && hook().machine->isAudioEnabled() && hook().audio && hook().audio->isRunning() ? 1 : 0;
}
}

#endif
