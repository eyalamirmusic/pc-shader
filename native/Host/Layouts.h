#pragma once

// Every data layout the host shares with the emulator's GPU code, in one
// place. The source of truth is the WGSL (../../shaders/*.wgsl) and the web
// host (../../main.js) until the EDSL port replaces them; each block below
// names the lines it mirrors, and the static_asserts pin sizes and offsets so
// a drift shows up as a compile error rather than a corrupted packet.

#include <array>
#include <cstddef>
#include <cstdint>

namespace PcShader
{
// ---- Buffer sizes (main.js, top of file) ----------------------------------

// Up to a 2.88 MB floppy in drive A:.
inline constexpr std::uint32_t floppyBufBytes = 2949120;
// C: starts 3 MB into the unified disk buffer (pc_cpu.wgsl HDD_WORD_OFF * 4).
inline constexpr std::uint32_t hddByteOffset = 3u * 1024u * 1024u;
inline constexpr std::uint32_t hddBufBytes = 16u * 1024u * 1024u;
inline constexpr std::uint32_t diskBufBytes = hddByteOffset + hddBufBytes;
// 1 MB PC address space + 2 MB LIM EMS (128 x 16 KB pages).
inline constexpr std::uint32_t pcMemBytes = 3u * 1024u * 1024u;
// The memory buffer also holds the per-address profile (HEAT, 4 MB) and the
// translation table (16 KB) after the PC's memory (main.js memBuf,
// translator.js HEAT/META/TABLE).
inline constexpr std::uint32_t memBufBytes = pcMemBytes + 4u * 1024u * 1024u + 16384u;
inline constexpr std::uint32_t vgaVramBytes = 256u * 1024u; // 4 planes
inline constexpr std::uint32_t stateBufBytes = 16384;       // PcState
inline constexpr std::uint32_t uopBufBytes = 32u * 1024u * 1024u;
inline constexpr std::uint32_t audioBufFloats = 4096;
inline constexpr std::uint32_t audioBufBytes = audioBufFloats * 4u;
inline constexpr std::uint32_t inputU32Count = 64;
inline constexpr std::uint32_t biosBytes = 65536;
inline constexpr std::uint32_t biosLoadAddress = 0xF0000;

// fast_exec.wgsl: `mem: array<u32, 0x1c1000>` and `uops: array<vec4<u32>, 0x200000>`.
static_assert(memBufBytes == 0x1c1000u * 4u, "memBuf must match fast_exec.wgsl's mem array");
static_assert(uopBufBytes == 0x200000u * 16u, "uopBuf must match fast_exec.wgsl's uops array");
// fast_exec.wgsl: `vga_vram: array<u32, 65536>`.
static_assert(vgaVramBytes == 65536u * 4u);
// pc_cpu.wgsl: `const HDD_WORD_OFF: u32 = 786432u; // 3 MB / 4 bytes`.
static_assert(hddByteOffset == 786432u * 4u);

// ---- Pacing constants (main.js) -------------------------------------------

inline constexpr std::uint32_t autoStartCyclesPerSample = 80; // AUTO_START
inline constexpr std::uint32_t jitSlots = 30;                 // JIT_SLOTS
inline constexpr std::uint32_t audioLeadSamples = 2400;       // AUDIO_LEAD, 50 ms
inline constexpr std::uint32_t sampleRate = 48000;
inline constexpr std::uint32_t packetSamples = 800;           // one 60 Hz frame
inline constexpr std::uint32_t maxPacketSamples = audioBufFloats;

// ---- InputFrame (pc_cpu.wgsl `struct InputFrame`, main.js buildInputFrame) -
//
// 64 u32 words, written once per dispatch chunk. Field order and types are
// the WGSL struct's; the word index each field sits at is what main.js writes
// (inputU32[n] / inputI32[n] / inputF32[n]).

namespace KeyEvents
{
// pc_cpu.wgsl ingest_key: 0..255 are raw scancode bytes, 256 + i is a
// physical key (XT_KEYS[i]), 512 marks a release, 1024 is Ctrl+Alt+Del.
inline constexpr std::uint32_t firstPhysicalKey = 256;
inline constexpr std::uint32_t releaseBit = 512;
inline constexpr std::uint32_t ctrlAltDel = 1024;
} // namespace KeyEvents

inline constexpr std::uint32_t maxKeysPerPacket = 32;

struct InputPacket
{
    std::uint32_t kbdCount = 0;                         // word 0
    std::array<std::uint32_t, maxKeysPerPacket> keys {}; // words 1..32
    std::int32_t mouseDx = 0;                           // 33
    std::int32_t mouseDy = 0;                           // 34
    std::uint32_t mouseButtons = 0;                     // 35: 1 left, 2 right, 4 middle
    std::uint32_t mouseAbsX = 0;                        // 36: 0..65535
    std::uint32_t mouseAbsY = 0;                        // 37
    std::uint32_t mouseMode = 0;                        // 38: 0 absolute, 1 pointer lock
    std::uint32_t mouseHasMove = 0;                     // 39
    std::uint32_t year = 0;                             // 40
    std::uint32_t month = 0;                            // 41: 1..12
    std::uint32_t day = 0;                              // 42
    std::uint32_t cyclesPerSample = 0;                  // 43: speed mode when auto-paced
    std::uint32_t dispatchSamples = 0;                  // 44
    std::uint32_t audioOffset = 0;                      // 45
    std::uint32_t weekday = 0;                          // 46: 0 = Sunday
    std::uint32_t isFirstDispatch = 0;                  // 47
    std::uint32_t resetRequest = 0;                     // 48
    std::uint32_t bootDrive = 0;                        // 49: 0x00 A:, 0x80 C:
    std::uint32_t floppyBytes = 0;                      // 50
    std::uint32_t hddBytes = 0;                         // 51
    std::uint32_t hour = 0;                             // 52
    std::uint32_t minute = 0;                           // 53
    std::uint32_t second = 0;                           // 54
    std::uint32_t phase = 0;                            // 55: translator phase (5 = off)
    std::uint32_t audio = 0;                            // 56: audio enabled
    std::uint32_t lowAudio = 0;                         // 57
    std::uint32_t audioDrop = 0;                        // 58: 1 low, 2 underrun
    float backlogMs = 0.f;                              // 59 (accumMs)
    float serviceMs = 0.f;                              // 60
    std::uint32_t completions = 0;                      // 61
    float queuedMs = 0.f;                               // 62
    std::uint32_t resetSpeed = 0;                       // 63
};

static_assert(sizeof(InputPacket) == inputU32Count * 4u, "InputFrame is 256 bytes");
static_assert(offsetof(InputPacket, keys) == 1 * 4);
static_assert(offsetof(InputPacket, mouseDx) == 33 * 4);
static_assert(offsetof(InputPacket, mouseHasMove) == 39 * 4);
static_assert(offsetof(InputPacket, year) == 40 * 4);
static_assert(offsetof(InputPacket, cyclesPerSample) == 43 * 4);
static_assert(offsetof(InputPacket, weekday) == 46 * 4);
static_assert(offsetof(InputPacket, bootDrive) == 49 * 4);
static_assert(offsetof(InputPacket, hour) == 52 * 4);
static_assert(offsetof(InputPacket, phase) == 55 * 4);
static_assert(offsetof(InputPacket, backlogMs) == 59 * 4);
static_assert(offsetof(InputPacket, resetSpeed) == 63 * 4);

// Translator phases (translator.js IDLE..COMPACT, pc_cpu.wgsl profile_request);
// 5 is what main.js sends when the loop is driven by hand (no translator).
enum class TranslatorPhase : std::uint32_t
{
    Idle = 0,
    Profile = 1,
    Busy = 2,
    Full = 3,
    Compact = 4,
    Manual = 5,
};

// ---- Indirect args and the pacing report (pc_cpu.wgsl CompFinArgs) --------

struct DispatchArgs // pc_cpu.wgsl `struct DispatchArgs`
{
    std::uint32_t x = 0, y = 0, z = 0, pad = 0;
};
static_assert(sizeof(DispatchArgs) == 16);

// What cold_finish leaves for the host after one packet: the 20 bytes main.js
// reads back at ind_cf + 24 (`[request, ready, slots, clock, packet]`).
struct Report
{
    std::uint32_t request = 0;   // translator request: 0 none, 1 start, 2 early, 3 full, 4 rebuild
    std::uint32_t confirmed = 0; // the installed translation runs ("ready")
    std::uint32_t slots = jitSlots;              // JIT slots the next packet needs
    std::uint32_t clock = autoStartCyclesPerSample; // auto-paced cycles per sample
    std::uint32_t samples = packetSamples;       // next packet's PCM length (800 or 640)
};
static_assert(sizeof(Report) == 20, "the pacing report is 20 bytes");

struct CompFinArgs // pc_cpu.wgsl `struct CompFinArgs`
{
    std::uint32_t compX = 0, compY = 0, compZ = 0;
    std::uint32_t finX = 0, finY = 0, finZ = 0;
    Report report;
};
static_assert(sizeof(CompFinArgs) == 44);
static_assert(offsetof(CompFinArgs, report) == 24, "main.js reads the report at ind_cf + 24");
inline constexpr std::uint32_t reportOffset = offsetof(CompFinArgs, report);
inline constexpr std::uint32_t finishArgsOffset = offsetof(CompFinArgs, finX); // dispatchIndirect(indCompFinBuf, 12)

// ---- vga_render.wgsl `struct RenderUniform` -------------------------------

struct RenderUniform
{
    float canvasW = 1280.f;
    float canvasH = 960.f;
    std::uint32_t crtEffect = 1; // 0 flat, 1 CRT, 2 drawn into the monitor scene
    std::uint32_t pad0 = 0;
};
static_assert(sizeof(RenderUniform) == 16);

// ---- PcState words ---------------------------------------------------------
//
// The host does not hard-code PcState offsets: the EDSL kernels flatten the
// state into their own word layout (Kernels/PcLayout.h St::), which is not
// the WGSL struct's. Whatever the host reads from the state buffer it reads
// at the offsets the kernels report (Gpu/InterpreterKernels.h StateLayout).

// ---- The buffer set and its bindings (main.js createBindGroup calls) ------

enum class BufferId : std::uint8_t
{
    State,        // pc-state, PcState
    Mem,          // pc-ram-rom (+ profile + translation table)
    VgaVram,      // vga-vram
    Disk,         // disk-floppy-hdd
    Audio,        // speaker-pcm, f32 x 4096
    Input,        // input-frame, InputPacket
    Uops,         // gpu-uop-cache
    IndCompFin,   // ind-comp-fin, CompFinArgs (indirect + report)
    IndFast,      // ind-fast, DispatchArgs
    IndCold,      // ind-cold, DispatchArgs
    ViewUniform,  // render-uniform, RenderUniform
    Count
};

inline constexpr std::size_t bufferCount = static_cast<std::size_t>(BufferId::Count);

inline constexpr std::array<std::uint32_t, bufferCount> bufferBytes {
    stateBufBytes,
    memBufBytes,
    vgaVramBytes,
    diskBufBytes,
    audioBufBytes,
    inputU32Count * 4u,
    uopBufBytes,
    sizeof(CompFinArgs),
    sizeof(DispatchArgs),
    sizeof(DispatchArgs),
    sizeof(RenderUniform),
};

inline constexpr std::array<const char*, bufferCount> bufferLabels {
    "pc-state", "pc-ram-rom", "vga-vram", "disk-floppy-hdd", "speaker-pcm",
    "input-frame", "gpu-uop-cache", "ind-comp-fin", "ind-fast", "ind-cold",
    "render-uniform",
};

struct Binding
{
    std::uint32_t slot;
    BufferId buffer;
};

// The pipelines, and the @binding each buffer sits at in their WGSL.
namespace Bindings
{
// uop_compile.wgsl compile_page
inline constexpr std::array<Binding, 5> compile {{
    {0, BufferId::Mem}, {1, BufferId::Uops}, {2, BufferId::State},
    {3, BufferId::IndFast}, {4, BufferId::IndCold},
}};
// fast_exec.wgsl fast_main (base and translated pipelines alike)
inline constexpr std::array<Binding, 7> fast {{
    {0, BufferId::State}, {1, BufferId::Mem}, {2, BufferId::Uops},
    {3, BufferId::Audio}, {4, BufferId::IndCompFin}, {6, BufferId::IndCold},
    {7, BufferId::VgaVram},
}};
// pc_cpu.wgsl cold_init
inline constexpr std::array<Binding, 7> coldInit {{
    {0, BufferId::State}, {1, BufferId::Mem}, {2, BufferId::VgaVram},
    {6, BufferId::Input}, {7, BufferId::IndCompFin}, {8, BufferId::IndFast},
    {9, BufferId::IndCold},
}};
// pc_cpu.wgsl cold_step
inline constexpr std::array<Binding, 7> coldStep {{
    {0, BufferId::State}, {1, BufferId::Mem}, {2, BufferId::VgaVram},
    {3, BufferId::Disk}, {5, BufferId::Audio}, {7, BufferId::IndCompFin},
    {8, BufferId::IndFast},
}};
// pc_cpu.wgsl cold_finish
inline constexpr std::array<Binding, 5> coldFinish {{
    {0, BufferId::State}, {1, BufferId::Mem}, {2, BufferId::VgaVram},
    {3, BufferId::Disk}, {5, BufferId::Audio},
}};
// vga_render.wgsl vs_main / fs_main
inline constexpr std::array<Binding, 3> render {{
    {0, BufferId::State}, {1, BufferId::VgaVram}, {2, BufferId::ViewUniform},
}};
} // namespace Bindings
} // namespace PcShader
