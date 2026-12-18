#pragma once

// The host's input packet into the machine state: pc_cpu.wgsl's
// ingest_host_input (and ingest_key) as an EACP shader-EDSL compute kernel.
//
// The web version calls it at the top of `main` / cold_init on a packet's
// first dispatch. Here it is its own one-thread kernel, dispatched in the
// same (serial) compute pass just before PcCpuKernel, so the interpreter
// kernel stays untouched: it works on PcState (St::) directly, before
// PcCpuKernel loads its HotState copy from there.
//
// What it does, per first-dispatch packet:
//   - the RTC (BCD year/month/day, hour/minute/second, weekday);
//   - the VGA frame counter (the text cursor's blink clock);
//   - the disk geometry from the mounted image sizes, and the boot drive;
//   - up to 32 key events into the keyboard FIFO, physical keys through the
//     XT set 1 table (`keyTable`, uploaded once by the host: xtKeyTable()).
// Not ported: the mouse (the kernel has no UART, serial mouse or INT 33h
// registers yet, so nothing would read it) and display_start/display_changes
// (no state fields for them yet).

#include "PcLayout.h"

#include <eacp/GPU/GPU.h>

#include <array>
#include <cstdint>

namespace PcShader
{
using namespace eacp::GPU;

// The packet words the ingest reads (pc_cpu.wgsl InputFrame; the host's
// InputPacket in Host/Layouts.h, which InterpreterKernels.cpp checks these
// against at compile time).
namespace InWord
{
inline constexpr unsigned kbdCount = 0;
inline constexpr unsigned keys = 1; // 32
inline constexpr unsigned year = 40;
inline constexpr unsigned month = 41;
inline constexpr unsigned day = 42;
inline constexpr unsigned weekday = 46;
inline constexpr unsigned isFirstDispatch = 47;
inline constexpr unsigned bootDrive = 49;
inline constexpr unsigned floppyBytes = 50;
inline constexpr unsigned hddBytes = 51;
inline constexpr unsigned hour = 52;
inline constexpr unsigned minute = 53;
inline constexpr unsigned second = 54;
inline constexpr unsigned maxKeys = 32;
} // namespace InWord

// pc_cpu.wgsl XT_KEYS: the XT set 1 make code of physical key 256 + i
// (> 0xFF: an E0-prefixed key).
inline constexpr unsigned xtKeyCount = 99;
const std::array<std::uint32_t, xtKeyCount>& xtKeyTable();

struct PcIngestKernel final : ComputeProgram
{
    PcIngestKernel();

    void define() override;

    Uniform<UIntOutputBuffer> st; // PcState words (St::)
    Uniform<UIntInputBuffer> input; // the packet (In::)
    Uniform<UIntInputBuffer> keyTable; // xtKeyTable()
    EACP_SHADER(st, input, keyTable)
};
} // namespace PcShader
