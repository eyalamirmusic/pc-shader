#pragma once

// What the app embeds with res_embed (App/CMakeLists.txt), shared with the
// web version: the BIOS, the default disks and the monitor's sounds.

#include <cstdint>
#include <span>

namespace PcShader::Assets
{
// Empty when the resource is not embedded.
std::span<const std::uint8_t> get(const char* name);

inline constexpr auto bios = "bios.bin";       // bios/bios.bin, 64 KB at 0xF0000
inline constexpr auto floppy = "freedos.img";  // disks/freedos.img, drive A:
inline constexpr auto hdd = "hdd.img";         // disks/hdd.img, drive C:
inline constexpr auto degauss = "degauss.bin"; // int16 PCM, 48 kHz
inline constexpr auto buttons = "buttons.bin"; // float32 clips, 32 kHz
} // namespace PcShader::Assets
