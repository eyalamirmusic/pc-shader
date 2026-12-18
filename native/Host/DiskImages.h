#pragma once

// Disk images: main.js loadDiskFile / saveGpuDisk / the default disks, minus
// the GPU writes. The unified disk buffer holds A: at byte 0 (up to 2.88 MB)
// and C: at 3 MB (up to 16 MB); the packet tells the guest how many bytes of
// each are real (floppyBytes, hddBytes).

#include "Layouts.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace PcShader
{
enum class Drive
{
    A,
    C
};

enum class DriveTarget
{
    A,
    C,
    Auto // C: when the image is larger than the floppy buffer (a drop)
};

struct PreparedImage
{
    Drive drive = Drive::A;
    std::uint32_t byteOffset = 0;      // into the disk buffer
    std::vector<std::uint8_t> bytes;   // zero-padded to whole words, capped
    std::uint32_t reportedBytes = 0;   // what the packet's floppy/hddBytes says
};

// main.js loadDiskFile: A: keeps the image's own length (capped), C: its
// word-rounded length (capped to 16 MB).
PreparedImage prepareImage(std::span<const std::uint8_t> raw, DriveTarget target);

// main.js saveGpuDisk: whole 512-byte sectors only; 0 saves nothing.
inline std::uint32_t savableBytes(std::uint32_t bytes)
{
    return bytes - bytes % 512u;
}

inline std::uint32_t driveOffset(Drive drive)
{
    return drive == Drive::A ? 0u : hddByteOffset;
}

inline const char* defaultSaveName(Drive drive)
{
    return drive == Drive::A ? "floppy_a.img" : "hdd_c.img";
}

// The extensions panel.js offers for each drive.
std::vector<std::string> imageExtensions(Drive drive);

std::optional<std::vector<std::uint8_t>> readFile(const std::filesystem::path& path);
bool writeFile(const std::filesystem::path& path, std::span<const std::uint8_t> bytes);
} // namespace PcShader
