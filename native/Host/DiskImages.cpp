#include "DiskImages.h"

#include <algorithm>
#include <fstream>

namespace PcShader
{
PreparedImage prepareImage(std::span<const std::uint8_t> raw, DriveTarget target)
{
    auto size = raw.size();
    auto rounded = (size + 3u) / 4u * 4u;
    auto isHdd = target == DriveTarget::C || (target == DriveTarget::Auto && size > floppyBufBytes);

    auto image = PreparedImage {};
    image.drive = isHdd ? Drive::C : Drive::A;
    image.byteOffset = driveOffset(image.drive);

    auto cap = static_cast<std::size_t>(isHdd ? hddBufBytes : floppyBufBytes);
    auto kept = std::min(cap, rounded);
    image.bytes.assign(kept, 0);
    std::copy_n(raw.begin(), std::min(size, kept), image.bytes.begin());

    image.reportedBytes = static_cast<std::uint32_t>(isHdd ? kept : std::min(size, kept));
    return image;
}

std::vector<std::string> imageExtensions(Drive drive)
{
    if (drive == Drive::A)
        return {"img", "ima", "flp", "bin", "dsk"};

    return {"img", "vhd", "raw", "hd", "dsk"};
}

std::optional<std::vector<std::uint8_t>> readFile(const std::filesystem::path& path)
{
    auto file = std::ifstream(path, std::ios::binary);

    if (!file)
        return std::nullopt;

    auto bytes = std::vector<std::uint8_t>(std::istreambuf_iterator<char>(file), {});

    if (file.bad())
        return std::nullopt;

    return bytes;
}

bool writeFile(const std::filesystem::path& path, std::span<const std::uint8_t> bytes)
{
    auto file = std::ofstream(path, std::ios::binary | std::ios::trunc);

    if (!file)
        return false;

    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(file);
}
} // namespace PcShader
