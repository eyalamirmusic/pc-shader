#include "GpuCore.h"

#include <algorithm>

namespace PcShader
{
GpuCore::GpuCore(std::unique_ptr<InterpreterKernels> kernelsToUse, eacp::GPU::Device& deviceToUse)
    : device(deviceToUse)
    , gpuBuffers(deviceToUse)
    , kernels(std::move(kernelsToUse))
{
}

bool GpuCore::prepare(std::string& error)
{
    if (!kernels)
    {
        error = "no interpreter kernels";
        return false;
    }

    if (!gpuBuffers.isValid())
    {
        error = "could not allocate the emulator's GPU buffers";
        return false;
    }

    return kernels->prepare(gpuBuffers, error);
}

void GpuCore::loadBios(std::span<const std::uint8_t> rom)
{
    gpuBuffers.upload(BufferId::Mem, biosLoadAddress, rom);
}

void GpuCore::writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes)
{
    gpuBuffers.upload(BufferId::Disk, byteOffset, bytes);
}

std::vector<std::uint8_t> GpuCore::readDisk(std::uint32_t byteOffset, std::uint32_t bytes)
{
    return gpuBuffers.read(BufferId::Disk, byteOffset, bytes);
}

void GpuCore::submit(const PacketRequest& request, PacketDone done)
{
    for (auto& chunk: request.chunks)
    {
        auto packet = chunk;
        kernels->beginPacket(packet);
        gpuBuffers.writeInput(packet);

        auto commands = device.makeCommandBuffer();
        kernels->encodePacket(commands, packet, request.slots);
        commands.commit();
    }

    auto result = PacketResult {};

    if (request.measure && request.chunks.size() == 1)
    {
        result.hasReport = true;
        result.report = gpuBuffers.readReport();
    }

    if (request.captureAudio)
        result.pcm = gpuBuffers.readPcm(request.totalSamples);

    done(std::move(result));
}

std::string GpuCore::textScreen()
{
    auto layout = kernels->stateLayout();
    std::uint32_t cr[32] {};
    gpuBuffers[BufferId::State].read(cr, sizeof(cr), layout.vgaCrtc * 4);

    // VRAM: four planes interleaved, one byte each, a word per offset; text
    // mode keeps the character in plane 0 and the attribute in plane 1.
    auto vram = std::vector<std::uint32_t>(vgaVramBytes / 4);
    gpuBuffers[BufferId::VgaVram].read(vram.data(), vgaVramBytes, 0);

    auto start = ((cr[0x0C] & 0xFFu) << 8u) | (cr[0x0D] & 0xFFu);
    auto columns = std::clamp(cr[0x01] + 1u, 40u, 80u);
    auto stride = std::max(cr[0x13] * 2u, columns);
    auto text = std::string {};

    for (auto row = 0u; row < 25u; ++row)
    {
        auto line = std::string {};

        for (auto column = 0u; column < columns; ++column)
        {
            auto ch = vram[(start + row * stride + column) & 0x7FFFu] & 0xFFu;
            line += ch >= 32u && ch < 127u ? static_cast<char>(ch) : ' ';
        }

        line.erase(line.find_last_not_of(' ') + 1);
        text += line + "\n";
    }

    return text;
}

std::optional<GuestStatus> GpuCore::guestStatus()
{
    auto layout = kernels->stateLayout();
    std::uint32_t words[5] {};
    gpuBuffers[BufferId::State].read(words, sizeof(words), layout.guestReport * 4);

    auto status = GuestStatus {};
    status.instructions = (std::uint64_t {words[1]} << 32) | words[0];
    status.cycles = words[2];
    status.halted = words[3] != 0;
    status.cs = static_cast<std::uint16_t>(words[4] >> 16);
    status.ip = static_cast<std::uint16_t>(words[4] & 0xFFFF);
    return status;
}

} // namespace PcShader
