#include "GpuCore.h"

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
        gpuBuffers.writeInput(chunk);

        auto commands = device.makeCommandBuffer();
        {
            auto pass = commands.beginCompute();
            kernels->encodePacket(pass, request.slots);
        }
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

} // namespace PcShader
