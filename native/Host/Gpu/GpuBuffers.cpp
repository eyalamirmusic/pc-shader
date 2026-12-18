#include "GpuBuffers.h"

#include <cstring>

namespace PcShader
{
GpuBuffers::GpuBuffers(eacp::GPU::Device& device)
    : device_(device)
{
    for (std::size_t i = 0; i < bufferCount; ++i)
        buffers[i] = std::make_unique<eacp::GPU::Buffer>(
            device.makeBuffer(static_cast<std::int64_t>(bufferBytes[i]),
                              eacp::GPU::BufferUsage::Storage));

    // A fresh buffer's contents are unspecified on some backends; the
    // indirect args and the report must start at zero.
    for (auto id: {BufferId::IndCompFin, BufferId::IndFast, BufferId::IndCold, BufferId::Input})
    {
        auto zeros = std::vector<std::uint8_t>(bufferBytes[index(id)], 0);
        upload(id, 0, zeros);
    }
}

bool GpuBuffers::isValid() const
{
    for (auto& buffer: buffers)
        if (!buffer || !buffer->isValid())
            return false;

    return true;
}

void GpuBuffers::upload(BufferId id, std::uint32_t byteOffset, std::span<const std::uint8_t> bytes)
{
    (*this)[id].update(bytes.data(), static_cast<std::int64_t>(bytes.size()), byteOffset);
}

void GpuBuffers::stage(BufferId id, std::uint32_t byteOffset, std::span<const std::uint8_t> bytes)
{
    staged.push_back({id, byteOffset, {bytes.begin(), bytes.end()}});
}

void GpuBuffers::stageInput(const InputPacket& packet)
{
    stage(BufferId::Input, 0, {reinterpret_cast<const std::uint8_t*>(&packet), sizeof(packet)});
}

void GpuBuffers::writeViewUniform(const RenderUniform& uniform)
{
    (*this)[BufferId::ViewUniform].update(&uniform, sizeof(uniform), 0);
}

std::vector<std::uint8_t> GpuBuffers::read(BufferId id, std::uint32_t byteOffset, std::uint32_t bytes) const
{
    auto out = std::vector<std::uint8_t>(bytes, 0);
    (*this)[id].read(out.data(), bytes, byteOffset);
    return out;
}

Report GpuBuffers::readReport() const
{
    auto report = Report {};
    (*this)[BufferId::IndCompFin].read(&report, sizeof(report), reportOffset);
    return report;
}

std::vector<float> GpuBuffers::readPcm(std::uint32_t samples) const
{
    auto pcm = std::vector<float>(std::min(samples, audioBufFloats), 0.f);
    (*this)[BufferId::Audio].read(pcm.data(), static_cast<std::int64_t>(pcm.size() * 4), 0);
    return pcm;
}
} // namespace PcShader
