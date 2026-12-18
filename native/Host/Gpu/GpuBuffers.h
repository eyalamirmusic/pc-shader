#pragma once

// The emulator's GPU buffers (main.js "Allocate GPU buffers"), one per
// BufferId in Layouts.h, at the sizes and with the bindings listed there.
// Every buffer is a storage buffer: kernels read and write them, the indirect
// ones are also dispatch arguments, and the host reads back the PCM, the
// report and the disks. Main thread only (eacp's GPU rule).

#include "../Layouts.h"

#include <eacp/GPU/GPU.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace PcShader
{
class GpuBuffers
{
public:
    explicit GpuBuffers(eacp::GPU::Device& device = eacp::GPU::Device::shared());

    bool isValid() const;

    eacp::GPU::Buffer& operator[](BufferId id) { return *buffers[index(id)]; }
    const eacp::GPU::Buffer& operator[](BufferId id) const { return *buffers[index(id)]; }

    // Host writes, ordered after work already submitted (Buffer::update). On
    // Metal that is a wait for the newest submission, so the packet path
    // uses stage() instead.
    void upload(BufferId id, std::uint32_t byteOffset, std::span<const std::uint8_t> bytes);
    void writeViewUniform(const RenderUniform& uniform);

    // A host write that lands in order with the packets, without waiting for
    // any: queued here, and recorded by GpuCore as a copy at the start of the
    // next packet's command buffer (before that packet's passes, after every
    // earlier packet's). For the per-packet words: the input packet and the
    // report the kernels compute on the host. Offsets and sizes are multiples
    // of four.
    struct StagedWrite
    {
        BufferId id;
        std::uint32_t byteOffset = 0;
        std::vector<std::uint8_t> bytes;
    };

    void stage(BufferId id, std::uint32_t byteOffset, std::span<const std::uint8_t> bytes);
    void stageInput(const InputPacket& packet);
    std::vector<StagedWrite> takeStaged() { return std::exchange(staged, {}); }
    bool hasStaged() const { return !staged.empty(); }

    // Readbacks, waiting for the newest submission (Buffer::read).
    std::vector<std::uint8_t> read(BufferId id, std::uint32_t byteOffset, std::uint32_t bytes) const;
    Report readReport() const;
    std::vector<float> readPcm(std::uint32_t samples) const;

    eacp::GPU::Device& device() { return device_; }

private:
    static std::size_t index(BufferId id) { return static_cast<std::size_t>(id); }

    eacp::GPU::Device& device_;
    std::array<std::unique_ptr<eacp::GPU::Buffer>, bufferCount> buffers;
    std::vector<StagedWrite> staged;
};
} // namespace PcShader
