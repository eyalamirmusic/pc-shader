#include "GpuCore.h"

#include <algorithm>
#include <cstring>

namespace PcShader
{
namespace
{
constexpr std::int64_t minUploadBytes = 4096;
} // namespace

GpuCore::GpuCore(std::unique_ptr<InterpreterKernels> kernelsToUse, eacp::GPU::Device& deviceToUse)
    : device(deviceToUse)
    , gpuBuffers(deviceToUse)
    , kernels(std::move(kernelsToUse))
{
}

GpuCore::~GpuCore()
{
    // The completions are not delivered: whoever would receive them may be
    // gone. The command buffers must finish before their buffers go.
    for (auto& slot: slots)
        if (slot.commands)
            slot.commands->wait();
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

    for (auto& slot: slots)
    {
        slot.readback = std::make_unique<eacp::GPU::Buffer>(
            device.makeBuffer(readbackPcm + audioBufBytes, eacp::GPU::BufferUsage::Storage));

        if (!slot.readback->isValid())
        {
            error = "could not allocate the readback buffers";
            return false;
        }

#ifdef __EMSCRIPTEN__
        slot.webReadback = std::make_unique<WebReadback>(device, readbackPcm + audioBufBytes);
        slot.webReadback->setOnReady([this] { poll(); });
#endif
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

void GpuCore::setView(const RenderUniform& view)
{
    kernels->setView(view);

    if (viewWritten && std::memcmp(&*viewWritten, &view, sizeof(view)) == 0)
        return;

    gpuBuffers.writeViewUniform(view);
    viewWritten = view;
}

GpuCore::Slot& GpuCore::freeSlot()
{
    if (pendingCount == ringSize)
        deliverOldest();

    auto& slot = slots[static_cast<std::size_t>((oldest + pendingCount) % ringSize)];
    slot.commands.reset();
    slot.uploadIndex = 0;
    slot.uploadOffset = 0;
    return slot;
}

// The staged writes go into the slot's upload space (no packet still in
// flight reads it: the slot's last command buffer has finished) and are
// copied into place by the slot's command buffer, in order with its passes.
void GpuCore::recordStaged(Slot& slot)
{
    auto& commands = *slot.commands;

    for (auto& write: gpuBuffers.takeStaged())
    {
        auto bytes = static_cast<std::int64_t>(write.bytes.size());

        if (bytes == 0)
            continue;

        while (slot.uploadIndex < slot.uploads.size()
               && slot.uploadOffset + bytes > slot.uploads[slot.uploadIndex]->size())
        {
            ++slot.uploadIndex;
            slot.uploadOffset = 0;
        }

        if (slot.uploadIndex == slot.uploads.size())
            slot.uploads.push_back(std::make_unique<eacp::GPU::Buffer>(device.makeBuffer(
                std::max(minUploadBytes, bytes), eacp::GPU::BufferUsage::Storage)));

        auto& upload = *slot.uploads[slot.uploadIndex];
        upload.updateUnordered(write.bytes.data(), bytes, slot.uploadOffset);
        commands.copy(upload, gpuBuffers[write.id], slot.uploadOffset, write.byteOffset, bytes);
        slot.uploadOffset += (bytes + 255) / 256 * 256;
    }
}

void GpuCore::submit(const PacketRequest& request, PacketDone done)
{
    auto& slot = freeSlot();
    slot.commands.emplace(device);
    auto& commands = *slot.commands;

    for (auto& packet: request.chunks)
    {
        gpuBuffers.stageInput(packet);
        recordStaged(slot);
        kernels->encodePacket(commands, packet, request.slots);
    }

    // What the kernels staged while encoding lands before the next packet.
    slot.hasReport = request.measure && request.chunks.size() == 1;
    slot.pcmFloats = request.captureAudio ? std::min(request.totalSamples, audioBufFloats) : 0;

    if (slot.hasReport)
        commands.copy(gpuBuffers[BufferId::IndCompFin],
                      *slot.readback,
                      reportOffset,
                      readbackReport,
                      sizeof(Report));

    if (slot.pcmFloats > 0)
        commands.copy(gpuBuffers[BufferId::Audio],
                      *slot.readback,
                      0,
                      readbackPcm,
                      std::int64_t {slot.pcmFloats} * 4);

    slot.done = std::move(done);
    commands.submit();
    ++pendingCount;

#ifdef __EMSCRIPTEN__
    if (slot.hasReport || slot.pcmFloats > 0)
        slot.webReadback->request(*slot.readback, readbackPcm + std::int64_t {slot.pcmFloats} * 4);
#endif
}

void GpuCore::deliverOldest()
{
    auto& slot = slots[static_cast<std::size_t>(oldest)];
    auto& commands = *slot.commands;
    commands.wait();

    auto result = PacketResult {};

#ifdef __EMSCRIPTEN__
    auto& web = *slot.webReadback;

    if (slot.hasReport)
        result.hasReport = web.read(&result.report, sizeof(Report), readbackReport);

    if (slot.pcmFloats > 0)
    {
        result.pcm.resize(slot.pcmFloats);

        if (!web.read(result.pcm.data(), std::int64_t {slot.pcmFloats} * 4, readbackPcm))
            result.pcm.clear();
    }

    web.release();
#else
    if (slot.hasReport)
    {
        result.hasReport = true;
        commands.read(*slot.readback, &result.report, sizeof(Report), readbackReport);
    }

    if (slot.pcmFloats > 0)
    {
        result.pcm.resize(slot.pcmFloats);
        commands.read(*slot.readback,
                      result.pcm.data(),
                      std::int64_t {slot.pcmFloats} * 4,
                      readbackPcm);
    }
#endif

    auto done = std::move(slot.done);
    slot.done = {};
    oldest = (oldest + 1) % ringSize;
    --pendingCount;

    // Last: the callback may submit the next packet into this slot.
    if (done)
        done(std::move(result));
}

bool GpuCore::oldestComplete() const
{
    auto& slot = slots[static_cast<std::size_t>(oldest)];

#ifdef __EMSCRIPTEN__
    if (slot.hasReport || slot.pcmFloats > 0)
        return slot.webReadback->ready();
#endif

    return slot.commands->isComplete();
}

void GpuCore::poll()
{
    while (pendingCount > 0 && oldestComplete())
        deliverOldest();
}

void GpuCore::waitIdle()
{
    while (pendingCount > 0)
        deliverOldest();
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
#ifdef __EMSCRIPTEN__
    // A blocking read, which the web refuses outside main() (WebReadback.h).
    return std::nullopt;
#endif


    auto layout = kernels->stateLayout();
    auto last = std::max({layout.cs, layout.ip, layout.halted, layout.cyclesLo,
                          layout.instructionsLo, layout.instructionsHi});
    auto words = std::vector<std::uint32_t>(last + 1u);
    gpuBuffers[BufferId::State].read(words.data(), static_cast<std::int64_t>(words.size() * 4), 0);

    auto status = GuestStatus {};
    status.instructions =
        (std::uint64_t {words[layout.instructionsHi]} << 32) | words[layout.instructionsLo];
    status.cycles = words[layout.cyclesLo];
    status.halted = words[layout.halted] != 0;
    status.cs = static_cast<std::uint16_t>(words[layout.cs]);
    status.ip = static_cast<std::uint16_t>(words[layout.ip]);
    return status;
}

} // namespace PcShader
