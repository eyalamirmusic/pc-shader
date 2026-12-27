#include "GpuCore.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include <eacp/Core/Platform/Platform.h>
#include <eacp/GPU/Shader/Dxc.h>

namespace PcShader
{
namespace
{
constexpr std::int64_t minUploadBytes = 4096;

// PCSHADER_JIT_RECORDS: unset, "" or "0" off; "1" on; anything else on, and
// the directory the dumps go to.
std::optional<std::string> jitRecordsSetting()
{
#ifdef __EMSCRIPTEN__
    return std::nullopt;
#else
#if defined(_MSC_VER)
#pragma warning(suppress : 4996) // getenv
#endif
    const char* value = std::getenv("PCSHADER_JIT_RECORDS");

    if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0)
        return std::nullopt;

    return std::strcmp(value, "1") == 0 ? std::string {} : std::string {value};
#endif
}

// PCSHADER_JIT: "0" off, anything else on; unset or "" on, unless a mode that
// is defined by installing nothing was asked for: PCSHADER_JIT_RECORDS or
// PCSHADER_TRANSLATED_EMPTY (Kernels/InterpreterKernels.cpp).
bool jitSetting()
{
#ifdef __EMSCRIPTEN__
    return false;
#else
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996) // getenv
#endif
    const char* value = std::getenv("PCSHADER_JIT");
    const char* empty = std::getenv("PCSHADER_TRANSLATED_EMPTY");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    if (value != nullptr && *value != '\0')
        return std::strcmp(value, "0") != 0;

    auto translatedEmpty = empty != nullptr && *empty != '\0' && std::strcmp(empty, "0") != 0;
    return !translatedEmpty && !jitRecordsSetting();
#endif
}

// The JIT compiles its kernels from source. On Windows that takes DXC: FXC,
// which eacp uses without it, does not finish these kernels in reasonable time.
bool jitCompilerReady()
{
    return !eacp::Platform::isWindows()
           || eacp::GPU::Dxc::load().state == eacp::GPU::Dxc::State::loaded;
}

// The labelled passes of a finished command buffer; 0 without GPU timestamps.
double passMilliseconds(eacp::GPU::CommandBuffer& commands)
{
    auto total = 0.0;

    for (auto& pass: commands.timings().passes)
        total += pass.milliseconds;

    return total;
}
} // namespace

bool jitRequested()
{
    return jitSetting();
}

bool jitAvailable()
{
    return jitSetting() && jitCompilerReady();
}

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

    if (!kernels->prepare(gpuBuffers, error))
        return false;

    stats = JitStats::create();
    kernels->setPassTimings(stats != nullptr);

    auto records = jitRecordsSetting();
    auto installs = jitAvailable();

    if (jitRequested() && !installs)
        std::fprintf(stderr, "jit: off (DXC is not loaded), the interpreter runs\n");

    if (records || installs)
    {
        auto started = std::chrono::steady_clock::now();
        auto why = std::string {};

        if (kernels->prepareTranslator(why))
        {
            auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started);
            std::fprintf(stderr, "%s, translator kernels ready in %.0f ms\n",
                         installs ? "jit: on" : "jit records: on", ms.count());
            translator.emplace();
            recordsDir = records.value_or(std::string {});
            jitInstalls = installs;
        }
        else
        {
            std::fprintf(stderr, "jit: off (%s), the interpreter runs\n", why.c_str());
        }
    }

    return true;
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
    slot.jitJob.reset();
    return slot;
}

// translator.js update()/finish(), in queue order: the clear before the mode
// word (written after it on the web), both before scan and generate.
void GpuCore::submitTranslatorJob(const Translator::Job& job, std::uint64_t packet)
{
    auto& slot = freeSlot();
    slot.commands.emplace(device);
    auto& commands = *slot.commands;

    if (job.clearProfile)
        commands.fill({&gpuBuffers[BufferId::Mem],
                       std::int64_t {heatWord} * 4,
                       std::int64_t {metaWord - heatWord} * 4 + 16});

    if (job.mode)
    {
        auto mode = *job.mode;
        gpuBuffers.stage(BufferId::Mem,
                         (metaWord + 1) * 4,
                         {reinterpret_cast<const std::uint8_t*>(&mode), sizeof(mode)});
    }

    recordStaged(slot);

    if (job.generate)
    {
        if (!slot.jitDump)
            slot.jitDump = std::make_unique<eacp::GPU::Buffer>(device.makeBuffer(
                std::int64_t {translateDumpWords} * 4 + translateOutBytes, eacp::GPU::BufferUsage::Storage));

        kernels->encodeTranslate(commands, *slot.jitDump);
    }

    slot.jitJob = job;
    slot.jitPacket = packet;
    slot.hasReport = false;
    slot.pcmFloats = 0;
    slot.done = {};
    commands.submit();
    ++pendingCount;
    ++slotsSubmitted;
}

void GpuCore::deliverTranslatorJob(Slot& slot)
{
    auto job = *slot.jitJob;
    slot.jitJob.reset();

    if (!job.generate)
        return;

    if (stats)
        stats->translated(passMilliseconds(*slot.commands));

#ifndef __EMSCRIPTEN__
    // The dump, then the whole out buffer (encodeTranslate).
    auto all = std::vector<std::uint32_t>(translateDumpWords + translateOutBytes / 4);
    slot.commands->read(*slot.jitDump, all.data(), static_cast<std::int64_t>(all.size() * 4));
    auto words = std::span<std::uint32_t>(all).first(translateDumpWords);
    auto outWords = std::span<const std::uint32_t>(all).subspan(translateDumpWords);
    words[0] = job.request;

    // out[0..3]: ops, token end, selected slot, compact; then the records.
    auto* records = words.data() + 1 + translateOutHeaderWords;
    std::fprintf(stderr,
                 "jit records: packet %llu request %u: ops %u blocks %u cases %u selected %u "
                 "compact %u tokens %u\n",
                 static_cast<unsigned long long>(slot.jitPacket),
                 job.request,
                 records[1],
                 records[2],
                 records[5],
                 records[3],
                 records[4],
                 words[2]);

    if (!recordsDir.empty())
    {
        auto path = recordsDir + "/jit." + std::to_string(slot.jitPacket) + ".bin";
        auto file = std::ofstream(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(words.data()),
                   static_cast<std::streamsize>(words.size() * 4));
    }

    // A build started: the job finishes when it is activated or dropped.
    if (jitInstalls && startJit(job, words, outWords, slot.jitPacket))
        return;
#endif

    translator->finished(job);
}

// translator.js finish() after the read-back. A pass that selected a table
// slot either reuses the slot's kernel, activated now, or (when the pass
// built a new table whose WGSL would fit the web's text buffer) starts its
// build, which serviceJit() activates once compiled if no newer request
// came meanwhile. True when a build was started.
bool GpuCore::startJit(const Translator::Job& job,
                       std::span<const std::uint32_t> words,
                       std::span<const std::uint32_t> outWords,
                       std::uint64_t packet)
{
    auto program = JitProgram {};
    auto error = std::string {};
    auto at = static_cast<unsigned long long>(packet);

    auto reject = [&](const std::string& why)
    {
        if (stats)
            stats->rejected(job, why);

        return false;
    };

    if (!translator->current(job))
        return reject("superseded before its pass was read");

    if (!parseJitDump(words, program, error))
    {
        std::fprintf(stderr, "jit: packet %llu: records rejected (%s)\n", at, error.c_str());
        return reject(error);
    }

    if (program.selected == 0)
        return reject("the pass selected nothing");

    if (program.ops == 0)
    {
        std::fprintf(stderr, "jit: packet %llu: slot %u reused\n", at, program.selected);

        if (stats)
            stats->hit(job, program.selected);

        activateJit(job, program.selected, false, 0);
        return false;
    }

    // translator.js: no body (empty, or over 512 KiB of text), no install.
    auto textBytes = translatedTextBytes(outWords);

    if (!translatedTextFits(textBytes))
    {
        std::fprintf(stderr, "jit: packet %llu: %u bytes of WGSL text, not installed\n", at, textBytes);
        return reject(std::to_string(textBytes) + " bytes of WGSL text");
    }

    if (!kernels->buildJit(program, job.epoch, jitSynchronous, error))
    {
        std::fprintf(stderr, "jit: packet %llu: nothing built (%s)\n", at, error.c_str());
        return reject(error);
    }

    if (stats)
        stats->miss(job, program, textBytes);

    pendingJit = PendingJit {job, program.selected, packet, slotsDelivered};

    if (jitSynchronous)
        serviceJit();

    return true;
}

// The builds finished since the last call: the pending one is activated if
// its request is still current, and its job finishes either way (the web's
// finish() resolving); older ones are dropped.
void GpuCore::serviceJit()
{
    while (auto built = kernels->takeJitBuild())
    {
        if (stats)
            stats->compiled(*built);

        if (!pendingJit || pendingJit->job.epoch != built->ticket)
        {
            if (stats)
                stats->superseded(built->ticket, "a newer build was started");

            continue;
        }

        auto pending = *pendingJit;
        pendingJit.reset();

        if (stats && built->ok && !translator->current(pending.job))
            stats->superseded(built->ticket, "a newer request came");

        if (!built->ok)
            std::fprintf(stderr, "jit: request %llu: nothing built (%s)\n",
                         static_cast<unsigned long long>(built->ticket), built->error.c_str());
        else if (!translator->current(pending.job))
            std::fprintf(stderr, "jit: request %llu: superseded, not installed\n",
                         static_cast<unsigned long long>(built->ticket));
        else if (activateJit(pending.job, pending.selected, true, slotsDelivered - pending.delivered)
                 && !jitSynchronous)
            std::fprintf(stderr, "jit: packet %llu: installed %llu packets later\n",
                         static_cast<unsigned long long>(pending.packet),
                         static_cast<unsigned long long>(slotsDelivered - pending.delivered));

        translator->finished(pending.job);
    }
}

// translator.js activate(): the kernel and its op table, then META+1..3 (the
// compact mode 2, the instruction counters cleared) before the next packet.
bool GpuCore::activateJit(const Translator::Job& job, std::uint32_t selected, bool built, std::uint64_t packetsWaited)
{
    // A reused slot keeps the kind it was built as (out[3] is not set then).
    auto compact = false;
    auto error = std::string {};
    auto started = std::chrono::steady_clock::now();

    if (!kernels->activateJit(selected, built, slotsSubmitted, compact, error))
    {
        std::fprintf(stderr, "jit: slot %u: nothing installed (%s)\n", selected, error.c_str());

        if (stats)
            stats->rejected(job, error);

        return false;
    }

    if (stats)
    {
        auto took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started);
        stats->installed(job, compact, packetsWaited, took.count());
    }

    std::uint32_t meta[3] = {compact ? 2u : 0u, 0u, 0u};
    gpuBuffers.stage(BufferId::Mem, (metaWord + 1) * 4, {reinterpret_cast<const std::uint8_t*>(meta), sizeof(meta)});
    translator->installed(job, compact);
    return true;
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
    // A compiled kernel is swapped in at a packet boundary: this one on.
    if (translator)
        serviceJit();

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
    slot.translatorFeeds = !request.chunks.empty()
                           && request.chunks.front().phase != static_cast<std::uint32_t>(TranslatorPhase::Manual);
    slot.translatorEpoch = translator ? translator->epoch() : 0;
    slot.pcmFloats = request.captureAudio ? std::min(request.totalSamples, audioBufFloats) : 0;

    if (stats)
    {
        auto* first = request.chunks.empty() ? nullptr : &request.chunks.front();
        slot.statsTag = stats->tag(first ? first->phase : 0);
        slot.statsClock = first ? first->cyclesPerSample : 0;
        slot.statsSamples = request.totalSamples;
    }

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
    ++slotsSubmitted;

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

    // Slots complete in submission order: every kernel replaced before this
    // one was submitted has run its last packet.
    ++slotsDelivered;

    if (translator)
        kernels->releaseJit(slotsDelivered);

    if (slot.jitJob)
    {
        deliverTranslatorJob(slot);
        oldest = (oldest + 1) % ringSize;
        --pendingCount;
        return;
    }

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

    if (stats)
    {
        auto clock = slot.statsClock == 0 && result.hasReport ? result.report.clock : slot.statsClock;
        stats->packet(slot.statsTag, passMilliseconds(commands), double(clock) * slot.statsSamples);
    }

    auto done = std::move(slot.done);
    slot.done = {};
    oldest = (oldest + 1) % ringSize;
    --pendingCount;
    auto packet = packetsDelivered++;

    // translator.js update() runs on the delivered report, and queues its
    // work before the packets submitted after it. A slot is free here.
    // As main.js, only reports of packets that ran the translator's phase
    // (not 5, a loop driven by hand) and were sent since its last request.
    if (translator && result.hasReport && slot.translatorFeeds
        && slot.translatorEpoch == translator->epoch())
    {
        auto before = translator->phase();
        auto job = translator->update(result.report.request, result.report.confirmed);

        if (stats && !job.empty())
            stats->request(job, before, packet);

        // translator.js update(START): install() with no pipeline.
        if (jitInstalls && job.clearProfile)
        {
            kernels->uninstallJit();

            if (stats)
                stats->uninstalled();
        }

        if (!job.empty())
            submitTranslatorJob(job, packet);
    }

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

    if (translator)
        serviceJit();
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
