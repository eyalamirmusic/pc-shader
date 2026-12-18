#include "Machine.h"

#include <chrono>

namespace PcShader
{
namespace
{
double steadyMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
} // namespace

Machine::Machine(EmulatorCore& core, PcmRing& ringToUse, Clock clock)
    : core_(&core)
    , ring(ringToUse)
    , now(clock ? std::move(clock) : Clock(steadyMs))
{
}

bool Machine::loadBios(std::span<const std::uint8_t> rom)
{
    if (rom.size() != biosBytes)
        return false;

    core_->loadBios(rom);
    return true;
}

void Machine::mount(std::span<const std::uint8_t> raw, DriveTarget target, std::string name)
{
    auto image = prepareImage(raw, target);
    core_->writeDisk(image.byteOffset, image.bytes);

    if (image.drive == Drive::A)
    {
        floppyBytes = image.reportedBytes;
        floppyName = std::move(name);
    }
    else
    {
        hddBytes = image.reportedBytes;
        hddName = std::move(name);
    }
}

void Machine::unmount(Drive drive)
{
    (drive == Drive::A ? floppyBytes : hddBytes) = 0;
    (drive == Drive::A ? floppyName : hddName).clear();
}

void Machine::setCore(EmulatorCore& core)
{
    core_->waitIdle();

    // The mounted disks move to the new core as they are now, so a disk
    // mounted while the loading screen was up survives the swap.
    for (auto drive: {Drive::A, Drive::C})
    {
        auto bytes = (diskBytes(drive) + 3u) / 4u * 4u;

        if (bytes > 0)
            core.writeDisk(driveOffset(drive), core_->readDisk(driveOffset(drive), bytes));
    }

    core_ = &core;
    reset();
}

void Machine::reset()
{
    resetPending = true;
    input_.clearQueue();
}

std::vector<std::uint8_t> Machine::diskContents(Drive drive)
{
    auto bytes = savableBytes(diskBytes(drive));

    if (bytes == 0)
        return {};

    return core_->readDisk(driveOffset(drive), bytes);
}

void Machine::readAudioStatus(bool playing)
{
    auto status = ring.status();
    pacer_.audioPlayed(status.played);

    if (status.low != seenLow)
    {
        seenLow = status.low;

        if (seenLow)
            pacer_.audioLow();
        else
            pacer_.audioReady();
    }

    if (status.underruns != seenUnderruns)
    {
        seenUnderruns = status.underruns;

        if (playing)
            pacer_.audioUnderrun();
    }
}

void Machine::frame(bool audioRunning)
{
    core_->poll();

    auto playing = audioEnabled && audioRunning;
    auto capture = audioEnabled;
    readAudioStatus(playing);

    completedSincePump = 0;
    // main.js translator.busy: profiling or compiling, when the reserve grows.
    auto phase = core_->translatorPhase();
    auto translatorBusy = phase == TranslatorPhase::Profile || phase == TranslatorPhase::Busy;
    auto plan = pacer_.tick(now(), playing, capture, translatorBusy, resetPending);

    // Refill on completions, as main.js does from each delivered readback.
    // Every plan the Pacer hands out is submitted: it has already counted its
    // packets in flight and its samples, so a plan dropped here would hold
    // the pacer at its in-flight cap for good.
    for (int round = 0;; ++round)
    {
        for (int i = 0; i < plan.count; ++i)
            submit(plan.samples[i], capture);

        if (round + 1 >= maxRefills || !playing || completedSincePump == 0
            || !pacer_.isAutoLoop())
            break;

        completedSincePump = 0;
        readAudioStatus(playing);
        plan = pacer_.pump(true, 0, capture, resetPending);
    }
}

void Machine::submit(std::uint32_t samples, bool capture, bool paced)
{
    auto chunks = planChunks(samples, pacer_.cyclesPerSample());
    auto packets = std::vector<InputPacket> {};
    auto clock = WallClock::now();
    auto offset = std::uint32_t {0};

    for (std::size_t i = 0; i < chunks.size(); ++i)
    {
        auto context = DispatchContext {};
        context.dispatchSamples = chunks[i];
        context.audioOffset = offset;
        context.isFirst = i == 0;
        context.reset = i == 0 && resetPending;
        context.bootDrive = bootDrive;
        context.floppyBytes = floppyBytes;
        context.hddBytes = hddBytes;
        context.clock = clock;

        auto packet = buildPacket(input_, context);
        pacer_.fill(packet, core_->translatorPhase(), audioEnabled);
        packets.push_back(packet);
        offset += chunks[i];
    }

    resetPending = false;

    auto request = PacketRequest {};
    request.chunks = packets;
    request.slots = pacer_.slots();
    request.totalSamples = samples;
    request.captureAudio = capture || !paced;
    // main.js measures single-dispatch packets only.
    request.measure = packets.size() == 1;

    auto submitTime = now();
    ++submitted;

    core_->submit(request,
                 [this, submitTime, samples, capture, paced](PacketResult&& result)
                 {
                     if (!paced)
                     {
                         if (capture && result.ok && !result.pcm.empty())
                             ring.push(result.pcm.data(), static_cast<std::uint32_t>(result.pcm.size()));
                         return;
                     }

                     if (result.ok && result.hasReport)
                         pacer_.report(result.report);

                     if (capture)
                     {
                         if (result.ok && !result.pcm.empty())
                             ring.push(result.pcm.data(), static_cast<std::uint32_t>(result.pcm.size()));
                         else
                             pacer_.audioLost(samples);
                     }

                     pacer_.completed(submitTime, samples, now());
                     ++completedSincePump;
                 });
}
} // namespace PcShader
