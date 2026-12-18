#include <Pacer.h>

#include <NanoTest/NanoTest.h>

using namespace nano;
using namespace PcShader;

auto pacerChunks = test("Pacer/smallPacketsAreOneDispatch") = []
{
    auto chunks = planChunks(800, 80);
    check(chunks.size() == 1);
    check(chunks[0] == 800);
    check(planChunks(0, 80).empty());
};

auto pacerSplit = test("Pacer/largeCycleBudgetsSplit") = []
{
    // 4096 samples at 400 cycles: 1.6M cycles, chunks of at most 2000 samples.
    auto chunks = planChunks(4096, 400);
    check(chunks.size() == 3);
    check(chunks[0] == 1365 && chunks[1] == 1365 && chunks[2] == 1366);

    auto total = 0u;
    for (auto n: chunks)
        total += n;
    check(total == 4096);
};

auto pacerWallClock = test("Pacer/withoutAudioFollowsTheWallClock") = []
{
    auto pacer = Pacer {};

    // The first tick starts with one frame banked: one packet.
    auto plan = pacer.tick(0, false, false, false, true);
    check(plan.count == 1);
    check(plan.samples[0] == 800);
    check(pacer.inFlight() == 1);

    pacer.completed(0, 800, 5);
    plan = pacer.tick(1000.0 / 60.0, false, false, false, false);
    check(plan.count == 1);
};

auto pacerInFlight = test("Pacer/capsPacketsInFlight") = []
{
    auto pacer = Pacer {};
    auto submitted = 0;

    for (int i = 0; i < 20; ++i)
        submitted += pacer.tick(i * 100.0, false, false, false, false).count;

    check(pacer.inFlight() == Pacer::maxInFlight);
    check(submitted == Pacer::maxInFlight);
};

auto pacerAudioClock = test("Pacer/audioPlayedDrivesSubmission") = []
{
    auto pacer = Pacer {};

    // Nothing played yet: the 50 ms lead allows two packets in flight.
    auto plan = pacer.pump(true, 0, true, true);
    check(plan.count == 2);
    check(pacer.submittedSamples() == 1600);

    // Both complete; one more fits in the lead, then it is spent until
    // playback catches up.
    pacer.completed(0, 800, 4);
    pacer.completed(0, 800, 8);
    check(pacer.pump(true, 0, true, false).count == 1);
    pacer.completed(8, 800, 12);
    check(pacer.pump(true, 0, true, false).count == 0);

    pacer.audioPlayed(800);
    plan = pacer.pump(true, 0, true, false);
    check(plan.count == 1);
};

auto pacerReport = test("Pacer/reportSetsClockSlotsAndPacketSize") = []
{
    auto pacer = Pacer {};
    pacer.report({0, 0, 12, 150, 640});
    check(pacer.cyclesPerSample() == 150);
    check(pacer.slots() == 12);
    check(pacer.audioPacket() == 640);

    pacer.setSpeed(200);
    pacer.report({0, 0, 12, 90, 800});
    check(pacer.cyclesPerSample() == 200); // fixed speed ignores the clock
    check(pacer.slots() == jitSlots);      // and runs every slot
};

auto pacerFill = test("Pacer/fillSendsAndClearsTheAccumulators") = []
{
    auto pacer = Pacer {};
    pacer.setSpeed(0);
    pacer.audioUnderrun();
    pacer.tick(0, false, false, false, false);
    pacer.completed(0, 800, 10);

    auto packet = InputPacket {};
    pacer.fill(packet, TranslatorPhase::Profile, true);
    check(packet.cyclesPerSample == 0); // auto mode sends the speed mode
    check(packet.phase == 1);
    check(packet.audio == 1);
    check(packet.lowAudio == 1);
    check(packet.audioDrop == 2);
    check(packet.completions == 1);
    check(packet.resetSpeed == 1);
    check(packet.serviceMs > 0.f);

    auto next = InputPacket {};
    pacer.fill(next, TranslatorPhase::Idle, true);
    check(next.audioDrop == 0);
    check(next.completions == 0);
    check(next.resetSpeed == 0);
    check(next.lowAudio == 1); // until the output says ready

    pacer.audioReady();
    pacer.fill(next, TranslatorPhase::Idle, true);
    check(next.lowAudio == 0);
};

auto pacerOffset = test("Pacer/640SamplePacketsFinishThePartialFrame") = []
{
    auto pacer = Pacer {};
    pacer.report({0, 0, 30, 80, 640});

    auto plan = pacer.pump(true, 0, true, true);
    check(plan.count == 2);
    check(plan.samples[0] == 640 && plan.samples[1] == 640);
    check(pacer.packetOffset() == 480);

    // Back to 800: the next packet completes the frame.
    pacer.report({0, 0, 30, 80, 800});
    pacer.completed(0, 640, 1);
    pacer.completed(0, 640, 2);
    pacer.audioPlayed(4000);
    plan = pacer.pump(true, 0, true, false);
    check(plan.samples[0] == 320);
};
