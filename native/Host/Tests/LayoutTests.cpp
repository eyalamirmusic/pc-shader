#include <Layouts.h>

#include <NanoTest/NanoTest.h>

#include <cstring>

using namespace nano;
using namespace PcShader;

auto layoutPacketWords = test("Layout/packetFieldsSitAtMainJsWords") = []
{
    auto packet = InputPacket {};
    packet.kbdCount = 3;
    packet.keys[31] = 0x1234;
    packet.mouseDx = -5;
    packet.year = 2026;
    packet.resetSpeed = 7;
    packet.backlogMs = 1.5f;

    std::uint32_t words[64];
    std::memcpy(words, &packet, sizeof(words));

    check(words[0] == 3);
    check(words[32] == 0x1234);
    check(static_cast<std::int32_t>(words[33]) == -5);
    check(words[40] == 2026);
    check(words[63] == 7);

    float backlog;
    std::memcpy(&backlog, &words[59], 4);
    check(backlog == 1.5f);
};

auto layoutDefaultsZero = test("Layout/aFreshPacketIsAllZeros") = []
{
    auto packet = InputPacket {};
    std::uint32_t words[64];
    std::memcpy(words, &packet, sizeof(words));

    for (auto word: words)
        check(word == 0);
};

auto layoutReport = test("Layout/reportIsReadAt24") = []
{
    std::uint32_t raw[11] = {1, 1, 1, 2, 2, 2, 4, 1, 12, 95, 640};
    CompFinArgs args;
    std::memcpy(&args, raw, sizeof(raw));

    check(args.report.request == 4);
    check(args.report.confirmed == 1);
    check(args.report.slots == 12);
    check(args.report.clock == 95);
    check(args.report.samples == 640);
    check(finishArgsOffset == 12);
};

auto layoutBuffers = test("Layout/bufferSizesMatchMainJs") = []
{
    check(bufferBytes[static_cast<int>(BufferId::Disk)] == 19u * 1024u * 1024u);
    check(bufferBytes[static_cast<int>(BufferId::IndCompFin)] == 24u + 20u);
    check(bufferBytes[static_cast<int>(BufferId::Input)] == 256u);
    check(bufferBytes[static_cast<int>(BufferId::Mem)] == 3u * 1024u * 1024u + 4u * 1024u * 1024u + 16384u);
};
