// pc_cpu.wgsl ingest_host_input / ingest_key / bcd. See PcIngestKernel.h.

#include "PcIngestKernel.h"

namespace PcShader
{
const std::array<std::uint32_t, xtKeyCount>& xtKeyTable()
{
    // Copied from pc_cpu.wgsl XT_KEYS, in its order (Host/KeyMap.cpp names).
    static constexpr std::array<std::uint32_t, xtKeyCount> table {
        0x38u,   0xe038u, 0xe050u, 0xe04Bu, 0xe04Du, 0xe048u, 0x29u,   0x2Bu, // AltLeft
        0x0Eu,   0x1Au,   0x1Bu,   0x3Au,   0x33u,   0x1Du,   0xe01Du, 0xe053u, // Backspace
        0x0Bu,   0x02u,   0x03u,   0x04u,   0x05u,   0x06u,   0x07u,   0x08u, // Digit0
        0x09u,   0x0Au,   0xe04Fu, 0x1Cu,   0x0Du,   0x01u,   0x3Bu,   0x44u, // Digit8
        0x57u,   0x58u,   0x3Cu,   0x3Du,   0x3Eu,   0x3Fu,   0x40u,   0x41u, // F11
        0x42u,   0x43u,   0xe047u, 0xe052u, 0x1Eu,   0x30u,   0x2Eu,   0x20u, // F8
        0x12u,   0x21u,   0x22u,   0x23u,   0x17u,   0x24u,   0x25u,   0x26u, // KeyE
        0x32u,   0x31u,   0x18u,   0x19u,   0x10u,   0x13u,   0x1Fu,   0x14u, // KeyM
        0x16u,   0x2Fu,   0x11u,   0x2Du,   0x15u,   0x2Cu,   0x0Cu,   0x45u, // KeyU
        0x52u,   0x4Fu,   0x50u,   0x51u,   0x4Bu,   0x4Cu,   0x4Du,   0x47u, // Numpad0
        0x48u,   0x49u,   0x4Eu,   0x53u,   0xe035u, 0xe01Cu, 0x37u,   0x4Au, // Numpad8
        0xe051u, 0xe049u, 0x34u,   0x28u,   0x46u,   0x27u,   0x2Au,   0x36u, // PageDown
        0x35u,   0x39u,   0x0Fu, // Slash
    };
    return table;
}

PcIngestKernel::PcIngestKernel()
    : ComputeProgram(ThreadGroupShape {1})
{
    compile();
}

void PcIngestKernel::define()
{
    auto thread = threadId();
    auto u = [&](unsigned value) { return unsignedInteger(value); };
    auto let = [&](const UInt& value) { return var(value).get(); };

    // kbd_push, on the state words (PcCpuKernel's works on its HotState).
    auto kbdPush = function<void(UInt)>(
        "ingest_kbd_push",
        [&](UInt scancode)
        {
            auto head = let(st[St::kbdHead]);
            auto next = let((head + 1u) & 63u);
            ifThen(next != st[St::kbdTail],
                   [&]
                   {
                       write(st, u(St::kbdFifo) + head, scancode & 0xFFu);
                       write(st, St::kbdHead, next);
                   });
        });

    // ingest_key: 0..255 raw bytes, 1024 Ctrl+Alt+Del, else 256 + key index
    // with 512 marking a release.
    auto ingestKey = function<void(UInt)>(
        "ingest_key",
        [&](UInt event)
        {
            ifThen(event < 256u,
                   [&]
                   {
                       kbdPush(event);
                       returnEarly();
                   });
            ifThen(event == 1024u,
                   [&]
                   {
                       for (auto code: {0x1du, 0x38u, 0x53u, 0xd3u, 0xb8u, 0x9du})
                           kbdPush(u(code));
                       returnEarly();
                   });
            auto index = let(event & 255u);
            ifThen(index < xtKeyCount,
                   [&]
                   {
                       auto code = let(keyTable[index]);
                       ifThen(code > 255u, [&] { kbdPush(u(0xe0u)); });
                       kbdPush(code | ((event & 512u) >> 2u));
                   });
        });

    auto bcd = [&](const UInt& value) { return (value / 10u) * 16u + value % 10u; };
    auto in = [&](unsigned word) { return input[word]; };

    ifThen(thread == 0u && in(InWord::isFirstDispatch) != 0u,
           [&]
           {
               auto year = let(in(InWord::year));
               write(st,
                     St::rtcYmd,
                     (bcd(year / 100u) << 24u) | (bcd(year % 100u) << 16u)
                         | (bcd(in(InWord::month)) << 8u) | bcd(in(InWord::day)));
               write(st,
                     St::rtcHms,
                     (bcd(in(InWord::hour)) << 16u) | (bcd(in(InWord::minute)) << 8u)
                         | bcd(in(InWord::second)));
               write(st, St::rtcDow, in(InWord::weekday) + 1u);
               write(st, St::vgaFrameCounter, st[St::vgaFrameCounter] + 1u);

               auto floppySectors = let(in(InWord::floppyBytes) / 512u);
               write(st, St::floppySectors, floppySectors);
               write(st, St::floppyHeads, u(2u));
               write(st, St::floppyCyls, select(floppySectors == 720u, 40u, 80u));
               write(st,
                     St::floppySpt,
                     select(floppySectors == 720u || floppySectors == 1440u,
                            u(9u),
                            select(floppySectors == 2400u,
                                   u(15u),
                                   select(floppySectors == 5760u, 36u, 18u))));

               auto hddSectors = let(in(InWord::hddBytes) / 512u);
               write(st, St::hddSectors, hddSectors);
               write(st, St::hddSpt, u(63u));
               write(st, St::hddHeads, u(16u));
               write(st,
                     St::hddCyls,
                     select(hddSectors > 0u, max(u(1u), hddSectors / (63u * 16u)), u(0u)));
               write(st, St::bootDrive, in(InWord::bootDrive));

               auto count = let(min(in(InWord::kbdCount), u(InWord::maxKeys)));
               auto i = var(u(0u));
               loop(i.get() < count,
                    [&]
                    {
                        ingestKey(input[u(InWord::keys) + i.get()]);
                        i += 1u;
                    });
           });
}
} // namespace PcShader
