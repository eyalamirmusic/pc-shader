// The chipset subset: 8259 PIC, 8253 PIT (channels 0 and 1, channel 2 counted
// only), 8255/8042 ports, CMOS/RTC, the VGA register file, the debug port and
// the GPU DMA disk controller. pc_cpu.wgsl's pic_*, kbd_push, io_in8/16,
// io_out8/16, disk_exec_cmd and pit_step_sample.
//
// Not ported in the spike: the speaker (spk_* and speaker.wgsl), the COM1
// UART and serial mouse, the INT 33h mouse registers, EMS and the keyboard
// pump. Their ports read 0xFF (or 0) and ignore writes.

#include "PcCpuKernel.h"

namespace PcShader
{
void PcCpuKernel::defineChipset()
{
    picRaiseIrq = function<void(UInt)>(
        "pic_raise_irq",
        [&](UInt irq)
        {
            ifThen(irq < 8u,
                   [&] { setHot(Hot::picIrr, hot(Hot::picIrr) | (u(1u) << irq)); });
        });

    picLowerIrq = function<void(UInt)>(
        "pic_lower_irq",
        [&](UInt irq)
        {
            ifThen(irq < 8u,
                   [&] { setHot(Hot::picIrr, hot(Hot::picIrr) & ~(u(1u) << irq)); });
        });

    picPendingIrq = function<UInt()>(
        "pic_pending_irq",
        [&]
        {
            auto pending = let(hot(Hot::picIrr) & (~hot(Hot::picImr) & 0xFFu));
            ifThen(pending == 0u, [&] { returnEarly(u(noIrq)); });
            auto first = let(countTrailingZeros(pending));
            auto isr = let(hot(Hot::picIsr));
            ifThen(isr != 0u && countTrailingZeros(isr) <= first,
                   [&] { returnEarly(u(noIrq)); });
            return first;
        });

    kbdPush = function<void(UInt)>(
        "kbd_push",
        [&](UInt scancode)
        {
            auto head = let(hot(Hot::kbdHead));
            auto next = let((head + 1u) & 63u);
            ifThen(next != hot(Hot::kbdTail),
                   [&]
                   {
                       setState(u(St::kbdFifo) + head, scancode & 0xFFu);
                       setHot(Hot::kbdHead, next);
                   });
        });

    // PIT channel n's counter and reload sit side by side in HotState.
    auto pitCountIndex = [&](const UInt& channel) { return u(Hot::pitC0) + channel * 2u; };
    auto pitReloadIndex = [&](const UInt& channel) { return u(Hot::pitR0) + channel * 2u; };

    ioIn8 = function<UInt(UInt)>(
        "io_in8",
        [&](UInt port)
        {
            auto result = var(u(0xFFu));

            auto pitRead = [&]
            {
                auto channel = let(port - 0x40u);
                auto latched = let(state(u(St::pitLatched) + channel));
                auto value =
                    let(select(latched != 0u,
                               state(u(St::pitLatch) + channel) & 0xFFFFu,
                               hot(pitCountIndex(channel)) & 0xFFFFu));
                auto access = let(state(u(St::pitAccess) + channel));
                auto readHi = u(St::pitReadHi) + channel;

                ifThen(
                    access == 1u,
                    [&]
                    {
                        setState(u(St::pitLatched) + channel, u(0u));
                        result = value & 0xFFu;
                    },
                    [&]
                    {
                        ifThen(
                            access == 2u,
                            [&]
                            {
                                setState(u(St::pitLatched) + channel, u(0u));
                                result = (value >> 8u) & 0xFFu;
                            },
                            [&]
                            {
                                ifThen(
                                    state(readHi) == 0u,
                                    [&]
                                    {
                                        setState(readHi, u(1u));
                                        result = value & 0xFFu;
                                    },
                                    [&]
                                    {
                                        setState(readHi, u(0u));
                                        setState(u(St::pitLatched) + channel, u(0u));
                                        result = (value >> 8u) & 0xFFu;
                                    });
                            });
                    });
            };

            auto cmosRead = [&]
            {
                auto index = let(state(St::cmosIdx) & 0x7Fu);
                auto hms = let(state(St::rtcHms));
                auto ymd = let(state(St::rtcYmd));
                result = u(0u);
                switchOn(index,
                         caseOf(0x00, [&] { result = hms & 0xFFu; }),
                         caseOf(0x02, [&] { result = (hms >> 8u) & 0xFFu; }),
                         caseOf(0x04, [&] { result = (hms >> 16u) & 0xFFu; }),
                         caseOf(0x06, [&] { result = state(St::rtcDow) & 0xFFu; }),
                         caseOf(0x07, [&] { result = ymd & 0xFFu; }),
                         caseOf(0x08, [&] { result = (ymd >> 8u) & 0xFFu; }),
                         caseOf(0x09, [&] { result = (ymd >> 16u) & 0xFFu; }),
                         caseOf(0x32, [&] { result = (ymd >> 24u) & 0xFFu; }),
                         caseOf(0x0A, [&] { result = u(0x26u); }),
                         caseOf(0x0B, [&] { result = u(0x02u); }),
                         caseOf(0x0D, [&] { result = u(0x80u); }),
                         caseOf(0x10, [&] { result = u(0x40u); }),
                         caseOf(0x14, [&] { result = u(0x01u); }),
                         caseOf(0x15, [&] { result = u(0x80u); }),
                         caseOf(0x16, [&] { result = u(0x02u); }));
            };

            auto inputStatus1 = [&]
            {
                setState(St::vgaAcFlipFlop, 0u);
                auto inVblank = let(select(hot(Hot::vgaBeam) >= 750u, 8u, 0u));
                auto phase = let((state(St::vgaScanlinePhase) + 1u) & 0x3FFu);
                setState(St::vgaScanlinePhase, phase);
                auto inHblank = select((phase & 15u) >= 8u || inVblank != 0u, 1u, 0u);
                auto polls = let(hot(Hot::polls3da) + 1u);
                setHot(Hot::polls3da, polls);
                ifThen(polls >= 32u, [&] { setHot(Hot::ioSync, 2u); });
                result = inVblank | inHblank;
            };

            auto dacRead = [&]
            {
                auto colour = let(state(u(St::vgaDac) + (state(St::vgaDacReadIdx) & 0xFFu)));
                auto sub = let(state(St::vgaDacReadSub));
                switchOn(sub,
                         caseOf(0,
                                [&]
                                {
                                    result = (colour >> 16u) & 0x3Fu;
                                    setState(St::vgaDacReadSub, 1u);
                                }),
                         caseOf(1,
                                [&]
                                {
                                    result = (colour >> 8u) & 0x3Fu;
                                    setState(St::vgaDacReadSub, 2u);
                                }),
                         defaultCase(
                             [&]
                             {
                                 result = colour & 0x3Fu;
                                 setState(St::vgaDacReadSub, 0u);
                                 setState(St::vgaDacReadIdx,
                                          (state(St::vgaDacReadIdx) + 1u) & 0xFFu);
                             }));
            };

            auto port60 = [&]
            {
                result = state(St::port60) & 0xFFu;
                setHot(Hot::port64Status, hot(Hot::port64Status) & ~u(1u));
                setState(St::kbdIrqPending, 0u);
                picLowerIrq(u(1u));
                setHot(Hot::kbdDelay, 2u);
                setHot(Hot::ioSync, 1u);
            };

            auto port61 = [&]
            {
                auto refresh = (hot(Hot::cyclesLo) >> 7u) & 1u;
                auto timer2 = hot(Hot::pitO2) & 1u;
                result = (hot(Hot::port61) & 0x0Fu) | (refresh << 4u) | (timer2 << 5u);
            };

            switchOn(
                port,
                caseOf(0x20,
                       [&]
                       {
                           result = select(state(St::picReadIsr) != 0u,
                                           hot(Hot::picIsr),
                                           hot(Hot::picIrr))
                                    & 0xFFu;
                       }),
                caseOf(0x21, [&] { result = hot(Hot::picImr) & 0xFFu; }),
                caseOf(0xA0, [&] { result = u(0u); }),
                caseOf(0xA1, [&] { result = state(St::pic2Imr) & 0xFFu; }),
                caseOf({0x40, 0x41, 0x42}, pitRead),
                caseOf(0x60, port60),
                caseOf(0x61, port61),
                caseOf(0x62, [&] { result = ((hot(Hot::pitO2) & 1u) << 5u) | 0x0Cu; }),
                caseOf(0x64, [&] { result = hot(Hot::port64Status) & 0xFFu; }),
                caseOf(0x71, cmosRead),
                caseOf({0x3DA, 0x3BA}, inputStatus1),
                caseOf(0x3C0, [&] { result = state(St::vgaAcIdx) & 0x3Fu; }),
                caseOf(0x3C1,
                       [&]
                       {
                           result = state(u(St::vgaAc) + (state(St::vgaAcIdx) & 0x1Fu))
                                    & 0xFFu;
                       }),
                caseOf(0x3C2, [&] { result = u(0x10u); }),
                caseOf(0x3C4, [&] { result = state(St::vgaSeqIdx) & 7u; }),
                caseOf(0x3C5,
                       [&]
                       {
                           result = state(u(St::vgaSr) + (state(St::vgaSeqIdx) & 7u))
                                    & 0xFFu;
                       }),
                caseOf(0x3C6, [&] { result = state(St::vgaDacMask) & 0xFFu; }),
                caseOf(0x3C7, [&] { result = state(St::vgaDacState) & 3u; }),
                caseOf(0x3C8, [&] { result = state(St::vgaDacWriteIdx) & 0xFFu; }),
                caseOf(0x3C9, dacRead),
                caseOf(0x3CC, [&] { result = state(St::vgaMiscOut) & 0xFFu; }),
                caseOf(0x3CE, [&] { result = state(St::vgaGcIdx) & 0x0Fu; }),
                caseOf(0x3CF,
                       [&]
                       {
                           result = state(u(St::vgaGc) + (state(St::vgaGcIdx) & 0x0Fu))
                                    & 0xFFu;
                       }),
                caseOf({0x3D4, 0x3B4}, [&] { result = state(St::vgaCrtcIdx) & 0x1Fu; }),
                caseOf({0x3D5, 0x3B5},
                       [&]
                       {
                           result =
                               state(u(St::vgaCr) + (state(St::vgaCrtcIdx) & 0x1Fu))
                               & 0xFFu;
                       }),
                caseOf(0x3D8, [&] { result = state(St::vgaCgaMode) & 0xFFu; }),
                caseOf(0x3D9, [&] { result = state(St::vgaCgaColor) & 0xFFu; }),
                caseOf(0x507, [&] { result = state(St::diskStatus) & 0xFFu; }));

            return result.get();
        });

    ioIn16 = function<UInt(UInt)>(
        "io_in16",
        [&](UInt port)
        {
            auto result = var(u(0u));
            auto handled = var(true);

            switchOn(port,
                     caseOf(0x501, [&] { result = state(St::diskResA) & 0xFFFFu; }),
                     caseOf(0x502, [&] { result = state(St::diskResB) & 0xFFFFu; }),
                     caseOf(0x503, [&] { result = state(St::diskResC) & 0xFFFFu; }),
                     caseOf(0x504, [&] { result = state(St::diskResD) & 0xFFFFu; }),
                     caseOf(0x506, [&] { result = state(St::diskStatus) & 0xFFFFu; }),
                     // Mouse (0x510..0x524) and EMS (0x530..0x536) registers
                     // are not ported: they read 0.
                     caseOf({0x510, 0x512, 0x514, 0x516, 0x518, 0x51A, 0x51C,
                             0x51E, 0x520, 0x522, 0x524, 0x530, 0x532, 0x534, 0x536},
                            [&] { result = u(0u); }),
                     defaultCase([&] { handled = false; }));

            ifThen(!handled.get(),
                   [&]
                   {
                       auto low = ioIn8(port);
                       auto high = ioIn8((port + 1u) & 0xFFFFu);
                       result = low | (high << 8u);
                   });

            return result.get();
        });

    ioOut8 = function<void(UInt, UInt)>(
        "io_out8",
        [&](UInt port, UInt valueIn)
        {
            setHot(Hot::polls3da, 0u);
            setHot(Hot::idlePolls, 0u);
            auto value = let(valueIn & 0xFFu);

            auto picCommand = [&]
            {
                ifThen(
                    (value & 0x10u) != 0u,
                    [&]
                    {
                        setState(St::picIcwStep, 1u);
                        setState(St::picIcw4Needed, value & 1u);
                        setHot(Hot::picIsr, 0u);
                        setHot(Hot::picImr, 0u);
                    },
                    [&]
                    {
                        ifThen(
                            (value & 0x08u) != 0u,
                            [&]
                            {
                                ifThen((value & 0x02u) != 0u,
                                       [&] { setState(St::picReadIsr, value & 1u); });
                            },
                            [&]
                            {
                                auto command = let((value >> 5u) & 7u);
                                auto isr = let(hot(Hot::picIsr));
                                ifThen(command == 1u && isr != 0u,
                                       [&]
                                       {
                                           setHot(Hot::picIsr,
                                                  isr & ~(u(1u) << countTrailingZeros(isr)));
                                       });
                                ifThen(command == 3u,
                                       [&]
                                       {
                                           setHot(Hot::picIsr,
                                                  isr & ~(u(1u) << (value & 7u)));
                                       });
                            });
                    });
            };

            auto picData = [&]
            {
                auto step = let(state(St::picIcwStep));
                switchOn(step,
                         caseOf(1,
                                [&]
                                {
                                    setHot(Hot::picVecBase, value & 0xF8u);
                                    setState(St::picIcwStep, 2u);
                                }),
                         caseOf(2,
                                [&]
                                {
                                    setState(St::picIcwStep,
                                             select(state(St::picIcw4Needed) != 0u,
                                                    3u,
                                                    0u));
                                }),
                         caseOf(3, [&] { setState(St::picIcwStep, 0u); }),
                         defaultCase([&] { setHot(Hot::picImr, value); }));
            };

            auto pic2Data = [&]
            {
                auto step = let(state(St::pic2IcwStep));
                switchOn(step,
                         caseOf(1,
                                [&]
                                {
                                    setState(St::pic2VecBase, value & 0xF8u);
                                    setState(St::pic2IcwStep, 2u);
                                }),
                         caseOf(2, [&] { setState(St::pic2IcwStep, 3u); }),
                         caseOf(3, [&] { setState(St::pic2IcwStep, 0u); }),
                         defaultCase([&] { setState(St::pic2Imr, value); }));
            };

            auto pitControl = [&]
            {
                auto channel = let((value >> 6u) & 3u);
                ifThen(channel < 3u,
                       [&]
                       {
                           auto access = let((value >> 4u) & 3u);
                           ifThen(
                               access == 0u,
                               [&]
                               {
                                   ifThen(state(u(St::pitLatched) + channel) == 0u,
                                          [&]
                                          {
                                              setState(u(St::pitLatch) + channel,
                                                       hot(pitCountIndex(channel))
                                                           & 0xFFFFu);
                                              setState(u(St::pitLatched) + channel,
                                                       u(1u));
                                          });
                               },
                               [&]
                               {
                                   setState(u(St::pitAccess) + channel, access);
                                   auto bits = (value >> 1u) & 7u;
                                   auto mode = let(select(bits >= 6u, bits - 4u, bits));
                                   setState(u(St::pitMode) + channel, mode);
                                   setState(u(St::pitReadHi) + channel, u(0u));
                                   setState(u(St::pitWriteHi) + channel, u(0u));
                                   ifThen(channel == 2u,
                                          [&]
                                          {
                                              setHot(Hot::pitM2, mode);
                                              setHot(Hot::pit2Period, 0u);
                                              setHot(Hot::pitO2,
                                                     select(mode == 0u, 0u, 1u));
                                              setHot(Hot::ioSync, 1u);
                                          });
                               });
                       });
            };

            auto pitData = [&]
            {
                auto channel = let(port - 0x40u);
                auto access = let(state(u(St::pitAccess) + channel));
                auto reload = var(u(0u));
                auto done = var(false);

                switchOn(access,
                         caseOf(1,
                                [&]
                                {
                                    reload = value;
                                    done = true;
                                }),
                         caseOf(2,
                                [&]
                                {
                                    reload = value << 8u;
                                    done = true;
                                }),
                         defaultCase(
                             [&]
                             {
                                 auto writeHi = let(state(u(St::pitWriteHi) + channel));
                                 ifThen(
                                     (writeHi & 1u) == 0u,
                                     [&]
                                     {
                                         setState(u(St::pitWriteHi) + channel,
                                                  u(1u) | (value << 8u));
                                     },
                                     [&]
                                     {
                                         reload = ((writeHi >> 8u) & 0xFFu) | (value << 8u);
                                         setState(u(St::pitWriteHi) + channel, u(0u));
                                         done = true;
                                     });
                             }));

                ifThen(done.get(),
                       [&]
                       {
                           auto r = let(select((reload.get() & 0xFFFFu) == 0u,
                                               u(65536u),
                                               reload.get() & 0xFFFFu));
                           setHot(pitReloadIndex(channel), r);
                           // In periodic modes a divisor-only write takes
                           // effect on reload.
                           ifThen(channel != 2u || hot(Hot::pit2Period) == 0u
                                      || hot(Hot::pitM2) == 0u
                                      || (hot(Hot::port61) & 1u) == 0u,
                                  [&]
                                  {
                                      setHot(pitCountIndex(channel), r);
                                      ifThen(channel == 2u,
                                             [&] { setHot(Hot::pit2Period, r); });
                                  });
                           ifThen(channel == 0u || channel == 2u,
                                  [&] { setHot(Hot::ioSync, 1u); });
                           ifThen(channel == 2u && hot(Hot::pitM2) == 0u,
                                  [&] { setHot(Hot::pitO2, 0u); });
                       });
            };

            auto port61 = [&]
            {
                auto oldGate = let(hot(Hot::port61) & 1u);
                auto newGate = let(value & 1u);
                auto mode2 = let(hot(Hot::pitM2));
                ifThen(mode2 != 0u && newGate == 0u, [&] { setHot(Hot::pitO2, 1u); });
                ifThen(oldGate == 0u && newGate != 0u && mode2 != 0u
                           && hot(Hot::pit2Period) != 0u,
                       [&]
                       {
                           auto reload2 = let(hot(Hot::pitR2));
                           setHot(Hot::pitC2, reload2);
                           setHot(Hot::pit2Period, reload2);
                       });
                setHot(Hot::port61, value);
                ifThen((value & 0x80u) != 0u,
                       [&]
                       {
                           setHot(Hot::port64Status, hot(Hot::port64Status) & ~u(1u));
                           setState(St::kbdIrqPending, 0u);
                           picLowerIrq(u(1u));
                       });
                setHot(Hot::ioSync, 1u);
            };

            auto port64 = [&]
            {
                setState(St::kbdCmd, value);
                ifThen(value == 0xAAu,
                       [&]
                       {
                           kbdPush(u(0x55u));
                           setHot(Hot::ioSync, 1u);
                       });
                ifThen(value == 0xFEu,
                       [&]
                       {
                           setHot(Hot::resetReq, 1u);
                           setHot(Hot::ioSync, 1u);
                       });
            };

            auto debugPort = [&]
            {
                auto head = let(state(St::dbgHead));
                setState(u(St::dbgBuf) + (head & 255u), value);
                setState(St::dbgHead, head + 1u);
                setState(St::vgaPortDebug, value);
            };

            auto attributeWrite = [&]
            {
                ifThen(
                    state(St::vgaAcFlipFlop) == 0u,
                    [&]
                    {
                        setState(St::vgaAcIdx, value & 0x3Fu);
                        setState(St::vgaAcFlipFlop, 1u);
                    },
                    [&]
                    {
                        setState(u(St::vgaAc) + (state(St::vgaAcIdx) & 0x1Fu), value);
                        setState(St::vgaAcFlipFlop, 0u);
                    });
            };

            auto dacWrite = [&]
            {
                auto index = let(state(St::vgaDacWriteIdx) & 0xFFu);
                auto colour = var(state(u(St::vgaDac) + index));
                auto level = value & 0x3Fu;
                auto sub = let(state(St::vgaDacWriteSub));
                switchOn(sub,
                         caseOf(0,
                                [&]
                                {
                                    colour = (colour.get() & 0x00FFFFu) | (level << 16u);
                                    setState(St::vgaDacWriteSub, 1u);
                                }),
                         caseOf(1,
                                [&]
                                {
                                    colour = (colour.get() & 0xFF00FFu) | (level << 8u);
                                    setState(St::vgaDacWriteSub, 2u);
                                }),
                         defaultCase(
                             [&]
                             {
                                 colour = (colour.get() & 0xFFFF00u) | level;
                                 setState(St::vgaDacWriteSub, 0u);
                                 setState(St::vgaDacWriteIdx, (index + 1u) & 0xFFu);
                             }));
                setState(u(St::vgaDac) + index, colour.get());
            };

            auto cgaMode = [&]
            {
                setState(St::vgaCgaMode, value);
                auto ac10 = let(state(St::vgaAc + 0x10));
                setState(St::vgaAc + 0x10,
                         select((value & 0x20u) != 0u, ac10 | 0x08u, ac10 & ~u(0x08u)));
            };

            switchOn(
                port,
                caseOf(0x20, picCommand),
                caseOf(0x21, picData),
                caseOf(0xA0,
                       [&]
                       {
                           ifThen((value & 0x10u) != 0u,
                                  [&] { setState(St::pic2IcwStep, 1u); });
                       }),
                caseOf(0xA1, pic2Data),
                caseOf(0x43, pitControl),
                caseOf({0x40, 0x41, 0x42}, pitData),
                caseOf(0x61, port61),
                caseOf(0x64, port64),
                caseOf(0x70, [&] { setState(St::cmosIdx, value & 0x7Fu); }),
                caseOf(0xE9, debugPort),
                caseOf(0x3C0, attributeWrite),
                caseOf(0x3C2, [&] { setState(St::vgaMiscOut, value); }),
                caseOf(0x3C4, [&] { setState(St::vgaSeqIdx, value & 7u); }),
                caseOf(0x3C5,
                       [&] { setState(u(St::vgaSr) + (state(St::vgaSeqIdx) & 7u), value); }),
                caseOf(0x3C6, [&] { setState(St::vgaDacMask, value); }),
                caseOf(0x3C7,
                       [&]
                       {
                           setState(St::vgaDacReadIdx, value);
                           setState(St::vgaDacReadSub, 0u);
                           setState(St::vgaDacState, 3u);
                       }),
                caseOf(0x3C8,
                       [&]
                       {
                           setState(St::vgaDacWriteIdx, value);
                           setState(St::vgaDacWriteSub, 0u);
                           setState(St::vgaDacState, 0u);
                       }),
                caseOf(0x3C9, dacWrite),
                caseOf(0x3CE, [&] { setState(St::vgaGcIdx, value & 0x0Fu); }),
                caseOf(0x3CF,
                       [&] { setState(u(St::vgaGc) + (state(St::vgaGcIdx) & 0x0Fu), value); }),
                caseOf({0x3D4, 0x3B4}, [&] { setState(St::vgaCrtcIdx, value & 0x1Fu); }),
                caseOf({0x3D5, 0x3B5},
                       [&]
                       { setState(u(St::vgaCr) + (state(St::vgaCrtcIdx) & 0x1Fu), value); }),
                caseOf(0x3D8, cgaMode),
                caseOf(0x3D9, [&] { setState(St::vgaCgaColor, value); }),
                // GPU DMA disk controller: run by the packet loop, outside
                // cpu_step, as in WGSL.
                caseOf(0x507,
                       [&]
                       {
                           setHot(Hot::diskCmdReq, value | 0x100u);
                           setHot(Hot::ioSync, 1u);
                       }));
        });

    ioOut16 = function<void(UInt, UInt)>(
        "io_out16",
        [&](UInt port, UInt valueIn)
        {
            auto value = let(valueIn & 0xFFFFu);
            auto handled = var(true);

            switchOn(port,
                     caseOf(0x500, [&] { setState(St::diskDrive, value); }),
                     caseOf(0x501, [&] { setState(St::diskLbaLo, value); }),
                     caseOf(0x502, [&] { setState(St::diskLbaHi, value); }),
                     caseOf(0x503, [&] { setState(St::diskCount, value); }),
                     caseOf(0x504, [&] { setState(St::diskDmaSeg, value); }),
                     caseOf(0x505, [&] { setState(St::diskDmaOff, value); }),
                     // Mouse and EMS registers: not ported, writes ignored.
                     caseOf({0x510, 0x512, 0x514, 0x516, 0x518, 0x51A, 0x51C,
                             0x51E, 0x520, 0x530, 0x532, 0x534, 0x536, 0x538},
                            [&] {}),
                     defaultCase([&] { handled = false; }));

            ifThen(!handled.get(),
                   [&]
                   {
                       ioOut8(port, value & 0xFFu);
                       ioOut8((port + 1u) & 0xFFFFu, (value >> 8u) & 0xFFu);
                   });
        });

    diskExecCmd = function<void(UInt)>(
        "disk_exec_cmd",
        [&](UInt command)
        {
            auto clearResults = [&]
            {
                setState(St::diskResA, 0u);
                setState(St::diskResB, 0u);
                setState(St::diskResC, 0u);
                setState(St::diskResD, 0u);
            };

            auto drive = let(state(St::diskDrive) & 0xFFu);
            auto isHdd = let(drive == 0x80u);
            auto isFloppy = drive == 0x00u;
            ifThen(!isHdd && !isFloppy,
                   [&]
                   {
                       setState(St::diskStatus, 0x01u);
                       clearResults();
                       returnEarly();
                   });

            auto totalSectors =
                let(select(isHdd, state(St::hddSectors), state(St::floppySectors)));

            ifThen(command == 3u,
                   [&]
                   {
                       ifThen(
                           totalSectors == 0u,
                           [&]
                           {
                               setState(St::diskStatus, 0x01u);
                               clearResults();
                           },
                           [&]
                           {
                               setState(St::diskStatus, 0u);
                               setState(St::diskResA, totalSectors & 0xFFFFu);
                               setState(St::diskResB,
                                        select(isHdd,
                                               state(St::hddSpt),
                                               state(St::floppySpt)));
                               setState(St::diskResC,
                                        select(isHdd,
                                               state(St::hddHeads),
                                               state(St::floppyHeads)));
                               setState(St::diskResD,
                                        select(isHdd,
                                               state(St::hddCyls),
                                               state(St::floppyCyls)));
                           });
                       returnEarly();
                   });

            ifThen(command == 4u,
                   [&]
                   {
                       setState(St::diskStatus, 0u);
                       setState(St::diskResA, state(St::bootDrive));
                       setState(St::diskResB,
                                select(state(St::floppySectors) > 0u, 1u, 0u));
                       setState(St::diskResC, select(state(St::hddSectors) > 0u, 1u, 0u));
                       setState(St::diskResD, (totalSectors >> 16u) & 0xFFFFu);
                       returnEarly();
                   });

            auto lba = let(state(St::diskLbaLo) | (state(St::diskLbaHi) << 16u));
            auto count = let(state(St::diskCount) & 0xFFu);
            ifThen(totalSectors == 0u || lba + count > totalSectors,
                   [&]
                   {
                       setState(St::diskStatus, 0x04u);
                       returnEarly();
                   });

            auto segBase = let((state(St::diskDmaSeg) & 0xFFFFu) << 4u);
            auto offset = let(state(St::diskDmaOff) & 0xFFFFu);
            auto totalBytes = let(count * 512u);
            auto diskOffset = let(lba * 512u);
            auto baseWord = let(select(isHdd, u(hddWordOffset), u(0u)));
            auto startPhys = let((segBase + offset) & 0xFFFFFu);
            auto alignedFast = let(offset + totalBytes <= 0x10000u
                                   && (startPhys & 3u) == 0u
                                   && startPhys + totalBytes <= 0xA0000u);

            auto diskByte = [&](const UInt& byteOffset)
            {
                auto index = (byteOffset >> 2u) + baseWord;
                return (disk[index] >> ((byteOffset & 3u) * 8u)) & 0xFFu;
            };

            ifThen(
                command == 1u,
                [&]
                {
                    ifThen(
                        alignedFast,
                        [&]
                        {
                            auto words = let(totalBytes >> 2u);
                            auto to = let(startPhys >> 2u);
                            auto from = let(baseWord + (diskOffset >> 2u));
                            auto i = var(u(0u));
                            loop(i.get() < words,
                                 [&]
                                 {
                                     write(mem, to + i.get(), disk[from + i.get()]);
                                     i += 1u;
                                 });
                            setHot(Hot::fetchWord, Hot::noFetchWord);
                        },
                        [&]
                        {
                            auto i = var(u(0u));
                            loop(i.get() < totalBytes,
                                 [&]
                                 {
                                     memW8(segBase,
                                           (offset + i.get()) & 0xFFFFu,
                                           diskByte(diskOffset + i.get()));
                                     i += 1u;
                                 });
                        });
                    setState(St::diskStatus, 0u);
                },
                [&]
                {
                    ifThen(
                        command == 2u,
                        [&]
                        {
                            auto i = var(u(0u));
                            loop(i.get() < totalBytes,
                                 [&]
                                 {
                                     auto byteOffset = diskOffset + i.get();
                                     auto index = (byteOffset >> 2u) + baseWord;
                                     auto shift = (byteOffset & 3u) * 8u;
                                     auto value =
                                         memR8(segBase, (offset + i.get()) & 0xFFFFu);
                                     write(disk,
                                           index,
                                           (disk[index] & ~(u(0xFFu) << shift))
                                               | (value << shift));
                                     i += 1u;
                                 });
                            setState(St::diskStatus, 0u);
                        },
                        [&] { setState(St::diskStatus, 0x01u); });
                });
        });

    // pit_step_sample without the speaker: advance the PIT by one 48 kHz
    // sample and raise IRQ0 when channel 0 wraps.
    pitStepSample = function<void()>(
        "pit_step_sample",
        [&]
        {
            auto acc = let(hot(Hot::pitAcc) + 1193182u);
            auto ticks = let(acc / 48000u);
            setHot(Hot::pitAcc, acc - ticks * 48000u);

            for (auto channel = 0u; channel < 3u; ++channel)
            {
                auto countIndex = Hot::pitC0 + channel * 2u;
                auto reloadIndex = Hot::pitR0 + channel * 2u;
                auto count = let(hot(countIndex));
                ifThen(
                    count <= ticks,
                    [&]
                    {
                        auto reload = let(max(hot(reloadIndex), 1u));
                        setHot(countIndex, reload - ((ticks - count) % reload));
                        if (channel == 0u)
                            picRaiseIrq(u(0u));
                    },
                    [&] { setHot(countIndex, count - ticks); });
            }
        });
}
} // namespace PcShader
