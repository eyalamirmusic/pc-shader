// The packet: pc_cpu.wgsl's load_hot_state / save_hot_state and the `main`
// entry point (the interpreter-only loop: no run_fast_burst, no audio out).

#include "PcCpuKernel.h"

namespace PcShader
{
PcCpuKernel::PcCpuKernel(HotStorage storage)
    : ComputeProgram(ThreadGroupShape {1})
    , hotStorage(storage)
{
    compile();
}

void PcCpuKernel::define()
{
    // One thread runs the machine; the index only fixes the dispatch rank.
    auto thread = threadId();

    if (hotStorage == HotStorage::Private)
        hotPrivate = std::make_unique<Held<PrivateArray<UInt, (int) Hot::words>>>(
            [&] { return moduleArray<UInt, (int) Hot::words>(); });
    else
        h = shared<UInt>((int) Hot::words);

    if (hotStorage == HotStorage::Split)
    {
        hotScalars.resize(Hot::words);
        for (auto index = 0u; index < Hot::words; ++index)
            if (isScalarWord(index))
                hotScalars[index] = std::make_unique<Held<Var<UInt>>>(
                    [&] { return moduleVar(u(0u)); });
    }

    defineMemory();
    defineChipset();
    defineCpu();
    defineCpuStep();
    definePacket(thread);
}

void PcCpuKernel::definePacket(const UInt& thread)
{
    loadHotState = function<void()>(
        "load_hot_state",
        [&]
        {
            for (auto i = 0u; i < 8u; ++i)
                setHot(Hot::regs + i, state(St::regs + i));

            for (auto i = 0u; i < 4u; ++i)
            {
                auto segment = let(state(St::sregs + i) & 0xFFFFu);
                setHot(Hot::sregs + i, segment);
                setHot(Hot::sbase + i, segment << 4u);
            }

            auto copy = [&](unsigned to, unsigned from) { setHot(to, state(from)); };
            copy(Hot::ip, St::ip);
            copy(Hot::flags, St::flags);
            copy(Hot::halted, St::halted);
            copy(Hot::inhibitIrq, St::inhibitIrq);
            copy(Hot::cyclesLo, St::cyclesLo);
            copy(Hot::cyclesHi, St::cyclesHi);
            copy(Hot::instLo, St::instLo);
            copy(Hot::instHi, St::instHi);
            copy(Hot::picIrr, St::picIrr);
            copy(Hot::picIsr, St::picIsr);
            copy(Hot::picImr, St::picImr);
            copy(Hot::picVecBase, St::picVecBase);
            copy(Hot::pitAcc, St::pitAcc);
            for (auto channel = 0u; channel < 3u; ++channel)
            {
                copy(Hot::pitC0 + channel * 2u, St::pitCount + channel);
                copy(Hot::pitR0 + channel * 2u, St::pitReload + channel);
            }
            copy(Hot::pitM2, St::pitMode + 2);
            copy(Hot::pitO2, St::pitOut + 2);
            copy(Hot::pit2Period, St::pit2Period);
            copy(Hot::port61, St::port61);
            copy(Hot::port64Status, St::port64Status);
            copy(Hot::kbdHead, St::kbdHead);
            copy(Hot::kbdTail, St::kbdTail);
            copy(Hot::kbdDelay, St::kbdDelay);
            copy(Hot::uartLsr, St::uartLsr);
            copy(Hot::uartRxHead, St::uartRxHead);
            copy(Hot::uartRxTail, St::uartRxTail);

            setHot(Hot::vgaBeam, state(St::vgaStatus1) % 800u);
            setHot(Hot::polls3da, 0u);
            setHot(Hot::idlePolls, 0u);
            setHot(Hot::ioSync, 0u);
            setHot(Hot::resetReq, 0u);
            setHot(Hot::diskCmdReq, 0u);
            setHot(Hot::fetchWord, Hot::noFetchWord);
            setHot(Hot::fetchW0, 0u);
            setHot(Hot::fetchW1, 0u);
        });

    saveHotState = function<void()>(
        "save_hot_state",
        [&]
        {
            for (auto i = 0u; i < 8u; ++i)
                setState(St::regs + i, hot(Hot::regs + i));
            for (auto i = 0u; i < 4u; ++i)
                setState(St::sregs + i, hot(Hot::sregs + i));

            auto copy = [&](unsigned to, unsigned from) { setState(to, hot(from)); };
            copy(St::ip, Hot::ip);
            copy(St::flags, Hot::flags);
            copy(St::halted, Hot::halted);
            copy(St::inhibitIrq, Hot::inhibitIrq);
            copy(St::cyclesLo, Hot::cyclesLo);
            copy(St::cyclesHi, Hot::cyclesHi);
            copy(St::instLo, Hot::instLo);
            copy(St::instHi, Hot::instHi);
            copy(St::picIrr, Hot::picIrr);
            copy(St::picIsr, Hot::picIsr);
            copy(St::picImr, Hot::picImr);
            copy(St::picVecBase, Hot::picVecBase);
            copy(St::pitAcc, Hot::pitAcc);
            for (auto channel = 0u; channel < 3u; ++channel)
            {
                copy(St::pitCount + channel, Hot::pitC0 + channel * 2u);
                copy(St::pitReload + channel, Hot::pitR0 + channel * 2u);
            }
            copy(St::pitMode + 2, Hot::pitM2);
            copy(St::pitOut + 2, Hot::pitO2);
            copy(St::pit2Period, Hot::pit2Period);
            copy(St::port61, Hot::port61);
            copy(St::port64Status, Hot::port64Status);
            copy(St::kbdHead, Hot::kbdHead);
            copy(St::kbdTail, Hot::kbdTail);
            copy(St::kbdDelay, Hot::kbdDelay);
            copy(St::uartLsr, Hot::uartLsr);
            copy(St::uartRxHead, Hot::uartRxHead);
            copy(St::uartRxTail, Hot::uartRxTail);
            setState(St::vgaStatus1, hot(Hot::vgaBeam));

            // The 20-byte report the host reads back every packet.
            setState(St::report + 0, hot(Hot::instLo));
            setState(St::report + 1, hot(Hot::instHi));
            setState(St::report + 2, hot(Hot::cyclesLo));
            setState(St::report + 3, hot(Hot::halted));
            setState(St::report + 4, (sreg(1) << 16u) | ip());
        });

    // kbd_pump: move the next scancode into port 60h and raise IRQ1.
    auto kbdPump = function<void()>(
        "kbd_pump",
        [&]
        {
            auto delay = let(hot(Hot::kbdDelay));
            ifThen(delay > 0u,
                   [&]
                   {
                       setHot(Hot::kbdDelay, delay - 1u);
                       returnEarly();
                   });
            auto tail = let(hot(Hot::kbdTail));
            ifThen((hot(Hot::port64Status) & 1u) == 0u && tail != hot(Hot::kbdHead),
                   [&]
                   {
                       setState(St::port60, state(u(St::kbdFifo) + tail));
                       setHot(Hot::kbdTail, (tail + 1u) & 63u);
                       setHot(Hot::port64Status, hot(Hot::port64Status) | 1u);
                       setState(St::kbdIrqPending, 1u);
                       picRaiseIrq(u(1u));
                   });
        });

    auto stepSamples = [&](const UInt& count)
    {
        auto k = var(u(0u));
        loop(k.get() < count,
             [&]
             {
                 pitStepSample();
                 k += 1u;
             });
    };
    auto advanceBeam = [&](const UInt& count)
    { setHot(Hot::vgaBeam, (hot(Hot::vgaBeam) + count) % 800u); };
    auto keyQueued = [&]
    { return hot(Hot::kbdDelay) > 0u || hot(Hot::kbdTail) != hot(Hot::kbdHead); };

    ifThen(thread == 0u,
           [&]
           {
               loadHotState();

               auto cyclesPerSample = let(max(input[In::cyclesPerSample], 20u));
               auto samples = let(min(input[In::dispatchSamples], 48000u));
               auto s = var(u(0u));

               loop(s.get() < samples,
                    [&]
                    {
                        auto remaining = let(samples - s.get());
                        auto port61 = let(hot(Hot::port61));
                        auto bitbang = let((port61 & 3u) == 2u);
                        auto tone = let((port61 & 3u) == 3u);

                        auto block = var(u(1u));
                        auto counter0 = let(hot(Hot::pitC0));
                        ifThen(!bitbang && !keyQueued() && counter0 > 26u,
                               [&]
                               {
                                   auto safe = (counter0 - 1u) / 25u;
                                   auto most = select(tone, 8u, 32u);
                                   block = min(remaining, max(min(most, safe), 1u));
                               });

                        ifThen(keyQueued(), [&] { kbdPump(); });

                        // HLT with no IRQ able to wake the CPU: skip the block.
                        ifThen(hot(Hot::halted) != 0u && picPendingIrq() == noIrq,
                               [&]
                               {
                                   stepSamples(block.get());
                                   s += block.get();
                                   advanceBeam(block.get());
                                   continueLoop();
                               });

                        auto target = let(block.get() * cyclesPerSample);
                        auto blockCycles = var(u(0u));
                        auto samplesDone = var(block.get());
                        auto safety = var(block.get() * 128u);
                        setHot(Hot::ioSync, 0u);

                        auto samplesSoFar = [&]
                        {
                            return max(min(block.get(),
                                           (blockCycles.get() + cyclesPerSample - 1u)
                                               / cyclesPerSample),
                                       1u);
                        };

                        loop(blockCycles.get() < target && safety.get() > 0u,
                             [&]
                             {
                                 safety -= 1u;
                                 blockCycles += cpuStep();

                                 auto diskCommand = let(hot(Hot::diskCmdReq));
                                 ifThen(diskCommand != 0u,
                                        [&]
                                        {
                                            setHot(Hot::diskCmdReq, 0u);
                                            diskExecCmd(diskCommand & 0xFFu);
                                        });

                                 // A keyboard-controller reset is not ported:
                                 // the request is dropped.
                                 setHot(Hot::resetReq, 0u);

                                 // Nested, not `&&`: a call that touches
                                 // module state is recorded as a statement
                                 // ahead of the condition, so `&&` would run
                                 // pic_pending_irq after every instruction.
                                 ifThen(hot(Hot::halted) != 0u,
                                        [&]
                                        {
                                            ifThen(picPendingIrq() == noIrq,
                                                   [&] { breakLoop(); });
                                        });
                                 ifThen(hot(Hot::ioSync) >= 2u,
                                        [&]
                                        {
                                            samplesDone = samplesSoFar();
                                            breakLoop();
                                        });
                                 ifThen(block.get() > 1u
                                            && (hot(Hot::port61) != port61
                                                || hot(Hot::ioSync) != 0u),
                                        [&]
                                        {
                                            samplesDone = samplesSoFar();
                                            breakLoop();
                                        });
                             });

                        stepSamples(samplesDone.get());
                        s += samplesDone.get();
                        advanceBeam(samplesDone.get());

                        // VSync (2) and keyboard-idle (3) spin-waits: jump the
                        // PIT to the next retrace edge or IRQ0 tick.
                        auto sync = let(hot(Hot::ioSync));
                        ifThen(sync >= 2u,
                               [&]
                               {
                                   setHot(Hot::ioSync, 0u);
                                   setHot(Hot::polls3da, 0u);
                                   setHot(Hot::idlePolls, 0u);
                                   auto counter = let(hot(Hot::pitC0));
                                   ifThen(s.get() < samples && !bitbang && !keyQueued()
                                              && picPendingIrq() == noIrq && counter > 26u,
                                          [&]
                                          {
                                              auto skip = var(min(samples - s.get(),
                                                                  (counter - 1u) / 25u));
                                              ifThen(sync == 2u,
                                                     [&]
                                                     {
                                                         auto beam = let(hot(Hot::vgaBeam));
                                                         auto toEdge =
                                                             select(beam < 750u,
                                                                    750u - beam,
                                                                    800u - beam);
                                                         skip = min(skip.get(), toEdge);
                                                     });
                                              stepSamples(skip.get());
                                              s += skip.get();
                                              advanceBeam(skip.get());
                                          });
                               });
                    });

               saveHotState();
           });
}
} // namespace PcShader
