// cpu_step: execute one 8086/80186 instruction and return its cycle cost.
// A port of the WGSL function of that name: the IRQ check, the prefix loop,
// the hot opcode ranges as an if-chain, and every other opcode as one switch
// built from a runtime list of cases (SwitchCases).

#include "PcCpuKernel.h"


namespace PcShader
{
void PcCpuKernel::defineCpuStep()
{
    cpuStep = function<UInt()>(
        "cpu_step",
        [&]
        {
            // IRQ check: one AND when nothing is pending.
            auto pending = let(hot(Hot::picIrr) & (~hot(Hot::picImr) & 0xFFu));
            ifThen(pending != 0u && hot(Hot::inhibitIrq) == 0u && (flags() & F_IF) != 0u,
                   [&]
                   {
                       auto irq = picPendingIrq();
                       ifThen(irq != noIrq,
                              [&]
                              {
                                  auto bit = let(u(1u) << irq);
                                  setHot(Hot::picIrr, hot(Hot::picIrr) & ~bit);
                                  setHot(Hot::picIsr, hot(Hot::picIsr) | bit);
                                  doInt(hot(Hot::picVecBase) + irq);
                                  returnEarly(u(24u));
                              });
                   });

            ifThen(hot(Hot::halted) != 0u, [&] { returnEarly(u(16u)); });

            auto wasInhibit = let(hot(Hot::inhibitIrq));
            setHot(Hot::inhibitIrq, 0u);
            auto trapPending = let((flags() & F_TF) != 0u && wasInhibit == 0u);

            auto opIp = let(ip());
            setHot(Hot::segOverride, Hot::noSegment);
            auto repMode = var(u(0u));
            auto opcode = var(fetch8());

            // Prefixes: only loop when the first byte could be one.
            auto isPrefix = [&](const UInt& b)
            {
                return b == 0x26u || b == 0x2Eu || b == 0x36u || b == 0x3Eu || b == 0xF0u
                       || b == 0xF2u || b == 0xF3u;
            };
            ifThen(isPrefix(opcode.get()),
                   [&]
                   {
                       auto count = var(u(0u));
                       loop(count.get() < 15u,
                            [&]
                            {
                                ifThen(!isPrefix(opcode.get()), [&] { breakLoop(); });
                                switchOn(opcode.get(),
                                         caseOf(0x26, [&] { setHot(Hot::segOverride, 0u); }),
                                         caseOf(0x2E, [&] { setHot(Hot::segOverride, 1u); }),
                                         caseOf(0x36, [&] { setHot(Hot::segOverride, 2u); }),
                                         caseOf(0x3E, [&] { setHot(Hot::segOverride, 3u); }),
                                         caseOf(0xF2, [&] { repMode = u(1u); }),
                                         caseOf(0xF3, [&] { repMode = u(2u); }));
                                opcode = fetch8();
                                count += 1u;
                            });
                   });

            auto op = let(opcode.get());
            auto rep = let(repMode.get());
            auto cycles = var(u(4u));

            auto interrupt = [&](unsigned vector)
            {
                setIp(opIp);
                doInt(u(vector));
            };

            // --- Group 1: ALU r/m,r / r,r/m / acc,imm (0x00..0x3F, low 3 bits 0..5)
            auto group1 = [&]
            {
                auto alu = let((op >> 3u) & 7u);
                auto store = alu != 7u;
                switchOn(
                    op & 7u,
                    caseOf(0,
                           [&]
                           {
                               decodeModrm();
                               auto r = aluOp(alu, readRm8(), getR8(modrmReg()), boolean(false));
                               ifThen(store, [&] { writeRm8(r); });
                           }),
                    caseOf(1,
                           [&]
                           {
                               decodeModrm();
                               auto r = aluOp(alu, readRm16(), reg(modrmReg()), boolean(true));
                               ifThen(store, [&] { writeRm16(r); });
                           }),
                    caseOf(2,
                           [&]
                           {
                               decodeModrm();
                               auto r = aluOp(alu, getR8(modrmReg()), readRm8(), boolean(false));
                               ifThen(store, [&] { setR8(modrmReg(), r); });
                           }),
                    caseOf(3,
                           [&]
                           {
                               decodeModrm();
                               auto r = aluOp(alu, reg(modrmReg()), readRm16(), boolean(true));
                               ifThen(store, [&] { setReg(modrmReg(), r); });
                           }),
                    caseOf(4,
                           [&]
                           {
                               auto imm = fetch8();
                               auto r = aluOp(alu, getR8(u(0u)), imm, boolean(false));
                               ifThen(store, [&] { setR8(u(0u), r); });
                           }),
                    defaultCase(
                        [&]
                        {
                            auto imm = fetch16();
                            auto r = aluOp(alu, reg(0u), imm, boolean(true));
                            ifThen(store, [&] { setReg(0u, r); });
                        }));
                cycles = u(3u);
            };

            auto incDec = [&]
            {
                auto index = let(op & 7u);
                auto savedCf = let(flags() & F_CF);
                auto r = aluOp(select(op >= 0x48u, 5u, 0u), reg(index), u(1u), boolean(true));
                setReg(index, r);
                setFlagsWord((flags() & ~u(F_CF)) | savedCf);
                cycles = u(2u);
            };

            auto jcc = [&]
            {
                auto rel = let(sext8(fetch8()));
                ifThen(
                    evalCc(op & 0xFu),
                    [&]
                    {
                        setIp((ip() + rel) & 0xFFFFu);
                        cycles = u(6u);
                    },
                    [&] { cycles = u(3u); });
            };

            auto xchgAx = [&]
            {
                auto index = let(op & 7u);
                auto ax = let(reg(0u));
                setReg(0u, reg(index));
                setReg(index, ax);
                cycles = u(2u);
            };

            // --- Everything else: one switch over a runtime-built case list.
            auto cases = SwitchCases {};
            auto on = [&](std::initializer_list<std::int64_t> labels, auto body)
            {
                cases.add(caseOf(labels, std::function<void()>(body)));
            };

            // Segment PUSH / POP
            on({0x06}, [&] { push16(sreg(0)); });
            on({0x07}, [&] { setSreg(u(0u), pop16()); });
            on({0x0E}, [&] { push16(sreg(1)); });
            on({0x16}, [&] { push16(sreg(2)); });
            on({0x17},
               [&]
               {
                   setSreg(u(2u), pop16());
                   setHot(Hot::inhibitIrq, 1u);
               });
            on({0x1E}, [&] { push16(sreg(3)); });
            on({0x1F}, [&] { setSreg(u(3u), pop16()); });

            // BCD adjust
            auto decimalAdjust = [&](bool subtract)
            {
                auto oldAl = let(getR8(u(0u)));
                auto oldCf = let((flags() & F_CF) != 0u);
                auto al = var(oldAl);
                auto cf = var(false);
                ifThen(
                    (oldAl & 0x0Fu) > 9u || (flags() & F_AF) != 0u,
                    [&]
                    {
                        if (subtract)
                        {
                            auto borrow = al.get() < 6u;
                            cf = oldCf || borrow;
                            al = (al.get() - 6u) & 0xFFu;
                        }
                        else
                        {
                            auto sum = let(al.get() + 6u);
                            al = sum & 0xFFu;
                            cf = oldCf || sum > 0xFFu;
                        }
                        setFlagBit(u(F_AF), boolean(true));
                    },
                    [&] { setFlagBit(u(F_AF), boolean(false)); });
                ifThen(oldAl > 0x99u || oldCf,
                       [&]
                       {
                           al = (subtract ? al.get() - 0x60u : al.get() + 0x60u) & 0xFFu;
                           cf = true;
                       });
                setR8(u(0u), al.get());
                setSzp(al.get(), boolean(false));
                setFlagBit(u(F_CF), cf.get());
            };
            on({0x27}, [&] { decimalAdjust(false); }); // DAA
            on({0x2F}, [&] { decimalAdjust(true); }); // DAS

            auto asciiAdjust = [&](bool subtract)
            {
                auto al = var(getR8(u(0u)));
                auto ah = var(getR8(u(4u)));
                ifThen(
                    (al.get() & 0x0Fu) > 9u || (flags() & F_AF) != 0u,
                    [&]
                    {
                        al = (subtract ? al.get() - 6u : al.get() + 6u) & 0xFFu;
                        ah = (subtract ? ah.get() - 1u : ah.get() + 1u) & 0xFFu;
                        setFlagBit(u(F_AF | F_CF), boolean(true));
                    },
                    [&] { setFlagBit(u(F_AF | F_CF), boolean(false)); });
                setR8(u(0u), al.get() & 0x0Fu);
                setR8(u(4u), ah.get());
            };
            on({0x37}, [&] { asciiAdjust(false); }); // AAA
            on({0x3F}, [&] { asciiAdjust(true); }); // AAS

            // 80186: PUSHA / POPA / BOUND / PUSH imm / IMUL imm / INS / OUTS
            on({0x60},
               [&]
               {
                   auto sp = let(reg(4u));
                   push16(reg(0u));
                   push16(reg(1u));
                   push16(reg(2u));
                   push16(reg(3u));
                   push16(sp);
                   push16(reg(5u));
                   push16(reg(6u));
                   push16(reg(7u));
                   cycles = u(12u);
               });
            on({0x61},
               [&]
               {
                   setReg(7u, pop16());
                   setReg(6u, pop16());
                   setReg(5u, pop16());
                   pop16();
                   setReg(3u, pop16());
                   setReg(2u, pop16());
                   setReg(1u, pop16());
                   setReg(0u, pop16());
                   cycles = u(12u);
               });
            on({0x62},
               [&]
               {
                   decodeModrm();
                   auto index = let(sext16i(reg(modrmReg())));
                   auto low = let(sext16i(memR16(eaBase(), eaOff())));
                   auto high = let(sext16i(memR16(eaBase(), (eaOff() + 2u) & 0xFFFFu)));
                   ifThen(index < low || index > high, [&] { interrupt(5u); });
               });
            on({0x68}, [&] { push16(fetch16()); });
            on({0x6A}, [&] { push16(sext8(fetch8())); });
            auto imulImmediate = [&](bool wide)
            {
                decodeModrm();
                auto source = let(sext16i(readRm16()));
                auto imm = let(wide ? sext16i(fetch16()) : sext8i(fetch8()));
                auto product = let(source * imm);
                auto result = let(toUInt(product) & 0xFFFFu);
                setReg(modrmReg(), result);
                setFlagBit(u(F_CF | F_OF), product != sext16i(result));
                cycles = u(10u);
            };
            on({0x69}, [&] { imulImmediate(true); });
            on({0x6B}, [&] { imulImmediate(false); });

            auto stringIo = [&](bool wide, bool output)
            {
                auto step = wide ? 2u : 1u;
                auto down = let((flags() & F_DF) != 0u);
                ifThen(rep == 0u || reg(1u) != 0u,
                       [&]
                       {
                           auto port = let(reg(2u));
                           if (!output)
                           {
                               auto di = let(reg(7u));
                               if (wide)
                                   memW16(sbase(0), di, ioIn16(port));
                               else
                                   memW8(sbase(0), di, ioIn8(port));
                               setReg(7u, advance(di, step, down));
                           }
                           else
                           {
                               auto si = let(reg(6u));
                               auto source = let(dataSegmentBase());
                               if (wide)
                                   ioOut16(port, memR16(source, si));
                               else
                                   ioOut8(port, memR8(source, si));
                               setReg(6u, advance(si, step, down));
                           }
                           ifThen(rep != 0u,
                                  [&]
                                  {
                                      auto cx = let((reg(1u) - 1u) & 0xFFFFu);
                                      setReg(1u, cx);
                                      ifThen(cx != 0u, [&] { setIp(opIp); });
                                  });
                       });
                cycles = u(6u);
            };
            on({0x6C}, [&] { stringIo(false, false); });
            on({0x6D}, [&] { stringIo(true, false); });
            on({0x6E}, [&] { stringIo(false, true); });
            on({0x6F}, [&] { stringIo(true, true); });

            // ALU r/m, imm
            on({0x80, 0x82},
               [&]
               {
                   decodeModrm();
                   auto imm = fetch8();
                   auto r = aluOp(modrmReg(), readRm8(), imm, boolean(false));
                   ifThen(modrmReg() != 7u, [&] { writeRm8(r); });
               });
            on({0x81},
               [&]
               {
                   decodeModrm();
                   auto imm = fetch16();
                   auto r = aluOp(modrmReg(), readRm16(), imm, boolean(true));
                   ifThen(modrmReg() != 7u, [&] { writeRm16(r); });
               });
            on({0x83},
               [&]
               {
                   decodeModrm();
                   auto imm = let(sext8(fetch8()));
                   auto r = aluOp(modrmReg(), readRm16(), imm, boolean(true));
                   ifThen(modrmReg() != 7u, [&] { writeRm16(r); });
               });

            // TEST and XCHG
            on({0x84},
               [&]
               {
                   decodeModrm();
                   aluOp(u(4u), readRm8(), getR8(modrmReg()), boolean(false));
               });
            on({0x85},
               [&]
               {
                   decodeModrm();
                   aluOp(u(4u), readRm16(), reg(modrmReg()), boolean(true));
               });
            on({0x86},
               [&]
               {
                   decodeModrm();
                   auto a = readRm8();
                   auto b = getR8(modrmReg());
                   writeRm8(b);
                   setR8(modrmReg(), a);
               });
            on({0x87},
               [&]
               {
                   decodeModrm();
                   auto a = readRm16();
                   auto b = let(reg(modrmReg()));
                   writeRm16(b);
                   setReg(modrmReg(), a);
               });

            // MOV variants
            on({0x88},
               [&]
               {
                   decodeModrm();
                   writeRm8(getR8(modrmReg()));
               });
            on({0x89},
               [&]
               {
                   decodeModrm();
                   writeRm16(reg(modrmReg()));
               });
            on({0x8A},
               [&]
               {
                   decodeModrm();
                   setR8(modrmReg(), readRm8());
               });
            on({0x8B},
               [&]
               {
                   decodeModrm();
                   setReg(modrmReg(), readRm16());
               });
            on({0x8C},
               [&]
               {
                   decodeModrm();
                   writeRm16(hot(u(Hot::sregs) + (modrmReg() & 3u)));
               });
            on({0x8D},
               [&]
               {
                   decodeModrm();
                   setReg(modrmReg(), eaOff());
               });
            on({0x8E},
               [&]
               {
                   decodeModrm();
                   auto segment = let(modrmReg() & 3u);
                   setSreg(segment, readRm16());
                   ifThen(segment == 2u, [&] { setHot(Hot::inhibitIrq, 1u); });
               });
            on({0x8F},
               [&]
               {
                   decodeModrm();
                   writeRm16(pop16());
               });

            // CBW, CWD, CALL far, WAIT, PUSHF, POPF, SAHF, LAHF
            on({0x98}, [&] { setReg(0u, sext8(reg(0u) & 0xFFu)); });
            on({0x99},
               [&] { setReg(2u, select((reg(0u) & 0x8000u) != 0u, 0xFFFFu, 0x0000u)); });
            on({0x9A},
               [&]
               {
                   auto newIp = fetch16();
                   auto newCs = fetch16();
                   push16(sreg(1));
                   push16(ip());
                   setSreg(u(1u), newCs);
                   setIp(newIp);
                   cycles = u(10u);
               });
            on({0x9B}, [&] {});
            on({0x9C}, [&] { push16(flags() | FLAGS_FIXED_ON); });
            on({0x9D}, [&] { setFlags(pop16()); });
            on({0x9E},
               [&]
               {
                   auto ah = (reg(0u) >> 8u) & 0xFFu;
                   setFlagsWord((flags() & 0xFF00u) | (ah & 0xD5u) | 0x02u);
               });
            on({0x9F}, [&] { setR8(u(4u), (flags() & 0xD5u) | 0x02u); });

            // MOV AL/AX, moffs
            on({0xA0},
               [&]
               {
                   auto offset = fetch16();
                   setR8(u(0u), memR8(dataSegmentBase(), offset));
               });
            on({0xA1},
               [&]
               {
                   auto offset = fetch16();
                   setReg(0u, memR16(dataSegmentBase(), offset));
               });
            on({0xA2},
               [&]
               {
                   auto offset = fetch16();
                   memW8(dataSegmentBase(), offset, reg(0u) & 0xFFu);
               });
            on({0xA3},
               [&]
               {
                   auto offset = fetch16();
                   memW16(dataSegmentBase(), offset, reg(0u));
               });

            // String operations, batched up to 256 iterations a step.
            auto readSized = [&](bool wide, const UInt& base, const UInt& offset)
            { return wide ? memR16(base, offset) : memR8(base, offset); };
            auto writeSized = [&](bool wide, const UInt& base, const UInt& offset, const UInt& value)
            {
                if (wide)
                    memW16(base, offset, value);
                else
                    memW8(base, offset, value & 0xFFu);
            };

            auto movs = [&](bool wide)
            {
                auto step = wide ? 2u : 1u;
                auto down = let((flags() & F_DF) != 0u);
                auto source = let(dataSegmentBase());
                auto target = let(sbase(0));
                auto si = var(reg(6u));
                auto di = var(reg(7u));
                ifThen(
                    rep == 0u,
                    [&]
                    {
                        writeSized(wide, target, di.get(), readSized(wide, source, si.get()));
                        setReg(6u, advance(si.get(), step, down));
                        setReg(7u, advance(di.get(), step, down));
                    },
                    [&]
                    {
                        ifThen(reg(1u) != 0u,
                               [&]
                               {
                                   auto batch = let(min(reg(1u), 256u));
                                   auto i = var(u(0u));
                                   loop(i.get() < batch,
                                        [&]
                                        {
                                            writeSized(wide,
                                                       target,
                                                       di.get(),
                                                       readSized(wide, source, si.get()));
                                            si = advance(si.get(), step, down);
                                            di = advance(di.get(), step, down);
                                            i += 1u;
                                        });
                                   setReg(6u, si.get());
                                   setReg(7u, di.get());
                                   auto cx = let((reg(1u) - batch) & 0xFFFFu);
                                   setReg(1u, cx);
                                   ifThen(cx != 0u, [&] { setIp(opIp); });
                                   cycles = batch * 3u;
                               });
                    });
            };
            on({0xA4}, [&] { movs(false); });
            on({0xA5}, [&] { movs(true); });

            // CMPS and SCAS: compare, and with REPE/REPNE stop on ZF.
            auto compareString = [&](bool wide, bool scan)
            {
                auto step = wide ? 2u : 1u;
                auto down = let((flags() & F_DF) != 0u);
                ifThen(rep == 0u || reg(1u) != 0u,
                       [&]
                       {
                           auto batch = let(select(rep != 0u, min(reg(1u), 256u), u(1u)));
                           auto source = let(dataSegmentBase());
                           auto target = let(sbase(0));
                           auto ax = let(reg(0u));
                           auto si = var(reg(6u));
                           auto di = var(reg(7u));
                           auto cx = var(reg(1u));
                           auto ran = var(u(0u));
                           auto stop = [&](const Bool& zf)
                           { return (rep == 2u && !zf) || (rep == 1u && zf); };

                           loop(ran.get() < batch,
                                [&]
                                {
                                    auto left = scan ? (wide ? ax : ax & 0xFFu)
                                                     : readSized(wide, source, si.get());
                                    aluOp(u(7u),
                                          left,
                                          readSized(wide, target, di.get()),
                                          boolean(wide));
                                    if (!scan)
                                        si = advance(si.get(), step, down);
                                    di = advance(di.get(), step, down);
                                    ran += 1u;
                                    ifThen(rep != 0u,
                                           [&]
                                           {
                                               cx = (cx.get() - 1u) & 0xFFFFu;
                                               ifThen(stop((flags() & F_ZF) != 0u),
                                                      [&] { breakLoop(); });
                                           });
                                });

                           if (!scan)
                               setReg(6u, si.get());
                           setReg(7u, di.get());
                           ifThen(rep != 0u,
                                  [&]
                                  {
                                      setReg(1u, cx.get());
                                      ifThen(cx.get() != 0u
                                                 && !stop((flags() & F_ZF) != 0u),
                                             [&] { setIp(opIp); });
                                  });
                           cycles = ran.get() * 4u;
                       });
            };
            on({0xA6}, [&] { compareString(false, false); });
            on({0xA7}, [&] { compareString(true, false); });
            on({0xAE}, [&] { compareString(false, true); });
            on({0xAF}, [&] { compareString(true, true); });

            on({0xA8}, [&] { aluOp(u(4u), reg(0u) & 0xFFu, fetch8(), boolean(false)); });
            on({0xA9}, [&] { aluOp(u(4u), reg(0u), fetch16(), boolean(true)); });

            auto stos = [&](bool wide)
            {
                auto step = wide ? 2u : 1u;
                auto down = let((flags() & F_DF) != 0u);
                auto target = let(sbase(0));
                auto ax = let(reg(0u));
                auto di = var(reg(7u));
                ifThen(
                    rep == 0u,
                    [&]
                    {
                        writeSized(wide, target, di.get(), ax);
                        setReg(7u, advance(di.get(), step, down));
                    },
                    [&]
                    {
                        ifThen(reg(1u) != 0u,
                               [&]
                               {
                                   auto batch = let(min(reg(1u), 256u));
                                   auto i = var(u(0u));
                                   loop(i.get() < batch,
                                        [&]
                                        {
                                            writeSized(wide, target, di.get(), ax);
                                            di = advance(di.get(), step, down);
                                            i += 1u;
                                        });
                                   setReg(7u, di.get());
                                   auto cx = let((reg(1u) - batch) & 0xFFFFu);
                                   setReg(1u, cx);
                                   ifThen(cx != 0u, [&] { setIp(opIp); });
                                   cycles = batch * 3u;
                               });
                    });
            };
            on({0xAA}, [&] { stos(false); });
            on({0xAB}, [&] { stos(true); });

            auto lods = [&](bool wide)
            {
                auto step = wide ? 2u : 1u;
                auto down = let((flags() & F_DF) != 0u);
                ifThen(rep == 0u || reg(1u) != 0u,
                       [&]
                       {
                           auto si = let(reg(6u));
                           auto value = readSized(wide, dataSegmentBase(), si);
                           if (wide)
                               setReg(0u, value);
                           else
                               setR8(u(0u), value);
                           setReg(6u, advance(si, step, down));
                           ifThen(rep != 0u,
                                  [&]
                                  {
                                      auto cx = let((reg(1u) - 1u) & 0xFFFFu);
                                      setReg(1u, cx);
                                      ifThen(cx != 0u, [&] { setIp(opIp); });
                                  });
                       });
            };
            on({0xAC}, [&] { lods(false); });
            on({0xAD}, [&] { lods(true); });

            // Shifts and rotates (80186 C0/C1, 8086 D0..D3)
            on({0xC0},
               [&]
               {
                   decodeModrm();
                   auto count = fetch8();
                   writeRm8(shiftOp(modrmReg(), readRm8(), count, boolean(false)));
               });
            on({0xC1},
               [&]
               {
                   decodeModrm();
                   auto count = fetch8();
                   writeRm16(shiftOp(modrmReg(), readRm16(), count, boolean(true)));
               });
            on({0xD0},
               [&]
               {
                   decodeModrm();
                   writeRm8(shiftOp(modrmReg(), readRm8(), u(1u), boolean(false)));
               });
            on({0xD1},
               [&]
               {
                   decodeModrm();
                   writeRm16(shiftOp(modrmReg(), readRm16(), u(1u), boolean(true)));
               });
            on({0xD2},
               [&]
               {
                   decodeModrm();
                   writeRm8(shiftOp(modrmReg(), readRm8(), reg(1u) & 0xFFu, boolean(false)));
               });
            on({0xD3},
               [&]
               {
                   decodeModrm();
                   writeRm16(shiftOp(modrmReg(), readRm16(), reg(1u) & 0xFFu, boolean(true)));
               });

            // RET / LES / LDS / MOV r/m,imm / ENTER / LEAVE / RETF / INT / IRET
            on({0xC2},
               [&]
               {
                   auto n = fetch16();
                   setIp(pop16());
                   setReg(4u, (reg(4u) + n) & 0xFFFFu);
               });
            on({0xC3}, [&] { setIp(pop16()); });
            auto loadFarPointer = [&](unsigned segment)
            {
                decodeModrm();
                setReg(modrmReg(), memR16(eaBase(), eaOff()));
                setSreg(u(segment), memR16(eaBase(), (eaOff() + 2u) & 0xFFFFu));
            };
            on({0xC4}, [&] { loadFarPointer(0); });
            on({0xC5}, [&] { loadFarPointer(3); });
            on({0xC6},
               [&]
               {
                   decodeModrm();
                   writeRm8(fetch8());
               });
            on({0xC7},
               [&]
               {
                   decodeModrm();
                   writeRm16(fetch16());
               });
            on({0xC8}, // ENTER
               [&]
               {
                   auto allocation = fetch16();
                   auto level = let(fetch8() & 0x1Fu);
                   push16(reg(5u));
                   auto framePointer = let(reg(4u));
                   ifThen(level > 0u,
                          [&]
                          {
                              auto i = var(u(1u));
                              loop(i.get() < level,
                                   [&]
                                   {
                                       setReg(5u, (reg(5u) - 2u) & 0xFFFFu);
                                       push16(memR16(sbase(2), reg(5u)));
                                       i += 1u;
                                   });
                              push16(framePointer);
                          });
                   setReg(5u, framePointer);
                   setReg(4u, (reg(4u) - allocation) & 0xFFFFu);
               });
            on({0xC9},
               [&]
               {
                   setReg(4u, reg(5u));
                   setReg(5u, pop16());
               });
            on({0xCA},
               [&]
               {
                   auto n = fetch16();
                   setIp(pop16());
                   setSreg(u(1u), pop16());
                   setReg(4u, (reg(4u) + n) & 0xFFFFu);
               });
            on({0xCB},
               [&]
               {
                   setIp(pop16());
                   setSreg(u(1u), pop16());
               });
            on({0xCC}, [&] { doInt(u(3u)); });
            on({0xCD},
               [&]
               {
                   doInt(fetch8());
                   cycles = u(16u);
               });
            on({0xCE}, [&] { ifThen((flags() & F_OF) != 0u, [&] { doInt(u(4u)); }); });
            on({0xCF},
               [&]
               {
                   setIp(pop16());
                   setSreg(u(1u), pop16());
                   setFlags(pop16());
                   cycles = u(10u);
               });

            // AAM, AAD, SALC, XLAT, ESC
            on({0xD4},
               [&]
               {
                   auto base = let(fetch8());
                   ifThen(
                       base == 0u,
                       [&] { interrupt(0u); },
                       [&]
                       {
                           auto al = let(reg(0u) & 0xFFu);
                           auto remainder = let(al % base);
                           setReg(0u, ((al / base) << 8u) | remainder);
                           setSzp(remainder, boolean(false));
                       });
               });
            on({0xD5},
               [&]
               {
                   auto base = fetch8();
                   auto result =
                       let((((reg(0u) >> 8u) & 0xFFu) * base + (reg(0u) & 0xFFu)) & 0xFFu);
                   setReg(0u, result);
                   setSzp(result, boolean(false));
               });
            on({0xD6}, [&] { setR8(u(0u), select((flags() & F_CF) != 0u, 0xFFu, 0x00u)); });
            on({0xD7},
               [&]
               {
                   setR8(u(0u),
                         memR8(dataSegmentBase(), (reg(3u) + (reg(0u) & 0xFFu)) & 0xFFFFu));
               });
            on({0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF}, [&] { decodeModrm(); });

            // LOOPcc / JCXZ
            auto loopOp = [&](int zfWanted)
            {
                auto rel = let(sext8(fetch8()));
                auto cx = let((reg(1u) - 1u) & 0xFFFFu);
                setReg(1u, cx);
                auto zf = (flags() & F_ZF) != 0u;
                auto taken = zfWanted < 0 ? cx != 0u
                                          : (zfWanted == 1 ? cx != 0u && zf : cx != 0u && !zf);
                ifThen(taken, [&] { setIp((ip() + rel) & 0xFFFFu); });
            };
            on({0xE0}, [&] { loopOp(0); });
            on({0xE1}, [&] { loopOp(1); });
            on({0xE2}, [&] { loopOp(-1); });
            on({0xE3},
               [&]
               {
                   auto rel = let(sext8(fetch8()));
                   ifThen(reg(1u) == 0u, [&] { setIp((ip() + rel) & 0xFFFFu); });
               });

            // IN / OUT
            on({0xE4}, [&] { setR8(u(0u), ioIn8(fetch8())); });
            on({0xE5}, [&] { setReg(0u, ioIn16(fetch8())); });
            on({0xE6}, [&] { ioOut8(fetch8(), reg(0u) & 0xFFu); });
            on({0xE7}, [&] { ioOut16(fetch8(), reg(0u)); });
            on({0xEC}, [&] { setR8(u(0u), ioIn8(reg(2u))); });
            on({0xED}, [&] { setReg(0u, ioIn16(reg(2u))); });
            on({0xEE}, [&] { ioOut8(reg(2u), reg(0u) & 0xFFu); });
            on({0xEF}, [&] { ioOut16(reg(2u), reg(0u)); });

            // CALL / JMP
            on({0xE8},
               [&]
               {
                   auto rel = fetch16();
                   push16(ip());
                   setIp((ip() + rel) & 0xFFFFu);
               });
            on({0xE9},
               [&]
               {
                   auto rel = fetch16();
                   setIp((ip() + rel) & 0xFFFFu);
               });
            on({0xEA},
               [&]
               {
                   auto newIp = fetch16();
                   auto newCs = fetch16();
                   setIp(newIp);
                   setSreg(u(1u), newCs);
               });
            on({0xEB},
               [&]
               {
                   auto rel = let(sext8(fetch8()));
                   setIp((ip() + rel) & 0xFFFFu);
               });

            // HLT, CMC and the flag instructions
            on({0xF4},
               [&]
               {
                   setHot(Hot::halted, 1u);
                   cycles = u(16u);
               });
            on({0xF5}, [&] { setFlagsWord(flags() ^ F_CF); });
            on({0xF8}, [&] { setFlagsWord(flags() & ~u(F_CF)); });
            on({0xF9}, [&] { setFlagsWord(flags() | F_CF); });
            on({0xFA}, [&] { setFlagsWord(flags() & ~u(F_IF)); });
            on({0xFB},
               [&]
               {
                   setFlagsWord(flags() | F_IF);
                   setHot(Hot::inhibitIrq, 1u);
               });
            on({0xFC}, [&] { setFlagsWord(flags() & ~u(F_DF)); });
            on({0xFD}, [&] { setFlagsWord(flags() | F_DF); });

            // Group 3: TEST/NOT/NEG/MUL/IMUL/DIV/IDIV
            on({0xF6},
               [&]
               {
                   decodeModrm();
                   auto v = readRm8();
                   switchOn(
                       modrmReg(),
                       caseOf({0, 1}, [&] { aluOp(u(4u), v, fetch8(), boolean(false)); }),
                       caseOf(2, [&] { writeRm8(~v & 0xFFu); }),
                       caseOf(3,
                              [&]
                              {
                                  writeRm8(aluOp(u(5u), u(0u), v, boolean(false)));
                                  setFlagBit(u(F_CF), v != 0u);
                              }),
                       caseOf(4,
                              [&]
                              {
                                  auto product = let((reg(0u) & 0xFFu) * v);
                                  setReg(0u, product & 0xFFFFu);
                                  setFlagBit(u(F_CF | F_OF), (product & 0xFF00u) != 0u);
                                  cycles = u(12u);
                              }),
                       caseOf(5,
                              [&]
                              {
                                  auto product = let(sext8i(reg(0u)) * sext8i(v));
                                  setReg(0u, toUInt(product) & 0xFFFFu);
                                  setFlagBit(u(F_CF | F_OF),
                                             product != sext8i(toUInt(product)));
                                  cycles = u(12u);
                              }),
                       caseOf(6,
                              [&]
                              {
                                  ifThen(
                                      v == 0u,
                                      [&] { interrupt(0u); },
                                      [&]
                                      {
                                          auto ax = let(reg(0u));
                                          auto quotient = let(ax / v);
                                          ifThen(
                                              quotient > 0xFFu,
                                              [&] { interrupt(0u); },
                                              [&] { setReg(0u, ((ax % v) << 8u) | quotient); });
                                      });
                                  cycles = u(16u);
                              }),
                       defaultCase(
                           [&]
                           {
                               auto divisor = let(sext8i(v));
                               ifThen(
                                   divisor == 0,
                                   [&] { interrupt(0u); },
                                   [&]
                                   {
                                       auto dividend = let(sext16i(reg(0u)));
                                       auto quotient = let(dividend / divisor);
                                       ifThen(
                                           quotient < -128 || quotient > 127,
                                           [&] { interrupt(0u); },
                                           [&]
                                           {
                                               auto remainder = dividend - quotient * divisor;
                                               setReg(0u,
                                                      ((toUInt(remainder) & 0xFFu) << 8u)
                                                          | (toUInt(quotient) & 0xFFu));
                                           });
                                   });
                               cycles = u(16u);
                           }));
               });

            on({0xF7},
               [&]
               {
                   decodeModrm();
                   auto v = readRm16();
                   switchOn(
                       modrmReg(),
                       caseOf({0, 1}, [&] { aluOp(u(4u), v, fetch16(), boolean(true)); }),
                       caseOf(2, [&] { writeRm16(~v & 0xFFFFu); }),
                       caseOf(3,
                              [&]
                              {
                                  writeRm16(aluOp(u(5u), u(0u), v, boolean(true)));
                                  setFlagBit(u(F_CF), v != 0u);
                              }),
                       caseOf(4,
                              [&]
                              {
                                  auto product = let(reg(0u) * v);
                                  setReg(0u, product & 0xFFFFu);
                                  auto high = let((product >> 16u) & 0xFFFFu);
                                  setReg(2u, high);
                                  setFlagBit(u(F_CF | F_OF), high != 0u);
                                  cycles = u(16u);
                              }),
                       caseOf(5,
                              [&]
                              {
                                  auto product = let(sext16i(reg(0u)) * sext16i(v));
                                  auto bits = let(toUInt(product));
                                  setReg(0u, bits & 0xFFFFu);
                                  setReg(2u, (bits >> 16u) & 0xFFFFu);
                                  setFlagBit(u(F_CF | F_OF), product != sext16i(bits));
                                  cycles = u(16u);
                              }),
                       caseOf(6,
                              [&]
                              {
                                  ifThen(
                                      v == 0u,
                                      [&] { interrupt(0u); },
                                      [&]
                                      {
                                          auto dividend = let((reg(2u) << 16u) | reg(0u));
                                          auto quotient = let(dividend / v);
                                          ifThen(
                                              quotient > 0xFFFFu,
                                              [&] { interrupt(0u); },
                                              [&]
                                              {
                                                  setReg(0u, quotient & 0xFFFFu);
                                                  setReg(2u, (dividend % v) & 0xFFFFu);
                                              });
                                      });
                                  cycles = u(20u);
                              }),
                       defaultCase(
                           [&]
                           {
                               auto divisor = let(sext16i(v));
                               auto dividend = let(toInt((reg(2u) << 16u) | reg(0u)));
                               ifThen(
                                   divisor == 0
                                       || (toUInt(dividend) == 0x80000000u
                                           && divisor == -1),
                                   [&] { interrupt(0u); },
                                   [&]
                                   {
                                       auto quotient = let(dividend / divisor);
                                       ifThen(
                                           quotient < -32768 || quotient > 32767,
                                           [&] { interrupt(0u); },
                                           [&]
                                           {
                                               auto remainder = dividend - quotient * divisor;
                                               setReg(0u, toUInt(quotient) & 0xFFFFu);
                                               setReg(2u, toUInt(remainder) & 0xFFFFu);
                                           });
                                   });
                               cycles = u(20u);
                           }));
               });

            // Group 4: INC/DEC r/m8
            on({0xFE},
               [&]
               {
                   decodeModrm();
                   auto savedCf = let(flags() & F_CF);
                   auto which = let(modrmReg());
                   ifThen(which == 0u || which == 1u,
                          [&]
                          {
                              writeRm8(aluOp(select(which == 0u, 0u, 5u),
                                             readRm8(),
                                             u(1u),
                                             boolean(false)));
                              setFlagsWord((flags() & ~u(F_CF)) | savedCf);
                          });
               });

            // Group 5: INC/DEC/CALL/CALLF/JMP/JMPF/PUSH
            on({0xFF},
               [&]
               {
                   decodeModrm();
                   auto incDec16 = [&](unsigned aluCode)
                   {
                       auto savedCf = let(flags() & F_CF);
                       writeRm16(aluOp(u(aluCode), readRm16(), u(1u), boolean(true)));
                       setFlagsWord((flags() & ~u(F_CF)) | savedCf);
                   };
                   auto farTarget = [&](bool call)
                   {
                       auto newIp = memR16(eaBase(), eaOff());
                       auto newCs = memR16(eaBase(), (eaOff() + 2u) & 0xFFFFu);
                       if (call)
                       {
                           push16(sreg(1));
                           push16(ip());
                       }
                       setIp(newIp);
                       setSreg(u(1u), newCs);
                   };
                   switchOn(modrmReg(),
                            caseOf(0, [&] { incDec16(0u); }),
                            caseOf(1, [&] { incDec16(5u); }),
                            caseOf(2,
                                   [&]
                                   {
                                       auto target = readRm16();
                                       push16(ip());
                                       setIp(target);
                                   }),
                            caseOf(3, [&] { farTarget(true); }),
                            caseOf(4, [&] { setIp(readRm16()); }),
                            caseOf(5, [&] { farTarget(false); }),
                            caseOf({6, 7}, [&] { push16(readRm16()); }));
               });

            // 80286 real-mode 0x0F: SMSW only
            on({0x0F},
               [&]
               {
                   auto second = fetch8();
                   ifThen(
                       second == 0x01u,
                       [&]
                       {
                           decodeModrm();
                           ifThen(
                               modrmReg() == 4u,
                               [&] { writeRm16(u(0xFFF0u)); },
                               [&] { interrupt(6u); });
                       },
                       [&] { interrupt(6u); });
               });

            cases.add(defaultCase(std::function<void()>([&] { interrupt(6u); })));

            // The hot ranges first, as an if-chain, then the switch.
            ifThen(
                op < 0x40u && (op & 7u) < 6u,
                group1,
                [&]
                {
                    ifThen(
                        op >= 0x40u && op <= 0x4Fu,
                        incDec,
                        [&]
                        {
                            ifThen(
                                op >= 0x50u && op <= 0x57u,
                                [&] { push16(reg(op & 7u)); },
                                [&]
                                {
                                    ifThen(
                                        op >= 0x58u && op <= 0x5Fu,
                                        [&] { setReg(op & 7u, pop16()); },
                                        [&]
                                        {
                                            ifThen(
                                                op >= 0x70u && op <= 0x7Fu,
                                                jcc,
                                                [&]
                                                {
                                                    ifThen(
                                                        op >= 0x90u && op <= 0x97u,
                                                        xchgAx,
                                                        [&]
                                                        {
                                                            ifThen(
                                                                op >= 0xB0u && op <= 0xB7u,
                                                                [&]
                                                                {
                                                                    setR8(op & 7u, fetch8());
                                                                    cycles = u(2u);
                                                                },
                                                                [&]
                                                                {
                                                                    ifThen(
                                                                        op >= 0xB8u
                                                                            && op <= 0xBFu,
                                                                        [&]
                                                                        {
                                                                            setReg(op & 7u,
                                                                                   fetch16());
                                                                            cycles = u(2u);
                                                                        },
                                                                        [&]
                                                                        { switchOn(op, cases); });
                                                                });
                                                        });
                                                });
                                        });
                                });
                        });
                });

            // 64-bit instruction and cycle counters
            auto oldInst = let(hot(Hot::instLo));
            setHot(Hot::instLo, oldInst + 1u);
            ifThen(oldInst == 0xFFFFFFFFu,
                   [&] { setHot(Hot::instHi, hot(Hot::instHi) + 1u); });
            auto oldCycles = let(hot(Hot::cyclesLo));
            auto newCycles = let(oldCycles + cycles.get());
            setHot(Hot::cyclesLo, newCycles);
            ifThen(newCycles < oldCycles,
                   [&] { setHot(Hot::cyclesHi, hot(Hot::cyclesHi) + 1u); });

            ifThen(trapPending, [&] { doInt(u(1u)); });

            return cycles.get();
        });
}
} // namespace PcShader
