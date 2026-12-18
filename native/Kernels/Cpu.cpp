// The 8086/80186 interpreter: pc_cpu.wgsl's register, fetch, stack, flag and
// ModR/M helpers, alu_op, shift_op, eval_cc and cpu_step, ported to the EDSL
// one WGSL `fn` to one `function`.
//
// Porting notes (see native/Spike/README.md for the full list):
// - WGSL `select(f, t, c)` is EDSL `select(c, t, f)`.
// - A WGSL `let` that reads state written later in the same function is
//   `let(...)` here (a `var` read once): an EDSL handle is re-evaluated where
//   it is used, so without it the read would see the new value.
// - Instructions sharing a WGSL case and differing only by operand size
//   (MOVSB/MOVSW, ...) are recorded once per size from a C++ lambda, so each
//   case is specialised rather than testing `is16` at run time.

#include "PcCpuKernel.h"

#include <limits>

namespace PcShader
{
static_assert(Hot::regs == 0, "registers are indexed by number from 0");

void PcCpuKernel::defineCpu()
{
    setSreg = function<void(UInt, UInt)>(
        "set_sreg",
        [&](UInt index, UInt valueIn)
        {
            auto value = valueIn & 0xFFFFu;
            setHot(u(Hot::sregs) + index, value);
            setHot(u(Hot::sbase) + index, value << 4u);
        });

    getR8 = function<UInt(UInt)>(
        "get_r8",
        [&](UInt index)
        {
            auto r = reg(index & 3u);
            return select(index >= 4u, (r >> 8u) & 0xFFu, r & 0xFFu);
        });

    setR8 = function<void(UInt, UInt)>(
        "set_r8",
        [&](UInt index, UInt valueIn)
        {
            auto value = valueIn & 0xFFu;
            auto r = index & 3u;
            auto current = reg(r);
            setReg(r,
                   select(index >= 4u,
                          (current & 0x00FFu) | (value << 8u),
                          (current & 0xFF00u) | value));
        });

    // Instruction bytes come from a two-word window (Hot::fetchWord), refilled
    // with two independent loads when IP leaves it, so straight-line code
    // costs one memory round trip per 4-8 bytes instead of one per byte. Stores
    // into the window invalidate it (see Memory.cpp), so it always reads what
    // memory holds. Split storage only: in workgroup memory the window costs
    // more than it saves (0.79 -> 0.75 MIPS on Metal, 0.17 -> 0.16 on Vulkan),
    // so the other storages fetch as the WGSL does.
    if (!fetchWindow())
    {
        fetch8 = function<UInt()>(
            "fetch8",
            [&]
            {
                auto address = let((sbase(1) + ip()) & 0xFFFFFu);
                setIp((ip() + 1u) & 0xFFFFu);
                return (mem[address >> 2u] >> ((address & 3u) * 8u)) & 0xFFu;
            });

        fetch16 = function<UInt()>(
            "fetch16",
            [&]
            {
                auto pc = let(ip());
                auto address = let((sbase(1) + pc) & 0xFFFFFu);
                ifThen(pc < 0xFFFFu && (address & 3u) <= 2u,
                       [&]
                       {
                           setIp(pc + 2u);
                           returnEarly((mem[address >> 2u] >> ((address & 3u) * 8u))
                                       & 0xFFFFu);
                       });
                auto low = fetch8();
                auto high = fetch8();
                return low | (high << 8u);
            });
    }
    else
    {
        fetch8 = function<UInt()>(
            "fetch8",
            [&]
            {
                auto address = let((sbase(1) + ip()) & 0xFFFFFu);
                setIp((ip() + 1u) & 0xFFFFu);
                auto word = let(address >> 2u);
                ifThen(word - hot(Hot::fetchWord) >= 2u,
                       [&]
                       {
                           setHot(Hot::fetchWord, word);
                           setHot(Hot::fetchW0, mem[word]);
                           setHot(Hot::fetchW1, mem[(word + 1u) & 0x3FFFFu]);
                       });
                auto bytes = select(word == hot(Hot::fetchWord),
                                    hot(Hot::fetchW0),
                                    hot(Hot::fetchW1));
                return (bytes >> ((address & 3u) * 8u)) & 0xFFu;
            });

        // Two fetch8s (the WGSL's slow path, which is also its definition):
        // both usually hit the window.
        fetch16 = function<UInt()>("fetch16",
                                   [&]
                                   {
                                       auto low = fetch8();
                                       auto high = fetch8();
                                       return low | (high << 8u);
                                   });
    }

    push16 = function<void(UInt)>(
        "push16",
        [&](UInt value)
        {
            auto sp = let((reg(u(4u)) - 2u) & 0xFFFFu);
            setReg(4, sp);
            memW16(sbase(2), sp, value & 0xFFFFu);
        });

    pop16 = function<UInt()>(
        "pop16",
        [&]
        {
            auto sp = let(reg(u(4u)));
            setReg(4, (sp + 2u) & 0xFFFFu);
            return memR16(sbase(2), sp);
        });

    setSzp = function<void(UInt, Bool)>(
        "set_szp",
        [&](UInt value, Bool is16)
        {
            auto mask = select(is16, 0xFFFFu, 0xFFu);
            auto sign = select(is16, 0x8000u, 0x80u);
            auto r = value & mask;
            setFlagsWord((flags() & ~u(F_SF | F_ZF | F_PF)) | flagIf((r & sign) != 0u, F_SF)
                         | flagIf(r == 0u, F_ZF) | flagIf(parityEven(r), F_PF));
        });

    setFlagBit = function<void(UInt, Bool)>(
        "set_flag_bit",
        [&](UInt mask, Bool condition)
        {
            auto f = flags();
            setFlagsWord(select(condition, f | mask, f & ~mask));
        });

    doInt = function<void(UInt)>(
        "do_int",
        [&](UInt vector)
        {
            setHot(Hot::polls3da, 0u);
            ifThen(vector != 0x16u && vector != 0x1Au && vector != 0x28u,
                   [&] { setHot(Hot::idlePolls, 0u); });
            push16(flags());
            push16(sreg(1));
            push16(ip());
            setFlagsWord(flags() & ~u(F_IF | F_TF));
            setHot(Hot::halted, 0u);
            auto target = let(mem[vector & 0xFFu]);
            setIp(target & 0xFFFFu);
            setSreg(u(1u), (target >> 16u) & 0xFFFFu);
        });

    decodeModrm = function<void()>(
        "decode_modrm",
        [&]
        {
            auto m = fetch8();
            auto mod = let((m >> 6u) & 3u);
            auto rm = let(m & 7u);
            setHot(Hot::modrmMod, mod);
            setHot(Hot::modrmReg, (m >> 3u) & 7u);
            setHot(Hot::modrmRm, rm);
            ifThen(mod == 3u, [&] { returnEarly(); });

            auto offset = var(u(0u));
            auto defaultSegment = var(u(3u)); // DS
            auto viaBp = [&](const UInt& value)
            {
                offset = value;
                defaultSegment = u(2u); // SS
            };

            switchOn(rm,
                     caseOf(0, [&] { offset = reg(u(3u)) + reg(u(6u)); }),
                     caseOf(1, [&] { offset = reg(u(3u)) + reg(u(7u)); }),
                     caseOf(2, [&] { viaBp(reg(u(5u)) + reg(u(6u))); }),
                     caseOf(3, [&] { viaBp(reg(u(5u)) + reg(u(7u))); }),
                     caseOf(4, [&] { offset = reg(u(6u)); }),
                     caseOf(5, [&] { offset = reg(u(7u)); }),
                     caseOf(6,
                            [&]
                            {
                                ifThen(
                                    mod == 0u,
                                    [&] { offset = fetch16(); },
                                    [&] { viaBp(reg(u(5u))); });
                            }),
                     defaultCase([&] { offset = reg(u(3u)); }));

            ifThen(mod == 1u, [&] { offset = offset.get() + sext8(fetch8()); });
            ifThen(mod == 2u, [&] { offset = offset.get() + fetch16(); });

            setHot(Hot::eaOff, offset.get() & 0xFFFFu);
            auto override = let(hot(Hot::segOverride));
            auto segment = select(override != Hot::noSegment, override, defaultSegment.get());
            setHot(Hot::eaBase, hot(u(Hot::sbase) + segment));
        });

    readRm8 = function<UInt()>("read_rm8",
                               [&]
                               {
                                   ifThen(modrmMod() == 3u,
                                          [&] { returnEarly(getR8(modrmRm())); });
                                   return memR8(eaBase(), eaOff());
                               });

    writeRm8 = function<void(UInt)>("write_rm8",
                                    [&](UInt value)
                                    {
                                        ifThen(
                                            modrmMod() == 3u,
                                            [&] { setR8(modrmRm(), value); },
                                            [&] { memW8(eaBase(), eaOff(), value); });
                                    });

    readRm16 = function<UInt()>("read_rm16",
                                [&]
                                {
                                    ifThen(modrmMod() == 3u,
                                           [&] { returnEarly(reg(modrmRm())); });
                                    return memR16(eaBase(), eaOff());
                                });

    writeRm16 = function<void(UInt)>(
        "write_rm16",
        [&](UInt value)
        {
            ifThen(
                modrmMod() == 3u,
                [&] { setReg(modrmRm(), value & 0xFFFFu); },
                [&] { memW16(eaBase(), eaOff(), value); });
        });

    aluOp = function<UInt(UInt, UInt, UInt, Bool)>(
        "alu_op",
        [&](UInt op, UInt aIn, UInt bIn, Bool is16)
        {
            auto mask = let(select(is16, 0xFFFFu, 0xFFu));
            auto sign = let(select(is16, 0x8000u, 0x80u));
            auto a = let(aIn & mask);
            auto b = let(bIn & mask);
            auto carryIn = let(flags() & F_CF);
            auto res = var(u(0u));
            auto cf = var(false);
            auto of = var(false);
            auto af = var(false);

            auto addLike = [&](const UInt& full)
            {
                res = full & mask;
                cf = full > mask;
                of = (((a ^ res.get()) & (b ^ res.get())) & sign) != 0u;
                af = ((a ^ b ^ res.get()) & 0x10u) != 0u;
            };
            auto subLike = [&](const UInt& borrowed, const Bool& carry)
            {
                res = borrowed & mask;
                cf = carry;
                of = (((a ^ b) & (a ^ res.get())) & sign) != 0u;
                af = ((a ^ b ^ res.get()) & 0x10u) != 0u;
            };

            switchOn(op,
                     caseOf(0, [&] { addLike(a + b); }), // ADD
                     caseOf(1, [&] { res = a | b; }), // OR
                     caseOf(2, [&] { addLike(a + b + carryIn); }), // ADC
                     caseOf(3, [&] { subLike(a - b - carryIn, a < b + carryIn); }), // SBB
                     caseOf(4, [&] { res = a & b; }), // AND
                     caseOf({5, 7}, [&] { subLike(a - b, a < b); }), // SUB, CMP
                     defaultCase([&] { res = a ^ b; })); // XOR

            auto r = res.get();
            setFlagsWord((flags() & ~u(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF))
                         | flagIf((r & sign) != 0u, F_SF) | flagIf(r == 0u, F_ZF)
                         | flagIf(parityEven(r), F_PF) | flagIf(cf.get(), F_CF)
                         | flagIf(of.get(), F_OF) | flagIf(af.get(), F_AF));
            return r;
        });

    shiftOp = function<UInt(UInt, UInt, UInt, Bool)>(
        "shift_op",
        [&](UInt op, UInt valueIn, UInt countIn, Bool is16)
        {
            auto count = let(countIn & 0x1Fu);
            auto mask = let(select(is16, 0xFFFFu, 0xFFu));
            auto bits = let(select(is16, 16u, 8u));
            auto sign = let(select(is16, 0x8000u, 0x80u));
            auto v = var(valueIn & mask);
            ifThen(count == 0u, [&] { returnEarly(v.get()); });

            auto cf = var(flags() & F_CF);

            auto setCarryOverflow = [&](const Bool& overflow)
            {
                setFlagsWord((flags() & ~u(F_CF | F_OF)) | flagIf(cf.get() != 0u, F_CF)
                             | flagIf(overflow, F_OF));
            };
            auto setShiftFlags = [&](const Bool& overflow)
            {
                auto r = v.get();
                setFlagsWord((flags() & ~u(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF))
                             | flagIf((r & sign) != 0u, F_SF) | flagIf(r == 0u, F_ZF)
                             | flagIf(parityEven(r), F_PF)
                             | flagIf(cf.get() != 0u, F_CF) | flagIf(overflow, F_OF));
            };
            auto msb = [&] { return (v.get() >> (bits - 1u)) & 1u; };

            switchOn(
                op,
                caseOf(0, // ROL
                       [&]
                       {
                           auto r = let(count & (bits - 1u));
                           ifThen(r != 0u,
                                  [&] { v = ((v.get() << r) | (v.get() >> (bits - r))) & mask; });
                           cf = v.get() & 1u;
                           setCarryOverflow((msb() ^ cf.get()) != 0u);
                       }),
                caseOf(1, // ROR
                       [&]
                       {
                           auto r = let(count & (bits - 1u));
                           ifThen(r != 0u,
                                  [&] { v = ((v.get() >> r) | (v.get() << (bits - r))) & mask; });
                           cf = msb();
                           setCarryOverflow(((msb() ^ (v.get() >> (bits - 2u))) & 1u) != 0u);
                       }),
                caseOf(2, // RCL
                       [&]
                       {
                           auto rotations = let(count % (bits + 1u));
                           auto i = var(u(0u));
                           loop(i.get() < rotations,
                                [&]
                                {
                                    auto newCf = let(msb());
                                    v = ((v.get() << 1u) | cf.get()) & mask;
                                    cf = newCf;
                                    i += 1u;
                                });
                           setCarryOverflow((msb() ^ cf.get()) != 0u);
                       }),
                caseOf(3, // RCR
                       [&]
                       {
                           auto rotations = let(count % (bits + 1u));
                           auto originalMsb = let(msb());
                           auto originalCf = let(cf.get());
                           auto i = var(u(0u));
                           loop(i.get() < rotations,
                                [&]
                                {
                                    auto newCf = let(v.get() & 1u);
                                    v = (v.get() >> 1u) | (cf.get() << (bits - 1u));
                                    cf = newCf;
                                    i += 1u;
                                });
                           setCarryOverflow((originalMsb ^ originalCf) != 0u);
                       }),
                caseOf({4, 6}, // SHL / SAL
                       [&]
                       {
                           ifThen(
                               count > bits,
                               [&]
                               {
                                   cf = u(0u);
                                   v = u(0u);
                               },
                               [&]
                               {
                                   cf = (v.get() >> (bits - count)) & 1u;
                                   v = select(count == bits, u(0u), (v.get() << count) & mask);
                               });
                           setShiftFlags((msb() ^ cf.get()) != 0u);
                       }),
                caseOf(5, // SHR
                       [&]
                       {
                           auto originalMsb = let((v.get() & sign) != 0u);
                           ifThen(
                               count > bits,
                               [&]
                               {
                                   cf = u(0u);
                                   v = u(0u);
                               },
                               [&]
                               {
                                   cf = (v.get() >> (count - 1u)) & 1u;
                                   v = select(count == bits, u(0u), v.get() >> count);
                               });
                           setShiftFlags(originalMsb);
                       }),
                defaultCase( // SAR
                    [&]
                    {
                        auto signedValue = let(select(is16, sext16i(v.get()), sext8i(v.get())));
                        ifThen(
                            count >= bits,
                            [&]
                            {
                                cf = select(signedValue < 0, 1u, 0u);
                                v = select(signedValue < 0, mask, u(0u));
                            },
                            [&]
                            {
                                cf = (v.get() >> (count - 1u)) & 1u;
                                v = toUInt(signedValue >> toInt(count)) & mask;
                            });
                        auto r = v.get();
                        setFlagsWord((flags() & ~u(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF))
                                     | flagIf((r & sign) != 0u, F_SF)
                                     | flagIf(r == 0u, F_ZF) | flagIf(parityEven(r), F_PF)
                                     | flagIf(cf.get() != 0u, F_CF));
                    }));
            return v.get();
        });

    evalCc = function<Bool(UInt)>(
        "eval_cc",
        [&](UInt cc)
        {
            auto f = let(flags());
            auto cf = (f & F_CF) != 0u;
            auto zf = (f & F_ZF) != 0u;
            auto sf = (f & F_SF) != 0u;
            auto of = (f & F_OF) != 0u;
            auto pf = (f & F_PF) != 0u;
            auto result = var(false);

            switchOn((cc >> 1u) & 7u,
                     caseOf(0, [&] { result = of; }),
                     caseOf(1, [&] { result = cf; }),
                     caseOf(2, [&] { result = zf; }),
                     caseOf(3, [&] { result = cf || zf; }),
                     caseOf(4, [&] { result = sf; }),
                     caseOf(5, [&] { result = pf; }),
                     caseOf(6, [&] { result = sf != of; }),
                     defaultCase([&] { result = zf || (sf != of); }));

            return result.get() != ((cc & 1u) != 0u);
        });

}
} // namespace PcShader
