// The system memory bus and the VGA memory window: pc_cpu.wgsl's
// vga_map_offset, vga_mem_r8, vga_mem_w8, phys_r8/w8 and mem_r8/w8/r16/w16.
//
// Not ported: the JIT's code-page invalidation (inval_code_page), since the
// spike has no translated code to invalidate.

#include "PcCpuKernel.h"

namespace PcShader
{
void PcCpuKernel::defineMemory()
{
    constexpr auto unmapped = 0xFFFFFFFFu;

    // vga_map_offset: the offset into the 64 KB plane window, or `unmapped`.
    auto vgaMapOffset = function<UInt(UInt)>(
        "vga_map_offset",
        [&](UInt phys)
        {
            auto mapSelect = (state(St::vgaGc + 6) >> 2u) & 3u;
            auto offset = var(u(unmapped));

            switchOn(mapSelect,
                     caseOf(0, [&] { offset = (phys - 0xA0000u) & 0xFFFFu; }),
                     caseOf(1,
                            [&]
                            {
                                ifThen(phys < 0xB0000u,
                                       [&] { offset = phys - 0xA0000u; });
                            }),
                     caseOf(2,
                            [&]
                            {
                                ifThen(phys >= 0xB0000u && phys < 0xB8000u,
                                       [&] { offset = phys - 0xB0000u; });
                            }),
                     defaultCase(
                         [&]
                         {
                             ifThen(phys >= 0xB8000u,
                                    [&] { offset = phys - 0xB8000u; });
                         }));

            return offset.get();
        });

    auto planeByte = [&](const UInt& word, const UInt& plane)
    { return (word >> (plane * 8u)) & 0xFFu; };

    vgaMemR8 = function<UInt(UInt)>(
        "vga_mem_r8",
        [&](UInt phys)
        {
            auto off = vgaMapOffset(phys);
            ifThen(off == unmapped, [&] { returnEarly(u(0xFFu)); });

            // Chain-4 (mode 13h)
            auto sr4 = let(state(St::vgaSr + 4));
            ifThen((sr4 & 0x08u) != 0u,
                   [&] { returnEarly(planeByte(vram[off & 0xFFFCu], off & 3u)); });

            // Odd/even host addressing (text mode and CGA graphics)
            auto gc5 = let(state(St::vgaGc + 5));
            ifThen((gc5 & 0x10u) != 0u || (sr4 & 0x04u) == 0u,
                   [&]
                   {
                       returnEarly(
                           planeByte(vram[(off >> 1u) & 0xFFFFu], off & 1u));
                   });

            // Planar: the read fills the latches.
            auto latched = let(vram[off & 0xFFFFu]);
            setState(St::vgaLatch, latched);

            ifThen((gc5 & 0x08u) == 0u,
                   [&]
                   {
                       auto readMap = state(St::vgaGc + 4) & 3u;
                       returnEarly(planeByte(latched, readMap));
                   });

            // Read mode 1: colour compare. The WGSL plane loop is a C++ loop,
            // so it is unrolled where it is recorded.
            auto compare = let(state(St::vgaGc + 2) & 0x0Fu);
            auto dontCare = let(state(St::vgaGc + 7) & 0x0Fu);
            auto result = var(u(0xFFu));

            for (auto p = 0u; p < 4u; ++p)
            {
                ifThen(((dontCare >> p) & 1u) != 0u,
                       [&]
                       {
                           auto planeValue = (latched >> (p * 8u)) & 0xFFu;
                           auto expect = select(((compare >> p) & 1u) != 0u,
                                                0xFFu,
                                                0x00u);
                           result = result.get()
                                    & (~(planeValue ^ expect) & 0xFFu);
                       });
            }

            return result.get();
        });

    auto vgaAlu = [&](const UInt& d, const UInt& latch, const UInt& op)
    {
        return select(op == 1u,
                      d & latch,
                      select(op == 2u, d | latch, select(op == 3u, d ^ latch, d)));
    };

    vgaMemW8 = function<void(UInt, UInt)>(
        "vga_mem_w8",
        [&](UInt phys, UInt valueIn)
        {
            setHot(Hot::polls3da, 0u);
            setHot(Hot::idlePolls, 0u);
            auto off = vgaMapOffset(phys);
            ifThen(off == unmapped, [&] { returnEarly(); });

            auto value = valueIn & 0xFFu;
            auto mapMask = let(state(St::vgaSr + 2) & 0x0Fu);
            auto sr4 = let(state(St::vgaSr + 4));

            auto storeByte = [&](const UInt& wordIndex, const UInt& plane)
            {
                ifThen(((mapMask >> plane) & 1u) != 0u,
                       [&]
                       {
                           auto shift = plane * 8u;
                           write(vram,
                                 wordIndex,
                                 (vram[wordIndex] & ~(0xFFu << shift))
                                     | (value << shift));
                       });
            };

            // Chain-4 (mode 13h)
            ifThen((sr4 & 0x08u) != 0u,
                   [&]
                   {
                       storeByte(let(off & 0xFFFCu), let(off & 3u));
                       returnEarly();
                   });

            // Odd/even (text mode and CGA)
            auto gc5 = let(state(St::vgaGc + 5));
            ifThen((gc5 & 0x10u) != 0u || (sr4 & 0x04u) == 0u,
                   [&]
                   {
                       storeByte(let((off >> 1u) & 0xFFFFu), let(off & 1u));
                       returnEarly();
                   });

            // Planar write modes 0..3
            auto wordIndex = let(off & 0xFFFFu);
            auto writeMode = let(gc5 & 3u);
            auto bitMask = let(state(St::vgaGc + 8) & 0xFFu);
            auto gc3 = let(state(St::vgaGc + 3));
            auto rotate = let(gc3 & 7u);
            auto aluOpValue = let((gc3 >> 3u) & 3u);
            auto setReset = let(state(St::vgaGc + 0) & 0x0Fu);
            auto setResetEnable = let(state(St::vgaGc + 1) & 0x0Fu);
            auto latch = let(state(St::vgaLatch));
            auto rotated =
                let(select(rotate == 0u,
                           value,
                           ((value >> rotate) | (value << (8u - rotate))) & 0xFFu));
            auto newWord = var(vram[wordIndex]);

            for (auto p = 0u; p < 4u; ++p)
            {
                ifThen(((mapMask >> p) & 1u) != 0u,
                       [&]
                       {
                           auto shift = p * 8u;
                           auto latchByte = (latch >> shift) & 0xFFu;
                           auto setResetByte =
                               select(((setReset >> p) & 1u) != 0u, 0xFFu, 0x00u);
                           auto notMask = ~bitMask & 0xFFu;

                           auto mode0 = vgaAlu(
                               select(((setResetEnable >> p) & 1u) != 0u,
                                      setResetByte,
                                      rotated),
                               latchByte,
                               aluOpValue);
                           auto mode2 = vgaAlu(
                               select(((value >> p) & 1u) != 0u, 0xFFu, 0x00u),
                               latchByte,
                               aluOpValue);
                           auto effectiveMask = rotated & bitMask;
                           auto mode3 = vgaAlu(setResetByte, latchByte, aluOpValue);

                           auto out = select(
                               writeMode == 0u,
                               (mode0 & bitMask) | (latchByte & notMask),
                               select(writeMode == 1u,
                                      latchByte,
                                      select(writeMode == 2u,
                                             (mode2 & bitMask) | (latchByte & notMask),
                                             (mode3 & effectiveMask)
                                                 | (latchByte
                                                    & (~effectiveMask & 0xFFu)))));

                           newWord = (newWord.get() & ~(u(0xFFu) << shift))
                                     | (out << shift);
                       });
            }

            write(vram, wordIndex, newWord.get());
        });

    physR8 = function<UInt(UInt)>(
        "phys_r8",
        [&](UInt addressIn)
        {
            auto address = addressIn & 0xFFFFFu;
            ifThen(address < 0xA0000u || address >= 0xC0000u,
                   [&] { returnEarly(planeByte(mem[address >> 2u], address & 3u)); });
            return vgaMemR8(address);
        });

    auto storeRamByte = [&](const UInt& address, const UInt& value)
    {
        auto index = let(address >> 2u);
        auto shift = (address & 3u) * 8u;
        write(mem,
              index,
              (mem[index] & ~(u(0xFFu) << shift)) | ((value & 0xFFu) << shift));
        storedMemWord(index);
    };

    physW8 = function<void(UInt, UInt)>(
        "phys_w8",
        [&](UInt addressIn, UInt value)
        {
            auto address = addressIn & 0xFFFFFu;
            ifThen(address < 0xA0000u,
                   [&]
                   {
                       storeRamByte(address, value);
                       returnEarly();
                   });
            ifThen(address < 0xC0000u,
                   [&]
                   {
                       vgaMemW8(address, value);
                       returnEarly();
                   });
            // Upper memory is RAM up to the BIOS ROM at F0000.
            ifThen(address < 0xF0000u, [&] { storeRamByte(address, value); });
        });

    memR8 = function<UInt(UInt, UInt)>("mem_r8",
                                      [&](UInt segBase, UInt offset)
                                      { return physR8(segBase + (offset & 0xFFFFu)); });

    memW8 = function<void(UInt, UInt, UInt)>(
        "mem_w8",
        [&](UInt segBase, UInt offset, UInt value)
        { physW8(segBase + (offset & 0xFFFFu), value); });

    memR16 = function<UInt(UInt, UInt)>(
        "mem_r16",
        [&](UInt segBase, UInt offsetIn)
        {
            auto offset = offsetIn & 0xFFFFu;
            auto address = (segBase + offset) & 0xFFFFFu;
            ifThen(offset < 0xFFFFu && (address & 3u) <= 2u
                       && (address < 0xA0000u || address >= 0xC0000u),
                   [&]
                   {
                       returnEarly((mem[address >> 2u] >> ((address & 3u) * 8u))
                                   & 0xFFFFu);
                   });
            auto low = physR8(address);
            auto high = physR8(segBase + ((offset + 1u) & 0xFFFFu));
            return low | (high << 8u);
        });

    memW16 = function<void(UInt, UInt, UInt)>(
        "mem_w16",
        [&](UInt segBase, UInt offsetIn, UInt value)
        {
            auto offset = offsetIn & 0xFFFFu;
            auto address = (segBase + offset) & 0xFFFFFu;
            ifThen(offset < 0xFFFFu && (address & 3u) <= 2u && address < 0xA0000u,
                   [&]
                   {
                       auto index = let(address >> 2u);
                       auto shift = (address & 3u) * 8u;
                       write(mem,
                             index,
                             (mem[index] & ~(u(0xFFFFu) << shift))
                                 | ((value & 0xFFFFu) << shift));
                       storedMemWord(index);
                       returnEarly();
                   });
            physW8(address, value & 0xFFu);
            physW8(segBase + ((offset + 1u) & 0xFFFFu), (value >> 8u) & 0xFFu);
        });
}
} // namespace PcShader
