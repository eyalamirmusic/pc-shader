#include <JitProgram.h>

#include <NanoTest/NanoTest.h>

#include <vector>

using namespace nano;
using namespace PcShader;

namespace
{
// translate.wgsl R_* offsets, from the dump's record start.
constexpr std::uint32_t rOps = 8;
constexpr std::uint32_t rBlocks = rOps + 5 * translateMaxOps;
constexpr std::uint32_t rCases = rBlocks + 8 * translateMaxOps;
constexpr std::uint32_t rLoads = rCases + translateMaxOps;

struct Dump
{
    std::vector<std::uint32_t> words = std::vector<std::uint32_t>(translateDumpWords);

    std::uint32_t& out(std::uint32_t i) { return words[1 + i]; }
    std::uint32_t& rec(std::uint32_t i) { return words[1 + translateOutHeaderWords + i]; }
};

// Two blocks of one and two ops, block 0 paired with block 1, one preload.
Dump twoBlocks()
{
    auto d = Dump {};
    d.words[0] = 3;
    d.out(0) = 3;
    d.out(2) = 2;
    d.out(3) = 0;

    auto op = [&](std::uint32_t k, std::uint32_t pc, std::uint32_t block)
    {
        d.out(4 + 5 * k) = pc | (block << 20);
        d.out(5 + 5 * k) = 0x80000024u + k;
    };
    op(0, 0x1234, 0);
    op(1, 0x2000, 1);
    op(2, 0x2003, 1);

    d.rec(0) = 1;
    d.rec(1) = 3;
    d.rec(2) = 2;
    d.rec(3) = 2;
    d.rec(5) = 1;
    d.rec(6) = 1;
    // Op 2: starts at length 3, cycles 5, count 1; three pops, the third from saved7.
    d.rec(rOps + 5 * 2) = 3 | (5 << 10) | (1 << 20);
    d.rec(rOps + 5 * 2 + 1) = (0x107u << 14) | 1024u;
    d.rec(rOps + 5 * 2 + 2) = (3u << 10) | (0x105u << 12) | (0x000u << 21);

    d.rec(rBlocks) = 0 | (1u << 16);
    d.rec(rBlocks + 1) = 0x1234;
    d.rec(rBlocks + 2) = 0x2000;
    d.rec(rBlocks + 3) = 3 | (4u << 10) | (1u << 20);
    d.rec(rBlocks + 7) = 0 | (1u << 16);
    d.rec(rBlocks + 8) = 1 | (2u << 16);
    d.rec(rBlocks + 9) = 0x2000;
    d.rec(rBlocks + 10) = 0x3000;
    d.rec(rBlocks + 11) = 5 | (9u << 10) | (2u << 20) | (1u << 30);
    d.rec(rBlocks + 15) = 1;
    d.rec(rCases) = 0 | (1u << 10) | 0x40000000u;
    d.rec(rLoads) = 0x77;
    return d;
}
} // namespace

auto jitParses = test("JitProgram/parsesTheRecords") = []
{
    auto d = twoBlocks();
    auto program = JitProgram {};
    auto error = std::string {};
    check(parseJitDump(d.words, program, error));
    check(error.empty());
    check(program.request == 3 && program.ops == 3 && program.selected == 2 && !program.compact);
    check(program.table.size() == 3 && program.blocks.size() == 2 && program.cases.size() == 1);
    check(program.outHeader.size() == translateOutHeaderWords);

    auto& op = program.table[2];
    check(op.pc == 0x2003 && op.block == 1 && op.x == 0x80000026u);
    check(op.length() == 3 && op.cycles() == 5 && op.count() == 1);
    check(op.ended() && op.pops() == 3);
    check(op.popEntry(0) == 0x105 && op.popEntry(1) == 0 && op.popEntry(2) == 0x107);

    auto& b0 = program.blocks[0];
    check(b0.firstOp == 0 && b0.opCount == 1 && b0.entry == 0x1234 && b0.successor == 0x2000);
    check(b0.length == 3 && b0.cycles == 4 && b0.count == 1 && !b0.ended);
    check(b0.preloads.size() == 1 && b0.preloads[0] == 0x77);

    auto& b1 = program.blocks[1];
    check(b1.firstOp == 1 && b1.opCount == 2 && b1.ended && b1.preloads.empty());

    check(program.cases[0].block == 0 && program.cases[0].paired && program.cases[0].pairedBlock == 1);
};

auto jitReuse = test("JitProgram/aReusedSlotHasNoTable") = []
{
    auto d = Dump {};
    d.out(2) = 3;
    d.rec(0) = 1;
    d.rec(3) = 3;
    auto program = JitProgram {};
    auto error = std::string {};
    check(parseJitDump(d.words, program, error));
    check(program.ops == 0 && program.selected == 3 && program.table.empty() && program.blocks.empty());
};

auto jitRejects = test("JitProgram/rejectsInconsistentRecords") = []
{
    auto program = JitProgram {};
    auto error = std::string {};

    auto version = twoBlocks();
    version.rec(0) = 2;
    check(!parseJitDump(version.words, program, error) && !error.empty());

    auto wrongBlock = twoBlocks();
    wrongBlock.out(4) = 0x1234 | (1u << 20);
    check(!parseJitDump(wrongBlock.words, program, error));

    auto badCase = twoBlocks();
    badCase.rec(rCases) = 5;
    check(!parseJitDump(badCase.words, program, error));

    auto shortDump = std::vector<std::uint32_t>(10);
    check(!parseJitDump(shortDump, program, error));
};

// translate.wgsl expand(): literal tokens by their emit() length, numbers by
// their digits, nothing when out[0] is clear or out[1] is out of range.
auto jitTextBytes = test("JitProgram/textBytesAsExpand") = []
{
    auto out = std::vector<std::uint32_t>(translateOutBytes / 4);
    out[0] = 1;
    out[1] = translateOutHeaderWords + 4;
    out[translateOutHeaderWords] = 0; // emit literal 0: 2 bytes
    out[translateOutHeaderWords + 1] = 4; // literal 4: 5 bytes
    out[translateOutHeaderWords + 2] = 0x80000000u; // 0: 1 digit
    out[translateOutHeaderWords + 3] = 0x80000000u | 12345u; // 5 digits
    check(translatedTextBytes(out) == 13);

    out[0] = 0;
    check(translatedTextBytes(out) == 0);

    out[0] = 1;
    out[1] = static_cast<std::uint32_t>(out.size()) + 1;
    check(translatedTextBytes(out) == 0);

    check(!translatedTextFits(0));
    check(translatedTextFits(translateOutBytes - 4));
    check(!translatedTextFits(translateOutBytes - 3));
};
