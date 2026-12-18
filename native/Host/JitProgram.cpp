#include "JitProgram.h"

#include "TranslateLiterals.h"

#include <iterator>

namespace PcShader
{
std::uint32_t translatedTextBytes(std::span<const std::uint32_t> out)
{
    if (out.size() < 2 || out[0] == 0 || out[1] > out.size() || out[1] <= translateOutHeaderWords)
        return 0;

    auto bytes = std::uint32_t {0};

    for (auto i = std::size_t {translateOutHeaderWords}; i < out[1]; ++i)
    {
        auto token = out[i];

        if (token < 0x80000000u)
        {
            // An id outside the dictionary reads past it on the GPU; count nothing.
            if (token < std::size(translateLiteralBytes))
                bytes += translateLiteralBytes[token];

            continue;
        }

        auto value = token & 0x7fffffffu;
        auto digits = 1u;

        while (value >= 10u)
        {
            value /= 10u;
            ++digits;
        }

        bytes += digits;
    }

    return bytes;
}

namespace
{
// translate.wgsl R_* offsets.
constexpr std::uint32_t rOps = 8;
constexpr std::uint32_t rBlocks = rOps + 5 * translateMaxOps;
constexpr std::uint32_t rCases = rBlocks + 8 * translateMaxOps;
constexpr std::uint32_t rLoads = rCases + translateMaxOps;
static_assert(rLoads + translateMaxOps == translateRecordWords);
} // namespace

bool parseJitDump(std::span<const std::uint32_t> words, JitProgram& program, std::string& error)
{
    program = JitProgram {};

    if (words.size() < translateDumpWords)
    {
        error = "short dump";
        return false;
    }

    auto out = words.subspan(1, translateOutHeaderWords);
    auto rec = words.subspan(1 + translateOutHeaderWords, translateRecordWords);
    program.request = words[0];
    program.ops = out[0];
    program.selected = out[2];
    program.compact = out[3] != 0;

    if (rec[0] != 1)
    {
        error = "records format " + std::to_string(rec[0]) + ", expected 1";
        return false;
    }

    if (program.ops == 0)
        return true;

    auto blocks = rec[2], cases = rec[5], pool = rec[6];

    if (program.ops > translateMaxOps || rec[1] != program.ops || blocks == 0 || blocks > translateMaxOps
        || cases > translateMaxOps || pool > translateMaxOps || (rec[4] != 0) != program.compact)
    {
        error = "records header does not match the op table";
        return false;
    }

    program.outHeader.assign(out.begin(), out.end());
    program.table.resize(program.ops);

    for (std::uint32_t k = 0; k < program.ops; ++k)
    {
        auto& op = program.table[k];
        auto* t = &out[4 + 5 * k];
        auto* r = &rec[rOps + 5 * k];
        op.pc = t[0] & 0xFFFFFu;
        op.block = t[0] >> 20;
        op.x = t[1];
        op.y = t[2];
        op.z = t[3];
        op.w = t[4];
        op.r0 = r[0];
        op.r1 = r[1];
        op.r2 = r[2];
        op.r3 = r[3];
        op.r4 = r[4];
    }

    program.blocks.resize(blocks);

    for (std::uint32_t i = 0; i < blocks; ++i)
    {
        auto& b = program.blocks[i];
        auto* r = &rec[rBlocks + 8 * i];
        b.firstOp = r[0] & 0xFFFFu;
        b.opCount = r[0] >> 16;
        b.entry = r[1];
        b.successor = r[2];
        b.length = r[3] & 1023u;
        b.cycles = (r[3] >> 10) & 1023u;
        b.count = (r[3] >> 20) & 1023u;
        b.ended = (r[3] & (1u << 30)) != 0;
        b.endsInCall = (r[3] >> 31) != 0;
        b.call = (r[4] >> 31) != 0;
        b.callOp = r[4] & 1023u;
        b.callCount = (r[4] >> 10) & 1023u;
        b.callCycleLimit = (r[4] >> 20) & 2047u;
        b.callTarget = r[5];
        b.openJoin = (r[6] >> 31) != 0;
        b.joinAt = r[6] & 1023u;
        b.joinCost = (r[6] >> 10) & 1023u;
        b.joinCount = (r[6] >> 20) & 1023u;

        auto offset = r[7] & 0xFFFFu, loads = r[7] >> 16;

        if (b.opCount == 0 || b.firstOp + b.opCount > program.ops || offset + loads > pool || loads > 48
            || (b.call && (b.callOp < b.firstOp || b.callOp >= b.firstOp + b.opCount)))
        {
            error = "block " + std::to_string(i) + " records are out of range";
            return false;
        }

        for (auto k = b.firstOp; k < b.firstOp + b.opCount; ++k)
        {
            if (program.table[k].block != i)
            {
                error = "op " + std::to_string(k) + " is not in block " + std::to_string(i);
                return false;
            }
        }

        b.preloads.assign(rec.begin() + rLoads + offset, rec.begin() + rLoads + offset + loads);
    }

    for (std::uint32_t c = 0; c < cases; ++c)
    {
        auto word = rec[rCases + c];
        auto entry = JitCase {};
        entry.block = word & 1023u;
        entry.paired = (word & 0x40000000u) != 0;
        entry.pairedBlock = (word >> 10) & 1023u;

        if (entry.block >= blocks || (entry.paired && entry.pairedBlock >= blocks))
        {
            error = "case " + std::to_string(c) + " names no block";
            return false;
        }

        program.cases.push_back(entry);
    }

    return true;
}
} // namespace PcShader
