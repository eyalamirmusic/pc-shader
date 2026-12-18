#pragma once

// One generate pass's answer, parsed: the op table and the micro-op records
// (shaders/translate_records.md) from a dump laid out as Translator.h
// translateDumpWords describes, [request, out[0 .. header), records].
//
// A JitProgram is what the native JIT builds the translated blocks from
// (Kernels/JitFastExec.h), and what translator.js finish() decides on:
// `selected` names the table slot (1-based; 0: nothing to install), `ops`
// is 0 when find_pipeline picked a slot already built.

#include "Translator.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace PcShader
{
struct JitOp
{
    std::uint32_t pc = 0; // linear address
    std::uint32_t block = 0; // dispatch id (case label)
    std::uint32_t x = 0, y = 0, z = 0, w = 0; // the uop_compile micro-op
    std::uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0; // record words w0-w4

    // w0: state at the op's start.
    std::uint32_t length() const { return r0 & 1023u; }
    std::uint32_t cycles() const { return (r0 >> 10) & 1023u; }
    std::uint32_t count() const { return (r0 >> 20) & 1023u; }
    bool inCall() const { return (r0 >> 31) != 0; }

    // w1: decisions.
    std::uint32_t flagFate() const { return r1 & 7u; }
    std::uint32_t branch() const { return (r1 >> 3) & 3u; }
    bool liveCondition() const { return (r1 & 32u) != 0; }
    std::uint32_t segmentGuard() const { return (r1 >> 6) & 3u; }
    bool alignGuard() const { return (r1 & 256u) != 0; }
    bool pushGuard() const { return (r1 & 512u) != 0; }
    bool ended() const { return (r1 & 1024u) != 0; }
    bool callFollows() const { return (r1 & 2048u) != 0; }
    bool joinCloses() const { return (r1 & 4096u) != 0; }

    // w2: stack slots.
    std::uint32_t firstSlot() const { return r2 & 255u; }
    std::uint32_t pushes() const { return (r2 >> 8) & 3u; }
    std::uint32_t pops() const { return (r2 >> 10) & 3u; }
    // A pop's entry: bit 8 from a saved slot (bits 0-7), else memory. Two
    // fit w2; a third (POP BP + RETF) is in w1 bits 14-22.
    std::uint32_t popEntry(std::uint32_t k) const
    {
        return k < 2 ? (r2 >> (12 + 9 * k)) & 511u : (r1 >> 14) & 511u;
    }

    // w3: stack arguments (+0, +2) and the prefetched word.
    std::uint32_t stackArg(std::uint32_t k) const { return (r3 >> (9 * k)) & 511u; }
    bool prefetched() const { return (r3 & (1u << 24)) != 0; }
    std::uint32_t aheadId() const { return (r3 >> 18) & 63u; }

    // w4: join close amounts.
    std::uint32_t joinCycles() const { return r4 & 0xFFFFu; }
    std::uint32_t joinCount() const { return r4 >> 16; }
};

struct JitBlock
{
    std::uint32_t firstOp = 0, opCount = 0;
    std::uint32_t entry = 0; // entry pc
    std::uint32_t successor = 0; // predicted successor pc (exitPc)
    std::uint32_t length = 0, cycles = 0, count = 0;
    bool ended = false, endsInCall = false;
    // The inlined call: valid, the CALL's op, count and cycleLimit at its
    // guard, and the target.
    bool call = false;
    std::uint32_t callOp = 0, callCount = 0, callCycleLimit = 0, callTarget = 0;
    // A join still open at the end.
    bool openJoin = false;
    std::uint32_t joinAt = 0, joinCost = 0, joinCount = 0;
    // aheadN = mem[(ss_base >> 2) + preloads[N]].
    std::vector<std::uint32_t> preloads;
};

struct JitCase
{
    std::uint32_t block = 0;
    bool paired = false;
    std::uint32_t pairedBlock = 0;
};

struct JitProgram
{
    std::uint32_t request = 0;
    std::uint32_t ops = 0; // out[0]: 0 unless this pass built a new table
    std::uint32_t selected = 0; // out[2]: 1-based table slot, 0 none
    bool compact = false; // out[3]
    std::vector<JitOp> table;
    std::vector<JitBlock> blocks;
    std::vector<JitCase> cases;
    // out[0 .. translateOutHeaderWords), as copied into the table slot.
    std::vector<std::uint32_t> outHeader;
};

// Parses a translateDumpWords dump. False with `error` when the records are
// not format 1 or do not describe the op table consistently; `program` then
// holds only the out header words (ops, selected, compact).
bool parseJitDump(std::span<const std::uint32_t> words, JitProgram& program, std::string& error);

// The bytes of WGSL text translate.wgsl expand() would write for a generate
// pass's token stream: `out` is the pass's whole out buffer (translateOutBytes),
// the tokens running from translateOutHeaderWords to out[1] when out[0] is set.
// Literal tokens count their emit() string, numbers their decimal digits.
std::uint32_t translatedTextBytes(std::span<const std::uint32_t> out);

// translator.js finish(): a new table is compiled only when its text is
// non-empty and fits the 512 KiB text buffer after its length word.
inline bool translatedTextFits(std::uint32_t bytes)
{
    return bytes != 0 && bytes <= translateOutBytes - 4;
}
} // namespace PcShader
