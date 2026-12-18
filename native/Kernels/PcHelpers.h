#pragma once

// Pure value helpers that need no recording context: each is an expression
// over its arguments, built from the EDSL's free functions.

#include <eacp/GPU/GPU.h>

namespace PcShader
{
using namespace eacp::GPU;

// Sign-extend a byte to 16 bits.
inline UInt sext8(const UInt& b)
{
    auto v = b & 0xFFu;
    return select((v & 0x80u) != 0u, v | 0xFF00u, v);
}

// Sign-extend a byte or word to a signed 32-bit value.
inline Int sext8i(const UInt& b) { return toInt((b & 0xFFu) ^ 0x80u) - 0x80; }
inline Int sext16i(const UInt& w) { return toInt((w & 0xFFFFu) ^ 0x8000u) - 0x8000; }

// x86 PF: set when the low byte has an even number of ones.
inline Bool parityEven(const UInt& value)
{
    return (countOneBits(value & 0xFFu) & 1u) == 0u;
}

inline UInt flagIf(const Bool& condition, unsigned flag)
{
    return select(condition, flag, 0u);
}

// WGSL's clamp on u32 with literal bounds (the EDSL's clamp is float-shaped).
inline UInt clampU(const UInt& value, unsigned low, unsigned high)
{
    return min(max(value, low), high);
}

// SI/DI after a string step: +step or -step by DF, wrapped to 16 bits.
inline UInt advance(const UInt& index, unsigned step, const Bool& down)
{
    return select(down, index - step, index + step) & 0xFFFFu;
}
} // namespace PcShader
