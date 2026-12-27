#pragma once

// The native JIT's translated kernel: fast_exec's translated variant
// (Generated/FastExec.h FastExecVariant<true, COMPACT>) with the blocks of
// one generate pass recorded at TRANSLATED_BLOCKS, built from the pass's
// micro-op records (JitProgram.h, shaders/translate_records.md) rather than
// from WGSL text.
//
// The blocks are what translate.wgsl's emit_body/dispatch and block() write
// as text for the same records, statement for statement: the same guards,
// side exits, flag writes (as the records' patched fates), joins, pairing,
// repeat loops, inlined calls and cycle/instruction accounting. WGSL's
// `break` out of the label switch (and out of the `switch 0u {default:}`
// blocks inside it) becomes a breakLoop out of a one-trip loop around the
// same code, so every jump lands where the WGSL's does; after the switch,
// `if !bail {continue;}` as in the text.
//
// The label switch itself is recorded as a balanced tree of ifs on Vulkan
// (Linux), where Mesa runs a switch as a linear chain of compares, and as a
// switch on Metal and D3D12. PCSHADER_JIT_SWITCH_TREE=0|1 overrides that, for
// comparing the two. The generated kernels' own switches are separate
// (Wgsl::switchTree).

#include <Gpu/GpuBuffers.h>
#include <JitProgram.h>

#include <eacp/GPU/GPU.h>

#include <functional>
#include <memory>
#include <string>

namespace PcShader
{
struct JitKernel
{
    std::unique_ptr<eacp::GPU::ComputeProgram> program;
    // Binds the program's buffers (fast_main's, from `buffers`).
    std::function<void(GpuBuffers& buffers)> bind;
};

// The kernel with `program`'s blocks recorded, bound to nothing yet. Touches
// no device, so a worker thread may record it (and compile its source) for
// the main thread to bind and prepare(). A record set the builder cannot
// reproduce returns no program, with `error` set.
JitKernel recordJitFastExec(const JitProgram& program, std::string& error);
} // namespace PcShader
