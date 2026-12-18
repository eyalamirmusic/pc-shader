#pragma once

// Where the EDSL kernels plug into the host.
//
// native/Kernels/ (built on another branch) defines a `pcshader-kernels`
// target. When the root CMakeLists finds it, the app links it, defines
// PCSHADER_HAS_KERNELS=1 and runs GpuCore over what makeInterpreterKernels()
// returns; otherwise the app runs FakeCore and nothing here is called.
//
// The kernels mirror the web version's pipelines (main.js):
//   cold_init   pc_cpu.wgsl      bindings Bindings::coldInit
//   compile_page uop_compile.wgsl Bindings::compile
//   fast_main   fast_exec.wgsl   Bindings::fast   (+ speaker.wgsl)
//   cold_step   pc_cpu.wgsl      Bindings::coldStep
//   cold_finish pc_cpu.wgsl      Bindings::coldFinish
//   vs_main/fs_main vga_render.wgsl Bindings::render
// Bindings are by BufferId (Layouts.h); the WGSL @binding numbers are listed
// there for reference, and an EDSL kernel binds its own members to them in
// whatever slots its Uniform<...> members get.

#include "GpuBuffers.h"

#include <cstdint>
#include <memory>
#include <string>

namespace PcShader
{
class InterpreterKernels
{
public:
    virtual ~InterpreterKernels() = default;

    // Compiles (or loads precompiled) pipelines and binds them to `buffers`,
    // which outlive this object. False with `error` set on failure; the host
    // then falls back to FakeCore.
    virtual bool prepare(GpuBuffers& buffers, std::string& error) = 0;

    // One dispatch chunk's compute (main.js encodeJitComputePass). The input
    // buffer already holds the chunk's InputPacket. Records:
    //   cold_init x1,
    //   `slots` x { compile_page indirect(IndCompFin, 0),
    //               fast_main   indirect(IndFast, 0),
    //               cold_step   indirect(IndCold, 0) },
    //   cold_finish indirect(IndCompFin, finishArgsOffset).
    // On return the report sits at IndCompFin + reportOffset and the chunk's
    // PCM at Audio[audioOffset .. audioOffset + dispatchSamples).
    virtual void encodePacket(eacp::GPU::ComputePass& pass, std::uint32_t slots) = 0;

    // The format and sample count of the target encodeDisplay draws into
    // (the CRT scene's offscreen vga target: RGBA8, one sample), which the
    // display pipeline is built for. Called before the first frame.
    virtual void setDisplayTarget(eacp::GPU::TextureFormat, int) {}

    // vga_render: the guest's screen into the pass's target, from PcState and
    // VRAM, with the RenderUniform in the ViewUniform buffer.
    virtual void encodeDisplay(eacp::GPU::RenderPass& pass) = 0;
};

// Defined by pcshader-kernels (native/Kernels/InterpreterKernels.cpp).
std::unique_ptr<InterpreterKernels> makeInterpreterKernels();
} // namespace PcShader
