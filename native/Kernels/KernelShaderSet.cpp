// Every kernel makeInterpreterKernels() builds, for eacp_add_precompiled_shaders
// to compile at build time (Kernels/CMakeLists.txt; on Windows, DXIL). Built
// into the pcshader-kernels-shaders tool, not the app. Constructed exactly as
// GeneratedInterpreterKernels constructs them (InterpreterKernels.cpp), so the
// blobs' keys are the sources the app asks for: change one, change both.

#include "Generated/FastExec.h"
#include "Generated/PcCpu.h"
#include "Generated/UopCompile.h"
#include "Generated/VgaRender.h"

#include <eacp/GPU/Codegen/ShaderSets.h>

EACP_SHADER_SET()
{
    namespace Gen = PcShader::Generated;

    visit<Gen::PcCpu::PcCpuColdInit>();
    visit<Gen::PcCpu::PcCpuColdStep>();
    visit<Gen::PcCpu::PcCpuColdFinish>();
    visit<Gen::UopCompile::UopCompile>(Gen::UopCompile::UopCompile::Entry::CompilePage);
    visit<Gen::FastExec::FastExec>(Gen::FastExec::FastExec::Entry::FastMain);
    visit<Gen::VgaRender::VgaRender>();
}
