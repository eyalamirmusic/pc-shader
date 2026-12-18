// Compile check of the generated pc_cpu kernel (native/Kernels/Generated/PcCpu.h,
// translated from shaders/pc_cpu.wgsl + speaker.wgsl with --keep-going, so the
// functions the translator could not handle are stubs). Records every entry
// point, emits its source for this backend and builds the pipeline. Nothing is
// dispatched. With PARITY_DUMP_DIR set, each entry's source is written there.

#include "PcCpu.h"

#include <NanoTest/NanoTest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace nano;
using namespace eacp;

namespace
{
using Kernel = PcShader::Generated::PcCpu::PcCpu;

void compileEntry(Kernel::Entry entry, const char* name)
{
    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto kernel = Kernel {entry};
    const auto& text = kernel.source().source;

    if (auto* dir = std::getenv("PARITY_DUMP_DIR"))
        std::ofstream(std::string(dir) + "/pc_cpu_" + name + ".txt") << text;

    kernel.prepare();

    std::printf("pc_cpu %s: %zu bytes of source, pipeline %s\n",
                name,
                text.size(),
                kernel.isValid() ? "valid" : "INVALID");

    check(kernel.isValid(), name);
}
} // namespace

auto tMain = test("PcCpuCompile/main") = [] { compileEntry(Kernel::Entry::Main, "main"); };

auto tColdInit = test("PcCpuCompile/coldInit") = []
{ compileEntry(Kernel::Entry::ColdInit, "cold_init"); };

auto tColdStep = test("PcCpuCompile/coldStep") = []
{ compileEntry(Kernel::Entry::ColdStep, "cold_step"); };

auto tColdFinish = test("PcCpuCompile/coldFinish") = []
{ compileEntry(Kernel::Entry::ColdFinish, "cold_finish"); };
