// Compile check of the generated compute kernels (native/Kernels/Generated):
// pc_cpu, fast_exec (each with speaker.wgsl appended, as main.js does),
// uop_compile and translate (its emit("...") calls interned, as translator.js
// does). Records every entry point, emits its source for this backend and
// builds the pipeline. Nothing is dispatched. With PARITY_DUMP_DIR set, each
// entry's source is written there.

#include "FastExec.h"
#include "PcCpu.h"
#include "Translate.h"
#include "UopCompile.h"

#include <eacp/GPU/Dxc/DxcResource.h>

#include <NanoTest/NanoTest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace nano;
using namespace eacp;

namespace
{
namespace Gen = PcShader::Generated;

// On Windows, PARITY_DXC=1 compiles through DXC (fetched into eacp's per-user
// cache) instead of FXC.
void useDxcIfAsked()
{
    static auto once = []
    {
        if (std::getenv("PARITY_DXC"))
        {
            GPU::Dxc::enableFromOnlineResource();
            auto status = GPU::Dxc::load();
            std::printf("DXC: %s %s %s\n",
                        std::string(GPU::Dxc::stateName(status.state)).c_str(),
                        status.version.c_str(),
                        status.error.c_str());
        }

        return true;
    }();

    (void) once;
}

template <typename Kernel>
void compileEntry(typename Kernel::Entry entry, const std::string& name)
{
    useDxcIfAsked();

    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto kernel = Kernel {entry};
    const auto& text = kernel.source().source;

    if (auto* dir = std::getenv("PARITY_DUMP_DIR"))
        std::ofstream(std::string(dir) + "/" + name + ".txt") << text;

    kernel.prepare();

    std::printf("%s: %zu bytes of source, pipeline %s\n",
                name.c_str(),
                text.size(),
                kernel.isValid() ? "valid" : "INVALID");

    check(kernel.isValid(), name);
}
} // namespace

auto tMain = test("PcCpuCompile/main") = []
{ compileEntry<Gen::PcCpu::PcCpu>(Gen::PcCpu::PcCpu::Entry::Main, "pc_cpu_main"); };

auto tColdInit = test("PcCpuCompile/coldInit") = []
{ compileEntry<Gen::PcCpu::PcCpu>(Gen::PcCpu::PcCpu::Entry::ColdInit, "pc_cpu_cold_init"); };

auto tColdStep = test("PcCpuCompile/coldStep") = []
{ compileEntry<Gen::PcCpu::PcCpu>(Gen::PcCpu::PcCpu::Entry::ColdStep, "pc_cpu_cold_step"); };

auto tColdFinish = test("PcCpuCompile/coldFinish") = []
{ compileEntry<Gen::PcCpu::PcCpu>(Gen::PcCpu::PcCpu::Entry::ColdFinish, "pc_cpu_cold_finish"); };

auto tFastMain = test("KernelCompile/fastExecMain") = []
{ compileEntry<Gen::FastExec::FastExec>(Gen::FastExec::FastExec::Entry::FastMain, "fast_exec_main"); };

auto tCompilePage = test("KernelCompile/uopCompilePage") = []
{
    compileEntry<Gen::UopCompile::UopCompile>(Gen::UopCompile::UopCompile::Entry::CompilePage,
                                              "uop_compile_page");
};

auto tScan = test("KernelCompile/translateScan") = []
{ compileEntry<Gen::Translate::Translate>(Gen::Translate::Translate::Entry::Scan, "translate_scan"); };

auto tGenerate = test("KernelCompile/translateGenerate") = []
{
    compileEntry<Gen::Translate::Translate>(Gen::Translate::Translate::Entry::Generate,
                                            "translate_generate");
};

auto tExpand = test("KernelCompile/translateExpand") = []
{ compileEntry<Gen::Translate::Translate>(Gen::Translate::Translate::Entry::Expand, "translate_expand"); };
