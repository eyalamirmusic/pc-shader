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

// Args construct the kernel: an Entry for a module with one entry point;
// nothing for the per-entry-point kernels of pc_cpu and translate.
template <typename Kernel, typename... Args>
void compileEntry(const std::string& name, const Args&... args)
{
    useDxcIfAsked();

    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto kernel = Kernel {args...};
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
{ compileEntry<Gen::PcCpu::PcCpuMain>("pc_cpu_main"); };

auto tColdInit = test("PcCpuCompile/coldInit") = []
{ compileEntry<Gen::PcCpu::PcCpuColdInit>("pc_cpu_cold_init"); };

auto tColdStep = test("PcCpuCompile/coldStep") = []
{ compileEntry<Gen::PcCpu::PcCpuColdStep>("pc_cpu_cold_step"); };

auto tColdFinish = test("PcCpuCompile/coldFinish") = []
{ compileEntry<Gen::PcCpu::PcCpuColdFinish>("pc_cpu_cold_finish"); };

auto tFastMain = test("KernelCompile/fastExecMain") = []
{ compileEntry<Gen::FastExec::FastExec>("fast_exec_main", Gen::FastExec::FastExec::Entry::FastMain); };

// The web JIT's translated kernel with no blocks, COMPACT off and on.
template <bool Compact>
void compileTranslated(const std::string& name)
{
    using Kernel = Gen::FastExec::FastExecVariant<true, Compact>;
    compileEntry<Kernel>(name, Kernel::Entry::FastMain);
}

auto tFastTranslated = test("KernelCompile/fastExecTranslated") = []
{ compileTranslated<false>("fast_exec_translated"); };

auto tFastCompact = test("KernelCompile/fastExecTranslatedCompact") = []
{ compileTranslated<true>("fast_exec_translated_compact"); };

auto tCompilePage = test("KernelCompile/uopCompilePage") = []
{
    compileEntry<Gen::UopCompile::UopCompile>("uop_compile_page",
                                              Gen::UopCompile::UopCompile::Entry::CompilePage);
};

auto tScan = test("KernelCompile/translateScan") = []
{ compileEntry<Gen::Translate::TranslateScan>("translate_scan"); };

auto tGenerate = test("KernelCompile/translateGenerate") = []
{ compileEntry<Gen::Translate::TranslateGenerate>("translate_generate"); };

auto tExpand = test("KernelCompile/translateExpand") = []
{ compileEntry<Gen::Translate::TranslateExpand>("translate_expand"); };
