// Parity of the generated pc_cpu kernel (Generated/PcCpu.h, Entry::Main: the
// interpreter, run_fast_burst and the speaker) against pc_cpu.wgsl's main.
// reference/reference.mjs ran the WGSL in Chrome on the same input: bios.bin
// booting into a spin-loop boot sector, a fixed clock, first 1000 packets of
// 1 sample at 20 cycles (a few instructions each, so a divergence is found
// close to the instruction that caused it), then 30 packets of 800 samples at
// 80 cycles, which reach the boot sector. PcState words 0..19 (registers,
// CS:IP, flags, cycle and instruction counts) must match after every packet,
// and memory and VRAM at the end. data/pccpu_spin.trace.bin is the golden
// trace; goldens.txt holds the hashes.

#include "PcCpu.h"

#include <eacp/GPU/Dxc/DxcResource.h>

#include <NanoTest/NanoTest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace nano;
using namespace eacp;

namespace
{
using Bytes = std::vector<std::uint8_t>;

constexpr auto finePackets = 1000;
constexpr auto coarsePackets = 30;
constexpr auto traceWords = 20;

Bytes readFile(const std::string& path)
{
    auto file = std::ifstream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::string fnv1a64(const std::uint8_t* bytes, std::size_t size)
{
    auto h = 0xcbf29ce484222325ull;

    for (auto i = std::size_t(0); i < size; ++i)
        h = (h ^ bytes[i]) * 0x100000001b3ull;

    char text[17];
    std::snprintf(text, sizeof text, "%016llx", (unsigned long long) h);
    return text;
}

std::map<std::string, std::string> goldenHashes()
{
    auto result = std::map<std::string, std::string> {};
    auto file = std::ifstream(std::string(PARITY_DATA_DIR) + "/../goldens.txt");
    auto line = std::string {};

    while (std::getline(file, line))
    {
        if (line.empty() || line[0] == '#')
            continue;

        auto in = std::istringstream(line);
        auto name = std::string {};
        auto value = std::string {};
        in >> name >> value;
        result[name] = value;
    }

    return result;
}

const char* backendName()
{
#if defined(__APPLE__)
    return "Metal";
#elif defined(_WIN32)
    return "D3D12";
#else
    return "Vulkan";
#endif
}

void useDxcIfAsked()
{
#if defined(_WIN32)
    static auto once = []
    {
        if (std::getenv("PARITY_DXC"))
        {
            GPU::Dxc::enableFromOnlineResource();
            GPU::Dxc::load();
        }

        return true;
    }();
    (void) once;
#endif
}

void describeWords(const char* label, const std::uint32_t* w)
{
    std::printf("    %s: CS:IP %04X:%04X AX %04X CX %04X DX %04X BX %04X SP %04X BP %04X "
                "SI %04X DI %04X ES %04X SS %04X DS %04X FL %04X halted %u cyc %u inst %u\n",
                label, w[9], w[12], w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                w[8], w[10], w[11], w[13], w[14], w[16], w[18]);
}
} // namespace

auto tPcCpuSpin = test("PcCpuParity/biosBootMatchesTheWgsl") = []
{
    namespace Gen = PcShader::Generated::PcCpu;
    using BufferUsage = GPU::BufferUsage;

    useDxcIfAsked();

    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto golden = readFile(std::string(PARITY_DATA_DIR) + "/pccpu_spin.trace.bin");
    auto packets = finePackets + coarsePackets;
    check(golden.size() == (std::size_t) packets * traceWords * 4,
          "data/pccpu_spin.trace.bin is missing; run reference/capture.mjs");

    if (golden.size() != (std::size_t) packets * traceWords * 4)
        return;

    auto bios = readFile(std::string(PC_SHADER_ROOT) + "/bios/bios.bin");
    check(bios.size() == 65536, "bios/bios.bin");

    auto start = std::chrono::steady_clock::now();
    auto cpu = Gen::PcCpu {Gen::PcCpu::Entry::Main};
    cpu.prepare();
    std::printf("[%s] pc_cpu main: pipeline built in %.0f ms\n",
                backendName(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count());
    check(cpu.isValid(), "the generated pc_cpu kernel did not build");

    if (!cpu.isValid())
        return;

    auto zeros = [](std::size_t bytes) { return Bytes(bytes, 0); };
    auto stateInit = zeros(16384);
    auto memInit = zeros(3 * 1024 * 1024 + 4 * 1024 * 1024 + 16384);
    std::memcpy(memInit.data() + 0xF0000, bios.data(), bios.size());
    auto diskInit = zeros(19 * 1024 * 1024);
    const std::uint8_t spin[] = {0xB9, 0x34, 0x12, 0x01, 0xC8, 0x31, 0xC2, 0x43,
                                 0xA3, 0x00, 0x05, 0x49, 0x75, 0xF5, 0xEB, 0xF0};
    std::memcpy(diskInit.data(), spin, sizeof spin);
    diskInit[510] = 0x55;
    diskInit[511] = 0xAA;
    auto vramInit = zeros(256 * 1024);
    auto audioInit = zeros(4096 * 4);
    auto smallInit = zeros(64);

    auto make = [&](Bytes& bytes)
    { return device.makeBuffer(bytes.data(), (std::int64_t) bytes.size(), BufferUsage::Storage); };
    auto st = make(stateInit);
    auto mem = make(memInit);
    auto vram = make(vramInit);
    auto disk = make(diskInit);
    auto audio = make(audioInit);
    auto indCf = device.makeBuffer(smallInit.data(), 44, BufferUsage::Storage);
    auto indFast = device.makeBuffer(smallInit.data(), 16, BufferUsage::Storage);
    auto indCold = device.makeBuffer(smallInit.data(), 16, BufferUsage::Storage);
    std::uint32_t in[64] = {};
    auto input = device.makeBuffer(in, sizeof in, BufferUsage::Storage);

    cpu.st = st;
    cpu.mem = mem;
    cpu.vga_vram = vram;
    cpu.disk = disk;
    cpu.audio_out = audio;
    cpu.inp = input;
    cpu.ind_cf = indCf;
    cpu.ind_fast = indFast;
    cpu.ind_cold = indCold;

    auto trace = Bytes((std::size_t) packets * traceWords * 4);
    auto firstDiff = -1;

    for (auto p = 0; p < packets; ++p)
    {
        auto fine = p < finePackets;
        std::fill(std::begin(in), std::end(in), 0u);
        in[36] = 32768;
        in[37] = 32768;
        in[40] = 2025;
        in[41] = 1;
        in[42] = 1;
        in[46] = 3;
        in[52] = 12;
        in[43] = fine ? 20u : 80u;
        in[44] = fine ? 1u : 800u;
        in[47] = 1;
        in[48] = p == 0 ? 1u : 0u;
        in[50] = 1474560;
        in[55] = 5;
        input.update(in, sizeof in);

        auto commands = device.makeCommandBuffer();
        {
            auto pass = commands.beginCompute();
            pass.dispatch(cpu, 1);
        }
        commands.commit();

        auto* record = trace.data() + (std::size_t) p * traceWords * 4;
        st.read(record, traceWords * 4, 0);

        if (firstDiff < 0
            && std::memcmp(record, golden.data() + (std::size_t) p * traceWords * 4, traceWords * 4)
                   != 0)
            firstDiff = p;
    }

    auto hashes = goldenHashes();
    auto compare = [&](const std::string& name, const std::uint8_t* bytes, std::size_t size)
    {
        auto hash = fnv1a64(bytes, size);
        auto ok = hashes[name] == hash;
        std::printf("[%s] %s: %s (fnv %s, golden %s)\n",
                    backendName(),
                    name.c_str(),
                    ok ? "bit-exact" : "DIFFERS",
                    hash.c_str(),
                    hashes[name].c_str());
        return ok;
    };

    auto traceOk = firstDiff < 0;
    std::printf("[%s] pccpu_spin trace: %s\n",
                backendName(),
                traceOk ? "all packets match" : "DIFFERS");

    if (!traceOk)
    {
        std::array<std::uint32_t, traceWords> got {}, want {}, before {};
        std::memcpy(got.data(), trace.data() + (std::size_t) firstDiff * traceWords * 4, traceWords * 4);
        std::memcpy(want.data(), golden.data() + (std::size_t) firstDiff * traceWords * 4, traceWords * 4);
        std::printf("  first difference after packet %d\n", firstDiff);

        if (firstDiff > 0)
        {
            std::memcpy(before.data(),
                        golden.data() + (std::size_t) (firstDiff - 1) * traceWords * 4,
                        traceWords * 4);
            describeWords("before", before.data());
        }

        describeWords("edsl  ", got.data());
        describeWords("wgsl  ", want.data());
    }

    check(traceOk, "per-packet registers");

    auto ram = Bytes(1024 * 1024);
    mem.read(ram.data(), (std::int64_t) ram.size());
    check(compare("pccpu_spin.ram.bin", ram.data(), ram.size()), "memory");

    auto screen = Bytes(256 * 1024);
    vram.read(screen.data(), (std::int64_t) screen.size());
    check(compare("pccpu_spin.vram.bin", screen.data(), screen.size()), "VRAM");

    // PcState also holds the speaker filter's floats, which WGSL lets round
    // differently per backend: reported, not required.
    auto state = Bytes(16384);
    st.read(state.data(), (std::int64_t) state.size());
    compare("pccpu_spin.state.bin", state.data(), state.size());
};
