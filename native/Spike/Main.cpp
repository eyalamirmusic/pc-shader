// pc-spike: a headless runner for the EDSL port of the emulator's interpreter.
//
// Loads bios/bios.bin, runs packets of the PcCpuKernel the way main.js runs
// the WGSL one (input words in, a 20-byte report out per packet), then reads
// back text-mode VRAM and prints the screen. Optionally renders the frame with
// TextModeKernel to a PNG, boots a floppy image, or runs a synthetic busy-loop
// boot sector to measure steady-state instructions per second.
//
//   pc-spike [--root DIR] [--packets N] [--samples N] [--cps N]
//            [--floppy IMG | --spin] [--png OUT.png] [--dump-shaders DIR]
//            [--overhead N] [--workgroup-hot | --private-hot | --split-hot]
//            [--dump-only] [--generated [--trace]] [--dxc (Windows)]
//            [--spin-op HH] [--micro]
//
// --trace (with --generated) prints PcState words 0..19 after every packet
// with a fixed clock, to diff against the WGSL (see web/trace.mjs).
//
// --dump-only exits after writing the --dump-shaders sources, before the
// native pipeline is built.
//
// --spin-op HH (with --spin) replaces the busy loop with 64 copies of the
// one-byte opcode HH (hex, e.g. 90 for NOP) and a JMP back: the cost of one
// opcode, to see whether it depends on where the opcode sits in the switch.

#include <PcCpuKernel.h>
#include <PcReset.h>
#include <TextModeKernel.h>

#include <FastExec.h> // native/Kernels/Generated
#include <PcCpu.h>
#include <UopCompile.h>

#if defined(_WIN32)
#include <eacp/GPU/Dxc/DxcResource.h>
#endif

#include <eacp/Core/App/App.h>
#include <eacp/GPU/GPU.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace PcShader;
using Clock = std::chrono::steady_clock;

namespace
{
int argCount = 0;
char** argValues = nullptr;

double millisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Options
{
    std::filesystem::path root = PC_SHADER_ROOT;
    int packets = 300;
    unsigned samples = 800;
    unsigned cyclesPerSample = 800;
    std::string floppy;
    bool spin = false;
    int spinOp = -1;
    bool micro = false;
    std::string png;
    std::string dumpShaders;
    int overheadPackets = 200;
    HotStorage hotStorage = defaultHotStorage;
    bool dumpOnly = false;
    bool generated = false;
    bool trace = false;
    bool dxc = false;
};

Options parse(int argc, char* argv[])
{
    auto options = Options {};

    for (auto i = 1; i < argc; ++i)
    {
        auto arg = std::string(argv[i]);
        auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };

        if (arg == "--root")
            options.root = next();
        else if (arg == "--packets")
            options.packets = std::stoi(next());
        else if (arg == "--samples")
            options.samples = (unsigned) std::stoul(next());
        else if (arg == "--cps")
            options.cyclesPerSample = (unsigned) std::stoul(next());
        else if (arg == "--floppy")
            options.floppy = next();
        else if (arg == "--spin")
            options.spin = true;
        else if (arg == "--micro")
            options.micro = true;
        else if (arg == "--spin-op")
            options.spinOp = std::stoi(next(), nullptr, 16);
        else if (arg == "--png")
            options.png = next();
        else if (arg == "--dump-shaders")
            options.dumpShaders = next();
        else if (arg == "--private-hot")
            options.hotStorage = HotStorage::Private;
        else if (arg == "--workgroup-hot")
            options.hotStorage = HotStorage::Workgroup;
        else if (arg == "--split-hot")
            options.hotStorage = HotStorage::Split;
        else if (arg == "--dump-only")
            options.dumpOnly = true;
        else if (arg == "--generated")
            options.generated = true;
        else if (arg == "--trace")
            options.trace = true;
        else if (arg == "--dxc")
            options.dxc = true;
        else if (arg == "--overhead")
            options.overheadPackets = std::stoi(next());
    }

    return options;
}

std::vector<std::uint8_t> readFile(const std::filesystem::path& path)
{
    auto file = std::ifstream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// A boot sector that never stops: ADD/XOR/INC/MOV [mem]/DEC/JNZ/JMP, for a
// steady-state instruction rate on a mix of register, memory and branch work.
std::vector<std::uint8_t> spinFloppy(int op = -1)
{
    auto image = std::vector<std::uint8_t>(1474560, 0);

    if (op >= 0)
    {
        // 64 x op, then jmp back to the first (EB rel8: -66).
        auto at = 0;
        for (; at < 64; ++at)
            image[(std::size_t) at] = (std::uint8_t) op;
        image[(std::size_t) at++] = 0xEB;
        image[(std::size_t) at] = (std::uint8_t) (-66);
        image[510] = 0x55;
        image[511] = 0xAA;
        return image;
    }

    const std::uint8_t code[] = {
        0xB9, 0x34, 0x12, // start: mov cx, 0x1234
        0x01, 0xC8, //       loop: add ax, cx
        0x31, 0xC2, //             xor dx, ax
        0x43, //                   inc bx
        0xA3, 0x00, 0x05, //       mov [0x500], ax
        0x49, //                   dec cx
        0x75, 0xF5, //             jnz loop
        0xEB, 0xF0, //             jmp start
    };
    std::memcpy(image.data(), code, sizeof(code));
    image[510] = 0x55;
    image[511] = 0xAA;
    return image;
}

std::string screenText(const std::vector<std::uint32_t>& vram,
                       const std::vector<std::uint32_t>& st)
{
    auto start = ((st[St::vgaCr + 0x0C] & 0xFFu) << 8u) | (st[St::vgaCr + 0x0D] & 0xFFu);
    auto columns = std::clamp(st[St::vgaCr + 0x01] + 1u, 40u, 80u);
    auto stride = std::max(st[St::vgaCr + 0x13] * 2u, columns);
    auto text = std::string();

    for (auto row = 0u; row < 25u; ++row)
    {
        auto line = std::string();
        for (auto column = 0u; column < columns; ++column)
        {
            auto ch = vram[(start + row * stride + column) & 0x7FFFu] & 0xFFu;
            line += (ch >= 32u && ch < 127u) ? (char) ch : ' ';
        }
        line.erase(line.find_last_not_of(' ') + 1);
        text += line + "\n";
    }

    return text;
}

// --- A minimal PNG writer: stored (uncompressed) deflate blocks. ---
std::uint32_t crc32(const std::uint8_t* data, std::size_t size, std::uint32_t crc = 0)
{
    static auto table = []
    {
        auto t = std::array<std::uint32_t, 256> {};
        for (auto n = 0u; n < 256u; ++n)
        {
            auto c = n;
            for (auto k = 0; k < 8; ++k)
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
            t[n] = c;
        }
        return t;
    }();

    crc = ~crc;
    for (auto i = 0u; i < size; ++i)
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
    return ~crc;
}

void writePng(const std::string& path, const std::vector<std::uint32_t>& rgba, int width, int height)
{
    auto raw = std::vector<std::uint8_t>();
    for (auto y = 0; y < height; ++y)
    {
        raw.push_back(0);
        auto row = reinterpret_cast<const std::uint8_t*>(rgba.data() + (std::size_t) y * width);
        raw.insert(raw.end(), row, row + width * 4);
    }

    auto zlib = std::vector<std::uint8_t> {0x78, 0x01};
    for (std::size_t at = 0; at < raw.size(); at += 65535)
    {
        auto length = (std::uint16_t) std::min<std::size_t>(65535, raw.size() - at);
        zlib.push_back(at + length == raw.size() ? 1 : 0);
        zlib.push_back(length & 0xFF);
        zlib.push_back(length >> 8);
        zlib.push_back(~length & 0xFF);
        zlib.push_back((~length >> 8) & 0xFF);
        zlib.insert(zlib.end(), raw.begin() + (std::ptrdiff_t) at, raw.begin() + (std::ptrdiff_t) (at + length));
    }
    auto a = 1u, b = 0u;
    for (auto byte: raw)
    {
        a = (a + byte) % 65521u;
        b = (b + a) % 65521u;
    }
    auto adler = (b << 16u) | a;
    for (auto shift: {24, 16, 8, 0})
        zlib.push_back((adler >> shift) & 0xFF);

    auto out = std::ofstream(path, std::ios::binary);
    auto be32 = [&](std::uint32_t v)
    {
        const std::uint8_t bytes[] = {(std::uint8_t) (v >> 24), (std::uint8_t) (v >> 16), (std::uint8_t) (v >> 8), (std::uint8_t) v};
        out.write((const char*) bytes, 4);
    };
    auto chunk = [&](const char* type, const std::vector<std::uint8_t>& data)
    {
        be32((std::uint32_t) data.size());
        auto body = std::vector<std::uint8_t>(type, type + 4);
        body.insert(body.end(), data.begin(), data.end());
        out.write((const char*) body.data(), (std::streamsize) body.size());
        be32(crc32(body.data(), body.size()));
    };

    const std::uint8_t signature[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    out.write((const char*) signature, 8);
    auto header = std::vector<std::uint8_t>(13, 0);
    for (auto i = 0; i < 4; ++i)
    {
        header[i] = (std::uint8_t) ((unsigned) width >> (24 - 8 * i));
        header[4 + i] = (std::uint8_t) ((unsigned) height >> (24 - 8 * i));
    }
    header[8] = 8; // bit depth
    header[9] = 6; // RGBA
    chunk("IHDR", header);
    chunk("IDAT", zlib);
    chunk("IEND", {});
}

void dumpShaders(const std::string& directory, const eacp::GPU::ShaderGraph& graph, const char* name)
{
    using eacp::GPU::ShaderBackend;
    std::filesystem::create_directories(directory);

    struct Dialect
    {
        ShaderBackend backend;
        const char* extension;
    };
    for (auto dialect: {Dialect {ShaderBackend::Metal, "metal"},
                        Dialect {ShaderBackend::DirectX, "hlsl"},
                        Dialect {ShaderBackend::Vulkan, "glsl"},
                        Dialect {ShaderBackend::WebGPU, "wgsl"}})
    {
        auto start = Clock::now();
        auto source = eacp::GPU::buildShader(graph, dialect.backend).source.source;
        auto took = millisecondsSince(start);
        auto path = std::filesystem::path(directory) / (std::string(name) + "." + dialect.extension);
        std::ofstream(path) << source;
        auto lines = std::count(source.begin(), source.end(), '\n');
        std::printf("  %-6s %8zu bytes %6ld lines  (emitted in %.1f ms) -> %s\n",
                    dialect.extension,
                    source.size(),
                    (long) lines,
                    took,
                    path.string().c_str());
    }
}

// --micro: one-thread microbenchmarks, to tell the GPU's single-lane costs
// apart between backends. params[0] picks the loop, params[1] the iterations:
//   0: dependent loads, idx = buf[idx] (buf holds a chain the host built)
//   1: dependent ALU, x = x * 1664525 + 1013904223
//   2: switch over `cases` cases picked pseudo-randomly, each `work` dependent
//      ALU steps with their own constants: same work per iteration whatever
//      `cases` is, but `cases` times the code.
//   3: the cases of 2 behind a balanced tree of ifs instead of a switch.
//   4: the cases of 2 as a two-level switch, on the high then the low bits.
struct MicroKernel final : ComputeProgram
{
    MicroKernel(int casesToUse, int workToUse)
        : cases(casesToUse)
        , work(workToUse)
    {
        compile();
    }

    void define() override
    {
        auto mode = var(params[0u]).get();
        auto n = var(params[1u]).get();
        auto x = var(unsignedInteger(1u));
        auto i = var(unsignedInteger(0u));

        ifThen(mode == 0u,
               [&]
               {
                   loop(i.get() < n,
                        [&]
                        {
                            x = buf[x.get()];
                            i += 1u;
                        });
               });
        ifThen(mode == 1u,
               [&]
               {
                   loop(i.get() < n,
                        [&]
                        {
                            x = x.get() * 1664525u + 1013904223u;
                            i += 1u;
                        });
               });
        ifThen(mode == 2u,
               [&]
               {
                   loop(i.get() < n,
                        [&]
                        {
                            auto clauses = SwitchCases {};
                            for (auto c = 0; c < cases; ++c)
                                clauses.add(caseOf(c,
                                                   std::function<void()>(
                                                       [&, c]
                                                       {
                                                           for (auto w = 0; w < work; ++w)
                                                           {
                                                               auto k = (unsigned) (c * 7919 + w * 104729 + 1);
                                                               x = (x.get() ^ k) * (k | 1u) + (k >> 3u);
                                                           }
                                                       })));
                            switchOn((i.get() * 2654435761u) >> (32u - (unsigned) caseBits()), clauses);
                            i += 1u;
                        });
               });
        // 3: the same cases as 2, reached by a balanced tree of ifs on the
        // selector's bits instead of a switch.
        ifThen(mode == 3u,
               [&]
               {
                   loop(i.get() < n,
                        [&]
                        {
                            auto sel = var((i.get() * 2654435761u) >> (32u - (unsigned) caseBits())).get();
                            std::function<void(int, int)> tree = [&](int low, int count)
                            {
                                if (count == 1)
                                {
                                    for (auto w = 0; w < work; ++w)
                                    {
                                        auto k = (unsigned) (low * 7919 + w * 104729 + 1);
                                        x = (x.get() ^ k) * (k | 1u) + (k >> 3u);
                                    }
                                    return;
                                }
                                auto half = count / 2;
                                ifThen(sel < (unsigned) (low + half),
                                       [&] { tree(low, half); },
                                       [&] { tree(low + half, count - half); });
                            };
                            tree(0, cases);
                            i += 1u;
                        });
               });
        // 4: the same cases as 2, as a switch on the selector's high bits
        // whose clauses switch on its low bits (16 x 16 for 256 cases).
        ifThen(mode == 4u,
               [&]
               {
                   loop(i.get() < n,
                        [&]
                        {
                            auto lowBits = caseBits() / 2;
                            auto lowCount = 1 << lowBits;
                            auto sel = var((i.get() * 2654435761u) >> (32u - (unsigned) caseBits())).get();
                            auto outer = SwitchCases {};
                            for (auto hi = 0; hi * lowCount < cases; ++hi)
                                outer.add(caseOf(hi,
                                                 std::function<void()>(
                                                     [&, hi]
                                                     {
                                                         auto inner = SwitchCases {};
                                                         for (auto lo = 0; lo < lowCount && hi * lowCount + lo < cases; ++lo)
                                                             inner.add(caseOf(lo,
                                                                              std::function<void()>(
                                                                                  [&, c = hi * lowCount + lo]
                                                                                  {
                                                                                      for (auto w = 0; w < work; ++w)
                                                                                      {
                                                                                          auto k = (unsigned) (c * 7919 + w * 104729 + 1);
                                                                                          x = (x.get() ^ k) * (k | 1u) + (k >> 3u);
                                                                                      }
                                                                                  })));
                                                         switchOn(sel & (unsigned) (lowCount - 1), inner);
                                                     })));
                            switchOn(sel >> (unsigned) lowBits, outer);
                            i += 1u;
                        });
               });

        write(out, unsignedInteger(0u), x.get());
    }

    int caseBits() const
    {
        auto bits = 0;
        while ((1 << bits) < cases)
            ++bits;
        return std::max(bits, 1);
    }

    int cases;
    int work;
    Uniform<UIntInputBuffer> params;
    Uniform<UIntOutputBuffer> buf;
    Uniform<UIntOutputBuffer> out;
    EACP_SHADER(params, buf, out)
};

int runMicro()
{
    auto& device = eacp::GPU::Device::shared();
    using eacp::GPU::BufferUsage;

    // A random cycle over 4M words (16 MB, past the caches) and one over 64
    // words (one cache's worth).
    auto chain = [](std::size_t words)
    {
        auto order = std::vector<std::uint32_t>(words);
        for (auto k = std::size_t(0); k < words; ++k)
            order[k] = (std::uint32_t) k;
        auto seed = std::uint32_t(12345);
        for (auto k = words - 1; k > 0; --k)
        {
            seed = seed * 1664525u + 1013904223u;
            std::swap(order[k], order[seed % (k + 1)]);
        }
        auto next = std::vector<std::uint32_t>(words);
        for (auto k = std::size_t(0); k < words; ++k)
            next[order[k]] = order[(k + 1) % words];
        return next;
    };

    struct Case
    {
        const char* name;
        int cases;
        int work;
        unsigned mode;
        std::size_t chainWords;
    };
    const Case table[] = {
        {"load chain, 64 words (cached)", 1, 1, 0, 64},
        {"load chain, 16 MB (memory)", 1, 1, 0, 4u << 20},
        {"ALU chain (mad)", 1, 1, 1, 64},
        {"switch 4 cases x 64 ops", 4, 64, 2, 64},
        {"switch 256 cases x 64 ops", 256, 64, 2, 64},
        {"switch 256 cases x 1 op", 256, 1, 2, 64},
        {"switch 4 cases x 1 op", 4, 1, 2, 64},
        {"if-tree 256 cases x 64 ops", 256, 64, 3, 64},
        {"if-tree 256 cases x 1 op", 256, 1, 3, 64},
        {"if-tree 4 cases x 64 ops", 4, 64, 3, 64},
        {"2-level switch 256 x 64 ops", 256, 64, 4, 64},
        {"2-level switch 256 x 1 op", 256, 1, 4, 64},
    };

    auto outInit = std::vector<std::uint32_t>(4, 0);
    auto out = device.makeBuffer(outInit.data(), 16, BufferUsage::Storage);

    for (const auto& row: table)
    {
        auto kernel = MicroKernel {row.cases, row.work};
        auto words = chain(row.chainWords);
        auto buf = device.makeBuffer(words.data(), (std::int64_t) (words.size() * 4), BufferUsage::Storage);
        std::uint32_t params[4] = {row.mode, 0, 0, 0};
        auto input = device.makeBuffer(params, sizeof(params), BufferUsage::Storage);
        kernel.params = input;
        kernel.buf = buf;
        kernel.out = out;
        kernel.prepare();
        if (!kernel.isValid())
        {
            std::printf("%-32s did not build\n", row.name);
            continue;
        }

        auto timeRun = [&](unsigned iterations)
        {
            params[1] = iterations;
            input.update(params, sizeof(params));
            auto best = 1e30;
            for (auto r = 0; r < 3; ++r)
            {
                auto start = Clock::now();
                auto commands = device.makeCommandBuffer();
                {
                    auto pass = commands.beginCompute();
                    pass.dispatch(kernel, 1);
                }
                commands.commit();
                std::uint32_t result = 0;
                out.read(&result, 4, 0);
                best = std::min(best, millisecondsSince(start));
            }
            return best;
        };

        auto small = 20000u;
        auto large = 220000u;
        auto a = timeRun(small);
        auto b = timeRun(large);
        std::printf("%-32s %8.1f ns/iteration  (%u: %.2f ms, %u: %.2f ms)\n",
                    row.name,
                    (b - a) * 1e6 / (double) (large - small),
                    small,
                    a,
                    large,
                    b);
    }

    return 0;
}

// --generated: the wgsl2edsl translation of the whole pc_cpu.wgsl `main`
// (interpreter + run_fast_burst), driven exactly as native/Spike/web/interp.html
// drives the WGSL: the kernel resets itself on the first packet, then runs
// packets of `samples` at `cps`; instruction and cycle counters are read from
// PcState words 16..19.
int runGenerated(const Options& options)
{
    namespace Gen = PcShader::Generated::PcCpu;
    auto& device = eacp::GPU::Device::shared();
    using eacp::GPU::BufferUsage;

    auto recordStart = Clock::now();
    auto cpu = Gen::PcCpu {Gen::PcCpu::Entry::Main};
    std::printf("Generated PcCpu: recorded + emitted in %.1f ms, native source %zu bytes, "
                "switches over %u case values as if-trees (WGSL2EDSL_SWITCH_TREE)\n",
                millisecondsSince(recordStart),
                cpu.source().source.size(),
                PcShader::Wgsl::switchTreeMinimum());

    if (!options.dumpShaders.empty())
        dumpShaders(options.dumpShaders, cpu.graph(), "pc_cpu_generated");
    if (options.dumpOnly)
        return 0;

    auto zeros = [](std::size_t bytes) { return std::vector<std::uint8_t>(bytes, 0); };
    auto stateInit = zeros(16384);
    auto memInit = zeros(3 * 1024 * 1024 + 4 * 1024 * 1024 + 16384);
    auto bios = readFile(options.root / "bios" / "bios.bin");
    std::memcpy(memInit.data() + biosAddress, bios.data(), std::min<std::size_t>(bios.size(), 65536));
    auto diskInit = zeros(19 * 1024 * 1024);
    auto floppy = options.spin ? spinFloppy(options.spinOp) : readFile(options.floppy);
    std::memcpy(diskInit.data(), floppy.data(), std::min(floppy.size(), diskInit.size()));
    auto vramInit = zeros(256 * 1024);
    auto audioInit = zeros(4096 * 4);
    auto smallInit = zeros(64);

    auto make = [&](std::vector<std::uint8_t>& bytes, std::size_t size)
    { return device.makeBuffer(bytes.data(), (std::int64_t) size, BufferUsage::Storage); };
    auto st = make(stateInit, stateInit.size());
    auto mem = make(memInit, memInit.size());
    auto vram = make(vramInit, vramInit.size());
    auto disk = make(diskInit, diskInit.size());
    auto audio = make(audioInit, audioInit.size());
    auto indCf = make(smallInit, 44);
    auto indFast = make(smallInit, 16);
    auto indCold = make(smallInit, 16);
    std::uint32_t in[64] = {};
    auto input = device.makeBuffer(in, sizeof(in), BufferUsage::Storage);

    cpu.st = st;
    cpu.mem = mem;
    cpu.vga_vram = vram;
    cpu.disk = disk;
    cpu.audio_out = audio;
    cpu.inp = input;
    cpu.ind_cf = indCf;
    cpu.ind_fast = indFast;
    cpu.ind_cold = indCold;

    auto prepareStart = Clock::now();
    cpu.prepare();
    std::printf("Generated PcCpu: pipeline built in %.1f ms\n", millisecondsSince(prepareStart));
    if (!cpu.isValid())
    {
        std::printf("pc-spike: the generated kernel did not build\n");
        return 1;
    }

    auto now = std::time(nullptr);
    auto* local = std::localtime(&now);
    if (options.trace)
    {
        // A fixed clock, 2025-01-01 12:00:00 (a Wednesday), as the goldens use.
        static auto fixed = std::tm {};
        fixed.tm_year = 125;
        fixed.tm_mon = 0;
        fixed.tm_mday = 1;
        fixed.tm_wday = 3;
        fixed.tm_hour = 12;
        local = &fixed;
    }
    auto counters = std::array<std::uint32_t, 20> {};
    auto busyInstructions = std::uint64_t(0);
    auto busyMs = 0.0;
    auto times = std::vector<double>();
    auto lastInst = std::uint64_t(0);

    for (auto p = 0; p < options.packets; ++p)
    {
        std::fill(std::begin(in), std::end(in), 0u);
        in[36] = 32768;
        in[37] = 32768;
        in[40] = (unsigned) local->tm_year + 1900;
        in[41] = (unsigned) local->tm_mon + 1;
        in[42] = (unsigned) local->tm_mday;
        in[43] = options.cyclesPerSample;
        in[44] = options.samples;
        in[46] = (unsigned) local->tm_wday;
        in[47] = 1;
        in[48] = p == 0 ? 1u : 0u; // reset on the first packet
        in[50] = (unsigned) floppy.size();
        in[52] = (unsigned) local->tm_hour;
        in[53] = (unsigned) local->tm_min;
        in[54] = (unsigned) local->tm_sec;
        in[55] = 5;
        input.update(in, sizeof(in));

        auto start = Clock::now();
        auto commands = device.makeCommandBuffer();
        {
            auto pass = commands.beginCompute();
            pass.dispatch(cpu, 1);
        }
        commands.commit();
        st.read(counters.data(), sizeof(counters), 0);
        auto ms = millisecondsSince(start);

        if (options.trace)
        {
            // PcState words 0..19 after the packet, as hex.
            std::printf("%d", p);
            for (auto word: counters)
                std::printf(" %x", word);
            std::printf("\n");
            std::fprintf(stderr, "packet %d: %.2f ms\n", p, ms);
        }

        auto inst = ((std::uint64_t) counters[19] << 32u) | counters[18];
        if (p >= 10)
        {
            busyInstructions += inst - lastInst;
            busyMs += ms;
            times.push_back(ms);
        }
        lastInst = inst;
    }

    std::sort(times.begin(), times.end());
    std::printf("Generated PcCpu: %llu instructions total, CS:IP %04X:%04X\n",
                (unsigned long long) lastInst,
                counters[9] & 0xFFFFu,
                counters[12] & 0xFFFFu);
    if (!times.empty())
        std::printf("Busy packets: %llu instructions in %.1f ms = %.2f MIPS (packet p50 %.2f ms)\n",
                    (unsigned long long) busyInstructions,
                    busyMs,
                    (double) busyInstructions / busyMs / 1000.0,
                    times[times.size() / 2]);

    auto state = std::vector<std::uint32_t>(16384 / 4);
    st.read(state.data(), 16384);
    auto screenWords = std::vector<std::uint32_t>(256 * 1024 / 4);
    vram.read(screenWords.data(), 256 * 1024);
    std::printf("%s", screenText(screenWords, state).c_str());
    return 0;
}

int run()
{
    auto options = parse(argCount, argValues);

#if defined(_WIN32)
    // FXC takes many minutes on these kernels; DXC (fetched into eacp's
    // per-user cache) builds them in seconds.
    if (options.dxc)
    {
        eacp::GPU::Dxc::enableFromOnlineResource();
        auto status = eacp::GPU::Dxc::load();
        std::printf("DXC: %s %s %s\n",
                    std::string(eacp::GPU::Dxc::stateName(status.state)).c_str(),
                    status.version.c_str(),
                    status.error.c_str());
    }
#endif

    auto& device = eacp::GPU::Device::shared();

    // --generated --dump-shaders DIR --dump-only: every generated compute
    // entry the app runs, in each backend's language.
    if (options.generated && options.dumpOnly && !options.dumpShaders.empty())
    {
        namespace Gen = PcShader::Generated;
        using Cpu = Gen::PcCpu::PcCpu;
        dumpShaders(options.dumpShaders, Cpu {Cpu::Entry::ColdInit}.graph(), "cold_init");
        dumpShaders(options.dumpShaders, Cpu {Cpu::Entry::ColdStep}.graph(), "cold_step");
        dumpShaders(options.dumpShaders, Cpu {Cpu::Entry::ColdFinish}.graph(), "cold_finish");
        dumpShaders(options.dumpShaders,
                    Gen::UopCompile::UopCompile {Gen::UopCompile::UopCompile::Entry::CompilePage}.graph(),
                    "compile_page");
        dumpShaders(options.dumpShaders,
                    Gen::FastExec::FastExec {Gen::FastExec::FastExec::Entry::FastMain}.graph(),
                    "fast_main");
        return 0;
    }

    if (options.micro)
        return runMicro();

    if (options.generated)
        return runGenerated(options);

    if (!device.isValid())
    {
        std::printf("pc-spike: no GPU device\n");
        return 1;
    }

    // --- Record and compile the kernels, timed ---
    auto recordStart = Clock::now();
    auto cpu = PcCpuKernel {options.hotStorage};
    auto recordMs = millisecondsSince(recordStart);
    auto text = TextModeKernel {};

    std::printf("PcCpuKernel: recorded + emitted in %.1f ms, native source %zu bytes\n",
                recordMs,
                cpu.source().source.size());

    if (!options.dumpShaders.empty())
    {
        std::printf("Generated sources:\n");
        dumpShaders(options.dumpShaders, cpu.graph(), "pc_cpu");
        dumpShaders(options.dumpShaders, text.graph(), "text_mode");
    }

    if (options.dumpOnly)
        return 0;

    // --- Buffers ---
    auto floppy = std::vector<std::uint8_t>();
    if (options.spin)
        floppy = spinFloppy(options.spinOp);
    else if (!options.floppy.empty())
        floppy = readFile(options.floppy);
    floppy.resize((floppy.size() + 3) & ~std::size_t(3));

    auto bios = readFile(options.root / "bios" / "bios.bin");
    if (bios.size() != (std::size_t) biosRomBytes)
    {
        std::printf("pc-spike: expected a 64 KB bios/bios.bin under %s\n", options.root.string().c_str());
        return 1;
    }

    auto memory = std::vector<std::uint8_t>((std::size_t) memBytes, 0);
    std::memcpy(memory.data() + biosAddress, bios.data(), bios.size());
    auto initialState = resetState(resetConfigNow((unsigned) floppy.size()));

    auto stateBuffer = device.makeBuffer(initialState.data(), stateBytes, eacp::GPU::BufferUsage::Storage);
    auto memBuffer = device.makeBuffer(memory.data(), memBytes, eacp::GPU::BufferUsage::Storage);
    auto zeroVram = std::vector<std::uint8_t>((std::size_t) vramBytes, 0);
    auto vramBuffer = device.makeBuffer(zeroVram.data(), vramBytes, eacp::GPU::BufferUsage::Storage);
    if (floppy.empty())
        floppy.resize(4, 0);
    auto diskBuffer = device.makeBuffer(floppy.data(), (std::int64_t) floppy.size(), eacp::GPU::BufferUsage::Storage);
    std::uint32_t inputWords[In::words] = {};
    auto inputBuffer = device.makeBuffer(inputWords, sizeof(inputWords), eacp::GPU::BufferUsage::Storage);
    auto pixelBuffer = device.makeBuffer((std::int64_t) textWidth * textHeight * 4);

    cpu.st = stateBuffer;
    cpu.mem = memBuffer;
    cpu.vram = vramBuffer;
    cpu.disk = diskBuffer;
    cpu.input = inputBuffer;

    auto prepareStart = Clock::now();
    cpu.prepare();
    auto prepareMs = millisecondsSince(prepareStart);
    std::printf("PcCpuKernel: pipeline built in %.1f ms (%s)\n",
                prepareMs,
                cpu.isPrecompiled() ? "precompiled" : "compiled from source at run time");

    if (!cpu.isValid())
    {
        std::printf("pc-spike: the CPU kernel did not build\n");
        return 1;
    }

    text.st = stateBuffer;
    text.vram = vramBuffer;
    text.pixels = pixelBuffer;
    text.prepare();

    // --- Packets ---
    auto runPacket = [&](unsigned samples, unsigned cps, std::uint32_t* report)
    {
        inputWords[In::dispatchSamples] = samples;
        inputWords[In::cyclesPerSample] = cps;
        inputBuffer.update(inputWords, sizeof(inputWords));

        auto commands = device.makeCommandBuffer();
        {
            auto pass = commands.beginCompute();
            pass.dispatch(cpu, 1);
        }
        commands.commit();
        stateBuffer.read(report, St::reportWords * 4, St::report * 4);
    };

    auto report = std::array<std::uint32_t, St::reportWords> {};
    auto instructions = [&] { return ((std::uint64_t) report[1] << 32u) | report[0]; };

    std::printf("\nRunning %d packets of %u samples at %u cycles/sample (%.1f MHz emulated)\n",
                options.packets,
                options.samples,
                options.cyclesPerSample,
                options.cyclesPerSample * 48000.0 / 1e6);

    auto times = std::vector<double>();
    auto busyInstructions = std::uint64_t(0);
    auto busyMs = 0.0;
    auto runStart = Clock::now();

    for (auto packet = 0; packet < options.packets; ++packet)
    {
        auto before = instructions();
        auto start = Clock::now();
        runPacket(options.samples, options.cyclesPerSample, report.data());
        auto took = millisecondsSince(start);
        times.push_back(took);

        auto ran = instructions() - before;
        // A packet that ran at least half its cycle budget counts as busy.
        if (ran * 4 >= (std::uint64_t) options.samples * options.cyclesPerSample / 2)
        {
            busyInstructions += ran;
            busyMs += took;
        }

        if (packet < 5 || (packet + 1) % 50 == 0)
            std::printf("  packet %4d: %8.2f ms, %10llu instructions total, CS:IP %04X:%04X%s\n",
                        packet,
                        took,
                        (unsigned long long) instructions(),
                        report[4] >> 16u,
                        report[4] & 0xFFFFu,
                        report[3] ? " (HLT)" : "");
    }

    auto totalMs = millisecondsSince(runStart);
    std::sort(times.begin(), times.end());
    auto percentile = [&](double p) { return times[(std::size_t) (p * (double) (times.size() - 1))]; };

    std::printf("\nTotal: %llu instructions in %.1f ms = %.2f MIPS overall\n",
                (unsigned long long) instructions(),
                totalMs,
                (double) instructions() / totalMs / 1000.0);
    if (busyMs > 0.0)
        std::printf("Busy packets: %llu instructions in %.1f ms = %.2f MIPS\n",
                    (unsigned long long) busyInstructions,
                    busyMs,
                    (double) busyInstructions / busyMs / 1000.0);
    std::printf("Packet wall time (dispatch + commit + 20-byte readback): p50 %.2f ms, p90 %.2f ms, max %.2f ms\n",
                percentile(0.5),
                percentile(0.9),
                times.back());

    // --- Screen ---
    auto state = std::vector<std::uint32_t>((std::size_t) (stateBytes / 4));
    stateBuffer.read(state.data(), stateBytes);
    auto vram = std::vector<std::uint32_t>((std::size_t) (vramBytes / 4));
    vramBuffer.read(vram.data(), vramBytes);

    std::printf("\n+--------------------------------------------------------------------------------+\n");
    auto screen = screenText(vram, state);
    auto at = std::size_t(0);
    while (at < screen.size())
    {
        auto end = screen.find('\n', at);
        std::printf("|%-80s|\n", screen.substr(at, end - at).c_str());
        at = end + 1;
    }
    std::printf("+--------------------------------------------------------------------------------+\n");

    if (state[St::dbgHead] != 0)
    {
        std::printf("Port E9 debug output: ");
        for (auto i = 0u; i < std::min(state[St::dbgHead], 256u); ++i)
            std::putchar((int) state[St::dbgBuf + i]);
        std::printf("\n");
    }

    if (!options.png.empty())
    {
        auto commands = device.makeCommandBuffer();
        {
            auto pass = commands.beginCompute();
            pass.dispatch(text, textWidth, textHeight);
        }
        commands.commit();
        auto pixels = std::vector<std::uint32_t>((std::size_t) textWidth * textHeight);
        pixelBuffer.read(pixels.data(), (std::int64_t) pixels.size() * 4);
        writePng(options.png, pixels, textWidth, textHeight);
        std::printf("Wrote %s\n", options.png.c_str());
    }

    // --- Fixed cost of a packet: one sample at the minimum clock ---
    if (options.overheadPackets > 0)
    {
        auto overhead = std::vector<double>();
        for (auto i = 0; i < options.overheadPackets; ++i)
        {
            auto start = Clock::now();
            runPacket(1, 20, report.data());
            overhead.push_back(millisecondsSince(start));
        }
        std::sort(overhead.begin(), overhead.end());
        std::printf("Empty-packet overhead (1 sample, write input + dispatch + commit + readback): "
                    "p50 %.3f ms, p90 %.3f ms, min %.3f ms\n",
                    overhead[overhead.size() / 2],
                    overhead[overhead.size() * 9 / 10],
                    overhead.front());
    }

    return 0;
}
} // namespace

int main(int argc, char* argv[])
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    argCount = argc;
    argValues = argv;
    return eacp::Apps::runConsole(argc, argv, run);
}
