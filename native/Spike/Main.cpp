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
//            [--overhead N] [--private-hot]

#include <PcCpuKernel.h>
#include <TextModeKernel.h>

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
    std::string png;
    std::string dumpShaders;
    int overheadPackets = 200;
    bool privateHot = false;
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
        else if (arg == "--png")
            options.png = next();
        else if (arg == "--dump-shaders")
            options.dumpShaders = next();
        else if (arg == "--private-hot")
            options.privateHot = true;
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

unsigned bcd(unsigned value)
{
    return ((value / 10u) << 4u) | (value % 10u);
}

// pc_reset and ingest_host_input's disk and clock fields, on the host: the
// spike starts from a reset machine rather than porting the reset kernel.
std::vector<std::uint32_t> resetState(unsigned floppyBytes)
{
    auto st = std::vector<std::uint32_t>((std::size_t) (stateBytes / 4), 0u);

    st[St::sregs + 1] = 0xF000u;
    st[St::ip] = 0xFFF0u;
    st[St::flags] = FLAGS_FIXED_ON;

    st[St::picVecBase] = 0x08u;
    st[St::pic2Imr] = 0xFFu;
    st[St::pic2VecBase] = 0x70u;

    for (auto c = 0u; c < 3u; ++c)
    {
        st[St::pitReload + c] = 65536u;
        st[St::pitCount + c] = 65536u;
        st[St::pitMode + c] = 3u;
        st[St::pitAccess + c] = 3u;
        st[St::pitOut + c] = 1u;
    }
    st[St::pit2Period] = 65536u;
    st[St::port64Status] = 0x14u;
    st[St::uartLsr] = 0x60u;

    st[St::floppySectors] = floppyBytes / 512u;
    st[St::floppyHeads] = 2u;
    st[St::floppyCyls] = st[St::floppySectors] == 720u ? 40u : 80u;
    switch (st[St::floppySectors])
    {
        case 720u:
        case 1440u:
            st[St::floppySpt] = 9u;
            break;
        case 2400u:
            st[St::floppySpt] = 15u;
            break;
        case 5760u:
            st[St::floppySpt] = 36u;
            break;
        default:
            st[St::floppySpt] = 18u;
    }
    st[St::bootDrive] = 0u;

    auto now = std::time(nullptr);
    auto local = *std::localtime(&now);
    auto year = (unsigned) local.tm_year + 1900u;
    st[St::rtcYmd] = (bcd(year / 100u) << 24u) | (bcd(year % 100u) << 16u)
                     | (bcd((unsigned) local.tm_mon + 1u) << 8u)
                     | bcd((unsigned) local.tm_mday);
    st[St::rtcHms] = (bcd((unsigned) local.tm_hour) << 16u)
                     | (bcd((unsigned) local.tm_min) << 8u) | bcd((unsigned) local.tm_sec);
    st[St::rtcDow] = (unsigned) local.tm_wday + 1u;

    st[St::vgaMiscOut] = 0x67u;
    st[St::vgaSr + 0] = 0x03u;
    st[St::vgaSr + 2] = 0x03u;
    st[St::vgaSr + 4] = 0x02u;
    st[St::vgaGc + 5] = 0x10u;
    st[St::vgaGc + 6] = 0x0Eu;
    st[St::vgaGc + 8] = 0xFFu;
    st[St::vgaCr + 0x01] = 79u;
    st[St::vgaCr + 0x07] = 0x1Fu;
    st[St::vgaCr + 0x09] = 0x4Fu;
    st[St::vgaCr + 0x0A] = 0x0Du;
    st[St::vgaCr + 0x0B] = 0x0Eu;
    st[St::vgaCr + 0x12] = 0x8Fu;
    st[St::vgaCr + 0x13] = 40u;
    st[St::vgaCr + 0x17] = 0xA3u;
    st[St::vgaCr + 0x18] = 0xFFu;
    for (auto i = 0u; i < 16u; ++i)
        st[St::vgaAc + i] = i;
    st[St::vgaAc + 0x10] = 0x0Cu;
    st[St::vgaAc + 0x12] = 0x0Fu;
    st[St::vgaDacMask] = 0xFFu;
    st[St::vgaCgaMode] = 0x29u;
    st[St::vgaCgaColor] = 0x30u;
    st[St::vgaStatus1] = 750u;

    return st;
}

// A boot sector that never stops: ADD/XOR/INC/MOV [mem]/DEC/JNZ/JMP, for a
// steady-state instruction rate on a mix of register, memory and branch work.
std::vector<std::uint8_t> spinFloppy()
{
    auto image = std::vector<std::uint8_t>(1474560, 0);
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

int run()
{
    auto options = parse(argCount, argValues);
    auto& device = eacp::GPU::Device::shared();

    if (!device.isValid())
    {
        std::printf("pc-spike: no GPU device\n");
        return 1;
    }

    // --- Record and compile the kernels, timed ---
    auto recordStart = Clock::now();
    auto cpu = PcCpuKernel {options.privateHot ? HotStorage::Private : HotStorage::Workgroup};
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

    // --- Buffers ---
    auto floppy = std::vector<std::uint8_t>();
    if (options.spin)
        floppy = spinFloppy();
    else if (!options.floppy.empty())
        floppy = readFile(options.floppy);
    floppy.resize((floppy.size() + 3) & ~std::size_t(3));

    auto bios = readFile(options.root / "bios" / "bios.bin");
    if (bios.size() != (std::size_t) biosBytes)
    {
        std::printf("pc-spike: expected a 64 KB bios/bios.bin under %s\n", options.root.string().c_str());
        return 1;
    }

    auto memory = std::vector<std::uint8_t>((std::size_t) memBytes, 0);
    std::memcpy(memory.data() + biosAddress, bios.data(), bios.size());
    auto initialState = resetState((unsigned) floppy.size());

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
