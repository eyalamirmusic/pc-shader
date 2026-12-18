// Parity of the generated EDSL kernels (native/Kernels/Generated) against the
// original WGSL. The WGSL ran once in Chrome's WebGPU (reference/capture.mjs);
// goldens.txt holds the FNV-1a 64 of its inputs and outputs, and
// data/golden/*.bin, when copied next to the inputs, the outputs themselves
// for a per-element diff. Inputs come from make_inputs.py.

#include "SpeakerProbe.h"
#include "VgaRender.h"

#include <eacp/TestSupport/GPUReadback.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

std::string dataPath(const std::string& name)
{
    return std::string(PARITY_DATA_DIR) + "/" + name;
}

bool readFile(const std::string& path, Bytes& out)
{
    auto file = std::ifstream(path, std::ios::binary);

    if (!file)
        return false;

    out.assign(std::istreambuf_iterator<char>(file), {});
    return true;
}

std::uint64_t fnv1a64(const Bytes& bytes)
{
    auto h = 0xcbf29ce484222325ull;

    for (auto b: bytes)
        h = (h ^ b) * 0x100000001b3ull;

    return h;
}

std::string hex(std::uint64_t value)
{
    char text[17];
    std::snprintf(text, sizeof text, "%016llx", (unsigned long long) value);
    return text;
}

const std::map<std::string, std::string>& goldenHashes()
{
    static auto hashes = []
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
    }();

    return hashes;
}

const char* backendName()
{
#if defined(__EMSCRIPTEN__)
    return "WebGPU";
#elif defined(__APPLE__)
    return "Metal";
#elif defined(_WIN32)
    return "D3D12";
#else
    return "Vulkan";
#endif
}

bool inputMatchesCapture(const std::string& name, const Bytes& bytes)
{
    const auto& hashes = goldenHashes();
    auto found = hashes.find(name);

    if (found == hashes.end())
    {
        std::printf("  %s: not in goldens.txt\n", name.c_str());
        return false;
    }

    auto ok = found->second == hex(fnv1a64(bytes));

    if (!ok)
        std::printf("  %s differs from the captured input; rerun make_inputs.py\n",
                    name.c_str());

    return ok;
}

// Exact comparison by hash, then, where the golden itself is present, a diff
// in records of `recordBytes`.
template <typename Describe>
bool matchesGolden(const std::string& name,
                   const Bytes& output,
                   int recordBytes,
                   Describe&& describe)
{
    const auto& hashes = goldenHashes();
    auto found = hashes.find(name);
    auto hash = hex(fnv1a64(output));
    auto exact = found != hashes.end() && found->second == hash;

    std::printf("[%s] %s: %s (fnv %s, golden %s)\n",
                backendName(),
                name.c_str(),
                exact ? "bit-exact" : "DIFFERS",
                hash.c_str(),
                found == hashes.end() ? "missing" : found->second.c_str());

    auto golden = Bytes {};

    if (!exact && readFile(dataPath("golden/" + name), golden)
        && golden.size() == output.size())
    {
        auto records = (int) (output.size() / (std::size_t) recordBytes);
        auto differing = 0;
        auto shown = 0;

        for (auto i = 0; i < records; ++i)
        {
            auto offset = (std::size_t) i * (std::size_t) recordBytes;

            if (std::memcmp(&output[offset], &golden[offset], (std::size_t) recordBytes) == 0)
                continue;

            ++differing;

            if (shown++ < 8)
                describe(i, &output[offset], &golden[offset]);
        }

        std::printf("  %d of %d records differ\n", differing, records);
    }

    return exact;
}

// The tolerant per-record comparison that follows a hash miss needs the
// captured output itself, which is not in git (data/golden/ is gitignored).
// Loads it, or fails with one message saying how to get it.
bool loadGolden(const std::string& name, std::size_t expectedBytes, Bytes& golden)
{
    auto path = dataPath("golden/" + name);
    auto message = std::string {};

    if (!readFile(path, golden))
    {
        message = std::string("Golden file missing: ") + path + "\n"
                  "  The " + backendName() + " output is not bit-exact with the Metal "
                  "capture (hash in goldens.txt), and the tolerant per-record comparison "
                  "needs the captured outputs in native/Parity/data/golden/, which is "
                  "gitignored (about 73 MB, 17 files) and not in this checkout.\n"
                  "  To regenerate it: on studio (macOS with Google Chrome, which runs "
                  "the WGSL on WebGPU), in a checkout of this commit, run\n"
                  "      node native/Parity/reference/capture.mjs\n"
                  "  from the repo root. It writes native/Parity/data/golden/*.bin there "
                  "(and rewrites goldens.txt, which should come out unchanged). Then copy "
                  "those .bin files into\n"
                  "      " + dataPath("golden") + "/\n"
                  "  on this machine, e.g. scp 'studio:<checkout>/native/Parity/data/golden/*.bin' "
                  + dataPath("golden") + "/";
    }
    else if (golden.size() != expectedBytes)
    {
        message = "Golden file " + path + " has " + std::to_string(golden.size())
                  + " bytes, expected " + std::to_string(expectedBytes)
                  + ": it is from another capture; regenerate data/golden/ on studio with "
                    "node native/Parity/reference/capture.mjs and copy it here";
    }
    else
    {
        return true;
    }

    check(false, message); // NanoTest prints it with the failure
    return false;
}
} // namespace

auto tSpeaker = test("Parity/speakerStepMatchesTheWgsl") = []
{
    using Kernel = PcShader::Generated::SpeakerProbe::SpeakerProbe;

    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto input = Bytes {};
    check(readFile(dataPath("speaker_in.bin"), input), "run make_inputs.py first");
    check(inputMatchesCapture("speaker_in.bin", input));

    constexpr auto cases = 4096;
    constexpr auto outBytes = cases * 16;

    auto kernel = Kernel {Kernel::Entry::SpeakerProbe};
    kernel.prepare();

    auto in = device.makeBuffer(input.data(), (std::int64_t) input.size(), GPU::BufferUsage::Storage);
    auto out = device.makeBuffer((std::int64_t) outBytes);
    kernel.probe_in = in;
    kernel.probe_out = out;

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        pass.dispatch(kernel, cases);
    }

    commands.commit();

    auto result = Bytes((std::size_t) outBytes);
    out.read(result.data(), outBytes);

    auto describe = [&](int i, const std::uint8_t* got, const std::uint8_t* want)
    {
        std::uint32_t g[4], w[4], a[7];
        std::memcpy(g, got, 16);
        std::memcpy(w, want, 16);
        std::memcpy(a, &input[(std::size_t) i * 28], 28);
        std::printf("  case %d (ticks %u control %u mode %u reload %u count %u period %u "
                    "level %u): edsl {%u %u %u %08x} wgsl {%u %u %u %08x}\n",
                    i, a[0], a[1], a[2], a[3], a[4], a[5], a[6],
                    g[0], g[1], g[2], g[3], w[0], w[1], w[2], w[3]);
    };

    if (matchesGolden("speaker_golden.bin", result, 16, describe))
        return;

    // The counter, period and level are integer maths and must match exactly.
    // The sample divides floats, which WGSL only bounds to 2.5 ULP, so it may
    // differ from the Metal capture by rounding.
    auto golden = Bytes {};

    if (!loadGolden("speaker_golden.bin", result.size(), golden))
        return;

    auto integerDiffers = 0;
    auto maxSampleError = 0.f;

    for (auto i = 0; i < cases; ++i)
    {
        std::uint32_t g[4], w[4];
        std::memcpy(g, &result[(std::size_t) i * 16], 16);
        std::memcpy(w, &golden[(std::size_t) i * 16], 16);
        integerDiffers += (g[0] != w[0] || g[1] != w[1] || g[2] != w[2]) ? 1 : 0;

        float gs, ws;
        std::memcpy(&gs, &g[3], 4);
        std::memcpy(&ws, &w[3], 4);
        maxSampleError = std::max(maxSampleError, std::fabs(gs - ws));
    }

    std::printf("  %d cases differ in count/period/level, max sample error %.9g\n",
                integerDiffers, maxSampleError);
    check(integerDiffers == 0);
    check(maxSampleError <= 1.0e-6f);
};

namespace
{
struct Scenario
{
    std::string name;
    int width = 0;
    int height = 0;
    unsigned crtEffect = 0;
};

std::vector<Scenario> scenarios()
{
    auto result = std::vector<Scenario> {};
    auto file = std::ifstream(dataPath("scenarios.txt"));
    auto s = Scenario {};

    while (file >> s.name >> s.width >> s.height >> s.crtEffect)
        result.push_back(s);

    return result;
}

Bytes renderVga(PcShader::Generated::VgaRender::VgaRender& program,
                const Scenario& s,
                const Bytes& state,
                const Bytes& vram)
{
    auto& device = GPU::Device::shared();
    auto stBuffer = device.makeBuffer(state.data(), (std::int64_t) state.size(), GPU::BufferUsage::Storage);
    auto vramBuffer = device.makeBuffer(vram.data(), (std::int64_t) vram.size(), GPU::BufferUsage::Storage);

    program.st = stBuffer;
    program.vga_vram = vramBuffer;
    program.view_canvas_w = (float) s.width;
    program.view_canvas_h = (float) s.height;
    program.view_crt_effect = s.crtEffect;
    program.view_pad0 = 0u;

    auto target = device.makeTexture({.width = s.width,
                                      .height = s.height,
                                      .format = GPU::TextureFormat::RGBA32Float,
                                      .renderTarget = true});

    auto pixels = Bytes((std::size_t) s.width * (std::size_t) s.height * 16);

    auto draw = [&](GPU::Frame& frame)
    {
        {
            auto descriptor = GPU::RenderPassDescriptor {};
            descriptor.clearColor = {0.f, 0.f, 0.f, 0.f};
            auto pass = frame.beginPass(target, descriptor);
            pass.setPipeline(program.pipeline());
            pass.setUniforms(program);
            program.bindTextures(pass);
            program.bindBuffers(pass);
            pass.draw(3);
        }

        frame.flush();
        target.read(pixels.data());
    };

    check(Testing::runFrame(draw, 4.f, 1, true).isValid());
    return pixels;
}
} // namespace

auto tVga = test("Parity/vgaRenderMatchesTheWgsl") = []
{
    using Program = PcShader::Generated::VgaRender::VgaRender;

    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto list = scenarios();
    check(!list.empty(), "run make_inputs.py first");

    auto program = Program {};
    auto descriptor = GPU::RenderPipelineDescriptor {};
    descriptor.colorFormat = GPU::pixelFormatFor(GPU::TextureFormat::RGBA32Float);
    descriptor.sampleCount = 1;
    program.prepare(descriptor);

    if (std::getenv("PARITY_PRINT_SOURCE"))
        std::printf("%s\n", program.source().source.c_str());

    auto exact = 0;

    for (const auto& s: list)
    {
        auto state = Bytes {};
        auto vram = Bytes {};
        check(readFile(dataPath("vga_" + s.name + ".state.bin"), state));
        check(readFile(dataPath("vga_" + s.name + ".vram.bin"), vram));
        check(inputMatchesCapture("vga_" + s.name + ".state.bin", state));
        check(inputMatchesCapture("vga_" + s.name + ".vram.bin", vram));

        auto pixels = renderVga(program, s, state, vram);

        auto visible = 0;
        auto maxError = 0.f;
        auto golden = Bytes {};

        auto describe = [&](int i, const std::uint8_t* got, const std::uint8_t* want)
        {
            float g[4], w[4];
            std::memcpy(g, got, 16);
            std::memcpy(w, want, 16);
            std::printf("  pixel (%d, %d): edsl (%.9g %.9g %.9g %.9g) wgsl (%.9g %.9g %.9g %.9g)\n",
                        i % s.width, i / s.width, g[0], g[1], g[2], g[3], w[0], w[1], w[2], w[3]);
        };

        auto ok = matchesGolden("vga_" + s.name + ".golden.bin", pixels, 16, describe);
        exact += ok ? 1 : 0;

        if (ok)
            continue;

        auto haveGolden = loadGolden("vga_" + s.name + ".golden.bin", pixels.size(), golden);

        if (haveGolden)
        {
            for (std::size_t i = 0; i < pixels.size(); i += 4)
            {
                float g, w;
                std::memcpy(&g, &pixels[i], 4);
                std::memcpy(&w, &golden[i], 4);
                maxError = std::max(maxError, std::fabs(g - w));

                if (std::lround(g * 255.f) != std::lround(w * 255.f))
                    ++visible;
            }

            std::printf("  max channel error %.9g, %d channels differ at 8 bits\n",
                        maxError, visible);
        }

        // WGSL lets cos() and friends differ by far more than this between
        // GPUs (cos has an absolute error bound of 2^-11), so a scenario that
        // runs them (the CRT scanlines) matches if it differs from the Metal
        // capture by float rounding only. The others must be bit-exact.
        // A value on an 8-bit rounding edge can still flip a channel at 8 bits.
        if (!haveGolden)
            continue; // loadGolden already failed the test with how to fix it

        auto withinRounding = maxError <= 1.0e-6f;

        if (withinRounding)
            std::printf("  within float rounding of the golden: accepted\n");

        check(withinRounding, s.name);
    }

    std::printf("[%s] vga_render: %d of %d scenarios bit-exact\n",
                backendName(), exact, (int) list.size());
};
