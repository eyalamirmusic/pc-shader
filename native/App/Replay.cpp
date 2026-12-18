#include "Replay.h"
#include "Assets.h"
#include "CrtScene.h"

#include <DiskImages.h>
#include <Gpu/GpuCore.h>

#include <eacp/Core/App/App.h>
#include <eacp/Core/Platform/Platform.h>
#include <eacp/GPU/Dxc/DxcResource.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace PcShader
{
using namespace eacp;

namespace
{
std::string stringArg(const char* name)
{
    auto& args = Apps::commandLineArgs();

    for (int i = 1; i + 1 < args.size(); ++i)
        if (args[i] == name)
            return args[i + 1];

    return {};
}

std::vector<std::uint8_t> readFile(const std::string& path)
{
    auto file = std::ifstream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

bool writeFile(const std::string& path, const void* data, std::size_t bytes)
{
    auto file = std::ofstream(path, std::ios::binary);
    file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(file);
}

struct OffscreenView final : GPU::GPUView
{
    void render(GPU::Frame& frame) override { draw(frame); }

    std::function<void(GPU::Frame&)> draw;
};

// vga_render as the goldens drew it: 640 x 480 RGBA8, crt_effect 0.
std::vector<std::uint8_t> renderFrame(GpuCore& gpu)
{
    auto crt = CrtScene {1};
    auto& target = crt.vgaTarget();
    gpu.setDisplayTarget(CrtScene::vgaFormat, 1);
    gpu.setView({float(CrtScene::vgaWidth), float(CrtScene::vgaHeight), 0u, 0u});

    auto view = OffscreenView {};
    view.setBounds({0.f, 0.f, 64.f, 64.f});
    view.draw = [&](GPU::Frame& frame)
    {
        {
            auto pass = frame.beginPass(target, {Graphics::Color {0.f, 0.f, 0.f}});
            gpu.drawScreen(pass);
        }

        frame.beginPass({Graphics::Color::black()});
    };

    if (!view.renderToImage(1.f))
        return {};

    auto pixels = std::vector<std::uint8_t>(std::size_t(CrtScene::vgaWidth) * CrtScene::vgaHeight * 4);
    target.read(pixels.data());
    return pixels;
}

bool saveCheckpoint(GpuCore& gpu, const std::string& base)
{
    auto& b = gpu.buffers();
    auto ok = true;
    auto save = [&](const char* ext, BufferId id, std::uint32_t offset, std::uint32_t bytes)
    {
        auto data = b.read(id, offset, bytes);
        ok = writeFile(base + ext, data.data(), data.size()) && ok;
    };

    save(".state", BufferId::State, 0, stateBufBytes);
    save(".ram", BufferId::Mem, 0, 0x100000);
    save(".ems", BufferId::Mem, 0x100000, 0x200000);
    save(".vram", BufferId::VgaVram, 0, vgaVramBytes);
    save(".floppy", BufferId::Disk, 0, floppyBufBytes);
    save(".hdd", BufferId::Disk, hddByteOffset, hddBufBytes);

    auto frame = renderFrame(gpu);
    ok = !frame.empty() && writeFile(base + ".frame", frame.data(), frame.size()) && ok;

    auto text = gpu.textScreen();
    ok = writeFile(base + ".txt", text.data(), text.size()) && ok;
    return ok;
}
} // namespace

bool wantsReplay()
{
    return !stringArg("--replay").empty();
}

int runReplay()
{
    auto inputs = readFile(stringArg("--replay"));
    auto outDir = stringArg("--replay-out");
    auto packets = inputs.size() / sizeof(InputPacket);

    if (packets == 0 || outDir.empty())
    {
        std::fprintf(stderr, "pc-shader replay: needs --replay INPUTS (raw) and --replay-out DIR\n");
        return 2;
    }

    auto checkpoints = std::set<std::size_t> {};
    {
        auto list = std::stringstream(stringArg("--replay-checkpoints"));

        for (auto item = std::string {}; std::getline(list, item, ',');)
            if (!item.empty())
                checkpoints.insert(static_cast<std::size_t>(std::atoi(item.c_str())));
    }

    // DXC on Windows (FXC cannot build these kernels in reasonable time),
    // with --dxc-args "<args>" in place of eacp's default -O1.
    if (Platform::isWindows())
    {
        GPU::Dxc::enableFromOnlineResource();

        if (auto args = stringArg("--dxc-args"); !args.empty())
        {
            auto options = GPU::Dxc::getOptions();
            options.arguments = {};
            options.arguments.add(args);
            GPU::Dxc::setOptions(options);
        }

        GPU::Dxc::load();
    }

    auto gpu = GpuCore {makeInterpreterKernels(), GPU::Device::shared()};
    auto error = std::string {};

    // As the web's golden capture, which holds the next packet until a
    // requested compile has installed or failed.
    gpu.setJitSynchronous(true);

    if (!gpu.prepare(error))
    {
        std::fprintf(stderr, "pc-shader replay: GPU core unavailable (%s)\n", error.c_str());
        return 1;
    }

    gpu.loadBios(Assets::get(Assets::bios));

    // As the capture loaded them (main.js): the raw images, padded to words.
    auto padded = [](std::span<const std::uint8_t> raw, std::size_t limit)
    {
        auto bytes = std::vector<std::uint8_t>(raw.begin(), raw.begin() + std::min(raw.size(), limit));
        bytes.resize((bytes.size() + 3) / 4 * 4, 0);
        return bytes;
    };
    gpu.writeDisk(0, padded(Assets::get(Assets::floppy), floppyBufBytes));
    gpu.writeDisk(hddByteOffset, padded(Assets::get(Assets::hdd), hddBufBytes));

    auto out = std::ofstream(outDir + "/packets.bin", std::ios::binary);
    auto ok = static_cast<bool>(out);
    auto phaseMismatches = 0;

    for (std::size_t p = 0; p < packets && ok; ++p)
    {
        if (checkpoints.contains(p))
            ok = saveCheckpoint(gpu, outDir + "/cp" + std::to_string(p)) && ok;

        auto packet = InputPacket {};
        std::memcpy(&packet, inputs.data() + p * sizeof(InputPacket), sizeof(InputPacket));

        // PCSHADER_JIT_RECORDS on a JIT run's inputs (phase not 5): the native
        // translator's phase replaces the recorded one, which it matches until
        // the web installed a translation (the web's FULL/COMPACT phases).
        if (gpu.runsTranslator() && packet.phase != static_cast<std::uint32_t>(TranslatorPhase::Manual))
        {
            auto phase = static_cast<std::uint32_t>(gpu.translatorPhase());

            if (phase != packet.phase && phaseMismatches++ == 0)
                std::fprintf(stderr, "jit records: packet %zu phase %u, recorded %u\n", p, phase, packet.phase);

            packet.phase = phase;
        }

        auto request = PacketRequest {};
        request.chunks = {&packet, 1};
        request.slots = jitSlots;
        request.totalSamples = packet.dispatchSamples;
        request.captureAudio = true;
        request.measure = true;

        auto result = PacketResult {};
        gpu.submit(request, [&](PacketResult&& done) { result = std::move(done); });
        gpu.waitIdle();

        std::uint32_t words[24] {};
        gpu.buffers()[BufferId::State].read(words, 19 * 4, 0);
        std::memcpy(words + 19, &result.report, sizeof(Report));
        result.pcm.resize(packetSamples, 0.f);

        out.write(reinterpret_cast<const char*>(words), sizeof(words));
        out.write(reinterpret_cast<const char*>(result.pcm.data()),
                  static_cast<std::streamsize>(packetSamples * 4));
        ok = ok && result.ok && result.hasReport;
    }

    if (ok && checkpoints.contains(packets))
        ok = saveCheckpoint(gpu, outDir + "/cp" + std::to_string(packets));

    if (gpu.runsTranslator())
        std::fprintf(stderr, "jit records: %d packets with another phase than recorded\n", phaseMismatches);

    std::printf("pc-shader replay: %zu packets -> %s (%s)\n", packets, outDir.c_str(), ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
} // namespace PcShader
