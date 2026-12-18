#include "Harness.h"

#include <DiskImages.h>
#include <Layouts.h>

#include <eacp/GPU/GPU.h>
#include <eacp/Graphics/Image/Image.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

namespace PcShader::E2E
{
using namespace eacp;

double wallMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::vector<std::uint8_t> readFile(const std::string& path)
{
    auto file = std::ifstream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::vector<std::uint32_t> textToScancodes(std::string_view text)
{
    static const auto table = std::map<char, std::uint32_t> {
        {'a', 0x1E}, {'b', 0x30}, {'c', 0x2E}, {'d', 0x20}, {'e', 0x12}, {'f', 0x21},
        {'g', 0x22}, {'h', 0x23}, {'i', 0x17}, {'j', 0x24}, {'k', 0x25}, {'l', 0x26},
        {'m', 0x32}, {'n', 0x31}, {'o', 0x18}, {'p', 0x19}, {'q', 0x10}, {'r', 0x13},
        {'s', 0x1F}, {'t', 0x14}, {'u', 0x16}, {'v', 0x2F}, {'w', 0x11}, {'x', 0x2D},
        {'y', 0x15}, {'z', 0x2C}, {'1', 0x02}, {'2', 0x03}, {'3', 0x04}, {'4', 0x05},
        {'5', 0x06}, {'6', 0x07}, {'7', 0x08}, {'8', 0x09}, {'9', 0x0A}, {'0', 0x0B},
        {' ', 0x39}, {'\n', 0x1C}, {'.', 0x34}, {'\\', 0x2B}, {'-', 0x0C},
    };

    auto out = std::vector<std::uint32_t> {};

    for (auto ch: text)
    {
        if (ch == ':')
        {
            out.insert(out.end(), {0x2A, 0x27, 0xA7, 0xAA});
            continue;
        }

        auto low = ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;

        if (auto it = table.find(low); it != table.end())
            out.insert(out.end(), {it->second, it->second | 0x80u});
    }

    return out;
}

namespace
{
// Delivers everything submitted (the asynchronous GpuCore has waitIdle; the
// synchronous one delivers inside submit).
template <typename Core>
void deliverAll(Core& c)
{
    if constexpr (requires { c.waitIdle(); })
        c.waitIdle();
    else
        c.poll();
}

struct OffscreenView final : GPU::GPUView
{
    void render(GPU::Frame& frame) override { draw(frame); }

    std::function<void(GPU::Frame&)> draw;
};

constexpr int vgaWidth = 640, vgaHeight = 480;
} // namespace

// Forwards to the GPU core and records, per completed packet, its PCM and
// (while tracing) the CRTC start address, as main.js copies them into the
// packet's staging buffer.
class Harness::TracingCore final : public EmulatorCore
{
public:
    TracingCore(Harness& ownerToUse, GpuCore& innerToUse)
        : owner(ownerToUse)
        , inner(innerToUse)
    {
    }

    std::string name() const override { return inner.name(); }
    void loadBios(std::span<const std::uint8_t> rom) override { inner.loadBios(rom); }

    void writeDisk(std::uint32_t byteOffset, std::span<const std::uint8_t> bytes) override
    {
        inner.writeDisk(byteOffset, bytes);
    }

    std::vector<std::uint8_t> readDisk(std::uint32_t byteOffset, std::uint32_t bytes) override
    {
        return inner.readDisk(byteOffset, bytes);
    }

    void submit(const PacketRequest& request, PacketDone done) override
    {
        auto seq = submitted++;
        inner.submit(request,
                     [this, seq, done = std::move(done)](PacketResult&& result) mutable
                     {
                         if (result.ok && !result.pcm.empty())
                             owner.pcm = result.pcm;

                         if (owner.tracing && result.ok)
                         {
                             auto cr = inner.buffers().read(
                                 BufferId::State, (owner.layout.vgaCrtc + 0x0C) * 4, 8);
                             auto word = [&](int i)
                             {
                                 return static_cast<std::uint32_t>(cr[i * 4])
                                        | static_cast<std::uint32_t>(cr[i * 4 + 1]) << 8;
                             };
                             owner.trace.push_back(
                                 {wallMs(), ((word(0) & 0xFFu) << 8) | (word(1) & 0xFFu), seq});
                         }

                         done(std::move(result));
                     });
    }

    void poll() override { inner.poll(); }
    void waitIdle() override { inner.waitIdle(); }
    std::optional<GuestStatus> guestStatus() override { return inner.guestStatus(); }
    TranslatorPhase translatorPhase() const override { return inner.translatorPhase(); }

private:
    Harness& owner;
    GpuCore& inner;
    std::uint64_t submitted = 0;
};

struct Harness::Display
{
    std::optional<GPU::Texture> target;
};

Harness::Harness() = default;

Harness::~Harness()
{
    audioStop = true;

    if (audioThread.joinable())
        audioThread.join();
}

bool Harness::start(const Options& options, std::string& error)
{
    auto kernels = makeInterpreterKernels();
    layout = kernels->stateLayout();
    gpu = std::make_unique<GpuCore>(std::move(kernels), GPU::Device::shared());

    auto prepareStart = wallMs();

    if (!gpu->prepare(error))
        return false;

    std::printf("e2e: GPU core prepared in %.0f ms\n", wallMs() - prepareStart);

    core = std::make_unique<TracingCore>(*this, *gpu);
    machine = std::make_unique<Machine>(*core,
                                        ring,
                                        [this] { return realtime ? wallMs() + wallBias : virtualMs; });
    virtualMs = wallMs();

    auto root = std::string(PCSHADER_REPO_ROOT);

    if (!machine->loadBios(readFile(root + "/bios/bios.bin")))
    {
        error = "bios/bios.bin is missing or not 64 KB";
        return false;
    }

    if (!options.floppy.empty())
        machine->mount(options.floppy, DriveTarget::A, "test.img");
    else if (options.mountFloppy)
        machine->mount(readFile(root + "/disks/freedos.img"), DriveTarget::A, "freedos.img");

    if (options.mountHdd)
        machine->mount(readFile(root + "/disks/hdd.img"), DriveTarget::C, "hdd.img");

    return true;
}

void Harness::settle()
{
    deliverAll(*gpu);
}

void Harness::pushScancodes(const std::vector<std::uint32_t>& codes)
{
    for (auto code: codes)
        machine->input().pushEvent(code);
}

void Harness::setMouseAbs(double nx, double ny, std::uint32_t buttons)
{
    machine->input().setPointerLocked(false);
    machine->input().mouseAbsolute(nx, ny);
    machine->input().setMouseButtons(buttons);
}

void Harness::stepFrames(int count)
{
    if (realtime)
    {
        // Back to the virtual clock, continuing from the wall clock's time.
        virtualMs = wallMs() + wallBias;
        realtime = false;
    }

    auto target = machine->packetsSubmitted() + static_cast<std::uint64_t>(count);

    for (int guard = 0; machine->packetsSubmitted() < target && guard < count * 8 + 16; ++guard)
    {
        virtualMs += Pacer::frameMs;
        machine->frame(false);
        // Deliver at once, as the synchronous core did: with packets left in
        // flight the Pacer banks the blocked ticks and then submits two a
        // tick, overshooting `count`, and the guest sees keys packets late
        // (Wolf3D then misses a menu Enter).
        settle();
    }

    settle();
}

void Harness::typeLine(std::string_view text)
{
    auto codes = textToScancodes(text);

    for (std::size_t i = 0; i < codes.size(); i += 4)
    {
        pushScancodes({codes.begin() + static_cast<std::ptrdiff_t>(i),
                       codes.begin() + static_cast<std::ptrdiff_t>(std::min(codes.size(), i + 4))});
        stepFrames(2);
    }
}

std::optional<std::string> Harness::waitForText(const std::function<bool(const std::string&)>& predicate,
                                                int maxSteps,
                                                int framesPerStep)
{
    for (int i = 0; i < maxSteps; ++i)
    {
        stepFrames(framesPerStep);

        if (auto screen = textScreen(); predicate(screen))
            return screen;
    }

    std::printf("e2e: timed out waiting for screen text. Last screen:\n%s", textScreen().c_str());
    return std::nullopt;
}

std::string Harness::textScreen()
{
    settle();
    return gpu->textScreen();
}

Registers Harness::registers()
{
    settle();
    auto bytes = gpu->buffers().read(BufferId::State, 0, 32);
    auto word = [&](int i)
    {
        return static_cast<std::uint32_t>(bytes[i * 4]) | static_cast<std::uint32_t>(bytes[i * 4 + 1]) << 8
               | static_cast<std::uint32_t>(bytes[i * 4 + 2]) << 16
               | static_cast<std::uint32_t>(bytes[i * 4 + 3]) << 24;
    };

    auto regs = Registers {};
    regs.ax = word(0);
    regs.cx = word(1);
    regs.dx = word(2);
    regs.bx = word(3);
    regs.sp = word(4);
    regs.bp = word(5);
    regs.si = word(6);
    regs.di = word(7);
    regs.status = gpu->guestStatus().value_or(GuestStatus {});
    return regs;
}

std::vector<std::uint32_t> Harness::readVram()
{
    settle();
    auto bytes = gpu->buffers().read(BufferId::VgaVram, 0, vgaVramBytes);
    auto words = std::vector<std::uint32_t>(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), words.size() * 4);
    return words;
}

std::vector<std::uint8_t> Harness::renderScreen(int& rows)
{
    settle();

    if (!display)
    {
        display = std::make_unique<Display>();
        auto descriptor = GPU::TextureDescriptor {};
        descriptor.width = vgaWidth;
        descriptor.height = vgaHeight;
        descriptor.format = GPU::TextureFormat::RGBA8Unorm;
        descriptor.renderTarget = true;
        display->target.emplace(GPU::Device::shared().makeTexture(descriptor));
        gpu->setDisplayTarget(GPU::TextureFormat::RGBA8Unorm, 1);
    }

    auto& target = *display->target;
    auto view = OffscreenView {};
    view.setBounds({0.f, 0.f, 64.f, 64.f});
    view.draw = [&](GPU::Frame& frame)
    {
        gpu->setView({float(vgaWidth), float(vgaHeight), 2u, 0u});

        {
            auto pass = frame.beginPass(target, {Graphics::Color {0.f, 0.f, 0.f}});
            gpu->drawScreen(pass);
        }

        frame.beginPass({Graphics::Color::black()});
    };

    auto pixels = std::vector<std::uint8_t>(std::size_t(vgaWidth) * vgaHeight * 4);

    if (!view.renderToImage(1.f))
    {
        rows = 0;
        return {};
    }

    target.read(pixels.data());
    rows = static_cast<int>(pixels[3] * 510.0 / 255.0 + 0.5);
    return pixels;
}

void Harness::saveShot(const std::string& path)
{
    auto rows = 0;
    auto pixels = renderScreen(rows);

    if (pixels.empty())
        return;

    for (std::size_t i = 3; i < pixels.size(); i += 4)
        pixels[i] = 255;

    auto data = Graphics::ImageData(static_cast<int>(pixels.size()));
    std::memcpy(data.data(), pixels.data(), pixels.size());
    Graphics::Image(vgaWidth, vgaHeight, std::move(data)).save(path);
    std::printf("  [Screenshot] saved %s (%d active rows)\n", path.c_str(), rows);
}

void Harness::startAudio()
{
    if (audioThread.joinable())
        return;

    audioStop = false;
    audioThread = std::thread(
        [this]
        {
            // A 48 kHz device asking for 480 samples every 10 ms, on an
            // absolute schedule so late wake-ups do not slow it down.
            constexpr int block = 480;
            auto buffer = std::vector<float>(block);
            auto next = std::chrono::steady_clock::now();

            while (!audioStop)
            {
                ring.render(buffer.data(), block, sampleRate);
                next += std::chrono::microseconds(10000);
                std::this_thread::sleep_until(next);
            }
        });
}

void Harness::useWallClock()
{
    if (!realtime)
    {
        wallBias = virtualMs - wallMs();
        realtime = true;
    }
}

bool Harness::runRealtime(double ms, const std::function<bool()>& stop)
{
    useWallClock();

    auto start = wallMs();
    auto next = std::chrono::steady_clock::now();

    while (wallMs() - start < ms)
    {
        machine->frame(audioRunning() && ring.status().running);

        if (stop && stop())
            return true;

        next += std::chrono::microseconds(16667);

        if (next > std::chrono::steady_clock::now())
            std::this_thread::sleep_until(next);
        else
            next = std::chrono::steady_clock::now();
    }

    return false;
}

void Harness::startDisplayTrace()
{
    trace.clear();
    tracing = true;
}

std::vector<TraceEntry> Harness::stopDisplayTrace()
{
    settle();
    tracing = false;
    return std::move(trace);
}
} // namespace PcShader::E2E
