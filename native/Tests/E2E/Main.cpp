// PcShaderE2E <scenario>: the end-to-end checks of test/verify_gpu.mjs, run
// natively on the GPU core with no window (Harness.h). CMakeLists.txt
// registers one CTest test per scenario. Exit code 0 when every check
// passes, 1 when one fails, 2 when the GPU core cannot come up.
//
//   boot          FreeDOS boots to A:\> and runs FDAUTO.BAT ("GPU-PC 8086/VGA"),
//                 then TYPE C:\README.TXT reads the hard disk (verify_gpu [1/5])
//   cputest       CPUTEST.COM reports "10 passed, 0 failed." ([2/5])
//   pcm           PIANO.COM: key Z plays C4 - peak > 0.05, every period within
//                 2 samples of 48000 * 4560 / 1193182, 261.6 Hz +- 1 across
//                 five packets ([3/5], the PCM half)
//   breakout      BREAKOUT.COM: ball, paddle and highlight pixel counts in every
//                 frame and the ball moving through launch and a bounce, driven
//                 by the absolute mouse ([4/5])
//   startup       auto pacing in real time: A:\> within 45 s, then CPUTEST's
//                 "10 passed, 0 failed." within 45 s (verify_gpu --startup)
//   asm NAME      test/NAME.asm (prebuilt in bin/) as the boot sector: halts at
//                 0000:7C00..7DFF within 30 s with the expected registers
//                 (verify_gpu --tight/--pairs/--loops/--ems/--latch)
//   wolf          Wolfenstein 3D on floor 1 in real time with audio: >= 30 page
//                 flips a second over 10 s, no gap over 66.67 ms, three pages
//                 (0 among them), zero audio underruns (verify_gpu --wolf).
//                 --speed N measures at N guest cycles per sample instead of
//                 auto pacing
//
// --dxc (Windows) compiles the kernels through DXC instead of FXC.

#include "Harness.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>

#include <eacp/Core/App/App.h>

#if PCSHADER_E2E_DXC
#include <eacp/GPU/Dxc/DxcResource.h>
#endif

namespace PcShader::E2E
{
namespace
{
int passed = 0, failed = 0;

void check(bool ok, const std::string& message)
{
    (ok ? passed : failed)++;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", message.c_str());
    std::fflush(stdout);
}

bool contains(const std::string& text, const char* needle)
{
    return text.find(needle) != std::string::npos;
}

std::string lineWith(const std::string& screen, const char* needle)
{
    auto at = screen.find(needle);

    if (at == std::string::npos)
        return {};

    auto begin = screen.rfind('\n', at);
    auto end = screen.find('\n', at);
    begin = begin == std::string::npos ? 0 : begin + 1;
    return screen.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}

std::string arg(int index)
{
    auto& args = eacp::Apps::commandLineArgs();
    return index < static_cast<int>(args.size()) ? args[index] : std::string {};
}

[[maybe_unused]] bool hasArg(const char* name)
{
    auto& args = eacp::Apps::commandLineArgs();
    return std::find(args.begin(), args.end(), name) != args.end();
}

std::string stringArg(const char* name)
{
    auto& args = eacp::Apps::commandLineArgs();

    for (int i = 1; i + 1 < static_cast<int>(args.size()); ++i)
        if (args[i] == name)
            return args[i + 1];

    return {};
}

// --shot PATH: the screen at the end of the scenario, as a PNG.
void maybeShot(Harness& pc)
{
    if (auto path = stringArg("--shot"); !path.empty())
        pc.saveShot(path);
}

double numberArg(const char* name, double fallback)
{
    auto& args = eacp::Apps::commandLineArgs();

    for (int i = 1; i + 1 < static_cast<int>(args.size()); ++i)
        if (args[i] == name)
            return std::atof(args[i + 1].c_str());

    return fallback;
}

// verify_gpu.mjs [1/5]: deterministic stepping at speed 340 to A:\>.
bool bootToPrompt(Harness& pc)
{
    pc.setSpeed(340);
    auto start = wallMs();
    auto screen = pc.waitForText([](auto& text) { return contains(text, "A:\\>"); }, 80, 4);

    if (!screen)
    {
        check(false, "FreeDOS booted to A:\\>");
        return false;
    }

    std::printf("  Booted to A:\\> in %.2f s (%llu packets)\n",
                (wallMs() - start) / 1000.0,
                static_cast<unsigned long long>(pc.packets()));
    check(contains(*screen, "GPU-PC 8086/VGA"), "FreeDOS 1.4 booted & ran FDAUTO.BAT");
    return true;
}

int boot(Harness& pc)
{
    if (!bootToPrompt(pc))
        return 1;

    pc.typeLine("type c:\\readme.txt\n");
    auto hdd = pc.waitForText([](auto& text) { return contains(text, "16 MB FAT16 Hard Disk"); }, 40, 3);
    check(hdd.has_value(), "FreeDOS mounted & read C:\\README.TXT via GPU DMA HDD");
    return 0;
}

int cputest(Harness& pc)
{
    if (!bootToPrompt(pc))
        return 1;

    auto start = wallMs();
    pc.typeLine("cputest\n");
    auto screen = pc.waitForText(
        [](auto& text) { return contains(text, "Result:") && contains(text, "failed."); }, 60, 4);

    if (screen)
        std::printf("%s", screen->c_str());

    auto summary = screen ? lineWith(*screen, "Result:") : std::string {};
    std::printf("  CPUTEST ran in %.2f s\n", (wallMs() - start) / 1000.0);
    check(contains(summary, "10 passed, 0 failed."), "CPUTEST result: \"" + summary + "\"");
    return 0;
}

int pcm(Harness& pc)
{
    if (!bootToPrompt(pc))
        return 1;

    pc.typeLine("piano\n");

    if (!pc.waitForText([](auto& text) { return contains(text, "PC SPEAKER SYNTHESIZER"); }, 30, 3))
    {
        check(false, "PIANO.COM started");
        return 1;
    }

    // Z plays C4 (261.6 Hz) for about 220 ms; five packets of its PCM.
    pc.pushScancodes({0x2C, 0xAC});
    pc.stepFrames(4);
    auto samples = pc.lastPcm();

    for (int i = 0; i < 4; ++i)
    {
        pc.stepFrames(1);
        samples.insert(samples.end(), pc.lastPcm().begin(), pc.lastPcm().end());
    }

    auto edges = std::vector<std::size_t> {};

    for (std::size_t i = 1; i < samples.size(); ++i)
        if (samples[i - 1] <= 0 && samples[i] > 0)
            edges.push_back(i);

    auto peak = 0.f;

    for (auto s: samples)
        peak = std::max(peak, std::abs(s));

    auto hz = edges.size() >= 2
                  ? 48000.0 * static_cast<double>(edges.size() - 1) / static_cast<double>(edges.back() - edges.front())
                  : 0.0;
    auto period = 48000.0 * 4560.0 / 1193182.0; // PIANO.COM's C4 divisor
    auto steady = true;

    for (std::size_t i = 1; i < edges.size(); ++i)
        steady = steady && std::abs(static_cast<double>(edges[i] - edges[i - 1]) - period) < 2.0;

    std::printf("  GPU PCM %zu samples, peak=%.4f, frequency=%.2f Hz, %zu rising edges\n",
                samples.size(),
                peak,
                hz,
                edges.size());
    check(samples.size() == 5 * 800 && peak > 0.05f && steady && std::abs(hz - 261.6) < 1.0,
          "C4 stays in tune across five GPU buffers");

    pc.stepFrames(15);
    pc.pushScancodes({0x01, 0x81});
    check(pc.waitForText([](auto& text) { return contains(text, "A:\\>"); }, 30, 3).has_value(),
          "ESC leaves PIANO.COM");
    return 0;
}

// verify_gpu.mjs checkBreakout: the ball (colour 14, 16 pixels), the paddle
// (11, 176) and the highlight (15, 88) in every frame, the ball rising after
// launch and coming back down after a bounce.
int breakout(Harness& pc)
{
    if (!bootToPrompt(pc))
        return 1;

    pc.typeLine("breakout\n");
    pc.stepFrames(8);
    pc.setSpeed(20);

    auto complete = true;
    auto frame = [&](int count)
    {
        pc.stepFrames(count);
        auto vram = pc.readVram();
        int ball = 0, paddle = 0, highlight = 0, y = -1;

        for (int i = 14 * 320; i < 200 * 320; ++i)
        {
            auto colour = (vram[static_cast<std::size_t>(i & ~3)] >> (8 * (i & 3))) & 255u;

            if (colour == 14)
            {
                ++ball;
                y = i / 320;
            }

            if (colour == 11)
                ++paddle;

            if (colour == 15)
                ++highlight;
        }

        if (ball != 16 || paddle != 176 || highlight != 88)
        {
            std::printf("  Incomplete Breakout frame {ball: %d, paddle: %d, highlight: %d}\n", ball, paddle, highlight);
            complete = false;
        }

        return y;
    };

    auto ready = frame(4);
    pc.setMouseAbs(0.45, 0.8, 1);
    auto launched = frame(4);
    pc.setMouseAbs(0.55, 0.8, 0);
    auto rising = frame(45);
    pc.setMouseAbs(0.38, 0.8, 0);
    auto bouncing = frame(15);
    pc.setSpeed(340);
    maybeShot(pc);

    std::printf("  Ball rows: ready %d, launched %d, rising %d, bouncing %d\n", ready, launched, rising, bouncing);
    check(complete && ready > launched && launched > rising && bouncing > rising,
          "Breakout draws the ball and paddle through launch and a brick bounce");

    pc.pushScancodes({0x01, 0x81});
    check(pc.waitForText([](auto& text) { return contains(text, "A:\\>"); }, 40, 3).has_value(),
          "ESC leaves BREAKOUT.COM");
    return 0;
}

// verify_gpu.mjs benchmarkStartup: the normal scheduler (auto pacing, wall
// clock) from reset through a DOS program.
int startup(Harness& pc)
{
    auto waitFor = [&](const char* text)
    {
        auto start = wallMs();
        auto found = pc.runRealtime(45000.0,
                                    [&, frames = 0]() mutable
                                    { return ++frames % 6 == 0 && contains(pc.textScreen(), text); });
        return found ? wallMs() - start : -1.0;
    };

    auto boot = waitFor("A:\\>");
    check(boot >= 0, "Auto boot reaches A:\\> within 45 s");

    if (boot < 0)
    {
        std::printf("%s", pc.textScreen().c_str());
        return 1;
    }

    pc.pushScancodes(textToScancodes("cputest\n"));
    auto cpuTest = waitFor("10 passed, 0 failed.");
    std::printf("  Auto startup (ms) { boot: %.0f, cpuTest: %.0f }\n", boot, cpuTest);
    check(cpuTest >= 0, "Auto CPUTEST reports 10 passed, 0 failed. within 45 s");

    if (cpuTest < 0)
        std::printf("%s", pc.textScreen().c_str());

    return 0;
}

struct AsmCase
{
    const char* label;
    std::map<std::string, std::uint32_t> expected;
};

int asmProgram(Harness& pc, const std::string& name)
{
    static const auto cases = std::map<std::string, AsmCase> {
        {"ems", {"EMS page switches and unmapping", {{"bx", 0xaaaa}, {"si", 16}}}},
        {"latch", {"Planar VGA latch copies", {{"bx", 0xaaaa}}}},
        {"loops", {"Shared stack, RAM copies and code invalidation", {{"bx", 0x3412}, {"cx", 0x3412}, {"dx", 0}}}},
        {"pairs",
         {"Paired block invalidation", {{"bx", 0xfff9}, {"si", 7}, {"ax", 0x700}, {"cx", 0}, {"dx", 16 + 7 * 8}}}},
        {"tight",
         {"Tight loop across packets",
          {{"ax", 2}, {"bp", 2}, {"cx", 0}, {"dx", 17}, {"bx", 34}, {"di", 2}, {"si", 103}}}},
    };

    auto start = wallMs();
    auto regs = Registers {};
    auto done = pc.runRealtime(30000.0,
                               [&]
                               {
                                   regs = pc.registers();
                                   auto& s = regs.status;
                                   return s.halted && s.cs == 0 && s.ip >= 0x7c00 && s.ip < 0x7e00;
                               });
    auto elapsed = wallMs() - start;
    auto& s = regs.status;
    auto values = std::map<std::string, std::uint32_t> {{"ax", regs.ax}, {"cx", regs.cx}, {"dx", regs.dx},
                                                        {"bx", regs.bx}, {"sp", regs.sp}, {"bp", regs.bp},
                                                        {"si", regs.si}, {"di", regs.di}};

    std::printf("  state {ax: %#x, cx: %#x, dx: %#x, bx: %#x, sp: %#x, bp: %#x, si: %#x, di: %#x, "
                "cs:ip %04X:%04X, halted %d, %llu instructions (%.2f MIPS)}\n",
                regs.ax, regs.cx, regs.dx, regs.bx, regs.sp, regs.bp, regs.si, regs.di, s.cs, s.ip,
                s.halted ? 1 : 0, static_cast<unsigned long long>(s.instructions),
                elapsed > 0 ? static_cast<double>(s.instructions) / elapsed / 1000.0 : 0.0);

    auto& test = cases.at(name);

    if (!done)
    {
        check(false, std::string(test.label) + ": halted in the boot sector within 30 s");
        return 1;
    }

    auto correct = std::all_of(test.expected.begin(),
                               test.expected.end(),
                               [&](auto& e) { return values.at(e.first) == e.second; });
    // verify_gpu.mjs also requires the web JIT to have translated the loop
    // (all but ems and latch); the native build has no translator yet, so
    // only the registers are checked here.
    char ms[32];
    std::snprintf(ms, sizeof(ms), "%.0f", elapsed);
    check(correct, std::string(test.label) + " in " + ms + " ms");
    return 0;
}

// verify_gpu.mjs waitForMenu: the highlighted (yellow) menu item, in the
// clip of the screen it screenshots, scaled to 64 x 12; more than 80 yellow
// pixels.
bool menuHighlighted(Harness& pc)
{
    auto rows = 0;
    auto pixels = pc.renderScreen(rows);

    if (pixels.empty() || rows <= 0)
        return false;

    auto x0 = 640.0 * 0.31, w = 640.0 * 0.28;
    auto y0 = rows * 0.66, h = rows * 0.06;
    auto yellow = 0;

    for (int cy = 0; cy < 12; ++cy)
        for (int cx = 0; cx < 64; ++cx)
        {
            double r = 0, g = 0, b = 0;
            int n = 0;

            for (auto y = static_cast<int>(y0 + h * cy / 12); y < static_cast<int>(y0 + h * (cy + 1) / 12); ++y)
                for (auto x = static_cast<int>(x0 + w * cx / 64); x < static_cast<int>(x0 + w * (cx + 1) / 64); ++x)
                {
                    auto* p = &pixels[(static_cast<std::size_t>(y) * 640 + static_cast<std::size_t>(x)) * 4];
                    r += p[0];
                    g += p[1];
                    b += p[2];
                    ++n;
                }

            if (n > 0 && r / n > 170 && g / n > 135 && b / n < 80)
                ++yellow;
        }

    return yellow > 80;
}

// verify_gpu.mjs benchmarkWolf + measureWolf.
int wolf(Harness& pc)
{
    if (!bootToPrompt(pc))
        return 1;

    auto budgetMs = numberArg("--menu-budget", 600.0) * 1000.0;
    auto launch = wallMs();
    pc.typeLine("wolf\n");

    auto menu = false;

    for (auto start = wallMs(); wallMs() - start < budgetMs;)
    {
        pc.stepFrames(60);

        if ((menu = menuHighlighted(pc)))
            break;

        pc.pushScancodes({57, 185});
    }

    if (!menu)
    {
        std::printf("%s", pc.textScreen().c_str());
        maybeShot(pc);
        check(false, "Wolfenstein 3D main menu within the " + std::to_string(int(budgetMs / 1000)) + " s budget");
        return 1;
    }

    std::printf("  Main menu after launch (ms) %.0f\n", wallMs() - launch);
    pc.stepFrames(60);
    pc.pushScancodes({49, 177});
    pc.stepFrames(25);

    for (auto delay: {45, 45, 185})
    {
        pc.pushScancodes({28});
        pc.stepFrames(8);
        pc.pushScancodes({156});
        pc.stepFrames(delay);
    }

    pc.stepFrames(200);
    pc.setSpeed(static_cast<std::uint32_t>(numberArg("--speed", 0.0)));
    pc.pushScancodes({77});
    pc.startAudio();
    pc.startDisplayTrace();
    pc.runRealtime(4000.0);

    // measureWolf: hold Ctrl (fire) and count page flips for 10 s.
    auto start = wallMs();
    pc.pushScancodes({29});
    pc.runRealtime(10000.0);
    auto end = wallMs();
    auto trace = pc.stopDisplayTrace();
    auto seconds = (end - start) / 1000.0;

    auto pages = std::set<std::uint32_t> {};
    auto last = trace.empty() ? start : trace.front().time;
    auto flips = 0;
    auto maxGapMs = 0.0, warmupGapMs = 0.0;
    auto complete = true;

    for (std::size_t i = 1; i < trace.size(); ++i)
    {
        auto& t = trace[i];
        complete = complete && t.seq == trace[i - 1].seq + 1;

        if (t.page == trace[i - 1].page)
            continue;

        if (t.time < start)
            warmupGapMs = std::max(warmupGapMs, t.time - last);
        else
        {
            pages.insert(t.page);
            ++flips;
            maxGapMs = std::max(maxGapMs, t.time - last);
        }

        last = t.time;
    }

    maxGapMs = std::max(maxGapMs, end - last);
    auto fps = flips / seconds;
    auto underruns = pc.audioUnderruns();

    std::printf("  Wolfenstein 3D { flips: %d, seconds: %.2f, fps: %.2f, maxGapMs: %.1f, warmupGapMs: %.1f, "
                "pages: [",
                flips, seconds, fps, maxGapMs, warmupGapMs);

    for (auto p: pages)
        std::printf(" %u", p);

    std::printf(" ], underruns: %u, packets traced: %zu, last page %u }\n",
                underruns,
                trace.size(),
                trace.empty() ? 0u : trace.back().page);
    maybeShot(pc);

    check(complete, "Complete frame trace");
    check(pc.audioRunning() && pages.size() == 3 && pages.contains(0), "Game and audio set up (three pages, 0 among them)");
    check(fps >= 30 && maxGapMs <= 1000.0 / 15 && underruns == 0,
          "30 game FPS, gaps <= 66.67 ms and zero audio underruns");
    return 0;
}

#if PCSHADER_E2E_DXC
void enableDxc()
{
    eacp::GPU::Dxc::enableFromOnlineResource();
    auto status = eacp::GPU::Dxc::load();
    std::printf("e2e: DXC %s %s %s\n",
                std::string(eacp::GPU::Dxc::stateName(status.state)).c_str(),
                status.version.c_str(),
                status.error.c_str());
}
#endif

int run()
{
    auto scenario = arg(1);
    auto options = Harness::Options {};

    if (scenario == "asm")
    {
        auto image = readFile(std::string(PCSHADER_E2E_BIN_DIR) + "/" + arg(2) + ".bin");

        if (image.empty())
        {
            std::printf("e2e: no prebuilt bin/%s.bin\n", arg(2).c_str());
            return 1;
        }

        image.resize(1474560);
        options.floppy = std::move(image);
    }

    static const auto known = std::set<std::string> {"boot", "cputest", "pcm", "breakout", "startup", "asm", "wolf"};

    if (!known.contains(scenario))
    {
        std::printf("usage: PcShaderE2E boot|cputest|pcm|breakout|startup|asm NAME|wolf [--dxc]\n");
        return 1;
    }

#if PCSHADER_E2E_DXC
    if (hasArg("--dxc"))
        enableDxc();
#endif

    auto pc = Harness {};
    auto error = std::string {};
    auto start = wallMs();

    if (!pc.start(options, error))
    {
        std::printf("e2e: GPU core unavailable: %s\n", error.c_str());
        return 2;
    }

    std::printf("e2e: %s %s\n", scenario.c_str(), arg(2).c_str());

    auto status = scenario == "boot"       ? boot(pc)
                  : scenario == "cputest"  ? cputest(pc)
                  : scenario == "pcm"      ? pcm(pc)
                  : scenario == "breakout" ? breakout(pc)
                  : scenario == "startup"  ? startup(pc)
                  : scenario == "asm"      ? asmProgram(pc, arg(2))
                                           : wolf(pc);

    std::printf("e2e: %d passed, %d failed in %.1f s (%llu packets)\n",
                passed,
                failed,
                (wallMs() - start) / 1000.0,
                static_cast<unsigned long long>(pc.packets()));
    std::fflush(stdout);
    return status != 0 || failed > 0 ? 1 : 0;
}
} // namespace
} // namespace PcShader::E2E

int main(int argc, char** argv)
{
    return eacp::Apps::runConsole(argc, argv, PcShader::E2E::run);
}
