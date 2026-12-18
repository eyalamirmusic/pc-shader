#pragma once

// `PcShader --headless [--packets N] [--realtime] [--type TEXT [--type-at P]]
// [--text]`: the emulator with no
// window and no audio device, for CI-style runs on any box (a locked desktop
// session included, where a window's frames never tick).
//
// Packets are driven by a loop of 60 Hz steps rather than by presented
// frames. The Machine's clock is the wall clock, so the Pacer and the auto
// clock see what packets really cost; a step that finishes early skips the
// rest of its 16.7 ms (the clock jumps on), or, with --realtime, sleeps it. It
// stops after N packets (default 600, ten seconds of guest time), prints one
// line - packets, samples, wall time, real-time factor, the guest's
// instructions and cycles and the rates they give - and exits 0 when the
// packets ran (and, on the GPU core, the guest executed code).
//
// --type TEXT types TEXT (letters, digits, space, . / \ -, '|' for Enter)
// once P packets have run (default N / 2), through the same input queue and
// packet ingest as the keyboard; --reset-at P presses Reset after P packets;
// --text prints the guest's text screen at the
// end (GPU core). --vga-snapshot PATH saves the guest's screen as vga_render
// draws it for the monitor (640 x 480, opaque) and --crt-snapshot PATH the
// monitor scene around it (1280 x 960), both as PNGs at the end (GPU core).

namespace PcShader
{
bool wantsHeadless();
int runHeadless();
} // namespace PcShader
