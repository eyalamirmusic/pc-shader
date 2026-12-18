#pragma once

// `PcShader --headless --replay INPUTS --replay-out DIR [--replay-checkpoints
// P1,P2,...] [--dxc-args ARGS]`: replays a recorded packet stream through the GPU core, as
// test/golden/README.md "Replaying a run" describes, and writes what each
// packet produced for test/replay_native.mjs to compare with the goldens.
//
// INPUTS is the raw (gunzipped) <scenario>/<mode>.inputs.bin: 256 bytes, the
// 64 InputFrame words, per packet. The BIOS and both default disks
// (freedos.img on A:, hdd.img on C:) are loaded as the capture did; every
// packet is one 800-sample dispatch chunk with JIT_SLOTS slots, submitted and
// waited on before the next.
//
// DIR/packets.bin: per packet, 24 u32 (PcState words 0..18, then the 5-word
// report) and the packet's 800 f32 of PCM. After P packets, for each P listed:
// DIR/cpP.state (16 KiB PcState), .ram (0..1 MiB), .ems (1..3 MiB of the
// memory buffer), .vram (256 KiB), .floppy (2,949,120 bytes), .hdd (16 MiB at
// 3 MiB), .frame (vga_render into 640 x 480 RGBA8 with crt_effect 0) and
// .txt (the text screen). Exits 0 when every packet ran.

namespace PcShader
{
bool wantsReplay();
int runReplay();
} // namespace PcShader
