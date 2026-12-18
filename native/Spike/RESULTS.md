# pc-spike results

Mac Studio (M4 Max, macOS 27, Metal), Release build of `native/` (eacp 17d1b8b9 via CPM),
2026-12-17. One thread runs the machine (`dispatch(cpu, 1)`), one command buffer per packet,
committed and waited on, then a 20-byte readback of the report.

## Build and boot

- `PcCpuKernel`: recorded + emitted in 6 ms, 169 KB of MSL; the Metal pipeline builds in
  ~550 ms on a cold run (2 ms once the OS shader cache has it).
- BIOS boot (`--png`, no disk): the first packet takes 110 ms (first use of the pipeline),
  the BIOS reaches its screen in ~50k instructions and halts at F000:020B waiting for a disk.
  The text screen reads "GPU-PC 80286/VGA BIOS v1.1 ... No bootable disk found" and
  `TextModeKernel` renders it correctly to the PNG.

## Per-packet cost

| Measure | p50 | p90 | min |
|---|---|---|---|
| Empty packet (1 sample at 20 cps: write input + dispatch + commit + readback) | 0.13-0.16 ms | 0.14-0.17 ms | 0.11 ms |
| Halted packet (800 samples, BIOS waiting at HLT) | 0.32 ms | 0.37 ms | - |
| Busy packet, 800 samples at 80 cps (64k cycles) | 23.3 ms | 23.6 ms | - |
| Busy packet, 800 samples at 800 cps (640k cycles) | 122.9 ms | 123.3 ms | - |

The fixed cost of a packet round trip is ~0.15 ms, small against a 16.7 ms frame.

## Instruction rate (`--spin`: ADD/XOR/INC/MOV [mem]/DEC/JNZ/JMP boot sector)

| HotState storage | MIPS |
|---|---|
| Workgroup memory (default, as the WGSL) | 0.81-0.83 |
| Private array (`--private-hot`) | did not build: the Metal compiler (AGXMetalG16X) failed with XPC_ERROR_CONNECTION_INTERRUPTED after 178 s and retries; reproduced on a second run (194 s) |

At ~0.8 MIPS (about 3.6 cycles per instruction in this mix), the interpreter alone keeps real
time only up to ~57 cycles per sample (~2.7 MHz emulated): a busy 800-sample packet at main.js's
starting clock (80 cps) takes 23 ms against a 16.7 ms frame.

## Web version

No web instruction-rate number is recorded in the repository (`test/verify_gpu.mjs` prints a
"Tight loop ... MIPS" figure when run, but no result is checked in), so there is nothing to
compare against yet. The web version reaches its speed through the JIT path (uop_compile /
fast_exec), which this spike does not port; the pure-interpreter rate above is the baseline the
JIT has to improve on.

## The app (`PcShader --smoke`)

Runs over ssh on the Studio (it opens its window on the logged-in desktop): the GPU core comes
up with the EDSL kernels ("core GpuCore (EDSL kernels)"). 600 refreshes in 10.2 s, but only 25
packets (21600 samples) were submitted in that time, with 2 audio underruns; the host's pacing
issues far fewer packets than the frame rate, which needs looking at on the host side.
