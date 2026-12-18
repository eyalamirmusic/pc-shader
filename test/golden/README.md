# Golden outputs for native parity tests

These files record what the current WebGPU/WGSL emulator does for a fixed stream of input
packets. A port (the native EACP build, or the EDSL web build) replays the same packets and
must reproduce the outputs below. `test/capture_golden.mjs` writes them; `manifest.json`
describes every run.

```sh
node test/capture_golden.mjs            # recapture everything (interpreter and JIT runs)
node test/capture_golden.mjs --repeat   # also replay each run a second time and compare
node test/capture_golden.mjs --check    # replay the committed inputs and compare with them
node test/capture_golden.mjs --only dos --mode interp
```

It needs Node 22+ and Chrome with WebGPU (macOS paths as in `verify_gpu.mjs`; set `CHROME`
elsewhere). It loads `index.html?capture`. That flag starts the page paused: no packet runs
until the script sends one, and a normal page load never sets it.

## Why the stream is deterministic

The emulator is deterministic for a given packet stream on one machine: every run below
was captured twice from a freshly loaded page and once more by `--check` in a new browser,
and all per-packet hashes and PCM matched. Variation in the normal app comes from the host,
and capture mode removes each source:

| Source in the live app | Capture mode |
| --- | --- |
| RTC words 40–42, 46, 52–54 come from `new Date()` every packet | Frozen at 2025-01-01 12:00:00, Wednesday. DOS time still advances from the guest PIT. |
| Packet size, cadence and the guest clock follow audio playback and `requestAnimationFrame` (`pump`) | Every packet is 800 samples at a fixed 340 cycles/sample (word 43 ≠ 0, so `auto_clock` never runs). The page starts with `autoLoop` off, so nothing runs before packet 0. |
| Host timing feedback (words 56–63: audio state, backlog, service time, completions) | All zero. |
| Packets submitted before a test switched to manual stepping (`verify_gpu.mjs` boots in Auto first) | Packet 0 carries `reset_request = 1` into freshly created, zeroed buffers. |
| Dispatch slots follow `autoSlots` from the GPU report | Always `JIT_SLOTS` = 30. |
| JIT pipelines install whenever the browser finishes compiling them | **Interpreter runs** send phase 5, so `pace_packet` and translation never run. **JIT runs** send the translator's phase, call `translator.update(request, ready)` after each packet, and wait for any requested compile to install or fail before sending the next packet. JIT changes then land on a fixed packet. |
| Mouse and keyboard events arrive asynchronously | Keys and absolute mouse positions are part of the recorded input words. |

The base fast path (`uop_compile` + `fast_exec`) runs in both modes; it is part of the
emulator, not the JIT. Only `translate.wgsl` and the generated kernels are switched off in
interpreter runs.

What is **not** neutralized, and why it doesn't matter yet: only one machine has been checked
(Apple M4 Max, Chrome over Metal). Float results (speaker filter, the DAC→RGB divide) could
round differently on another backend, so the pass criteria below allow for that.

## Scenarios

| Name | Input | Checkpoints |
| --- | --- | --- |
| `bios` | `disks/freedos.img` on A:, `disks/hdd.img` on C:, 30 packets | `post` (BIOS banner, kernel loading) |
| `dos` | Same disks. Boot to `A:\>`, `type c:\readme.txt`, `cputest`, `piano` + Z (C4), Esc, `paint` with two mouse-drawn waves | `dos-prompt`, `readme`, `cputest`, `piano-c4`, `paint` |
| `ems`, `latch`, `loops`, `pairs`, `tight` | `test/<name>.asm` assembled to a boot sector on an otherwise blank 1.44 MB floppy, run until HLT in the boot sector | `halt` |

The asm scenarios need NASM once. Their assembled `boot.bin` gets committed beside their
outputs so a replay needs no assembler (`NASM=/path/to/nasm node test/capture_golden.mjs
--only ems,latch,loops,pairs,tight`). **They have not been captured yet**: there was no NASM
on the capture machine. Until they are, the native harness checks them with the register
values in `verify_gpu.mjs` (also in `manifest.json` → `expect`).

## Files

Paths in the manifest are relative to this directory. A JIT run that produced a file identical
to the interpreter run points at the interpreter's copy.

- `manifest.json`
  - `host`: the fixed clock, cycles per sample (340), samples per packet (800), dispatch
    slots (30) and the frame size (640×480).
  - `files`: SHA-256 of `shaders/*.wgsl`, `main.js`, `translator.js`, `bios/bios.bin`,
    `disks/freedos.img` and `disks/hdd.img` as captured. If any of them changes, recapture
    the goldens and review the differences.
  - `capturedWith`: browser and platform.
  - `scenarios.<name>`: `floppy` (`file`, or `boot` for a boot sector padded with zeros to
    `bytes`), `hdd`, `expect` and `runs.interp` / `runs.jit`. Each run has `packets`,
    `inputs`, `trace`, `pcm`, `pcmSha256` and `checkpoints`.
- `<scenario>/<mode>.inputs.bin.gz`: the packets, gzip of `packets × 256` bytes. Each record
  is the 64 little-endian u32 words of `InputFrame` in `shaders/pc_cpu.wgsl`, exactly as
  written to the input buffer. Word 55 is the phase that was actually sent: always 5 in
  interpreter runs, and the host translator's phase in JIT runs. Words 59, 60 and 62 are f32 0.
- `<scenario>/<mode>.trace.jsonl.gz`: one JSON line per packet, after that packet ran:
  - `i`: packet index; `phase`: word 55 as sent.
  - `report`: the five u32 of the pacing report (`CompFinArgs.request, confirmed, slots,
    clock, samples`, bytes 24–43 of the `ind-comp-fin` buffer).
  - `regs`: `PcState` words 0–18: AX CX DX BX SP BP SI DI, ES CS SS DS, IP, FLAGS, halted,
    inhibit_irq, cycles lo/hi, instruction count lo.
  - `state`, `ram`, `vram`, `pcm`: the first 16 hex digits of SHA-256 of the whole 16 KiB
    `PcState` buffer, guest RAM `0..0x100000`, the 256 KiB VGA buffer, and this packet's
    800 f32 PCM samples.
- `<scenario>/<mode>.pcm.f32.gz`: every packet's PCM in order, little-endian f32,
  800 samples per packet at 48 kHz.
- `checkpoints[]` in the manifest, taken after `packet` packets: full SHA-256 of `state`, `ram`
  (0–1 MiB), `ems` (the 2 MiB EMS pool at 1–3 MiB of the memory buffer), `vram`, `floppy`
  (the first 2,949,120 bytes of the disk buffer), `hdd` (16 MiB from 3 MiB) and `frame`, plus
  `regs`, the 80×25 `text` from VRAM and `translated` (JIT confirmed).
- `<scenario>/<mode>.<checkpoint>.png`: `frame` as a PNG. `vga_render.wgsl` drew it into a
  640×480 `rgba8unorm` target with `crt_effect = 0`, and `frame` hashes those raw RGBA bytes.

## Replaying a run

1. Create the buffers zeroed, at the sizes in `main.js`: state 16 KiB, memory 3 MiB + 4 MiB + 16 KiB,
   VRAM 256 KiB, disk 19 MiB, uop cache 32 MiB, PCM 4096 floats.
2. Write `bios.bin` at memory 0xF0000. Write the floppy at disk offset 0, padded with zeros
   (a boot sector goes in the first 512 bytes of a 1,474,560-byte image), and `hdd.img` at
   3 MiB.
3. For each packet, write its 64 words to the input buffer and run the `main.js` packet:
   `cold_init`, then 30 times `compile_page` → `fast_main` (→ the base `fast_main` again
   while a compact kernel is installed) → `cold_step`, all indirect as in
   `encodeJitComputePass`, then `cold_finish`. Read the report, PCM, state, RAM and VRAM.
4. JIT runs: send your own translator's phase in word 55 (it should equal the recorded
   one), feed `report[0]` and `report[1]` to the translator after the packet, and finish
   any compile before the next packet.
5. Before the packet whose index is a checkpoint's `packet`, take the checkpoint.

## Pass criteria for the native harness

**Interpreter runs (phase 5) must be bit-exact.** This is the gate for every ported shader
except `translate`:

1. For every packet: `regs`, `report`, `ram` and `vram` equal the golden. Report the first
   packet and field that differs.
2. `state` equals the golden when the port keeps the `PcState` layout. The host already reads
   fixed offsets: 63, 253–265, 306 and 908.
3. At every checkpoint: `ram`, `ems`, `vram`, `floppy`, `hdd` and `state` are equal.
4. PCM: every sample's bits equal the golden. If a backend's float rounding differs, a
   max |Δ| ≤ 1e-6 per sample passes with a warning. Anything larger fails.
5. Frame: identical RGBA. A difference of ≤ 1 per channel on a backend with different
   float→unorm rounding passes with a warning. The checkpoint `text` must match exactly.

**JIT runs.** The JIT shifts cycle and instruction accounting slightly. In `dos`, packets
before the first full translation (packet 222) match the interpreter exactly. From then on
`regs` (cycles, instruction count, mid-loop registers) and per-packet `ram` differ from the
interpreter run. Every checkpoint's `ram`, `ems`, `vram`, `hdd` and `frame` still match the
interpreter run.

6. A port that keeps today's translator policy must reproduce the JIT golden exactly
   (criteria 1–5 against `runs.jit`, including the phase in word 55 and `report[0]` requests
   on the same packets).
7. A port whose JIT legitimately differs (the micro-op design in plan.md) must at least:
   match the interpreter golden until its first translated kernel is installed; at every
   checkpoint, match `ram`, `ems`, `vram`, `floppy`, `hdd`, `frame` and `text` of the
   interpreter run; and pass the functional checks below.

**Functional checks** (from `verify_gpu.mjs`, run on every platform):

8. `dos` / `cputest` checkpoint shows `Result: 10 passed, 0 failed.`
9. PIANO C4: packets 3–7 after the Z key-down packet (indices `piano-c4.packet − 18` to
   `− 13`) have peak > 0.05, rising zero crossings every 48000 × 4560 / 1193182 ≈ 183.4
   samples (±2), and 261.6 ± 1 Hz.
10. Each asm scenario halts in the boot sector (`CS = 0`, `0x7C00 ≤ IP < 0x7E00`) with the
    `expect` registers. With the JIT on, every scenario but `ems` and `latch` must also have
    translated code installed.
11. Real time, with the JIT and audio running, not replayed: Wolfenstein 3D averages at least
    30 page flips per second over 10 s, with no gap over 66.67 ms and no audio underruns
    (`verify_gpu.mjs --wolf`).
