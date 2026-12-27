# Plan: pc-shader on EACP + MakeASound, all shaders in the EDSL

## Goal

Port pc-shader from hand-written WGSL and browser JS to the EACP framework and MakeASound.
Every shader is written once in EACP's C++ shader EDSL and runs on all platforms:
Metal (macOS), D3D12 (Windows), Vulkan (Linux), and WebGPU in the browser. The web version
moves to the EDSL as well, as a build target. This fork is not connected to the live site.

## Status (2026-12-18)

- The native app runs on macOS (Metal), Linux (Vulkan) and Windows (D3D12), and boots
  FreeDOS. The EDSL web build boots FreeDOS in Chrome. Nothing deploys.
- Approach change: `tools/wgsl2edsl` translates all the WGSL (`pc_cpu`, `fast_exec`,
  `uop_compile`, `translate`, `speaker`, `vga_render`) to the EDSL mechanically, into
  `native/Kernels/Generated`. The app runs the generated kernels in main.js's order:
  cold_init, compile_page, fast_main, cold_step, cold_finish. The hand-written `PcCpuKernel`
  remains only in the spike.
- Results: replays are bit-exact on Metal, Vulkan and D3D12. E2E passes on Studio, Linux
  and Windows. Windows launches on precompiled DXIL. Older speed figures (not re-measured, the boxes were down): Windows 3.9-6
  MIPS, web on Studio ~1.9 MIPS.
- The JIT is on by default in the native app on macOS, Windows and Linux (2026-12-26). The
  interpreter runs until a kernel is ready and wherever the JIT cannot run. JIT replays of
  bios and dos are bit-exact against the web JIT goldens on Metal, Vulkan and D3D12. The
  EDSL web build has no JIT.
- JIT environment variables (native only):
  - `PCSHADER_JIT`: unset or 1 on, 0 off. Unset with `PCSHADER_TRANSLATED_EMPTY` or
    `PCSHADER_JIT_RECORDS` set is off, since those modes install nothing.
  - `PCSHADER_JIT_SWITCH_TREE=0|1`: the block switch as a tree of ifs. Default on for
    Vulkan/Linux, off for Metal and D3D12.
  - `PCSHADER_JIT_STATS=1`: logs compiles, installs and packet cost per kernel.
  - `PCSHADER_JIT_RECORDS=1|DIR`: dumps the micro-op records.
- Release speed, JIT off → on:
  - MIPS tight/pairs/loops: Studio 2.4/1.8/2.1 → 7.5/7.9/4.2; Linux 1.3/0.9/0.7 →
    6.0/6.4/1.6.
  - Wolf3D fps: Studio 24-26 → 38-41; Windows ~31 → 40-43; Linux 3.6-5.6 → 10-15.
- Details and numbers: `native/Spike/RESULTS.md`.

## Shape

- The whole emulator becomes EDSL compute and render programs: CPU interpreter, chipset,
  VGA, speaker, page compiler, fast executor, VGA renderer and the CRT scene.
- Static kernels are precompiled at build time with EACP's shader compiler: a metallib on
  macOS, DXIL/DXBC on Windows, SPIR-V on Linux. The web build ships WGSL, which the browser
  compiles itself.
- The JIT changes shape. Today `translate.wgsl` writes WGSL text on the GPU. In the port it
  writes a compact micro-op list. The C++ host builds an EDSL program from that list while
  the app runs, and EACP compiles it at runtime: Metal from source, DXC on Windows, glslang
  on Linux, and the browser's WGSL compiler on the web.
- Host logic (now `main.js`, `translator.js`, `monitor.js`, `audio-worklet.js`) moves to
  C++. QuakeEACP is the template: a GPU view, a keyboard table, and a MakeASound callback fed
  by a ring buffer.

## Already confirmed in EACP

- EDSL programs are recorded and emitted at runtime, so they can be built from data.
- Runtime compiling works on every backend: Metal from source, DXC/FXC on Windows,
  statically linked glslang on Linux, WGSL on the web.
- On Windows, DXC can be downloaded at runtime, and EACP keeps it in a per-user cache that
  all EACP apps share. An async fetch with progress and completion callbacks already exists,
  so a loading screen needs no EACP changes.
- The EDSL covers atomics, workgroup memory, barriers, the full set of bit operations,
  switch, loop, break and continue, functions, private arrays and custom workgroup sizes.
- EACP has an example of a waiting screen shown during slow shader compiles.
- Compile time is accepted.

## Phase 0: EACP gaps (land in EACP first)

- Functions that read and write module-scope workgroup and private state. 55 functions in
  `pc_cpu.wgsl` touch the shared state struct, and inlining all of them would blow up the
  main switch.
- Workgroup memory typed as a struct, or a clean pattern for flattening it into u32 arrays.
- `storageBarrier` and `workgroupUniformLoad`.
- `switchOn` taking a list of cases built at runtime, for JIT kernels. Done upstream (EACP
  #526, `SwitchCases`); pc-shader's pin 17d1b8b9 has it.
- Check whether `select` on u32 really works. An old ShaderToyEACP note says it doesn't, and
  the emulator uses about 650 of them.
- Optional: an on-disk pipeline cache so JIT kernels survive a relaunch.
- Optional: `Dxc::enableFromOnlineResourceAsync(onProgress, onDone)`, plus a README fix (the
  first launch no longer has to block).
- Status: done in EACP, except struct-typed workgroup memory (flattened to u32 arrays
  instead) and the on-disk pipeline cache. Both are optional.
- EACP gaps found along the way (not fixed yet):
  - no integer clamp
  - no `break` in the middle of a switch case
  - `a && f()` evaluates `f()` even when `f` touches shared state
  - workgroup memory is not zeroed, unlike WGSL
  - Mesa lowers switches to linear if-chains (tree-lowering proposal in
    `native/Spike/RESULTS.md`)
  - no async or callback GPU readback (the web build works around it)
  - the shader warm-up thread cannot use the device on the web
  - on D3D12 a switch with only a default clause never runs it
  - EACP's CPU executor gives wrong results when several switch clauses assign
    `threadId() + constant`
  - no non-blocking pipeline creation on the web (the pin calls `CreateComputePipeline`,
    not its async form); the web JIT needs it

## Phase 1: spike

- Port a small vertical slice to the EDSL: fetch and decode, a few ALU ops, port I/O and
  text-mode rendering. Boot to the BIOS screen on macOS.
- Measure dispatch and readback cost per 13 ms packet, and compare speed with the current
  web version.
- Status: done (`native/Spike`).

## Phase 2: core port

- Port `pc_cpu`, `speaker`, `uop_compile`, `fast_exec`, `translate` and `vga_render` file by
  file. Each gets a parity test against the web version on the same asm programs.
- C++ host:
  - GPU buffers
  - the 256-byte input packet
  - the 20-byte report and PCM readback ring
  - disk load and save
  - BIOS, disks and assets embedded with `res_embed`
- JIT: micro-ops go to the host, which builds EDSL kernels and compiles them on a worker
  thread, then swaps in the new pipeline.
- Startup:
  - The emulator boots straight away on the precompiled interpreter. JIT code switches in as
    it's ready, as the web version already does.
  - On Windows, the first launch shows the loading screen while DXC downloads with the async
    fetch, then points EACP at that copy and loads it. If the download fails, stalls or is
    skipped, the precompiled interpreter runs without the JIT.
  - EACP's waiting-screen example (with a progress bar) covers anything that has to block,
    such as a first launch with no precompiled kernels or the FXC fallback.
  - Done (orch/async-dxc): packets are submitted asynchronously, and the app opens on a
    loading screen while the kernels compile off the main thread (`App/KernelLoader.h`;
    numbers in `native/Spike/RESULTS.md`). FXC cannot build the full interpreter in 30
    minutes, so it is no real fallback. Runtime DXC cost ~20 s per launch, hence the
    precompiled DXIL below.
- Status: partial.
  - Done: all six WGSL files, through `wgsl2edsl` rather than by hand. Parity tests. Native
    host with pacing, async packets on a 4-slot ring, GPU-side ingest, pacing and speaker,
    and a headless mode. Loading screen with background kernel compile. Async DXC download.
  - Done: the JIT, on by default natively (`PCSHADER_JIT=0` turns it off). Built in order:
    - The translated FastExec variant and hook (`wgsl2edsl --variant/--hook`).
      `PCSHADER_TRANSLATED_EMPTY=1` is verified against web goldens in
      `test/golden-translated-empty` (web capture mode `?capture&translated-empty`).
    - `translate.wgsl` writes a micro-op record stream next to its WGSL tokens (spec
      `shaders/translate_records.md`). The web text output is unchanged.
      `PCSHADER_JIT_RECORDS=1|DIR` dumps the records.
    - `JitFastExec<COMPACT>` builds the block switch in EDSL from the records, a
      statement-for-statement port of translate.wgsl's emit code. Install works like the
      web's activate(), with compact mode, a 3-slot cache and an epoch.
    - `JitCompiler` compiles asynchronously on a worker with its own device and swaps at a
      packet boundary. Replays run it synchronously. Replaced kernels are freed after
      in-flight packets finish. The web's 512 KiB size guard is computed from tokens.
    - The block switch is a tree of ifs on Vulkan/Linux, which makes the JIT faster than the
      interpreter there.
    - On Windows the JIT needs DXC (`App/DxcForJit.h`). The app loads a cached copy at
      launch. Without one, the first launch keeps the loading screen up while DXC downloads
      and then has the JIT at once. An error, 15 s without progress or Esc starts the
      interpreter instead; the download goes on in the background for the next launch.
      A cached copy that does not load is deleted and downloaded again.
      For tests, `PCSHADER_DXC_DIR` replaces the cache directory and `PCSHADER_DXC_URL` the
      release URL.
  - Left (JIT): a persistent cache of translated kernels. Windows spends 11-19 s compiling
    per Wolf3D run, and the same kernels recur. Wolf3D e2e still fails its max-gap check
    with the JIT on or off, plus one underrun that also happens with it off (probably at
    startup).
  - Done: precompiled DXIL at build time. The Windows build embeds the interpreter kernels'
    DXIL, so they need no DXC at launch (kernels in ~1 s instead of 60-85 s, with
    the JIT on or off). Runtime DXC remains the fallback when the blobs are missing or stale.
  - Fixed: the D3D12 divergence. `pc_cpu` bound 9 storage buffers and D3D12's root
    signature dropped the 9th. `wgsl2edsl` now emits one kernel per entry point, binding
    only the buffers it uses, and refuses more than 8. Windows replays are bit-exact.
  - Fixed: the parity "regression" was missing gitignored goldens
    (`native/Parity/data/golden`, 73 MB, made by `native/Parity/reference/capture.mjs` on
    the Studio). With them, parity passes on Vulkan and D3D12.
  - Fixed: disks mounted during the loading screen survive startup.
  - Left: Linux speed. With the JIT off it is about 1.9-3x slower than Studio in MIPS. With
    the JIT and its switch tree Wolf3D runs at 10-15 fps, still below the 30 fps target.

## Phase 3: audio and input

- MakeASound at 48 kHz. Port the worklet's 16k ring as an SPSC ring buffer, keeping
  pre-roll, underrun reports and playback counts, which drive emulator pacing. Mix in the
  degauss and button sound effects.
- A table from eacp `KeyCode` to the emulator's key IDs. Pointer lock with `rawDelta` for
  the mouse. Release held keys when focus is lost.
- Native file picker and file drop for disk images. Save A: and C: to files.
- Status: mostly done. Audio, pacing and keyboard work. Left: verify the file picker, file
  drop and disk save.

## Phase 4: CRT scene

- `monitor.js` rewritten in the EDSL: procedural case geometry, 4x MSAA plus depth, and the
  tube shader (curvature, scanlines, glow, degauss).
- Baked textures replace the reflection video and the Canvas2D labels.
- Bezel buttons are hit-tested natively. GitHub and magazine links open in the system browser.
- Status: done. The CRT scene is in the EDSL with baked textures and bezel buttons; VGA
  output comes from the generated `vga_render`.

## Phase 5: tests and platforms

- A headless native test harness reusing `test/*.asm` and the `verify_gpu.mjs` pass
  criteria: CPUTEST 10/10, PCM waveform, and Wolf3D at 30 or more flips a second with no
  underruns.
- macOS first, then Windows (`win` builds, `win-desktop` tests), then Linux.
- Status: mostly done. The E2E suite (`native/Tests/E2E`) and the golden replay test pass on
  Studio, Linux and Windows. Left: the Wolf3D e2e check. It fails even with the JIT
  off: max frame gap 1-10 ms over the 66.67 ms limit, and one underrun, probably at startup
  (counted from audio start, including the 4 s warm-up). The fps target itself is met with
  the default JIT on Studio (38-41 fps) and Windows (40-43); Linux reaches 10-15.

## Phase 6: web version on the EDSL

- Build the browser version from the same EDSL source with EACP's web target: WebGPU,
  MakeASound's Web Audio backend, and an AudioWorklet thread as in QuakeEACP's web build.
- The web build is a build target only. Verify it locally and in tests; nothing deploys.
- This fork is not connected to the live site. There is no GitHub Pages switch-over here.
- The existing WGSL web version stays as the baseline: the EDSL web build must pass the
  same tests and match its speed.
- Remove the old WGSL and JS only once the EDSL web build passes and matches that baseline.
- Status: partial. `scripts/build-web.sh` builds it, `scripts/serve-web.mjs` serves it and
  `scripts/check-web.mjs` boots FreeDOS headless in Chrome, and `test/verify_gpu.mjs
  --edsl` passes 8/8 through the `window.__pcDebug` hook. Speed against the WGSL version:
  tight loop 2.2 vs 34 MIPS; Wolf3D under load 8.7 vs 18 MHz (0.48x). Closing the gap needs
  the JIT, which is not ported to the web build yet: it needs non-blocking pipeline
  creation on the web, which EACP's pin does not offer (Phase 0 gap). Open: an idle (HLT) guest costs as much GPU time as a running one. The old WGSL
  and JS stay.

## Risks

- If the EDSL's generated code is slower than the hand-written WGSL, the interpreter loop
  is where it shows, on both native and web.
- DXC needs a GPU with Shader Model 6. Without it, FXC is used, which is slower but still
  works.

## Open questions

- Is the magazine in scope for the native app, or does it stay web-only? Still open.

## References

- EACP: `~/Code/eacp` (GPU docs: `Lib/eacp/GPU/README.md`)
- MakeASound: `~/Code/MakeASound`
- Templates: `~/Code/QuakeEACP` (GPU view, input, audio, web build) and `~/Code/Mario-EACP`
  (CMake package finders)
