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

## Performance pass (orch/perf, 2026-12-17)

### Web baseline, same Studio

`node native/Spike/web/interp_drive.mjs 80 800 2000` (headless Chrome 159, WebGPU on Metal,
adapter apple/metal-3) runs `shaders/pc_cpu.wgsl` + `speaker.wgsl` as main.js builds them, on
the same spin boot sector, one 800-sample dispatch per packet, 100 measured packets:

| WGSL kernel | 80 cps | 800 cps | 2000 cps |
|---|---|---|---|
| `nofast` (run_fast_burst disabled: the pure interpreter, what PcCpuKernel ports) | 0.742 MIPS, 25.8 ms/packet | 0.756 | 0.757 |
| `normal` (as shipped: interpreter + run_fast_burst) | 1.869 MIPS, 10.3 ms/packet | 1.957 | 1.958 |

(At 800+ cps both are capped by the 128-instructions-per-sample safety limit: 102400
instructions a packet.) So the EDSL interpreter was never slower than the WGSL one: it was
~8% faster than the WGSL interpreter (0.81 vs 0.75). The web's 2.4x lead comes from
`run_fast_burst`, the fast path inside pc_cpu.wgsl's `main` that keeps IP, flags and segment
bases in locals, fetches instruction bytes a word at a time and computes flags lazily.

### What the generated MSL shows

`pc-spike --dump-shaders DIR --dump-only` (new: exits before building the pipeline). The MSL
mirrors the WGSL one function to one function; the switch, select and loop shapes are the
WGSL's. The cost is that every HotState access is a threadgroup load or store (`s0[16u]` for
IP, `s0[17u]` for flags...), in long dependent chains: fetch8 alone reads CS base and IP from
threadgroup memory, stores IP back, then loads memory. One finding in EACP's recording: a
`ShaderFunction` call that touches module or shared state is recorded as a statement ahead of
the condition it appears in, so `a && f()` always runs `f()` (the packet loop ran
`pic_pending_irq` after every instruction). Fixed here by nesting the `ifThen`.

### Changes (all behaviour-preserving)

- `HotStorage::Split` (`--split-hot`): the HotState words only ever indexed by a constant
  become module-scope private scalars (`moduleVar`), which Metal keeps in registers; the words
  indexed at run time (registers, segment registers and bases, PIT counters) stay in workgroup
  memory. `segOverride` and `eaOff` stay in workgroup memory too (below).
- Instruction-fetch window (Split only): fetch8 reads from two memory words held as scalars
  and reloads them (two independent loads) only when IP leaves them; fetch16 is two fetch8s.
  Every store into those words invalidates the window, so fetches see memory as it is.
- `pic_pending_irq` only when halted, after each instruction (above).
- Default storage: Split on Apple and Windows, Workgroup elsewhere (`defaultHotStorage`).

Parity: BIOS boot (60 packets at 80 cps) and a 300-packet FreeDOS boot at 800 cps
(`--floppy disks/freedos.img`, 30,025,073 instructions to the FreeDOS menu) give the same
instruction counts, CS:IP at every logged packet and screen text as the main-branch kernel.

### Results (`--spin`, 800 samples at 80 cps, busy packets)

| Platform | Before (workgroup) | After (default) | Other variants | Pipeline build |
|---|---|---|---|---|
| Studio, M4 Max, Metal | 0.79-0.83 | **1.50-1.63** (Split + window) | Split without window 1.41-1.56; workgroup + window 0.75 | 0.6 s -> ~22 s (cold; OS cache afterwards) |
| mbp-linux, M1 Max, Vulkan (Mesa, Asahi) | 0.17 | 0.17 (Workgroup) | Split 0.12-0.13; workgroup + window 0.16 | 6 s |
| win, RTX 5070 Ti, D3D12 (DXC; run on win-desktop) | 2.43 | **3.00** (Split + window) | - | 74-102 s (DXC + driver) |

FreeDOS boot (300 packets at 800 cps) on the Studio: 0.62 -> 0.86 MIPS. The 80 cps busy packet
drops from 23.3 ms to ~12 ms, so the interpreter alone now keeps real time to ~5 MHz emulated
on the Studio. Web shipped kernel on the same machine: 1.87-1.96 MIPS.

On FXC (the spike's default on Windows) the pipeline did not finish building in 15 minutes;
`--dxc` (new) loads DXC from eacp's cache.

### Why `--private-hot` kills the Metal compiler

Bisected with Split over subsets of words (each failure costs ~3 minutes): every word can be a
private scalar except `segOverride`. With it as a register, AGXMetalG16X compiles for more than
three minutes and its XPC service dies (XPC_ERROR_CONNECTION_INTERRUPTED), every time; with
it in workgroup memory the same kernel builds in 3-22 s. segOverride is set to a constant
(none, or 0..3 by a prefix) inside the prefix loop at the top of cpu_step and read only as a
dynamic index into the segment-base array. The likely mechanism is jump threading / tail
duplication on that constant-valued variable, cloning the 3000-line cpu_step body once per
value; `--private-hot` puts it (with everything else) in a private array that Metal promotes to
registers, so it hits the same blow-up. eaOff as a scalar builds but is slower (1.43 vs 1.56).
This is a Metal compiler limit, not EACP's codegen: the emitted MSL is plain. Nothing to
change in EACP; the kernel keeps segOverride in workgroup memory.

### The generated kernel (native/Kernels/Generated/PcCpu.h, `--generated`)

`pc-spike --generated` runs the wgsl2edsl translation of the whole pc_cpu.wgsl `main`
(interpreter + run_fast_burst + speaker) with the buffers and input words of interp.html:

At first it never reached the boot sector (CS:IP stuck in 0241:xxxx on every backend). Two
translator bugs, found by diffing per-packet registers against the WGSL at a few instructions a
packet (`pc-spike --generated --spin --trace` vs `node native/Spike/web/trace.mjs`):

- **`let` was lazy.** An EDSL expression is evaluated where it is used, so a WGSL `let` over
  mutable state re-read that state at each use. In `main`, `disk_exec_cmd(cmd)` read the command
  after `p_disk_cmd_req = 0` (so no disk read ever happened), and `orig_p61` compared port 61 with
  itself. wgsl2edsl now makes such a `let` a `var()` snapshot where it is declared (lets over
  constants, parameters and read-only buffers stay expressions).
- **Workgroup memory was not zeroed.** WGSL zero-initialises `var<workgroup>`; Vulkan, D3D12 and
  Metal do not, and HotState has fields `load_hot_state` never sets. Metal happened to start at
  zero; on Mesa (Asahi) the kernel ran on garbage and hung until the driver killed it, so most
  packets left the reset state behind. Every generated compute entry now clears its workgroup
  memory first.

`native/Parity/PcCpuParity` (`-DPARITY_COMPILE_PC_CPU=ON`) now checks it: 1000 packets of a few
instructions, then 30 of 800 samples into the boot sector; registers after every packet, and
memory, VRAM and PcState at the end, are bit-exact against the WGSL on Metal, Vulkan and D3D12.

`--spin`, busy packets (MIPS; 80 cps is time-budgeted, 800 cps hits the 102400-instruction cap):

| Platform | Generated, 80 / 800 cps | Hand-written (default), 80 / 800 cps | Web shipped kernel | Generated pipeline, cold / cached |
|---|---|---|---|---|
| Studio, M4 Max, Metal | 1.82-1.91 / 1.90-1.97 | 1.65 / 1.70 | 1.87 / 1.96 | 1.1 s / <10 ms (hand-written ~22 s cold) |
| mbp-linux, M1 Max, Vulkan | 0.37 / 0.38 | 0.18 / 0.09 | - | 13.2 s / 35 ms |
| win, RTX 5070 Ti, D3D12 (DXC) | 2.00 / 3.90 | 3.04 / 3.22 | - | 139-257 s / 7.4 s |

FreeDOS (`--floppy disks/freedos.img`, 300 packets at 800 cps) reaches the same FreeDOS screen
with 4.3M instructions instead of the hand-written kernel's 30M: the WGSL `main` skips HLT idle,
VSync polls and keyboard waits in O(1), which the hand-written port does not.

### Why linux (Asahi) is 5-10x slower than the Studio (orch/linux-perf, 2026-12-17)

mbp-linux runs on the GPU (Mesa 26.2.6 Honeykrisp, kernel 7.2.12 asahi 16K, not llvmpipe).
Release build, `pc-spike --generated --spin`: 0.38 MIPS (packet p50 267 ms), Studio 1.90.

**Cause: Mesa turns every `switch` into a linear chain of ifs.** Mesa's SPIR-V front end
lowers `OpSwitch` to one `if (sel == case)` per case in order (NIR has no switch or jump table),
and each test sits after the previous case's body, so reaching case k costs k compares and up to
k instruction-cache misses. Metal compiles the same switch to a jump table or tree.

`--micro` (new; one thread, ns per iteration, Mesa / Metal):

| loop | linux (M1 Max, Mesa) | Studio (M4 Max, Metal) |
|---|---|---|
| dependent load, 64 words / 16 MB | 45-58 / 380-434 | 40-42 / 241-262 |
| dependent ALU (mad) | 28.6 | 12.7 |
| switch, 4 cases x 64 ops | 493 | 351-355 |
| switch, 256 cases x 64 ops (same work, 64x the code) | **34,400** | 1,321 |
| switch, 256 cases x 1 op | 1,526 | 234 |
| balanced if-tree, 256 cases x 64 ops | **2,059** | 1,343 |
| balanced if-tree, 256 cases x 1 op | 608 | 161 |

Straight-line code and memory are 1.1-2.2x apart (the hardware gap); a large switch is 26x
apart, and the same cases behind a balanced if-tree bring Mesa back to 1.5x of Metal (Metal does
not change). In the real kernel, `--spin-op HH` (new: 64 copies of one opcode and a JMP), the
hand-written Workgroup kernel (its 256-way opcode switch is the dispatch):

| opcode | linux | Studio |
|---|---|---|
| 40 (INC AX) / 90 (NOP) / F8 (CLC) | 0.49 / 0.48 / **0.06** MIPS | 1.02 / 1.09 / 0.94 MIPS |

The generated kernel's fast burst dispatches on the high nibble (16 cases) and is flat by opcode
(0.60-0.65 MIPS on linux, 2.1-3.1 on the Studio): its 5x gap is most likely the other switches
on the path (ALU flags, conditions, cpu_step's 256-way switch whenever the burst falls back) and
code size, not yet measured one by one (AGX shaderdb: 215k instructions, 1.4 MB, vs 1.0 MB Workgroup and 2.0 MB
Split, which is why Split is slower than Workgroup here and faster on Metal).

Ruled out: register spilling (`AGX_MESA_DEBUG=shaderdb`: 26 spills / 2 fills, 400 B scratch in
the generated kernel; none in the hand-written ones), robustness (eacp enables none), memory type
(both Honeykrisp types are device-local; storage buffers are host-visible coherent), dispatch
overhead (a packet is 267 ms). SPIR-V optimisation: eacp runs glslang with the optimizer off and
without SPIRV-Tools, but the switch lowering happens in Mesa after that, so spirv-opt would not
help. dmesg shows 91 "GPU timeout" recoveries earlier today (not during these runs).

Fix: emit large switches as balanced if-trees (or a two-level switch on the high and low bits)
for Vulkan. Best placed in eacp's GLSL emitter (all users, all Mesa drivers) or in wgsl2edsl for
pc_cpu only; upstream Mesa would need a switch lowering by binary search in vtn.

### Switches as if-trees (orch/switch-tree, 2026-12-17)

**Lowering (tools/wgsl2edsl).** Every WGSL switch with 2+ case values is emitted in both
forms: its clause bodies become named C++ lambdas, called from the usual `switchOn` and from a
balanced binary if-tree, and `PcShader::Wgsl::switchTree(caseValues)` (Wgsl2EdslSupport.h) picks
one when the kernel is recorded. The tree: the selector is snapshotted into a `var`; the case
values (multi-value cases included) are sorted into segments of the u32/i32 range, contiguous
values of one clause merged into a range and the gaps given to `default` (or to nothing); then
`ifThen(sel < bound, low, high)` splits the segment list in half recursively, so a leaf needs no
equality test and a value costs about log2(segments) compares. A clause body longer than 6 lines
that the tree would reach from several leaves (a scattered multi-value case, a default between
sparse cases) is not duplicated: its leaves set a clause number, and a second small tree over
that number runs it once. WGSL clauses never fall through, so this is exact; the mid-clause
`break` flags are produced before either form, inside the shared bodies. The selection is a C++
`if` in the recorded kernel, so one generated header serves every backend:
`WGSL2EDSL_SWITCH_TREE=<n>` (env) or `switchTreeMinimum() = n` uses trees for switches with more
than n case values (0 = never); the default (`WGSL2EDSL_SWITCH_TREE_DEFAULT`) is 1 on Linux
(Vulkan) and macOS (Metal) and 0 on Windows (D3D12). `--switch-tree-floor` (default 1) is the
translator's own cut-off for emitting the dual form. pc_cpu has 15 switches: 123, 16, 15, 8, 10
x 7 and 4 case values.

The two-level switch (16 x 16 on the high and low bits) was measured with `--micro` mode 4 and
not adopted: Mesa 4,364 / 748 ns (256 cases x 64 / x 1 op) against the tree's 2,081 / 621 and
the flat switch's 34,444 / 1,530; Metal 1,323 / 226, the same as its flat switch. It still pays
Mesa's linear chain twice (up to 16 + 16 compares), the tree 8.

**Parity.** PcCpuParity (registers after each of 1030 packets, then memory, VRAM and PcState)
is bit-exact with trees on every switch (`WGSL2EDSL_SWITCH_TREE=1`, also 4 and 8) and without
(0) on Metal (Studio), Vulkan (mbp-linux) and D3D12 (DXC, `PARITY_DXC=1`, win-desktop).
PcCpuCompile (pc_cpu entries, fast_exec, uop_compile, translate) builds valid pipelines with
trees on Metal. PcShaderParity's speaker and vga kernels have no switches and their generated
headers are unchanged; they pass on Metal, and fail on Vulkan and FXC (speaker record,
text80_crt) exactly as without this change.

**Speed** (`pc-spike --generated --spin`, MIPS; 800 cps hits the instruction cap, 80 cps is
time-budgeted; `--spin-op HH` at 800 cps; two interleaved rounds each, which agreed within
0.01-0.02 on Metal and Mesa and ~0.2 on D3D12):

| | 80 cps | 800 cps | op 40 | op 90 | op F8 |
|---|---|---|---|---|---|
| mbp-linux, Vulkan (Mesa), switches | 0.37 | 0.38 | 0.60 | 0.62 | 0.65 |
| mbp-linux, trees > 8 values | 0.53 | 0.64 | 0.92 | 1.14 | 1.16 |
| mbp-linux, trees > 4 values | 0.62 | 0.65 | 0.94-0.95 | 1.06-1.15 | 0.94-1.16 |
| mbp-linux, **trees > 1 value (default)** | **0.65** | **0.69** | **0.95** | **1.15** | **1.16-1.17** |
| mbp-linux, trees > 16 values (only the 123-way; one round) | 0.36 | 0.37 | 0.55 | 0.59 | 0.62 |
| Studio, Metal, switches | 1.83 | 1.90 | 2.13-2.14 | 3.04-3.09 | 3.01 |
| Studio, trees > 8 values | 1.80-1.81 | 1.88 | 2.16 | 3.16 | 3.17 |
| Studio, **trees > 1 value (default)** | **1.93-1.94** | **2.01-2.02** | **2.26-2.27** | **3.11** | **3.11-3.12** |
| win, D3D12 (DXC), **switches (default)** | 3.85-3.86 | 4.08-4.09 | 5.27-5.30 | 6.29-6.31 | 5.44-6.09 |
| win, trees > 1 value | 3.87 | 4.05-4.07 | 4.69-5.09 | 6.44-6.45 | 5.61 |

Mesa: 1.6-1.9x on every workload, and the
small switches matter as much as the 123-way one: trees on that one alone change nothing, and
each lower cut-off helps. Linux is still 2.4-2.9x behind the Studio (0.69 vs 2.01), down from
5x; the straight-line micro loops are 1.1-2.2x apart, the rest is likely code size (i-cache).
Metal: 3-6% faster with trees everywhere, slightly slower with trees on only the large switches.
D3D12: no change beyond noise, so it stays off there.

Pipeline builds (pc_cpu `main`): Mesa cold (`MESA_SHADER_CACHE_DISABLE=true`, empty eacp cache)
11.5 s with switches, 14.1 s with trees; cached 35-40 ms either way. Metal cold 1.35 s with trees
(1.1 s before); cached < 10 ms. DXC + driver cold 226-244 s with trees (139-257 s before); warm
(DXC compiles every launch, the driver caches) 18-20 s against 13.5-14.5 s. Recorded MSL grows
353 KB -> 431 KB, GLSL 340 KB -> 417 KB (mostly nesting indentation).

**An eacp equivalent (proposal; eacp not modified).** The same transform belongs in eacp's
shader graph, where every user and every Mesa driver gets it:

- Where: lower `switchOn` in the GLSL (Vulkan) emitter, or as a graph pass before emission
  gated per backend, keeping MSL/HLSL as they are unless measured (Metal gains a few percent).
- How: the switch node already holds its clauses as bodies and int64 case values. Snapshot the
  selector in a temporary, build the sorted segment list (ranges, default in the gaps), emit
  nested `if (sel < k) {...} else {...}`, and for clause bodies reached from several leaves either
  emit them once behind a clause-number temporary (as above) or, since GLSL has no goto, inline
  them when they are small.
- Semantics to keep: a `breakLoop()` inside a clause must still leave the enclosing loop (inside
  an `if` it does naturally, unlike inside a GLSL `switch`), `returnEarly()` unchanged; eacp's
  switches have no fallthrough, so no extra state is needed.
- Knob: a device or pipeline option (`switchLowering = native | tree`, with a minimum case
  count), defaulting to tree on Vulkan; eacp could pick it per driver from
  `VkPhysicalDeviceDriverProperties` (Mesa drivers: Honeykrisp, RADV, ANV, NVK, Turnip) since
  proprietary Vulkan drivers may keep jump tables.
- Test: an eacp GPU test that a 256-case `switchOn` and its tree form produce identical results
  for all selector values, including negatives, gaps and default, on every backend.

Upstream Mesa: `vtn_handle_switch` (spirv_to_nir) emits one `if` per case; a binary-search
lowering there for switches past ~8 cases would fix every SPIR-V producer.

## The app (`PcShader --smoke`)

Runs over ssh on the Studio (it opens its window on the logged-in desktop). orch/async-dxc,
2026-12-17:

| | before (61937a2, synchronous packets) | after (asynchronous packets) |
|---|---|---|
| `--smoke 600` | 600 refreshes in 39.1 s (15 Hz), 2352 packets, 2 underruns | 600 refreshes in 10.0 s (60 Hz), ~600 packets, 2 underruns |

Each packet is now one command buffer from a ring of four slots (Host/Gpu/GpuCore.h): host
writes are staged and copied in by the packet's own command buffer, the report and PCM are
copied into the slot's readback buffer, and completions are delivered in order from the next
refresh's poll. The guest's speed is the GPU's either way (~0.6 MIPS before orch/perf); the
window no longer waits for it. The underruns are both in the first second (audio starts before
the first packet lands).

### Startup (App/KernelLoader.h)

The Split interpreter's pipeline is slow to build on a cold cache, so the window opens on a
loading screen (LoadingCore: a progress bar on the tube, the stage in the title) while the
libraries compile on a ShaderWarmUp worker and a worker with its own `GPU::Device` builds the
pipelines, which leaves the system cache to serve the main thread's `prepare()`.

| | cold | warm (second launch) | window while loading |
|---|---|---|---|
| Studio, Metal | 28.4 s, `prepare` 7 ms | 0.0 s | 59.9 Hz |
| win (D3D12, DXC -O1) | 94.5 s, `prepare` 69 ms | 7.8 s (the DXC compile, which eacp caches in memory only), `prepare` 60 ms | 32 Hz (the session's rate; 32 Hz after too) |
| linux (Asahi, Vulkan), headless | pipelines 5.4 s | 15 ms | - |

Windows compilers, `--headless --dxc --dxc-args <level>` (libraries on the worker, then
`prepare` on the main thread, which is where D3D12 builds the pipeline state):

| DXC level | DXC (HLSL to DXIL) | pipeline state (driver) | guest MIPS (1 s run) |
|---|---|---|---|
| -O0 | 12.4 s | 122.4 s | 0.09 |
| -O1 (eacp default) | 16.0 s (20.0 s warm) | 83.2 s cold, 0.37 s cached | 1.4-2.1 |
| -O3 | 13.4 s | 64.4 s | 0.9 |

FXC: the app before this branch (Workgroup interpreter, no DXC) was still in FXC after 30 min at
1.3 GB and was stopped; orch/perf saw the same for Split. FXC is not a usable fallback for the
full interpreter; precompiling DXIL at build time (`eacp_add_precompiled_shaders`, BACKENDS
dxil) would remove both the download and the per-launch DXC compile.

Precompiled DXIL (orch/precompiled-dxil): on Windows, `pcshader-kernels` embeds the DXIL of
the six generated kernels (`Kernels/KernelShaderSet.cpp`, compiled by the build's DXC at -O1),
and KernelLoader skips DXC altogether when every kernel's blob is there
(`interpreterKernelsPrecompiled`). A stale or missing blob falls back to runtime DXC as before.
PcShader.exe Release on win-desktop (RTX 5070 Ti), "kernels ready" from launch:

| build | launch 1 | launch 2 |
|---|---|---|
| precompiled DXIL | 1.3 s (prepare 496 ms) | 1.1 s (prepare 453 ms) |
| `-DEACP_PRECOMPILE_SHADERS=OFF` (runtime DXC, the fallback) | 58.7 s | 84.2 s |

E2E (`ctest -L e2e -LE slow`, 10 tests) passed with the blobs, 1.2-9 s each against ~10 s
each before.

With the per-entry-point kernels (orch/integrate), KernelShaderSet.cpp lists PcCpuColdInit,
ColdStep and ColdFinish; Release on win-desktop: "kernels precompiled (DXIL), DXC not
needed", kernels ready in 1.1 s on both of two launches (prepare 440-445 ms). MSVC builds
`pcshader-kernels` with /bigobj (Generated/PcCpu.h exceeds the default COFF section count).

## Speaker/VGA parity "regression": missing goldens (resolved)

Reported: Parity/speakerStepMatchesTheWgsl and the text80_crt VGA scenario fail on Vulkan and
Windows FXC at 0f7bcd1, though they passed at the 4b65283 merge. Cause: the checkouts that
failed had no `native/Parity/data/golden/*.bin`. Those files are gitignored (73 MB; only
their hashes, `goldens.txt`, are committed) and are made by
`node native/Parity/reference/capture.mjs` on the Studio (headless Chrome, WebGPU on Metal).
With them copied in, PcShaderParity passes on Vulkan and D3D12. 9316fc3 was not the cause.
Now a missing golden folder fails with a message saying how to regenerate it, and `ctest` runs
the test (Parity/CMakeLists.txt enables testing).

## The app on the generated kernels (orch/gen-switch, 2026-12-17)

The app's GPU core now runs the generated kernels on main.js's packet path
(Kernels/InterpreterKernels.cpp): cold_init, `slots` x {compile_page, fast_main, cold_step}
(indirect), cold_finish. Pacing (pace_packet/auto_clock), key ingest and the speaker run on
the GPU as on the web; vga_render reads the real state buffer. The hand-written adapter,
VgaStateBridge, PcIngestKernel and the host AutoClock are gone (PcCpuKernel stays for the spike).

Golden replay (`node test/replay_native.mjs --app <PcShader> --scenario bios|dos`, CTest
`GoldenReplay.*`): every packet's registers and report, every PCM sample, and every
checkpoint's state, RAM, EMS, VRAM, disks, frame and text are **bit-exact** on Metal (Studio)
and Vulkan (Asahi), bios (30 packets) and dos (402 packets, CPUTEST 10/10, piano, paint).

**D3D12 (win, DXC) diverges from packet 0**: fast_main exits to the cold path after a few
instructions and cold_step stops being dispatched (bisected with per-slot state dumps; uops
from compile_page are identical, the cold-only path matches Metal). Same with DXC -Od and
with fast_main dispatched directly. Programs still run correctly (CPUTEST 10/10, E2E passes)
on the slower cold path.

Fixed (orch/buffer-slots): the cause was the 9th storage buffer. The one `pc_cpu` kernel
declared all nine buffers its entry points use between them, and the D3D12 root signature
holds eight, so the 9th was silently dropped. `wgsl2edsl` now splits a multi-entry module
into one kernel per entry point (PcCpuMain, PcCpuColdInit/ColdStep/ColdFinish,
TranslateScan/Generate/Expand), each binding only the buffers it uses, as WebGPU's auto
layout does, and fails generation for a kernel with more than eight. The golden replays
(bios, dos) are now bit-exact on D3D12 as well.

Studio (Metal): headless 900 packets in 6.8 s (2.2x real time); `--smoke` 1200 refreshes in
20.0 s, 1207 packets, 3 underruns; Wolfenstein 3D 24 fps (hand-written: ~5).

Disk mount (orch/disk-mount): a disk mounted during the loading screen was replaced by the
default disks when the GPU core took over. Machine::setCore now carries the mounted disks
over and the new core only reloads the BIOS (MachineTests covers it).

## The EDSL web build under test (orch/web-debug, 2026-12-17)

`window.__pcDebug` (App/Web/DebugHook.*, `?debug`) exposes the machine to the same checks
the WGSL page offers, so `node test/verify_gpu.mjs --edsl` runs against the EDSL build:
**8/8 pass** on Studio (Chrome, WebGPU on Metal), CPUTEST 10/10 included.

Speed against the WGSL web version (Studio): tight loop 2.2 MIPS vs 34; Wolfenstein 3D under
load 8.7 MHz vs 18 (0.48x). Closing the gap needs the JIT. Open: an idle guest (HLT at the DOS prompt) costs as much GPU time per packet
as a running one on the EDSL web build.

## The JIT on by default (2026-12-26)

`PcShaderE2E wolf`, Release, page flips per second:

| Box | JIT off | JIT on |
|---|---|---|
| Studio (Metal) | 24-26 | 38-41 |
| Windows (D3D12, DXC) | ~31 | 40-43 |
| Linux (Asahi, Vulkan) | 3.6-5.6 | 10-15 |

- **Switch tree:** the Linux figure needs the translated kernels' block switch as a tree of
  ifs (`PCSHADER_JIT_SWITCH_TREE`, on by default there only). Without it the JIT gets
  2.8-3.5 fps, slower than the interpreter.
- **Tried and removed:** bringing the previous translated kernel back while its replacement
  is built ("JIT resume"). It gained no fps, and the Windows menu got 13% slower.
- **Next:** Windows spends 11-19 s compiling per run, and the same kernels recur. A
  persistent cache of translated kernels is the suggested next step.
