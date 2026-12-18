# GPU-PC — IBM PC (8086 / VGA) Emulator in WebGPU Shaders

An IBM PC (Intel 8086/80186 + VGA + PC Speaker + Mouse + Disks) emulator running **100% inside GPU shaders** (WebGPU WGSL compute & fragment shaders).

The host handles raw I/O and WebGPU pipeline management. All x86 instruction fetch/decode/execution, BIOS firmware execution, VGA register/planar memory logic, PIC/PIT/PPI/UART/mouse/disk DMA controllers, and 48 kHz PC Speaker audio synthesis run directly on the GPU.

---

## Architecture

### 100% GPU Execution (`shaders/`)
- **[`shaders/pc_cpu.wgsl`](../shaders/pc_cpu.wgsl)** — Single-workgroup WebGPU compute shader implementing the entire IBM PC motherboard:
  - **Intel 8086 / 80186 CPU**: Complete real-mode instruction set, prefixes (segment overrides, `REP`/`REPE`/`REPNE`, `LOCK`), accurate 8086 flags (`0xF002` fixed bits and 8086 `PUSH SP` behavior so Windows 3.0 Real Mode and DOS extenders detect an 8086/186 cleanly), ModR/M decoding, `DIV`/`IDIV` `#DE` traps (`INT 0`), BCD (`DAA`/`DAS`/`AAA`/`AAS`/`AAM`/`AAD`), shifts/rotates, interruptible batched `REP` string ops, and 80186 instructions (`PUSHA`/`POPA`, `PUSH imm`, `IMUL imm`, `BOUND`, `ENTER`/`LEAVE`, `INS`/`OUTS`, `#UD` `INT 6`).
  - **Memory & VGA Controller**: 1 MB PC RAM/ROM (`mem`) + 256 KB 4-plane packed-`u32` VGA VRAM (`vga_vram`, packing Planes 0–3 in bytes 0–3 of each `u32`). Full Sequencer, Graphics Controller (Write Modes 0–3, Read Modes 0–1, 4-byte hardware latches, barrel rotate, ALU raster ops, Set/Reset, Bit Mask), CRTC, Attribute Controller, 256-entry 18-bit DAC, Chain-4, Odd/Even, and CGA compatibility.
  - **Chipset**: Dual 8259A PICs (IRQs 0–7), 8253/8254 PIT (Ch0 18.2 Hz timer, Ch1 DRAM refresh, Ch2 PC Speaker), 8255 PPI / 8042 Keyboard Controller (64-byte XT Set 1 scancode FIFO, IRQ1), CMOS/RTC wall-clock registers.
  - **Mouse**:
    - **8250 COM1 UART (`0x3F8–0x3FF`, IRQ4)** with full Microsoft Serial Mouse `'M'` handshake on RTS `0→1` and 3-byte relative packets (used by Windows 1.x / 2.x / 3.0 Real Mode and `CTMOUSE` / `MOUSE.COM`).
    - **GPU Mouse Hardware Ports (`0x510–0x524`)** backing the BIOS `INT 33h` DOS mouse driver.
  - **GPU DMA Disk Controller (`0x500–0x507`)**: Reads and writes `floppy` (up to 2.88 MB Drive A:) and `hdd` (up to 16 MB Drive C:) GPU storage buffers directly into PC RAM inside the compute shader.
  - **Expanded memory (EMS)** — `fast_main` stages the port arguments. On a single-page switch, lane zero of `cold_step` validates the mapping and pauses x86 execution. All 32 lanes copy every 32nd word of the 16 KiB frame. A barrier completes the transfer before the next instruction fetch. Multi-page commands and the final cycle budget use synchronous copies.
  - **48 kHz PC Speaker PCM Synthesizer**: The CPU shaders share [speaker.wgsl](../shaders/speaker.wgsl) to integrate PIT channel 2 pulses (Mode 2), square waves (Mode 3), and terminal-count PWM (Mode 0). The GPU also handles port `0x61` bit-bang PCM and speaker filtering.

- **[`shaders/translate.wgsl`](../shaders/translate.wgsl)** — During automatic playback the GPU checks for tight loops after 12, 24 and 48 updates. A compact shader handles up to 100 frequently executed instruction bundles. It checks stack writes against decoded code, allows separate data and stack segments and passes the remaining cycles to the base shader in the same compute pass. Broader workloads profile for up to 96 updates. Full translation needs 120,000 bundle visits and 25 updates, with a final probe at update 96. After a failed translation it waits 48 updates, or 18 if the guest has flipped pages twice. It joins short branches, inlines direct near calls, reuses saved arguments and removes unused flag calculations. Full blocks load each aligned 32-bit word once for direct DS reads before the first possible store. The GPU expands tokens into WGSL bytes and chooses a cache slot. The host decodes the text, inserts it into the execution shader and requests compilation through WebGPU. Translation tables stay on the GPU. Two low-coverage checks restore the base pipeline and start a fresh profile. Auto adjusts the number of dispatches while profiling based on how often the GPU runs out of fast slots. During playback and recompilation, the GPU removes two slots after 12 consecutive packets finish without fallback. A spill adds ten slots, up to 92. It checks up to three cached pipelines before requesting another compilation. The GPU validates blocks against the live instruction cache and maps entry addresses to consecutive IDs in workgroup memory. Occasional packet resumes keep the surrounding loop intact. Compact blocks can repeat locally while the address, stack alignment and cycle budget allow it. Full blocks pair using observed branch targets. The second block keeps its own entry and runs directly after the first only if the address, cycle budget, stack alignment and code validation permit it. A register comparison can read a patched branch condition directly. A temporary byte patch outside generated code leaves those blocks active. The full shader evicts decoded pages that overlap the stack segment unless the current instruction or a pending patch prevents eviction. Other code changes, unsupported operations and interrupt boundaries return to the interpreter.
- **[`shaders/uop_compile.wgsl`](../shaders/uop_compile.wgsl)** and **[`shaders/fast_exec.wgsl`](../shaders/fast_exec.wgsl)** — The page compiler also packs strided byte transfers into groups of up to fourteen planar VGA writes. The execution shader checks page, timing and self-modification boundaries before using a group. For a full group it reads seven pixels at a time and writes the selected planes in guest order. On a cache miss, it can run a byte-copy sequence directly from the live x86 instructions, including the trailing stores and far return after a timer interrupt. On shared code and stack pages, the compiler leaves space for stack writes without invalidating the code. The fast path also handles CMC, PUSHA, POPA, graphics controller reads and PIC end-of-interrupt commands. Planar VGA byte and word reads feed the ALU directly. MOV, MOVSB and REP MOVSB copy latched pixels through the plane mask.

- **[`shaders/vga_render.wgsl`](../shaders/vga_render.wgsl)** — Fullscreen triangle fragment shader rasterizing directly from live GPU `vga_vram` and VGA hardware registers (zero CPU framebuffer conversion):
  - Text modes (`00h/01h/02h/03h/07h`) with Plane-2 CP437 fonts, hardware blinking cursor, blink/bright background attribute toggle.
  - VGA 256-color (`13h` 320×200 and Mode X planar 256-color) with split-screen (`Line Compare`) and smooth panning.
  - CGA 4-color (`04h/05h`) & 2-color (`06h`) with authentic IBM 5153 RGBI palette (including brown).
  - EGA/VGA 16-color & 2-color planar modes (`0Dh`, `0Eh`, `10h`, `11h`, `12h` up to 640×480×16).
  - DOS `INT 33h` cursor overlay (automatically hidden when `mouse_shown < 0` so Windows renders its own pointer) and toggleable subtle CRT scanlines.

### Native x86 BIOS (`bios/bios.asm` → `bios/bios.bin`)
- 64 KB ROM at `F000:0000`, executed natively by the GPU-emulated 8086 CPU.
- Full POST, IVT, BDA, authentic CP437 8×16 & 8×8 fonts (with the 8×8 lower font placed at exact IBM address `F000:FA6E`), `INT 08h/09h/10h/11h/12h/13h` (CHS + EDD LBA for A: and C:), `INT 14h/15h/16h` (with `HLT` idle), `INT 17h/19h/1Ah`, and built-in `INT 33h` DOS Mouse Driver (also exposed at fixed vector `F000:FF00`).

### Minimal Host I/O Plumbing (`index.html`, `main.js`, `translator.js`, `audio-worklet.js`, `serve.mjs`)
- In Safari, [a worker](../precompile.js) compiles each generated shader on a separate WebGPU device to warm the Metal cache. The emulator keeps running on the GPU while it waits, then creates the cached pipeline on its own device.
- Each packet carries a 256-byte input buffer with physical key IDs, mouse input, local time, disk sizes and host timing feedback. The GPU generates XT scancodes, encodes the RTC, determines drive geometry and sets the guest clock. It returns a 20-byte report with the JIT request, coverage status, dispatch count, clock and next audio packet size. The host reads it asynchronously alongside PCM when audio is enabled.
- The worklet starts playback at 1,280 samples (27 ms) and reports progress every 256 samples at 48 kHz. The host targets 50 ms including work in flight. As GPU time approaches a full frame, the host builds a reserve of up to 70 ms, or 260 ms during profiling and compilation. The reserve drains at fixed pitch as load drops.
- Automatic mode refills the queue on GPU completions and playback reports. Once translated code is active, it submits up to two 640-sample packets (13.3 ms each) at a time. The GPU checks how many cycles the guest used to avoid raising the clock during idle waits. Auto averages five completions and allows up to 800 cycles per sample once translation is confirmed. A low buffer reduces the guest cycle budget while the audio clock stays fixed.

---

## Quick Start

Requires a WebGPU-capable browser (Chrome, Edge, or Safari) and Node.js:

```bash
cd pc-shader
node serve.mjs
```

Open **http://localhost:8085** in your browser.

Try [Monitor](../monitor.html) or [Studio](../studio.html) on the same server.

In Monitor, Full centers the tube and hides the room.

[The 3D case](../monitor-model.js) shares a camera and a canvas with the tube. The GPU caches the case until a button changes state or the window resizes. [The CRT shader](../monitor.js) maps the live VGA raster onto convex glass with scanlines, phosphor glow and room reflections.

[The reflection](../reflection.mp4) is a silent 15-second loop made with [Kling 3 Pro](https://fal.ai/models/fal-ai/kling-video/v3/pro/image-to-video). The video includes the Gaussian blur, so the shader samples the room once per pixel. Reduced motion freezes the reflection.

[Bezel buttons](../buttons.bin) mix CC0 recordings of [keyboard switches](https://opengameart.org/content/keyboard-soundpack-1-typing-and-single-keystrokes) and a [mouse button](https://opengameart.org/content/middle-mouse-click) with a damped case resonance. Each of three press and release pairs contains two 4,096-sample clips of 32 kHz mono float32 PCM.

**Degauss** uses [Sanderboah’s Compaq CRT recording](https://freesound.org/people/Sanderboah/sounds/838728/) (CC0). [degauss.bin](../degauss.bin) contains two filtered excerpts starting at 12.375 s and 15.275 s, stored as 48 kHz mono signed 16-bit little-endian PCM. The GPU restores the relay timing and deflects the raster as the field fades.

1. Click the screen to capture the mouse and enable sound. Press `Esc` to release the mouse.
2. FreeDOS 1.4 boots automatically from `disks/freedos.img` (Drive `A:`) with a 16 MB FAT16 hard disk mounted on Drive `C:` (`disks/hdd.img`).
3. Try the included DOS demos at `A:\>`:
   - `CPUTEST` — 10-part 8086/186 CPU, VGA Mode 12h planar, PIT/IRQ0, PC Speaker, INT 33h, and COM1 serial mouse self-test suite.
   - `BREAKOUT` — VGA Mode 13h (320×200×256) Breakout game with mouse/keyboard controls and PC speaker sound effects.
   - `PAINT` — VGA Mode 12h (640×480×16) planar paint program with mouse cursor, 16-color palette swatches, and brush sizes.
   - `PIANO` — Interactive PC Speaker synthesizer & chiptune player (`Z`–`M`, `Q`–`U`, `1` = Ode to Joy, `2` = Retro Fanfare).

---

## Running DOS Games & Windows (1.x / 2.x / 3.0 Real Mode)

- **Mount Disks**: Drag and drop any `.img` / `.ima` floppy (≤ 2.88 MB → Drive `A:`) or hard disk image (> 2.88 MB, up to 16 MB → Drive `C:`) directly onto the monitor, or use the toolbar pickers.
- **Boot Drive**: Switch `Boot A:` / `Boot C:` and click **Reset** (or use **Save A:** / **Save C:** to download modified GPU disk buffers back to disk).
- **Windows 1.x / 2.x / 3.0**:
  - Use **Real Mode** (`win /r` on Windows 3.0) with **VGA** (640×480×16 Mode 12h) or **CGA** video and **Microsoft Serial Mouse on COM1**.

---

## Disk images

The boot floppy uses the 1.44 MB image from [FreeDOS 1.4 Floppy Edition](https://www.freedos.org/download/), with custom startup files, drivers and demos. FreeDOS provides package sources through its downloads page. The hard disk contains the shareware releases of [Wolfenstein 3D](../disks/wolf3d/READ1ST.TXT) and [Commander Keen 4: Secret of the Oracle](../disks/keen4/VENDOR.DOC). Their original notices are in the respective directories.

## Rebuilding & Automated Real-GPU Verification

Rebuilding requires NASM and Python 3. The GPU tests use Node.js 24 and Chrome on macOS.

```bash
# Assemble 64 KB BIOS ROM
nasm -Werror -f bin -I bios/ bios/bios.asm -o bios/bios.bin

nasm -Werror -f bin demos/gpuems.asm -o demos/GPUEMS.SYS

# Assemble DOS demos & zero-RAM mouse activator
for f in cputest breakout paint piano gpumouse; do
  nasm -Werror -f bin "demos/$f.asm" -o "demos/$(echo $f | tr a-z A-Z).COM"
done

# Rebuild default FreeDOS 1.4 floppy + 16 MB FAT16 HDD from the included disk files
python3 disks/make_disks.py

# Run end-to-end real-GPU verification suite (FreeDOS boot, HDD C:, CPUTEST 10/10,
# GPU PCM PC Speaker waveform verification, Mode 13h BREAKOUT, Mode 12h PAINT)
node test/verify_gpu.mjs
node test/verify_gpu.mjs --monitor  # Check the fixed case and CRT during a drag
node --test test/audio-worklet.mjs

# Exercise compiled loops with shared code and stack pages, RAM copies and self-modifying code
node test/verify_gpu.mjs --loops
node test/verify_gpu.mjs --latch  # Check planar VGA arithmetic, latches and masked copies
node test/verify_gpu.mjs --ems    # Check all 16 KiB across switches and unmapping
node test/verify_gpu.mjs --tight  # Measure a translated arithmetic loop across 100 packets
node test/verify_gpu.mjs --pairs  # Check reads around a store and patch the second block of a hot pair

# Replay the golden packet streams for native parity tests (see test/golden/README.md)
node test/capture_golden.mjs --check
node test/capture_golden.mjs --repeat  # Recapture, and confirm two runs match

# Time a default Auto boot to DOS and run CPUTEST
node test/verify_gpu.mjs --startup

# Both game tests require WOLF on the boot disk.
# Use Auto from boot, time the menu and Floor 1, warm up for eight seconds,
# then measure ten seconds of turning and firing. Count underruns from the DOS prompt.
node test/verify_gpu.mjs --startup --wolf

# Repeat on the curved CRT
node test/verify_gpu.mjs --startup --wolf --monitor

# Fixed speed during loading, then Auto with audio for a four-second warmup and ten-second test.
# Requires 30 VGA page changes per second on average, gaps ≤ 66.67 ms and no audio underruns.
node test/verify_gpu.mjs --wolf
```
