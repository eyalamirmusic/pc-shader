import { createTranslator } from './translator.js';
// ============================================================================
// GPU-PC Host I/O Layer (Strictly WebGPU Plumbing + Raw I/O Transport!)
// ============================================================================
// ZERO x86 emulation, ZERO BIOS/INT logic, ZERO VGA/PIT/PIC/UART/mouse/disk/
// audio logic runs on the CPU. Everything executes inside WGSL GPU shaders.
// ============================================================================

const FLOPPY_BUF_SIZE = 2949120;         // Up to 2.88 MB floppy buffer in GPU
const HDD_BYTE_OFFSET = 3 * 1024 * 1024; // 3 MB offset inside unified disk buffer
const HDD_BUF_SIZE    = 16 * 1024 * 1024; // 16 MB hard disk buffer in GPU
const DISK_BUF_SIZE   = HDD_BYTE_OFFSET + HDD_BUF_SIZE; // 19 MB unified floppy + HDD buffer
const MEM_BUF_SIZE    = 3 * 1024 * 1024;  // 1 MB PC address space + 2 MB LIM EMS (128 x 16 KB pages)
const VGA_VRAM_SIZE   = 256 * 1024;       // 256 KB 4-plane VGA VRAM
const STATE_BUF_SIZE   = 16384;            // PcState struct storage buffer
const UOP_BUF_SIZE     = 40 * 1024 * 1024; // 16 MB bundles + 8 MB scalar uOps + 16 MB strided copies
const INDIRECT_BUF_SIZE = 48;              // 4 x vec3<u32> indirect dispatch args
const AUTO_START = 80;
const JIT_SLOTS        = 30;               // Indirect dispatch slots per compute pass
const AUDIO_BUF_FLOATS = 4096;
const INPUT_U32_COUNT  = 64;

// Standard US KeyboardEvent.code -> IBM PC XT Set 1 scancode byte sequence
const SCANCODE_MAP = {
  Escape: [0x01], Digit1: [0x02], Digit2: [0x03], Digit3: [0x04], Digit4: [0x05],
  Digit5: [0x06], Digit6: [0x07], Digit7: [0x08], Digit8: [0x09], Digit9: [0x0A],
  Digit0: [0x0B], Minus: [0x0C], Equal: [0x0D], Backspace: [0x0E], Tab: [0x0F],
  KeyQ: [0x10], KeyW: [0x11], KeyE: [0x12], KeyR: [0x13], KeyT: [0x14],
  KeyY: [0x15], KeyU: [0x16], KeyI: [0x17], KeyO: [0x18], KeyP: [0x19],
  BracketLeft: [0x1A], BracketRight: [0x1B], Enter: [0x1C], ControlLeft: [0x1D],
  KeyA: [0x1E], KeyS: [0x1F], KeyD: [0x20], KeyF: [0x21], KeyG: [0x22],
  KeyH: [0x23], KeyJ: [0x24], KeyK: [0x25], KeyL: [0x26], Semicolon: [0x27],
  Quote: [0x28], Backquote: [0x29], ShiftLeft: [0x2A], Backslash: [0x2B],
  KeyZ: [0x2C], KeyX: [0x2D], KeyC: [0x2E], KeyV: [0x2F], KeyB: [0x30],
  KeyN: [0x31], KeyM: [0x32], Comma: [0x33], Period: [0x34], Slash: [0x35],
  ShiftRight: [0x36], NumpadMultiply: [0x37], AltLeft: [0x38], Space: [0x39],
  CapsLock: [0x3A],
  F1: [0x3B], F2: [0x3C], F3: [0x3D], F4: [0x3E], F5: [0x3F],
  F6: [0x40], F7: [0x41], F8: [0x42], F9: [0x43], F10: [0x44],
  NumLock: [0x45], ScrollLock: [0x46],
  Numpad7: [0x47], Numpad8: [0x48], Numpad9: [0x49], NumpadSubtract: [0x4A],
  Numpad4: [0x4B], Numpad5: [0x4C], Numpad6: [0x4D], NumpadAdd: [0x4E],
  Numpad1: [0x4F], Numpad2: [0x50], Numpad3: [0x51], Numpad0: [0x52],
  NumpadDecimal: [0x53],
  F11: [0x57], F12: [0x58],
  // E0 extended keys
  NumpadEnter: [0xE0, 0x1C], ControlRight: [0xE0, 0x1D], NumpadDivide: [0xE0, 0x35],
  AltRight: [0xE0, 0x38],
  Home: [0xE0, 0x47], ArrowUp: [0xE0, 0x48], PageUp: [0xE0, 0x49],
  ArrowLeft: [0xE0, 0x4B], ArrowRight: [0xE0, 0x4D],
  End: [0xE0, 0x4F], ArrowDown: [0xE0, 0x50], PageDown: [0xE0, 0x51],
  Insert: [0xE0, 0x52], Delete: [0xE0, 0x53],
};

function toBcd(n) {
  return ((Math.floor(n / 10) % 10) << 4) | (n % 10);
}

function detectFloppyGeometry(byteLen) {
  const sectors = Math.floor(byteLen / 512);
  if (sectors === 720)  return { sectors, spt: 9,  heads: 2, cyls: 40 }; // 360 KB
  if (sectors === 1440) return { sectors, spt: 9,  heads: 2, cyls: 80 }; // 720 KB
  if (sectors === 2400) return { sectors, spt: 15, heads: 2, cyls: 80 }; // 1.2 MB
  if (sectors === 5760) return { sectors, spt: 36, heads: 2, cyls: 80 }; // 2.88 MB
  return { sectors: sectors || 2880, spt: 18, heads: 2, cyls: 80 };      // 1.44 MB default
}

function detectHddGeometry(byteLen) {
  const sectors = Math.floor(byteLen / 512);
  if (sectors === 0) return { sectors: 0, spt: 63, heads: 16, cyls: 0 };
  const spt = 63;
  const heads = 16;
  const cyls = Math.max(1, Math.floor(sectors / (spt * heads)));
  return { sectors, spt, heads, cyls };
}

function showError(msg) {
  const box = document.getElementById('error-box');
  box.style.display = 'block';
  box.textContent = msg;
  const sl = document.getElementById('status-left');
  sl.textContent = 'WebGPU Error';
  sl.className = 'status-err';
}

async function fetchBytes(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

async function fetchText(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  return await res.text();
}

async function main() {
  const statusLeft = document.getElementById('status-left');
  const canvas = document.getElementById('screen');

  if (!navigator.gpu) {
    showError('WebGPU is not supported in this browser.\nUse Chrome, Edge, or Safari with WebGPU enabled on localhost.');
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    showError('No WebGPU GPU adapter found.');
    return;
  }

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 128 * 1024 * 1024),
      maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 8),
    },
  });

  device.addEventListener('uncapturederror', (e) => {
    console.error('WebGPU uncaptured error:', e.error.message || e.error);
    showError('WebGPU runtime error:\n' + e.error.message);
  });
  device.lost.then((info) => {
    console.error('WebGPU device lost:', info.reason, info.message);
  });

  const ctx = canvas.getContext('webgpu');
  const swapFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: swapFormat, alphaMode: canvas.prepareMonitor ? 'premultiplied' : 'opaque' });

  const monitor = canvas.prepareMonitor?.(device, swapFormat);

  // Load WGSL shaders, BIOS ROM, and default disk images
  statusLeft.textContent = 'Compiling WGSL GPU shaders...';
  const [compileWgsl, speaker, fast, hot, cpu, renderWgsl, biosBytes] = await Promise.all([
    fetchText('shaders/uop_compile.wgsl'),
    fetchText('shaders/speaker.wgsl'),
    fetchText('shaders/fast_exec.wgsl'),
    fetchText('shaders/hot_exec.wgsl'),
    fetchText('shaders/pc_cpu.wgsl'),
    fetchText('shaders/vga_render.wgsl'),
    fetchBytes('bios/bios.bin'),
  ]);

  const [fastWgsl, hotWgsl, cpuWgsl] = [fast, hot, cpu].map(src => src + '\n' + speaker);

  if (biosBytes.length !== 65536) {
    showError(`Expected 65536-byte bios/bios.bin, got ${biosBytes.length} bytes.`);
    return;
  }

  const compileModule = device.createShaderModule({ label: 'uop_compile.wgsl', code: compileWgsl });
  const fastModule = device.createShaderModule({ label: 'fast_exec.wgsl', code: fastWgsl });
  const hotModule = device.createShaderModule({ label: 'hot_exec.wgsl', code: hotWgsl });
  const cpuModule = device.createShaderModule({ label: 'pc_cpu.wgsl', code: cpuWgsl });
  const renderModule = device.createShaderModule({ label: 'vga_render.wgsl', code: renderWgsl });

  // Check shader compilation diagnostics explicitly
  for (const [name, mod] of [
    ['uop_compile.wgsl', compileModule],
    ['fast_exec.wgsl', fastModule],
    ['hot_exec.wgsl', hotModule],
    ['pc_cpu.wgsl', cpuModule],
    ['vga_render.wgsl', renderModule],
  ]) {
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length > 0) {
      const txt = errs.map((m) => `${name}:${m.lineNum}:${m.linePos}: ${m.message}`).join('\n');
      showError('WGSL Compilation Error:\n' + txt);
      return;
    }
  }

  const compilePipeline = device.createComputePipeline({
    label: 'uop-compile-pipeline',
    layout: 'auto',
    compute: { module: compileModule, entryPoint: 'compile_page' },
  });
  let fastPipeline = device.createComputePipeline({
    label: 'fast-exec-pipeline',
    layout: 'auto',
    compute: { module: fastModule, entryPoint: 'fast_main' },
  });
  const hotPipeline = device.createComputePipeline({
    label: 'hot-exec-pipeline',
    layout: 'auto',
    compute: { module: hotModule, entryPoint: 'hot_main' },
  });
  const coldInitPipeline = device.createComputePipeline({
    label: 'cold-init-pipeline',
    layout: 'auto',
    compute: { module: cpuModule, entryPoint: 'cold_init' },
  });
  const coldStepPipeline = device.createComputePipeline({
    label: 'cold-step-pipeline',
    layout: 'auto',
    compute: { module: cpuModule, entryPoint: 'cold_step' },
  });
  const coldFinishPipeline = device.createComputePipeline({
    label: 'cold-finish-pipeline',
    layout: 'auto',
    compute: { module: cpuModule, entryPoint: 'cold_finish' },
  });

  const renderPipeline = device.createRenderPipeline({
    label: 'vga-render-pipeline',
    layout: 'auto',
    vertex: { module: renderModule, entryPoint: 'vs_main' },
    fragment: { module: renderModule, entryPoint: 'fs_main', targets: [{ format: swapFormat }] },
    primitive: { topology: 'triangle-list' },
  });

  // Allocate GPU buffers
  const stateBuf = device.createBuffer({
    label: 'pc-state',
    size: STATE_BUF_SIZE,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const memBuf = device.createBuffer({
    label: 'pc-ram-rom',
    size: MEM_BUF_SIZE + 4 * 1024 * 1024 + 16384, // per-address profile and translation table
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const vgaVramBuf = device.createBuffer({
    label: 'vga-vram',
    size: VGA_VRAM_SIZE,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const diskBuf = device.createBuffer({
    label: 'disk-floppy-hdd',
    size: DISK_BUF_SIZE,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const audioBuf = device.createBuffer({
    label: 'speaker-pcm',
    size: AUDIO_BUF_FLOATS * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const inputBuf = device.createBuffer({
    label: 'input-frame',
    size: INPUT_U32_COUNT * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const uopBuf = device.createBuffer({
    label: 'gpu-uop-cache',
    size: UOP_BUF_SIZE,
    usage: GPUBufferUsage.STORAGE,
  });
  // Four separate indirect buffers so no dispatch ever binds its own indirect-args buffer as writable storage!
  const indCompFinBuf = device.createBuffer({
    label: 'ind-comp-fin',
    size: 32, // offset 0 = comp(x,y,z), offset 12 = fin(x,y,z)
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
  });
  const indFastBuf = device.createBuffer({
    label: 'ind-fast',
    size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
  });
  const indHotBuf = device.createBuffer({
    label: 'ind-hot',
    size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
  });
  const indColdBuf = device.createBuffer({
    label: 'ind-cold',
    size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
  });
  const viewUniformBuf = device.createBuffer({
    label: 'render-uniform',
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // 32-slot ring staging buffers for zero-drop, strictly in-order GPU -> AudioWorklet PCM readback
  const AUDIO_STAGING_COUNT = 32;
  const audioStaging = Array.from({ length: AUDIO_STAGING_COUNT }, (_, i) => ({
    buf: device.createBuffer({
      label: `audio-staging-${i}`,
      size: AUDIO_BUF_FLOATS * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    }),
    busy: false,
  }));
  let stagingIdx = 0;
  let audioSubmitSeq = 0;
  let audioNextPostSeq = 0;
  const audioPending = new Map();
  let displayTrace = null;

  function allocAudioStaging() {
    for (let i = 0; i < AUDIO_STAGING_COUNT; i++) {
      const idx = (stagingIdx + i) % AUDIO_STAGING_COUNT;
      if (!audioStaging[idx].busy) {
        stagingIdx = (idx + 1) % AUDIO_STAGING_COUNT;
        return audioStaging[idx];
      }
    }
    return null;
  }

  function flushPendingAudio() {
    while (audioPending.has(audioNextPostSeq)) {
      const samples = audioPending.get(audioNextPostSeq);
      audioPending.delete(audioNextPostSeq);
      audioNextPostSeq++;
      if (samples && audioNode) {
        audioNode.port.postMessage(samples, [samples.buffer]);
      }
    }
  }

  const compileBindGroup = device.createBindGroup({
    layout: compilePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: memBuf } },
      { binding: 1, resource: { buffer: uopBuf } },
      { binding: 2, resource: { buffer: stateBuf } },
      { binding: 3, resource: { buffer: indFastBuf } },
      { binding: 4, resource: { buffer: indColdBuf } },
    ],
  });

  const buildFastGroup = fastPipeline => device.createBindGroup({
    layout: fastPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateBuf } },
      { binding: 1, resource: { buffer: memBuf } },
      { binding: 2, resource: { buffer: uopBuf } },
      { binding: 3, resource: { buffer: audioBuf } },
      { binding: 4, resource: { buffer: indCompFinBuf } },
      { binding: 5, resource: { buffer: indHotBuf } },
      { binding: 6, resource: { buffer: indColdBuf } },
      { binding: 7, resource: { buffer: vgaVramBuf } },
    ],
  });

  const basePipeline = fastPipeline;
  const baseGroup = buildFastGroup(basePipeline);
  let fastBindGroup = baseGroup;
  const translator = await createTranslator(device, memBuf, uopBuf, fastWgsl, buildFastGroup,
    (pipeline = basePipeline, group = baseGroup) => {
      fastPipeline = pipeline;
      fastBindGroup = group;
    }, () => {
      if (speedMode === 0 && !lowAudio) {
        cyclesPerSample = Math.min(480, Math.round(cyclesPerSample * 2.05));
        completed = totalMs = usedCycles = plannedCycles = 0;
        lastCycles = null;
      }
    });

  const hotBindGroup = device.createBindGroup({
    layout: hotPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateBuf } },
      { binding: 1, resource: { buffer: memBuf } },
      { binding: 2, resource: { buffer: vgaVramBuf } },
      { binding: 3, resource: { buffer: uopBuf } },
      { binding: 4, resource: { buffer: audioBuf } },
      { binding: 5, resource: { buffer: indCompFinBuf } },
      { binding: 6, resource: { buffer: indColdBuf } },
      { binding: 7, resource: { buffer: indFastBuf } },
    ],
  });

  const coldInitBindGroup = device.createBindGroup({
    layout: coldInitPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateBuf } },
      { binding: 1, resource: { buffer: memBuf } },
      { binding: 2, resource: { buffer: vgaVramBuf } },
      { binding: 6, resource: { buffer: inputBuf } },
      { binding: 7, resource: { buffer: indCompFinBuf } },
      { binding: 8, resource: { buffer: indFastBuf } },
      { binding: 9, resource: { buffer: indColdBuf } },
      { binding: 10, resource: { buffer: indHotBuf } },
    ],
  });

  const coldStepBindGroup = device.createBindGroup({
    layout: coldStepPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateBuf } },
      { binding: 1, resource: { buffer: memBuf } },
      { binding: 2, resource: { buffer: vgaVramBuf } },
      { binding: 3, resource: { buffer: diskBuf } },
      { binding: 5, resource: { buffer: audioBuf } },
      { binding: 7, resource: { buffer: indCompFinBuf } },
      { binding: 8, resource: { buffer: indFastBuf } },
      { binding: 10, resource: { buffer: indHotBuf } },
    ],
  });

  const coldFinishBindGroup = device.createBindGroup({
    layout: coldFinishPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateBuf } },
      { binding: 1, resource: { buffer: memBuf } },
      { binding: 2, resource: { buffer: vgaVramBuf } },
      { binding: 3, resource: { buffer: diskBuf } },
      { binding: 5, resource: { buffer: audioBuf } },
    ],
  });

  const renderBindGroup = device.createBindGroup({
    layout: renderPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateBuf } },
      { binding: 1, resource: { buffer: vgaVramBuf } },
      { binding: 2, resource: { buffer: viewUniformBuf } },
    ],
  });

  // Upload 64 KB BIOS ROM into GPU memory at 0xF0000
  device.queue.writeBuffer(memBuf, 0xF0000, biosBytes);

  // Disk metadata (pure file size -> CHS geometry passed to GPU Disk Controller)
  let floppyGeom = { sectors: 0, spt: 18, heads: 2, cyls: 80 };
  let hddGeom = { sectors: 0, spt: 63, heads: 16, cyls: 0 };
  let bootDrive = 0x00;

  // Load default FreeDOS floppy & optional HDD image if present
  try {
    const fdBytes = await fetchBytes('disks/freedos.img');
    const aligned = new Uint8Array(Math.ceil(fdBytes.length / 4) * 4);
    aligned.set(fdBytes);
    device.queue.writeBuffer(diskBuf, 0, aligned);
    floppyGeom = detectFloppyGeometry(fdBytes.length);
  } catch (e) {
    console.warn('No default disks/freedos.img found:', e.message);
    document.getElementById('floppy-name').textContent = '(empty)';
  }

  try {
    const hdBytes = await fetchBytes('disks/hdd.img');
    const aligned = new Uint8Array(Math.min(HDD_BUF_SIZE, Math.ceil(hdBytes.length / 4) * 4));
    aligned.set(hdBytes.subarray(0, aligned.length));
    device.queue.writeBuffer(diskBuf, HDD_BYTE_OFFSET, aligned);
    hddGeom = detectHddGeometry(aligned.length);
  } catch {
    document.getElementById('hdd-name').textContent = '(none)';
  }

  // ---- Pure Host I/O Queues ----
  const kbdQueue = [];
  let mouseDx = 0;
  let mouseDy = 0;
  let mouseButtons = 0;
  let mouseAbsX = 32768;
  let mouseAbsY = 32768;
  let mouseHasMove = 0;
  let resetPending = 1;
  let crtEffect = document.body.dataset.design === 'studio' ? 0 : 1;
  let speedMode = 0;
  let cyclesPerSample = AUTO_START;
  let frameCounter = 0;

  // ---- AudioWorklet (plays GPU-synthesized 48 kHz PCM samples) ----
  let audioCtx = null;
  let audioNode = null;
  let audioEnabled = false;
  let audioMuted = false;
  let audioUnderruns = 0;
  let lowAudio = false;
  let audioSubmitted = 0;
  let audioPlayed = 0;
  const btnAudio = document.getElementById('btn-audio');
  const rngVol = document.getElementById('rng-vol');

  function updateSpeaker() {
    const on = audioEnabled && !audioMuted;
    btnAudio.classList.toggle('active', on);
    btnAudio.setAttribute('aria-pressed', String(on));
    btnAudio.title = on ? 'Mute speaker' : 'Enable speaker';
    document.getElementById('speaker-text').textContent = on ? 'Speaker: On' : 'Speaker: Muted';
  }

  async function ensureAudio() {
    if (!audioCtx) {
      audioCtx = new AudioContext({ sampleRate: 48000 });
      await audioCtx.audioWorklet.addModule('audio-worklet.js');
      audioNode = new AudioWorkletNode(audioCtx, 'gpu-speaker-processor', {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      audioNode.port.onmessage = ({data}) => {
        if (data.type === 'played') {
          audioPlayed = data.samples;
          if (autoLoop && audioCtx.state === 'running' && !document.hidden) pump(true, 0);
          return;
        }
        if (data.type === 'underrun') audioUnderruns = data.count;
        lowAudio = data.type !== 'ready';
        if (lowAudio && speedMode === 0) {
          cyclesPerSample = Math.max(20, Math.floor(cyclesPerSample * (translator.installed && data.type === 'low' ? 0.9 : 0.65)));
          throttle = 2;
        }
      };
      audioNode.connect(audioCtx.destination);
      audioNode.port.postMessage({ type: 'gain', value: Number(rngVol.value) / 100 });
      audioEnabled = true;
      audioMuted = false;
      updateSpeaker();
    } else if (audioCtx.state === 'suspended') {
      await audioCtx.resume();
    }
  }

  btnAudio.addEventListener('click', async () => {
    if (!audioCtx) {
      await ensureAudio();
      return;
    }
    if (!audioNode) return;
    audioMuted = !audioMuted;
    audioNode.port.postMessage({ type: 'mute', value: audioMuted });
    updateSpeaker();
  });

  rngVol.addEventListener('input', () => {
    if (audioNode) {
      audioNode.port.postMessage({ type: 'gain', value: Number(rngVol.value) / 100 });
    }
  });

  // ---- Keyboard Raw Scancode Capture ----
  function pushScancode(code, isBreak) {
    const seq = SCANCODE_MAP[code];
    if (!seq) return;
    if (seq.length === 2 && seq[0] === 0xE0) {
      kbdQueue.push(0xE0, isBreak ? (seq[1] | 0x80) : seq[1]);
    } else {
      kbdQueue.push(isBreak ? (seq[0] | 0x80) : seq[0]);
    }
  }

  const heldKeys = new Set();
  window.addEventListener('keydown', (e) => {
    if (e.target !== document.body && e.target !== canvas) return;
    if (e.code === 'Tab' && document.pointerLockElement !== canvas) return;
    if (SCANCODE_MAP[e.code]) {
      e.preventDefault();
      heldKeys.add(e.code);
      pushScancode(e.code, false);
    }
  });

  window.addEventListener('keyup', (e) => {
    if (heldKeys.delete(e.code)) {
      e.preventDefault();
      pushScancode(e.code, true);
    }
  });

  function releaseInput() {
    for (const code of heldKeys) pushScancode(code, true);
    heldKeys.clear();
    mouseButtons = mouseDx = mouseDy = mouseHasMove = 0;
  }
  window.addEventListener('blur', releaseInput);
  canvas.addEventListener('blur', releaseInput);

  // ---- Mouse Raw Movement & Buttons ----
  const hint = document.getElementById('mouse-hint');
  let absolute = !canvas.requestPointerLock;
  function useAbsolute() {
    absolute = true;
    hint.textContent = 'Mouse capture unavailable. Point inside the screen.';
  }
  if (absolute) useAbsolute();
  document.addEventListener('pointerlockerror', useAbsolute);
  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === canvas;
    if (!locked) releaseInput();
    absolute = false;
    hint.textContent = locked ? 'Press Esc to release the mouse' : 'Click the screen to capture the mouse';
  });
  canvas.addEventListener('mousedown', (e) => {
    canvas.focus({preventScroll: true});
    ensureAudio().catch(() => {});
    if (document.pointerLockElement !== canvas) {
      // Browsers may temporarily deny capture just after Esc. Retry on click.
      if (canvas.requestPointerLock && e.button === 0) {
        try { canvas.requestPointerLock()?.catch(useAbsolute); }
        catch { useAbsolute(); }
      }
      if (!absolute) return;
      updateAbsMouse(e);
    }
    if (e.button === 0) mouseButtons |= 1;
    if (e.button === 2) mouseButtons |= 2;
    if (e.button === 1) mouseButtons |= 4;
  });

  window.addEventListener('mouseup', (e) => {
    if (e.button === 0) mouseButtons &= ~1;
    if (e.button === 2) mouseButtons &= ~2;
    if (e.button === 1) mouseButtons &= ~4;
  });

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  function updateAbsMouse(e) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    let x = (e.clientX - rect.left) / rect.width;
    let y = (e.clientY - rect.top) / rect.height;
    const tube = monitor?.();
    if (tube) [x, y] = tube.unproject(x, y);
    const nx = Math.max(0, Math.min(1, x));
    const ny = Math.max(0, Math.min(1, y));
    mouseAbsX = Math.round(nx * 65535);
    mouseAbsY = Math.round(ny * 65535);
    mouseHasMove = 1;
  }

  window.addEventListener('mousemove', (e) => {
    if (document.pointerLockElement === canvas) {
      mouseDx += Math.round(e.movementX);
      mouseDy += Math.round(e.movementY);
    } else if (absolute && e.target === canvas) {
      updateAbsMouse(e);
    }
  });

  // ---- UI Controls ----
  document.getElementById('sel-boot').addEventListener('change', (e) => {
    bootDrive = Number(e.target.value);
  });

  document.getElementById('btn-reset').addEventListener('click', () => {
    resetPending = 1;
    kbdQueue.length = 0;
  });

  document.getElementById('btn-cad')?.addEventListener('click', () => {
    // Ctrl + Alt + Del make & break scancodes
    kbdQueue.push(0x1D, 0x38, 0x53, 0xD3, 0xB8, 0x9D);
  });

  document.addEventListener('displaychange', () => {
    crtEffect = document.body.dataset.design === 'studio' ? 0 : 1;
  });
  const btnCrt = document.getElementById('btn-crt');
  btnCrt?.addEventListener('click', () => {
    crtEffect = crtEffect ? 0 : 1;
    btnCrt.classList.toggle('active', !!crtEffect);
  });

  // ---- Disk Upload / Download (pure GPU buffer copy) ----
  async function loadDiskFile(file, target) {
    const raw = new Uint8Array(await file.arrayBuffer());
    const isHdd = target === 'c' || (target === 'auto' && raw.length > FLOPPY_BUF_SIZE);
    if (isHdd) {
      const cap = Math.min(HDD_BUF_SIZE, Math.ceil(raw.length / 4) * 4);
      const buf = new Uint8Array(cap);
      buf.set(raw.subarray(0, cap));
      device.queue.writeBuffer(diskBuf, HDD_BYTE_OFFSET, buf);
      hddGeom = detectHddGeometry(cap);
      document.getElementById('hdd-name').textContent = file.name;
    } else {
      const cap = Math.min(FLOPPY_BUF_SIZE, Math.ceil(raw.length / 4) * 4);
      const buf = new Uint8Array(cap);
      buf.set(raw.subarray(0, cap));
      device.queue.writeBuffer(diskBuf, 0, buf);
      floppyGeom = detectFloppyGeometry(raw.length);
      document.getElementById('floppy-name').textContent = file.name;
    }
  }

  document.getElementById('file-floppy').addEventListener('change', async (e) => {
    if (e.target.files[0]) await loadDiskFile(e.target.files[0], 'a');
  });
  document.getElementById('file-hdd').addEventListener('change', async (e) => {
    if (e.target.files[0]) await loadDiskFile(e.target.files[0], 'c');
  });

  async function saveGpuDisk(gpuBuf, byteOffset, byteSize, filename) {
    if (!byteSize) return;
    const staging = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(gpuBuf, byteOffset, staging, 0, byteSize);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Uint8Array(staging.getMappedRange()).slice();
    staging.unmap();
    staging.destroy();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([copy], { type: 'application/octet-stream' }));
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }

  document.getElementById('btn-save-a').addEventListener('click', () => {
    saveGpuDisk(diskBuf, 0, floppyGeom.sectors * 512, 'floppy_a.img');
  });
  document.getElementById('btn-save-c').addEventListener('click', () => {
    saveGpuDisk(diskBuf, HDD_BYTE_OFFSET, hddGeom.sectors * 512, 'hdd_c.img');
  });

  // Drag-and-drop disk images onto monitor
  const dropZone = document.getElementById('drop-zone');
  const dropOverlay = document.getElementById('drop-overlay');
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropOverlay.classList.add('visible');
  });
  dropZone.addEventListener('dragleave', () => dropOverlay.classList.remove('visible'));
  dropZone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropOverlay.classList.remove('visible');
    const file = e.dataTransfer.files[0];
    if (file) {
      await loadDiskFile(file, 'auto');
      resetPending = 1;
    }
  });

  // ---- InputFrame Packing & GPU Frame Execution ----
  const inputU32 = new Uint32Array(INPUT_U32_COUNT);
  const inputI32 = new Int32Array(inputU32.buffer);
  const viewData = new ArrayBuffer(16);
  const viewF32 = new Float32Array(viewData);
  const viewU32 = new Uint32Array(viewData);

  function buildInputFrame(dispatchSamples, audioOffset, isFirst, doReset) {
    inputU32.fill(0);
    if (isFirst) {
      const kCount = Math.min(kbdQueue.length, 32);
      inputU32[0] = kCount;
      for (let i = 0; i < kCount; i++) inputU32[1 + i] = kbdQueue.shift();
      inputI32[33] = mouseDx;
      inputI32[34] = mouseDy;
      mouseDx = 0;
      mouseDy = 0;
      inputU32[35] = mouseButtons;
      inputU32[36] = mouseAbsX;
      inputU32[37] = mouseAbsY;
      inputU32[38] = document.pointerLockElement === canvas ? 1 : 0;
      inputU32[39] = mouseHasMove;
      mouseHasMove = 0;
    }

    const now = new Date();
    const yr = now.getFullYear();
    inputU32[40] = (toBcd(Math.floor(yr / 100)) << 24) | (toBcd(yr % 100) << 16) | (toBcd(now.getMonth() + 1) << 8) | toBcd(now.getDate());
    inputU32[41] = (toBcd(now.getHours()) << 16) | (toBcd(now.getMinutes()) << 8) | toBcd(now.getSeconds());
    inputU32[42] = now.getDay() + 1;
    inputU32[43] = cyclesPerSample;
    inputU32[44] = dispatchSamples;
    inputU32[45] = audioOffset;
    inputU32[46] = frameCounter;
    inputU32[47] = isFirst ? 1 : 0;
    inputU32[48] = doReset ? 1 : 0;
    inputU32[49] = bootDrive;
    inputU32[50] = floppyGeom.sectors;
    inputU32[51] = floppyGeom.spt;
    inputU32[52] = floppyGeom.heads;
    inputU32[53] = floppyGeom.cyls;
    inputU32[54] = hddGeom.sectors;
    inputU32[55] = hddGeom.spt;
    inputU32[56] = hddGeom.heads;
    inputU32[57] = hddGeom.cyls;
  }

  // Give the fast path more slots when the last dispatch keeps spilling
  // into the interpreter in the finish pass. Decay during simpler workloads.
  let autoSlots = JIT_SLOTS;
  function encodeJitComputePass(enc) {
    const pass = enc.beginComputePass();
    pass.setPipeline(coldInitPipeline);
    pass.setBindGroup(0, coldInitBindGroup);
    pass.dispatchWorkgroups(1, 1, 1);

    // Translated packets need fewer trips through the fallback shaders.
    const slots = speedMode !== 0 ? JIT_SLOTS : translator.installed ? 22 : autoSlots;
    for (let s = 0; s < slots; s++) {
      pass.setPipeline(compilePipeline);
      pass.setBindGroup(0, compileBindGroup);
      pass.dispatchWorkgroupsIndirect(indCompFinBuf, 0);

      pass.setPipeline(fastPipeline);
      pass.setBindGroup(0, fastBindGroup);
      pass.dispatchWorkgroupsIndirect(indFastBuf, 0);

      // Compact kernels leave the rest of the time slice for the base shader.
      if (translator.compact) {
        pass.setPipeline(basePipeline);
        pass.setBindGroup(0, baseGroup);
        pass.dispatchWorkgroupsIndirect(indFastBuf, 0);
      }

      pass.setPipeline(hotPipeline);
      pass.setBindGroup(0, hotBindGroup);
      pass.dispatchWorkgroupsIndirect(indHotBuf, 0);

      pass.setPipeline(coldStepPipeline);
      pass.setBindGroup(0, coldStepBindGroup);
      pass.dispatchWorkgroupsIndirect(indColdBuf, 0);
    }

    pass.setPipeline(coldFinishPipeline);
    pass.setBindGroup(0, coldFinishBindGroup);
    pass.dispatchWorkgroupsIndirect(indCompFinBuf, 12);
    pass.end();
  }

  // Audio can request several packets between browser refreshes.
  let presented = false;
  function display(enc) {
    const tube = monitor?.();
    if (tube && autoLoop && presented) return;
    presented = true;
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: tube?.view ?? ctx.getCurrentTexture().createView(),
        loadOp: 'clear',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        storeOp: 'store',
      }],
    });
    pass.setPipeline(renderPipeline);
    pass.setBindGroup(0, renderBindGroup);
    pass.draw(3);
    pass.end();
    tube?.present(enc, ctx);
  }

  function stepGpuFrame(totalSamples, onDone = null) {
    // Batch GPU JIT compute + VGA render + audio staging copy into a single submission
    // whenever the frame fits within one safe Metal cycle budget (<= 1M cycles).
    const totalCycles = totalSamples * Math.max(1, cyclesPerSample);
    const maxCyclesPerDispatch = 800000;
    const chunkMax = Math.max(8, Math.floor(maxCyclesPerDispatch / Math.max(1, cyclesPerSample)));
    const sampleLimit = totalCycles <= 1000000 ? 2048 : Math.min(2048, chunkMax);
    const chunks = Math.ceil(totalSamples / sampleLimit);
    const baseChunk = Math.floor(totalSamples / chunks);

    viewF32[0] = canvas.width;
    viewF32[1] = canvas.height;
    viewU32[2] = monitor?.() ? 2 : crtEffect;
    viewU32[3] = 0;

    if (chunks === 1) {
      const doReset = (resetPending !== 0);
      if (doReset) resetPending = 0;
      buildInputFrame(totalSamples, 0, true, doReset);
      device.queue.writeBuffer(inputBuf, 0, inputU32);
      device.queue.writeBuffer(viewUniformBuf, 0, viewData);

      const enc = device.createCommandEncoder();
      encodeJitComputePass(enc);

      display(enc);

      const capture = audioEnabled;
      const measure = onDone && speedMode === 0 && !translator.installed;
      const stg = capture || measure ? allocAudioStaging() : null;
      const trace = displayTrace;
      let seq = -1;
      const offset = capture ? totalSamples * 4 : 0;
      if (stg && measure) {
        const stats = offset + (trace ? 8 : 0);
        enc.copyBufferToBuffer(stateBuf, 64, stg.buf, stats, 4);
        enc.copyBufferToBuffer(indCompFinBuf, 12, stg.buf, stats + 4, 4);
      }
      if (stg && capture) {
        enc.copyBufferToBuffer(audioBuf, 0, stg.buf, 0, totalSamples * 4);
        // Sample both CRTC start-address registers from the submitted frame.
        if (trace) enc.copyBufferToBuffer(stateBuf, 306 * 4, stg.buf, totalSamples * 4, 8);
        stg.busy = true;
        seq = audioSubmitSeq++;
        audioSubmitted += totalSamples;
      }

      device.queue.submit([enc.finish()]);

      if (stg) {
        const capturedCount = totalSamples;
        const mySeq = seq;
        const bytes = offset + (trace ? 8 : 0) + (measure ? 8 : 0);
        stg.buf.mapAsync(GPUMapMode.READ, 0, bytes).then(() => {
          const data = stg.buf.getMappedRange(0, bytes);
          let cycles = null;
          if (measure) {
            const stats = new Uint32Array(data, bytes - 8, 2);
            cycles = stats[0];
            autoSlots = Math.max(18, Math.min(92, autoSlots + (stats[1] ? 8 : -2)));
          }
          if (!capture) {
            stg.buf.unmap();
            stg.busy = false;
            onDone(false, cycles);
            return;
          }
          if (trace) {
            const [hi, lo] = new Uint32Array(data, capturedCount * 4, 2);
            trace.push({seq, time: performance.now(), page: hi * 256 + lo});
          }
          const samples = new Float32Array(data, 0, capturedCount).slice();
          stg.buf.unmap();
          stg.busy = false;
          audioPending.set(mySeq, samples);
          flushPendingAudio();
          if (onDone) onDone(true, cycles);
        }).catch(() => {
          stg.busy = false;
          if (!capture) { onDone(false); return; }
          audioSubmitted -= capturedCount;
          audioPending.set(mySeq, null);
          flushPendingAudio();
          if (onDone) onDone(false);
        });
      }

      frameCounter++;
      return !!stg;
    }

    // Split large sample counts and cycle budgets across dispatches.
    let offset = 0;
    for (let i = 0; i < chunks; i++) {
      const n = (i === chunks - 1) ? (totalSamples - offset) : baseChunk;
      if (n <= 0) continue;
      const isFirst = (i === 0);
      const doReset = (i === 0 && resetPending !== 0);
      if (doReset) resetPending = 0;
      buildInputFrame(n, offset, isFirst, doReset);
      device.queue.writeBuffer(inputBuf, 0, inputU32);
      const enc = device.createCommandEncoder();
      encodeJitComputePass(enc);
      device.queue.submit([enc.finish()]);
      offset += n;
    }

    device.queue.writeBuffer(viewUniformBuf, 0, viewData);
    const enc = device.createCommandEncoder();
    display(enc);

    // Copy GPU-synthesized PCM speaker buffer to ring staging buffer for AudioWorklet
    const stg = audioEnabled ? allocAudioStaging() : null;
    let seq = -1;
    if (stg) {
      enc.copyBufferToBuffer(audioBuf, 0, stg.buf, 0, totalSamples * 4);
      stg.busy = true;
      seq = audioSubmitSeq++;
      audioSubmitted += totalSamples;
    }

    device.queue.submit([enc.finish()]);

    if (stg) {
      const capturedCount = totalSamples;
      const mySeq = seq;
      stg.buf.mapAsync(GPUMapMode.READ, 0, capturedCount * 4).then(() => {
        const samples = new Float32Array(stg.buf.getMappedRange(0, capturedCount * 4)).slice();
        stg.buf.unmap();
        stg.busy = false;
        audioPending.set(mySeq, samples);
        flushPendingAudio();
        if (onDone) onDone(true);
      }).catch(() => {
        stg.busy = false;
        audioSubmitted -= capturedCount;
        audioPending.set(mySeq, null);
        flushPendingAudio();
        if (onDone) onDone(false);
      });
    }

    frameCounter++;
    return !!stg;
  }

  // ---- Pure GPU Inspection Hook (for automated headless GPU testing) ----
  let autoLoop = true;
  window.__pcDebug = {
    startDisplayTrace() { displayTrace = []; },
    stopDisplayTrace() {
      const trace = displayTrace;
      displayTrace = null;
      return trace.sort((a, b) => a.seq - b.seq);
    },
    get translated() { return translator.installed; },
    setAutoLoop(v) {
      autoLoop = !!v;
      if (!autoLoop) translator.pause();
    },
    async stepFrames(count = 1, samplesPerFrame = 800) {
      if (!Number.isInteger(samplesPerFrame) || samplesPerFrame < 1 || samplesPerFrame > AUDIO_BUF_FLOATS) {
        throw new RangeError('Invalid PCM frame size');
      }
      for (let i = 0; i < count; i++) {
        stepGpuFrame(samplesPerFrame);
      }
      await device.queue.onSubmittedWorkDone();
    },
    pushScancodes(arr) {
      for (const b of arr) kbdQueue.push(b);
    },
    setMouse(dx, dy, buttons) {
      mouseDx += dx;
      mouseDy += dy;
      mouseButtons = buttons;
    },
    setMouseAbs(nx, ny, buttons) {
      mouseAbsX = Math.round(Math.max(0, Math.min(1, nx)) * 65535);
      mouseAbsY = Math.round(Math.max(0, Math.min(1, ny)) * 65535);
      mouseButtons = buttons;
      mouseHasMove = 1;
    },
    setSpeed(cps) {
      speedMode = cps;
      cyclesPerSample = (cps === 0) ? AUTO_START : cps;
    },
    async loadFloppyBytes(uint8Array) {
      const aligned = new Uint8Array(Math.ceil(uint8Array.length / 4) * 4);
      aligned.set(uint8Array);
      device.queue.writeBuffer(diskBuf, 0, aligned);
      floppyGeom = detectFloppyGeometry(uint8Array.length);
      resetPending = 1;
    },
    async readState() {
      const sz = 256;
      const stg = device.createBuffer({ size: sz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(stateBuf, 0, stg, 0, sz);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(stg.getMappedRange()).slice();
      stg.unmap();
      stg.destroy();
      return {
        ax: u[0], cx: u[1], dx: u[2], bx: u[3], sp: u[4], bp: u[5], si: u[6], di: u[7],
        es: u[8], cs: u[9], ss: u[10], ds: u[11], ip: u[12], flags: u[13], halted: u[14],
        cycles: u[16], insts: u[18],
      };
    },
    async readTextScreen(rows = 25, cols = 80) {
      const sz = rows * cols * 4;
      const stg = device.createBuffer({ size: sz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(vgaVramBuf, 0, stg, 0, sz);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(stg.getMappedRange()).slice();
      stg.unmap();
      stg.destroy();
      const lines = [];
      for (let r = 0; r < rows; r++) {
        let s = '';
        for (let c = 0; c < cols; c++) {
          const ch = u[r * cols + c] & 0xFF;
          s += (ch >= 32 && ch < 127) ? String.fromCharCode(ch) : ' ';
        }
        lines.push(s.trimEnd());
      }
      return lines;
    },
    async readAudioSamples(count = 800) {
      const stg = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(audioBuf, 0, stg, 0, count * 4);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(stg.getMappedRange()).slice();
      stg.unmap();
      stg.destroy();
      return Array.from(f);
    },
    async readDebugPort() {
      const sz = STATE_BUF_SIZE;
      const stg = device.createBuffer({ size: sz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(stateBuf, 0, stg, 0, sz);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(stg.getMappedRange()).slice();
      stg.unmap();
      stg.destroy();
      return u;
    },
    async readMem(addr, len = 64) {
      const a0 = addr & ~3;
      const sz = Math.ceil(((addr - a0) + len) / 4) * 4;
      const stg = device.createBuffer({ size: sz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(memBuf, a0, stg, 0, sz);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const b = new Uint8Array(stg.getMappedRange()).slice(addr - a0, (addr - a0) + len);
      stg.unmap();
      stg.destroy();
      return Array.from(b);
    },
    get audioUnderruns() { return audioUnderruns; },
    get audioRunning() { return audioEnabled && audioCtx.state === 'running'; },
    async displayChanges() { return (await this.readDebugPort())[908]; },
    ready: true,
  };

  statusLeft.textContent = 'Running 100% on GPU (WebGPU WGSL)';
  statusLeft.className = 'status-ok';
  document.body.classList.add('running');

  // Normalize service times to 800 samples when adjusting the guest clock.
  const FRAME_MS = 1000 / 60;
  const MAX_IN_FLIGHT = 3;
  let lastTime = performance.now();
  let accumMs = FRAME_MS;
  let reserveMs = 0;
  let inFlight = 0;
  let fpsFrames = 0;
  let fpsLastUpdate = performance.now();
  let lastCompletion = 0;
  let throttle = 0;
  let totalMs = 0;
  let completed = 0;

  let lastCycles;
  let usedCycles = 0;
  let plannedCycles = 0;
  function onGpuFrameCompleted(submitted, samples, cycles, budget) {
    inFlight--;
    fpsFrames++;
    // Estimate service time without charging a frame for waiting behind its
    // predecessors. Adapt the guest cycle budget, keeping the PCM clock fixed.
    const now = performance.now();
    const service = (now - Math.max(submitted, lastCompletion)) * (800 / samples);
    totalMs += service;
    lastCompletion = now;
    // Respond to a load spike before five expensive packets drain the audio.
    if (speedMode === 0 && service > 30 && audioEnabled && (lowAudio || (accumMs > 35 && (!translator.installed || service > 48)))) {
      const safe = Math.max(20, Math.round(budget / samples * Math.max(0.4, FRAME_MS / service)));
      cyclesPerSample = Math.min(cyclesPerSample, safe);
      completed = totalMs = usedCycles = plannedCycles = 0;
      lastCycles = cycles;
      return;
    }
    if (cycles != null && lastCycles != null) {
      usedCycles += (cycles - lastCycles) >>> 0;
      plannedCycles += budget;
    }
    lastCycles = cycles;
    if (++completed < 5) return;
    const idle = usedCycles * 3 < plannedCycles;
    usedCycles = plannedCycles = 0;
    const ms = totalMs / completed;
    totalMs = completed = 0;
    if (speedMode !== 0) return;

    if (idle && cyclesPerSample >= AUTO_START) {
      cyclesPerSample = AUTO_START;
      return;
    }
    const queuedMs = now - submitted;
    if (throttle > 0) throttle--;
    // Adjust to measured GPU service time. A single late display callback
    // can queue two packets even when the GPU has ample headroom.
    const behind = lowAudio || accumMs > 3 * FRAME_MS || (!audioEnabled && queuedMs > 3 * FRAME_MS);
    const target = behind ? 14 : (translator.installed ? 17.25 : FRAME_MS);
    const limit = lowAudio || throttle ? 1 : 1.2;
    const scale = target / Math.max(1, ms);
    // Ease back while the worklet still has reserve. Avoid applying a second
    // large clock cut to the same late packet after a low-buffer report.
    const floor = translator.installed && audioEnabled ? 0.88 : (ms > 30 ? 0.5 : 0.8);
    const ratio = Math.max(floor, Math.min(limit, behind ? scale : 1 + 0.46 * (scale - 1)));
    if (ratio < 0.98 || ratio > 1.02) {
      cyclesPerSample = Math.max(audioEnabled ? 20 : 32, Math.min(480, Math.round(cyclesPerSample * ratio)));
    }
  }

  // Refill on audio consumption and GPU completion between display callbacks.
  function pump(playing, dt) {
    // Count submitted samples, including packets still in flight. Playback
    // stops consuming during an underrun, so no clock debt can accumulate.
    accumMs = playing
      ? (audioPlayed + 11200 - audioSubmitted) / 48 + reserveMs
      : Math.min(FRAME_MS * 8, accumMs + dt);
    let submitted = 0;
    // Shorter packets bound presentation jitter once the compiled blocks run.
    const samples = translator.installed && playing && speedMode === 0 ? 640 : 800;
    const ms = samples / 48;
    while (accumMs >= ms * 0.85 && submitted < 2) {
      if (inFlight >= (playing ? 2 : MAX_IN_FLIGHT)) {
        if (!playing) accumMs = Math.min(accumMs, FRAME_MS);
        break;
      }
      accumMs = Math.max(-FRAME_MS * 0.5, accumMs - ms);
      submitted++;
      translator.update();
      inFlight++;
      const submitTime = performance.now();
      const budget = samples * cyclesPerSample;
      const done = (delivered, cycles) => {
        onGpuFrameCompleted(submitTime, samples, cycles, budget);
        if (delivered && autoLoop && audioEnabled && audioCtx.state === 'running' && !document.hidden) pump(true, 0);
      };
      if (!stepGpuFrame(samples, done)) device.queue.onSubmittedWorkDone().then(() => done(false), () => done(false));
    }
  }

  function loop(now) {
    presented = false;
    const playing = audioEnabled && audioCtx.state === 'running';
    const dt = Math.min(100, Math.max(0, now - lastTime));
    lastTime = now;
    if (autoLoop) {
      // Some drivers stall delivery when an asynchronous pipeline finishes.
      // Build PCM ahead from the start of profiling and drain at fixed pitch.
      const targetReserve = playing && translator.busy ? 90 : 0;
      const extra = Math.max(-0.05 * dt, Math.min(0.12 * dt, targetReserve - reserveMs));
      reserveMs += extra;
      pump(playing, dt);

      const t = performance.now();
      if (t - fpsLastUpdate >= 500) {
        const fps = Math.round((fpsFrames * 1000) / (t - fpsLastUpdate));
        const mhz = (cyclesPerSample * 0.048).toFixed(1);
        statusLeft.textContent = `Running 100% on GPU (${fps} Hz · ${mhz} MHz)`;
        fpsFrames = 0;
        fpsLastUpdate = t;
      }
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
}

main().catch((err) => {
  console.error(err);
  showError(err.stack || String(err));
});
