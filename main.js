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
const UOP_BUF_SIZE     = 32 * 1024 * 1024; // 16 MiB bundles + 16 MiB strided copies
const INDIRECT_BUF_SIZE = 48;              // 4 x vec3<u32> indirect dispatch args
const AUTO_START = 80;
const JIT_SLOTS        = 30;               // Indirect dispatch slots per compute pass
const AUDIO_BUF_FLOATS = 4096;
const AUDIO_LEAD = 2400; // 50 ms including packets still on the GPU
const INPUT_U32_COUNT  = 64;
// ?capture starts paused and exposes deterministic packet stepping for test/capture_golden.mjs.
const CAPTURE = new URLSearchParams(location.search).has('capture');
// ?capture&translated-empty runs the translated fast_exec (TRANSLATED, not COMPACT) with no
// blocks and an empty op table in place of the base fast_main, as the native
// PCSHADER_TRANSLATED_EMPTY=1 does. Capture mode only.
const TRANSLATED_EMPTY = CAPTURE && new URLSearchParams(location.search).has('translated-empty');
// ?capture&jit-records keeps each translator generate pass's op table and micro-op records
// for capture.takeRecords() (test/capture_golden.mjs --records). ?capture&jit-records-only
// also installs nothing, as the native PCSHADER_JIT_RECORDS. Capture mode only.
const JIT_RECORDS_ONLY = CAPTURE && new URLSearchParams(location.search).has('jit-records-only');
const JIT_RECORDS = JIT_RECORDS_ONLY || CAPTURE && new URLSearchParams(location.search).has('jit-records');
const jitRecords = [];

// Physical key IDs index XT_KEYS in pc_cpu.wgsl. 0..255 are raw test bytes.
const keyIds = new Map(`
  AltLeft AltRight ArrowDown ArrowLeft ArrowRight ArrowUp Backquote Backslash
  Backspace BracketLeft BracketRight CapsLock Comma ControlLeft ControlRight Delete
  Digit0 Digit1 Digit2 Digit3 Digit4 Digit5 Digit6 Digit7
  Digit8 Digit9 End Enter Equal Escape F1 F10
  F11 F12 F2 F3 F4 F5 F6 F7
  F8 F9 Home Insert KeyA KeyB KeyC KeyD
  KeyE KeyF KeyG KeyH KeyI KeyJ KeyK KeyL
  KeyM KeyN KeyO KeyP KeyQ KeyR KeyS KeyT
  KeyU KeyV KeyW KeyX KeyY KeyZ Minus NumLock
  Numpad0 Numpad1 Numpad2 Numpad3 Numpad4 Numpad5 Numpad6 Numpad7
  Numpad8 Numpad9 NumpadAdd NumpadDecimal NumpadDivide NumpadEnter NumpadMultiply NumpadSubtract
  PageDown PageUp Period Quote ScrollLock Semicolon ShiftLeft ShiftRight
  Slash Space Tab
`.trim().split(/\s+/).map((code, i) => [code, 256 + i]));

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

  let audioCtx = null, audioMuted = false;
  const monitorSounds = new Set();
  function audioOutput() {
    return audioCtx ??= new AudioContext({ sampleRate: 48000 });
  }
  async function playMonitorSound(clip, rate = 1) {
    if (audioMuted) return;
    const output = audioOutput();
    if (output.state === 'suspended') output.resume();
    const buffer = await clip;
    if (!buffer || audioMuted) return;
    const source = output.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    source.connect(output.destination);
    monitorSounds.add(source);
    source.onended = () => monitorSounds.delete(source);
    source.start();
  }
  const tube = canvas.prepareMonitor?.(device, swapFormat, playMonitorSound, fetchBytes('degauss.bin'), fetchBytes('buttons.bin'));

  // Load WGSL shaders, BIOS ROM, and default disk images
  statusLeft.textContent = 'Compiling WGSL GPU shaders...';
  const [compileWgsl, speaker, fast, cpu, renderWgsl, biosBytes, generator] = await Promise.all([
    fetchText('shaders/uop_compile.wgsl'),
    fetchText('shaders/speaker.wgsl'),
    fetchText('shaders/fast_exec.wgsl'),
    fetchText('shaders/pc_cpu.wgsl'),
    fetchText('shaders/vga_render.wgsl'),
    fetchBytes('bios/bios.bin'),
    fetchText('shaders/translate.wgsl'),
  ]);

  const [fastWgsl, cpuWgsl] = [fast, cpu].map(src => src + '\n' + speaker);

  if (biosBytes.length !== 65536) {
    showError(`Expected 65536-byte bios/bios.bin, got ${biosBytes.length} bytes.`);
    return;
  }

  const compileModule = device.createShaderModule({ label: 'uop_compile.wgsl', code: compileWgsl });
  const fastModule = device.createShaderModule({ label: 'fast_exec.wgsl', code: fastWgsl });
  const cpuModule = device.createShaderModule({ label: 'pc_cpu.wgsl', code: cpuWgsl });
  const renderModule = device.createShaderModule({ label: 'vga_render.wgsl', code: renderWgsl });

  // Check shader compilation diagnostics explicitly
  for (const [name, mod] of [
    ['uop_compile.wgsl', compileModule],
    ['fast_exec.wgsl', fastModule],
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

  // Backend compilation can fail after WGSL validation succeeds.
  device.pushErrorScope('validation');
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
  const pipelineError = await device.popErrorScope();
  if (pipelineError) {
    console.error(pipelineError.message);
    const errors = pipelineError.message.match(/^.*\berror:.*$/gm);
    showError('WebGPU pipeline error:\n' + (errors?.join('\n') || pipelineError.message));
    return;
  }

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
  // Separate indirect buffers so no dispatch ever binds its own indirect-args buffer as writable storage!
  const reportBytes = 5 * 4;
  const indCompFinBuf = device.createBuffer({
    label: 'ind-comp-fin',
    size: 24 + reportBytes, // Two indirect dispatches followed by the pacing report
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
  });
  const indFastBuf = device.createBuffer({
    label: 'ind-fast',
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
      { binding: 6, resource: { buffer: indColdBuf } },
      { binding: 7, resource: { buffer: vgaVramBuf } },
    ],
  });

  const basePipeline = fastPipeline;
  const baseGroup = buildFastGroup(basePipeline);
  let fastBindGroup = baseGroup;
  const translator = await createTranslator(device, memBuf, uopBuf, fastWgsl, generator, buildFastGroup,
    (pipeline = basePipeline, group = baseGroup) => {
      fastPipeline = pipeline;
      fastBindGroup = group;
    }, JIT_RECORDS ? words => { jitRecords.push(words); return JIT_RECORDS_ONLY; } : null);
  if (TRANSLATED_EMPTY) {
    // The op table at TRACE_TABLE stays zero: nothing activates a translation in capture
    // interpreter runs, and the memory buffer starts zeroed.
    const code = fastWgsl
      .replace('const TRANSLATED = false;', 'const TRANSLATED = true;')
      .replace('// TRANSLATED_BLOCKS', '');
    const module = device.createShaderModule({ label: 'fast_exec.wgsl (translated, empty)', code });
    fastPipeline = device.createComputePipeline({ label: 'translated-empty', layout: 'auto',
      compute: { module, entryPoint: 'fast_main' } });
    fastBindGroup = buildFastGroup(fastPipeline);
  }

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

  let floppyBytes = 0, hddBytes = 0;
  let bootDrive = 0x00;

  // Load default FreeDOS floppy & optional HDD image if present
  try {
    const fdBytes = await fetchBytes('disks/freedos.img');
    const aligned = new Uint8Array(Math.ceil(fdBytes.length / 4) * 4);
    aligned.set(fdBytes);
    device.queue.writeBuffer(diskBuf, 0, aligned);
    floppyBytes = fdBytes.length;
  } catch (e) {
    console.warn('No default disks/freedos.img found:', e.message);
    document.getElementById('floppy-name').textContent = '(empty)';
  }

  try {
    const hdBytes = await fetchBytes('disks/hdd.img');
    const aligned = new Uint8Array(Math.min(HDD_BUF_SIZE, Math.ceil(hdBytes.length / 4) * 4));
    aligned.set(hdBytes.subarray(0, aligned.length));
    device.queue.writeBuffer(diskBuf, HDD_BYTE_OFFSET, aligned);
    hddBytes = aligned.length;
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

  // ---- AudioWorklet (plays GPU-synthesized 48 kHz PCM samples) ----
  let speakerSetup = null;
  let audioNode = null;
  let audioEnabled = false;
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
    const output = audioOutput();
    if (output.state === 'suspended') await output.resume();
    if (!speakerSetup) {
      speakerSetup = output.audioWorklet.addModule('audio-worklet.js');
      await speakerSetup;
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
        if (lowAudio) audioDrop = data.type === 'low' ? 1 : 2;
      };
      audioNode.connect(audioCtx.destination);
      if (rngVol) audioNode.port.postMessage({ type: 'gain', value: Number(rngVol.value) / 100 });
      audioEnabled = true;
      audioMuted = false;
      updateSpeaker();
    }
  }

  btnAudio.addEventListener('click', async () => {
    if (!speakerSetup) {
      await ensureAudio();
      return;
    }
    if (!audioNode) return;
    audioMuted = !audioMuted;
    if (audioMuted) for (const sound of monitorSounds) sound.stop();
    audioNode.port.postMessage({ type: 'mute', value: audioMuted });
    updateSpeaker();
  });

  rngVol?.addEventListener('input', () => {
    if (audioNode) {
      audioNode.port.postMessage({ type: 'gain', value: Number(rngVol.value) / 100 });
    }
  });

  // ---- Keyboard ----
  function pushKey(code, released) {
    kbdQueue.push(keyIds.get(code) | (released ? 512 : 0));
  }

  const heldKeys = new Set();
  window.addEventListener('keydown', (e) => {
    if (e.target !== document.body && e.target !== canvas) return;
    if (e.code === 'Tab' && !tube && document.pointerLockElement !== canvas) return;
    if (keyIds.has(e.code)) {
      e.preventDefault();
      heldKeys.add(e.code);
      pushKey(e.code, false);
    }
  });

  window.addEventListener('keyup', (e) => {
    if (heldKeys.delete(e.code)) {
      e.preventDefault();
      pushKey(e.code, true);
    }
  });

  function releaseInput() {
    for (const code of heldKeys) pushKey(code, true);
    heldKeys.clear();
    mouseButtons = mouseDx = mouseDy = mouseHasMove = 0;
  }
  window.addEventListener('blur', releaseInput);
  canvas.addEventListener('blur', releaseInput);

  // ---- Mouse Raw Movement & Buttons ----
  const hint = document.getElementById('mouse-hint');
  const captureHint = hint.textContent;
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
    hint.textContent = locked ? 'Press Esc to release the mouse' : captureHint;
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

  document.getElementById('btn-reset').addEventListener('click', async () => {
    await ensureAudio().catch(() => {});
    resetPending = 1;
    kbdQueue.length = 0;
  });

  document.getElementById('btn-cad')?.addEventListener('click', async () => {
    await ensureAudio().catch(() => {});
    kbdQueue.push(1024);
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
      hddBytes = cap;
      document.getElementById('hdd-name').textContent = file.name;
    } else {
      const cap = Math.min(FLOPPY_BUF_SIZE, Math.ceil(raw.length / 4) * 4);
      const buf = new Uint8Array(cap);
      buf.set(raw.subarray(0, cap));
      device.queue.writeBuffer(diskBuf, 0, buf);
      floppyBytes = Math.min(raw.length, cap);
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
    byteSize -= byteSize % 512;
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
    saveGpuDisk(diskBuf, 0, floppyBytes, 'floppy_a.img');
  });
  document.getElementById('btn-save-c').addEventListener('click', () => {
    saveGpuDisk(diskBuf, HDD_BYTE_OFFSET, hddBytes, 'hdd_c.img');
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
  const inputF32 = new Float32Array(inputU32.buffer);
  let audioDrop = 0, resetSpeed = 0;
  let serviceMs = 0, completions = 0, queuedMs = 0;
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
    inputU32[40] = now.getFullYear();
    inputU32[41] = now.getMonth() + 1;
    inputU32[42] = now.getDate();
    inputU32[43] = autoLoop ? speedMode : cyclesPerSample;
    inputU32[44] = dispatchSamples;
    inputU32[45] = audioOffset;
    inputU32[46] = now.getDay();
    inputU32[47] = isFirst ? 1 : 0;
    inputU32[48] = doReset ? 1 : 0;
    inputU32[49] = bootDrive;
    inputU32[50] = floppyBytes;
    inputU32[51] = hddBytes;
    inputU32[52] = now.getHours();
    inputU32[53] = now.getMinutes();
    inputU32[54] = now.getSeconds();
    inputU32[55] = autoLoop ? translator.phase : 5;
    inputU32[56] = audioEnabled;
    inputU32[57] = lowAudio;
    inputU32[58] = audioDrop;
    inputF32[59] = accumMs;
    inputF32[60] = serviceMs;
    inputU32[61] = completions;
    inputF32[62] = queuedMs;
    inputU32[63] = resetSpeed;
    if (autoLoop) audioDrop = resetSpeed = serviceMs = completions = 0;
  }

  let autoSlots = JIT_SLOTS, audioPacket = 800, packetOffset = 0;
  function encodeJitComputePass(enc, slots = speedMode !== 0 ? JIT_SLOTS : autoSlots) {
    const pass = enc.beginComputePass();
    pass.setPipeline(coldInitPipeline);
    pass.setBindGroup(0, coldInitBindGroup);
    pass.dispatchWorkgroups(1, 1, 1);

    // Translated packets need fewer trips through the fallback shaders.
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
    packetOffset = ((resetPending ? 0 : packetOffset) + totalSamples) % 800;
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
    viewU32[2] = tube ? 2 : crtEffect;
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
      const measure = !!onDone;
      const version = translator.epoch;
      const stg = capture || measure ? allocAudioStaging() : null;
      const trace = displayTrace;
      let seq = -1;
      const offset = capture ? totalSamples * 4 : 0;
      if (stg) stg.busy = true;
      if (stg && measure) {
        const stats = offset + (trace ? 8 : 0);
        enc.copyBufferToBuffer(indCompFinBuf, 24, stg.buf, stats, reportBytes);
      }
      if (stg && capture) {
        enc.copyBufferToBuffer(audioBuf, 0, stg.buf, 0, totalSamples * 4);
        // Sample both CRTC start-address registers from the submitted frame.
        if (trace) enc.copyBufferToBuffer(stateBuf, 306 * 4, stg.buf, totalSamples * 4, 8);
        seq = audioSubmitSeq++;
        audioSubmitted += totalSamples;
      }

      device.queue.submit([enc.finish()]);

      if (stg) {
        const capturedCount = totalSamples;
        const mySeq = seq;
        const bytes = offset + (trace ? 8 : 0) + (measure ? reportBytes : 0);
        stg.buf.mapAsync(GPUMapMode.READ, 0, bytes).then(() => {
          const data = stg.buf.getMappedRange(0, bytes);
          if (measure && autoLoop && version === translator.epoch) {
            const [request, ready, slots, clock, packet] = new Uint32Array(data, bytes - reportBytes, 5);
            translator.update(request, ready);
            autoSlots = slots;
            audioPacket = packet;
            if (!speedMode) cyclesPerSample = clock;
          }
          if (!capture) {
            stg.buf.unmap();
            stg.busy = false;
            onDone(false);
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
          if (onDone) onDone(true);
        }).catch(() => {
          stg.busy = false;
          if (!capture) { onDone(false); return; }
          audioSubmitted -= capturedCount;
          audioPending.set(mySeq, null);
          flushPendingAudio();
          if (onDone) onDone(false);
        });
      }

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

    return !!stg;
  }

  // ---- Pure GPU Inspection Hook (for automated headless GPU testing) ----
  let autoLoop = !CAPTURE;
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
      resetSpeed = 1;
      speedMode = cps;
      cyclesPerSample = (cps === 0) ? AUTO_START : cps;
    },
    async loadFloppyBytes(uint8Array) {
      const aligned = new Uint8Array(Math.ceil(uint8Array.length / 4) * 4);
      aligned.set(uint8Array);
      device.queue.writeBuffer(diskBuf, 0, aligned);
      floppyBytes = uint8Array.length;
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
    async readVram(sz = VGA_VRAM_SIZE) {
      const stg = device.createBuffer({ size: sz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(vgaVramBuf, 0, stg, 0, sz);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(stg.getMappedRange()).slice();
      stg.unmap();
      stg.destroy();
      return u;
    },
    async readTextScreen(rows = 25, cols = 80) {
      const u = await this.readVram(rows * cols * 4);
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

  if (CAPTURE) window.__pcDebug.capture = createCapture();

  // Golden capture: the harness supplies every input word, so wall-clock time,
  // host pacing and asynchronous JIT installs cannot change the guest's packet stream.
  function createCapture() {
    const FRAME_W = 640, FRAME_H = 480;
    const RAM_BYTES = 1024 * 1024;
    const read = (buf, size, offset = 0) => {
      const stg = device.createBuffer({size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(buf, offset, stg, 0, size);
      device.queue.submit([enc.finish()]);
      return stg;
    };
    const take = async stg => {
      await stg.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(stg.getMappedRange()).slice();
      stg.destroy();
      return bytes;
    };
    const sha = async bytes => [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
      .map(b => b.toString(16).padStart(2, '0')).join('');
    const base64 = bytes => {
      let s = '';
      for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      return btoa(s);
    };
    const text = vram => {
      const u = new Uint32Array(vram.buffer, 0, 25 * 80);
      const lines = [];
      for (let r = 0; r < 25; r++) {
        let s = '';
        for (let c = 0; c < 80; c++) {
          const ch = u[r * 80 + c] & 0xff;
          s += ch >= 32 && ch < 127 ? String.fromCharCode(ch) : ' ';
        }
        lines.push(s.trimEnd());
      }
      return lines;
    };
    // The VGA renderer into a fixed-size RGBA target without CRT effects.
    const framePipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {module: renderModule, entryPoint: 'vs_main'},
      fragment: {module: renderModule, entryPoint: 'fs_main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const frameView = device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    const viewWords = new ArrayBuffer(16);
    new Float32Array(viewWords, 0, 2).set([FRAME_W, FRAME_H]);
    device.queue.writeBuffer(frameView, 0, viewWords);
    const frameGroup = device.createBindGroup({
      layout: framePipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: stateBuf}},
        {binding: 1, resource: {buffer: vgaVramBuf}},
        {binding: 2, resource: {buffer: frameView}},
      ],
    });
    const frameTex = device.createTexture({size: [FRAME_W, FRAME_H], format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    async function frame() {
      const stg = device.createBuffer({size: FRAME_W * FRAME_H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({colorAttachments: [{view: frameTex.createView(), loadOp: 'clear',
        clearValue: {r: 0, g: 0, b: 0, a: 1}, storeOp: 'store'}]});
      pass.setPipeline(framePipeline);
      pass.setBindGroup(0, frameGroup);
      pass.draw(3);
      pass.end();
      enc.copyTextureToBuffer({texture: frameTex}, {buffer: stg, bytesPerRow: FRAME_W * 4}, [FRAME_W, FRAME_H]);
      device.queue.submit([enc.finish()]);
      return take(stg);
    }
    return {
      // Run one packet from 64 host-supplied input words and hash what it produced.
      async packet(words, jit = false) {
        const input = Uint32Array.from(words);
        if (jit) input[55] = translator.phase;
        const samples = input[44];
        if (input[45] || samples < 1 || samples > 2048 || samples * Math.max(20, input[43]) > 1000000) {
          throw RangeError('Capture packets must fit in one dispatch');
        }
        device.queue.writeBuffer(inputBuf, 0, input);
        const enc = device.createCommandEncoder();
        encodeJitComputePass(enc, JIT_SLOTS);
        device.queue.submit([enc.finish()]);
        const pending = [read(indCompFinBuf, reportBytes, 24), read(audioBuf, samples * 4), read(stateBuf, STATE_BUF_SIZE),
          read(memBuf, RAM_BYTES), read(vgaVramBuf, VGA_VRAM_SIZE)];
        const [report, pcm, state, ram, vram] = await Promise.all(pending.map(take));
        const words32 = new Uint32Array(report.buffer);
        if (jit) {
          translator.update(words32[0], words32[1]);
          // Hold the next packet until a requested compile has installed or failed.
          while (translator.phase === 2) await new Promise(resolve => setTimeout(resolve, 1));
        }
        const [s, r, v, p] = await Promise.all([state, ram, vram, pcm].map(sha));
        return {
          phase: input[55], report: [...words32], regs: [...new Uint32Array(state.buffer, 0, 19)],
          state: s, ram: r, vram: v, pcmHash: p, pcm: base64(pcm), text: text(vram),
        };
      },
      // Full hashes of every guest-visible buffer plus the rendered VGA frame.
      async snapshot() {
        const pending = [read(stateBuf, STATE_BUF_SIZE), read(memBuf, MEM_BUF_SIZE), read(vgaVramBuf, VGA_VRAM_SIZE),
          read(diskBuf, DISK_BUF_SIZE)];
        const [state, mem, vram, disk] = await Promise.all(pending.map(take));
        const rgba = await frame();
        const canvas = new OffscreenCanvas(FRAME_W, FRAME_H);
        canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba.buffer), FRAME_W, FRAME_H), 0, 0);
        const png = new Uint8Array(await (await canvas.convertToBlob({type: 'image/png'})).arrayBuffer());
        return {
          regs: [...new Uint32Array(state.buffer, 0, 19)],
          state: await sha(state), ram: await sha(mem.subarray(0, RAM_BYTES)), ems: await sha(mem.subarray(RAM_BYTES)),
          vram: await sha(vram), floppy: await sha(disk.subarray(0, FLOPPY_BUF_SIZE)),
          hdd: await sha(disk.subarray(HDD_BYTE_OFFSET)), frame: await sha(rgba),
          png: base64(png), text: text(vram), translated: translator.installed,
        };
      },
      get phase() { return translator.phase; },
      // The generate passes since the last call, each as base64 little-endian u32 words.
      takeRecords() {
        return jitRecords.splice(0).map(words => base64(new Uint8Array(words.buffer)));
      },
    };
  }

  statusLeft.textContent = 'Running 100% on GPU (WebGPU WGSL)';
  statusLeft.className = 'status-ok';
  document.body.classList.add('running');

  // Normalize service times to 800 samples when adjusting the guest clock.
  const FRAME_MS = 1000 / 60;
  const MAX_IN_FLIGHT = 3;
  let lastTime = performance.now();
  let accumMs = FRAME_MS;
  let reserveMs = 0, frameCost = 0, lightMs = 0;
  let inFlight = 0;
  let fpsFrames = 0;
  let fpsLastUpdate = performance.now();
  let lastCompletion = 0;
  function onGpuFrameCompleted(submitted, samples) {
    inFlight--;
    fpsFrames++;
    const now = performance.now();
    const cost = (now - Math.max(submitted, lastCompletion)) * (800 / samples);
    serviceMs += cost;
    frameCost += (Math.min(cost, 2 * FRAME_MS) - frameCost) / 8;
    queuedMs = now - submitted;
    completions++;
    lastCompletion = now;
  }

  // Refill on audio consumption and GPU completion between display callbacks.
  function pump(playing, dt) {
    // Count submitted samples, including packets still in flight. Playback
    // stops consuming during an underrun, so no clock debt can accumulate.
    accumMs = playing
      ? (audioPlayed + AUDIO_LEAD - audioSubmitted) / 48 + reserveMs
      : Math.min(FRAME_MS * 8, accumMs + dt);
    let submitted = 0;
    while (submitted < 2) {
      // Finish the partial frame when switching back from 640-sample packets.
      const samples = playing && audioPacket !== 800 ? audioPacket : 800 - packetOffset;
      const ms = samples / 48;
      if (accumMs < ms * 0.85) break;
      if (inFlight >= (playing ? 2 : MAX_IN_FLIGHT)) {
        if (!playing) accumMs = Math.min(accumMs, FRAME_MS);
        break;
      }
      accumMs = Math.max(-FRAME_MS * 0.5, accumMs - ms);
      submitted++;
      inFlight++;
      const submitTime = performance.now();
      const done = (delivered) => {
        onGpuFrameCompleted(submitTime, samples);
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
      // Only build a jitter reserve when GPU work takes most of a frame.
      const pressure = Math.max(0, Math.min(1, (frameCost - 11) / 3));
      const target = playing ? pressure * (translator.busy ? 260 : 70) : 0;
      // A brief pause between expensive packets is not sustained headroom.
      lightMs = frameCost < 10 ? lightMs + dt : 0;
      const drain = lightMs > 600 ? 0.18 : 0.025;
      reserveMs += Math.max(-drain * dt, Math.min(0.25 * dt, target - reserveMs));
      pump(playing, dt);

      const t = performance.now();
      // Firefox can hold completed readbacks for 100 ms until the next submit.
      if (!presented && inFlight && t - lastCompletion > FRAME_MS / 2) device.queue.submit([]);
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
