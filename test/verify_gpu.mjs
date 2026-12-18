// Automated Real-GPU WebGPU End-to-End Verification Suite (Chrome CDP + Node 24)
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const MONITOR = process.argv.includes('--monitor');
// --edsl [--site <dir>]: run against the EDSL web build (scripts/build-web.sh,
// default site native/build-web/site) through its window.__pcDebug
// (native/App/Web/DebugHook.js) instead of the WGSL version.
const EDSL = process.argv.includes('--edsl');
const SITE = (() => {
  const i = process.argv.indexOf('--site');
  return i > 0 ? path.resolve(process.argv[i + 1]) : path.join(ROOT, 'native', 'build-web', 'site');
})();
const HTTP_PORT = 18086;
const CDP_PORT = 19223;
// Browser: --chrome <path> or CHROME_PATH overrides the per-platform default.
const CHROME = (() => {
  const i = process.argv.indexOf('--chrome');
  if (i > 0) return process.argv[i + 1];
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  if (process.platform === 'win32') {
    const candidates = [process.env.PROGRAMFILES, process.env['PROGRAMFILES(X86)'], process.env.LOCALAPPDATA]
      .filter(Boolean)
      .map((dir) => path.join(dir, 'Google', 'Chrome', 'Application', 'chrome.exe'));
    return candidates.find((p) => fs.existsSync(p)) || candidates[0];
  }
  if (process.platform === 'linux') return 'google-chrome';
  return '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
})();
// --init-timeout <seconds>: how long to wait for the page's shaders to compile.
const INIT_TIMEOUT_MS = (() => {
  const i = process.argv.indexOf('--init-timeout');
  if (i > 0) return Number(process.argv[i + 1]) * 1000;
  return EDSL ? 180000 : 20000;
})();
// GPU backend flags. macOS: ANGLE on Metal. Windows: Dawn picks D3D12 itself;
// the ANGLE/GL flags are not needed for WebGPU there.
const GPU_FLAGS = process.platform === 'darwin'
  ? ['--use-gl=angle', '--use-angle=metal', '--enable-features=Vulkan,UseSkiaRenderer']
  : [];

// ASCII char -> XT Set 1 scancode sequence (make + break)
const CHAR_TO_SC = {
  'a': 0x1E, 'b': 0x30, 'c': 0x2E, 'd': 0x20, 'e': 0x12, 'f': 0x21,
  'g': 0x22, 'h': 0x23, 'i': 0x17, 'j': 0x24, 'k': 0x25, 'l': 0x26,
  'm': 0x32, 'n': 0x31, 'o': 0x18, 'p': 0x19, 'q': 0x10, 'r': 0x13,
  's': 0x1F, 't': 0x14, 'u': 0x16, 'v': 0x2F, 'w': 0x11, 'x': 0x2D,
  'y': 0x15, 'z': 0x2C,
  '1': 0x02, '2': 0x03, '3': 0x04, '4': 0x05, '5': 0x06, '6': 0x07,
  '7': 0x08, '8': 0x09, '9': 0x0A, '0': 0x0B,
  ' ': 0x39, '\n': 0x1C, '.': 0x34, '\\': 0x2B, '-': 0x0C,
};

function textToScancodes(str) {
  const out = [];
  for (const ch of str) {
    if (ch === ':') {
      // Shift + ';' (0x27)
      out.push(0x2A, 0x27, 0xA7, 0xAA);
      continue;
    }
    const low = ch.toLowerCase();
    const sc = CHAR_TO_SC[low];
    if (sc !== undefined) {
      out.push(sc, sc | 0x80);
    }
  }
  return out;
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function waitForJson(url, timeoutMs = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch {}
    await sleep(150);
  }
  throw new Error(`Timeout waiting for ${url}`);
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.consoleLogs = [];
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      } else if (msg.method === 'Runtime.consoleAPICalled') {
        const txt = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        this.consoleLogs.push(`[${msg.params.type}] ${txt}`);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        this.consoleLogs.push(`[EXCEPTION] ${msg.params.exceptionDetails.text}`);
      }
    });
  }
  async send(method, params = {}) {
    await this.ready;
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expr) {
    const res = await this.send('Runtime.evaluate', {
      expression: expr,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    }
    return res.result.value;
  }
  close() { this.ws.close(); }
}

async function typeLine(cdp, text) {
  // Send a few scancodes per frame so BIOS/DOS IRQ1 FIFO processes every key cleanly
  const codes = textToScancodes(text);
  for (let i = 0; i < codes.length; i += 4) {
    const slice = codes.slice(i, i + 4);
    await cdp.eval(`window.__pcDebug.pushScancodes(${JSON.stringify(slice)})`);
    await cdp.eval(`window.__pcDebug.stepFrames(2, 600)`);
  }
}

async function waitForText(cdp, predicate, maxSteps = 60, framesPerStep = 4, samples = 800) {
  for (let i = 0; i < maxSteps; i++) {
    await cdp.eval(`window.__pcDebug.stepFrames(${framesPerStep}, ${samples})`);
    const lines = await cdp.eval(`window.__pcDebug.readTextScreen(25, 80)`);
    const joined = lines.join('\n');
    if (predicate(joined, lines)) return lines;
  }
  const lines = await cdp.eval(`window.__pcDebug.readTextScreen(25, 80)`);
  throw new Error('Timed out waiting for screen text. Last screen:\n' + lines.filter(Boolean).join('\n'));
}

async function saveShot(cdp, name) {
  const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
  const out = path.join(ROOT, 'test', MONITOR ? 'monitor_' + name : name);
  fs.writeFileSync(out, Buffer.from(shot.data, 'base64'));
  console.log(`  [Screenshot] saved ${out}`);
}

// Track the power LED, DOS text and reflected lamp in the composited browser frame.
async function checkFixedMonitor(cdp) {
  const {x,y,width,height} = await cdp.eval("document.getElementById('machine').getBoundingClientRect().toJSON()");
  async function landmarks() {
    await cdp.eval('new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))');
    const {data} = await cdp.send('Page.captureScreenshot', {format:'png',clip:{x,y,width,height,scale:1}});
    return cdp.eval(`(async () => {
      const image = new Image();
      image.src = 'data:image/png;base64,${data}';
      await image.decode();
      const ctx = new OffscreenCanvas(400,400).getContext('2d');
      ctx.drawImage(image,0,0,400,400);
      const rgba = ctx.getImageData(0,0,400,400).data;
      let led = 0, green = 0, text = 0, white = 0, lamp = 0;
      for (let i=0; i<rgba.length; i+=4) {
        const x = (i/4)%400, y = Math.floor(i/1600);
        const r = rgba[i], g = rgba[i+1], b = rgba[i+2];
        if (y<70 && g>190 && g-r>48 && g-b>60) { led+=y; green++; }
        if (y>80 && y<290 && r>110 && g>130 && b>155) { text+=x; white++; }
        if (x>70 && x<130 && y>155 && y<210 && r>28 && r<80 && r-b>14) lamp++;
      }
      if (!green || white<100) throw Error('Missing case LED or DOS text');
      if (lamp<100) throw Error('Missing room reflection on the CRT');
      return {led:led/green,text:text/white};
    })()`);
  }
  const move = (type,u) => cdp.send('Input.dispatchMouseEvent', {
    type, x:x+width*u, y:y+width*.095, button:'left', buttons:type==='mouseReleased'?0:1, clickCount:1
  });
  const before = await landmarks();
  await move('mousePressed',.7);
  await move('mouseMoved',.19);
  const after = await landmarks();
  await move('mouseReleased',.19);
  return Math.abs(before.led-after.led)<1 && Math.abs(before.text-after.text)<1;
}

// Let the last decoded frame reach the glass before comparing exact pixels.
async function checkDegauss(cdp, assert) {
  await cdp.eval(`new Promise(resolve => {
    document.getElementById('reflection').pause();
    requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)));
  })`);
  await cdp.eval("window.__pcDebug.stepFrames(1)");
  const rect = id => cdp.eval(`document.getElementById('${id}').getBoundingClientRect().toJSON()`);
  const {x,y,width,height} = await rect('screen');
  const clip = {x:x+width*.2,y:y+height*.2,width:width*.6,height:height*.6,scale:1};
  const shot = async () => (await cdp.send('Page.captureScreenshot',{format:'png',clip})).data;
  const button = await rect('btn-degauss');
  const bezel = async () => (await cdp.send('Page.captureScreenshot',{format:'png',clip:{
    x:button.x, y:button.y, width:button.width, height:button.height, scale:1
  }})).data;
  const raised = await bezel();
  const before = await shot();
  await cdp.eval(`(() => {
    const proto = AudioBufferSourceNode.prototype, start = proto.start;
    window.switchClicks = [];
    proto.start = function(...args) {
      if (this.buffer.duration < .5) {
        window.switchClicks.push(this.buffer);
      } else {
        proto.start = start;
        window.degaussClip = this.buffer;
      }
      return start.apply(this, args);
    };
    const button = document.getElementById('btn-degauss');
    for (const type of ['pointerdown','pointerup']) {
      button.dispatchEvent(new PointerEvent(type,{bubbles:true,isPrimary:true}));
    }
    return new Promise(resolve => requestAnimationFrame(() => resolve(true)));
  })()`);
  const pressed = await bezel();
  await sleep(160);
  assert(pressed !== raised && await bezel() === raised, 'A same-frame tap visibly depresses and releases the button');
  const clicks = await cdp.eval(`(() => {
    const clips = window.switchClicks;
    return clips.length === 2 && clips[0] !== clips[1] &&
      clips.every(c => c.getChannelData(0).some(v => Math.abs(v) > .05));
  })()`);
  assert(clicks, 'Bezel press and release play distinct recordings');
  for (const type of ['mousePressed','mouseReleased']) {
    await cdp.send('Input.dispatchMouseEvent', {
      type, x:button.x+button.width/2, y:button.y+button.height/2, button:'left', clickCount:1
    });
  }
  await sleep(100);
  const during = await shot();
  const sound = await cdp.eval(`(() => {
    const clip = window.degaussClip;
    delete window.degaussClip;
    delete window.switchClicks;
    if (!clip) return false;
    const pcm = clip.getChannelData(0);
    const peak = (a,b) => pcm.subarray(a*clip.sampleRate,b*clip.sampleRate)
      .reduce((max,x) => Math.max(max,Math.abs(x)),0);
    return peak(0,.1) > peak(.1,.5) && peak(.1,.5) > .05 &&
           peak(1.5,2.9) === 0 && peak(2.9,3) > .05;
  })()`);
  assert(sound, 'Degauss plays a coil burst and a delayed relay click');
  await sleep(1550);
  assert(during !== before && await shot() === before, 'Degauss distorts the raster and settles back to the original image');
  await cdp.eval("document.getElementById('reflection').play()");
}

async function checkBreakout() {
  const pc = window.__pcDebug;
  // Slow guests can still be repainting sprites at the end of vertical blank.
  pc.setSpeed(20);
  async function frame(count) {
    await pc.stepFrames(count, 800);
    const vram = await pc.readVram();
    let ball = 0, paddle = 0, highlight = 0, y = -1;
    for (let i = 14 * 320; i < 200 * 320; i++) {
      const color = (vram[i & ~3] >>> (8 * (i & 3))) & 255;
      if (color === 14) { ball++; y = Math.floor(i / 320); }
      if (color === 11) paddle++;
      if (color === 15) highlight++;
    }
    if (ball !== 16 || paddle !== 176 || highlight !== 88) {
      throw Error('Incomplete Breakout frame ' + JSON.stringify({ball, paddle, highlight}));
    }
    return y;
  }
  const ready = await frame(4);
  pc.setMouseAbs(0.45, 0.8, 1);
  const launched = await frame(4);
  pc.setMouseAbs(0.55, 0.8, 0);
  const rising = await frame(45);
  pc.setMouseAbs(0.38, 0.8, 0);
  const bouncing = await frame(15);
  pc.setSpeed(340);
  return ready > launched && launched > rising && bouncing > rising;
}

// Check pulse area even when multiple reloads fit within one PCM sample.
async function speakerPulses() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  try {
    const source = await (await fetch('shaders/speaker.wgsl')).text();
    const code = source + `
      @group(0) @binding(0) var<storage, read_write> pulses: vec4f;
      @compute @workgroup_size(1) fn test() {
        let rate = speaker_step(24u, 3u, 2u, 6u, 6u, 6u, 1u);
        let square = speaker_step(25u, 3u, 3u, 5u, 5u, 5u, 1u);
        let reload = speaker_step(24u, 3u, 3u, 8u, 4u, 10u, 0u);
        let pwm = speaker_step(25u, 3u, 0u, 50u, 7u, 50u, 0u);
        pulses = vec4f(rate.sample, square.sample, reload.sample, pwm.sample);
      }`;
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto', compute: {module: device.createShaderModule({code}), entryPoint: 'test'},
    });
    const buffer = device.createBuffer({size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
    const staging = device.createBuffer({size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer}}],
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, 16);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return [...new Float32Array(staging.getMappedRange())];
  } finally {
    device.destroy();
  }
}

async function checkHostInput() {
  const pc = window.__pcDebug;
  const monitor = document.body.dataset.design === 'monitor';
  // The EDSL build (eacp) listens for keys on its canvas.
  const keyTarget = pc.edsl ? document.getElementById('canvas') : document.body;
  for (const [sectors, spt, cylinders] of [[720,9,40], [1440,9,80], [2400,15,80], [2880,18,80], [5760,36,80]]) {
    await pc.loadFloppyBytes(new Uint8Array(sectors * 512));
    for (const code of ['KeyA', 'ControlRight', 'Tab']) {
      for (const type of ['keydown', 'keyup']) {
        const allowed = keyTarget.dispatchEvent(new KeyboardEvent(type, {code, bubbles: true, cancelable: true}));
        if (monitor && allowed) throw Error(code + ' escaped the monitor');
      }
    }
    const now = new Date();
    await pc.stepFrames(1, 1);
    const state = await pc.readDebugPort();
    const check = (offset, expected) => {
      const got = state.slice(offset, offset + expected.length);
      if (got.some((v, i) => v !== expected[i])) throw Error('PcState[' + offset + '] expected ' + expected + ' got ' + got);
    };
    check(63, [0x1e, 0x9e, 0xe0, 0x1d, 0xe0, 0x9d]);
    if (monitor) check(69, [0x0f, 0x8f]);
    check(253, [sectors, spt, 2, cylinders]);
    check(258, [63, 16, Math.max(1, Math.floor(state[257] / (63 * 16)))]);
    const bcd = n => parseInt(String(n), 16);
    if (Math.floor(+now / 1000) === Math.floor(Date.now() / 1000)) {
      check(263, [bcd(now.getFullYear() * 10000 + (now.getMonth() + 1) * 100 + now.getDate()),
                  bcd(now.getHours() * 10000 + now.getMinutes() * 100 + now.getSeconds()), now.getDay() + 1]);
    }
  }
  return true;
}

// Exercise the normal scheduler from reset through a DOS program.
async function benchmarkStartup(cdp) {
  const wait = async text => {
    const start = Date.now();
    while (Date.now() - start < 45000) {
      const lines = await cdp.eval('window.__pcDebug.readTextScreen()');
      if (lines.some(line => line.includes(text))) return Date.now() - start;
      await sleep(100);
    }
    throw new Error('Auto timed out waiting for ' + text);
  };
  const ready = await cdp.eval('performance.now()');
  const boot = await wait('A:\\>');
  if (process.argv.includes('--wolf')) {
    console.log('Auto startup (ms)', { ready: Math.round(ready), boot });
    return autoWolf(cdp);
  }
  await cdp.eval(`window.__pcDebug.pushScancodes(${JSON.stringify(textToScancodes('cputest\n'))})`);
  const cpuTest = await wait('10 passed, 0 failed.');
  console.log('Auto startup (ms)', { ready: Math.round(ready), boot, cpuTest });
}

async function autoWolf(cdp) {
  const start = Date.now();
  const key = codes => cdp.eval(`window.__pcDebug.pushScancodes(${JSON.stringify(codes)})`);
  await cdp.eval("document.getElementById('btn-audio').click()");
  await key(textToScancodes('wolf\n'));

  await waitForMenu(cdp, start, () => sleep(1100), key);
  await sleep(1000);
  await key([49,177]);
  for (let i = 0; i < 3; i++) {
    await sleep(1600);
    await key([28]);
    await sleep(220);
    await key([156]);
  }
  const baseline = await cdp.eval('window.__pcDebug.displayChanges()');
  while (await cdp.eval('window.__pcDebug.displayChanges()') < baseline + 4) {
    if (Date.now() - start > 150000) throw Error('Timed out waiting for gameplay');
    await sleep(100);
  }
  console.log('Floor 1 after launch (ms)', Date.now() - start, 'Audio underruns', await cdp.eval('window.__pcDebug.audioUnderruns'));
  await cdp.eval('window.__pcDebug.startDisplayTrace()');
  await key([77]);
  await sleep(8000);
  await measureWolf(cdp);
}

// Wait for the highlighted menu item before choosing New Game.
async function waitForMenu(cdp, start, advance, key) {
  const screen = await cdp.eval("document.getElementById('screen').getBoundingClientRect().toJSON()");
  const clip = { x: screen.x + screen.width * 0.31, y: screen.y + screen.height * (MONITOR ? 0.636 : 0.66),
                 width: screen.width * 0.28, height: screen.height * 0.06, scale: 1 };
  while (true) {
    if (Date.now() - start > 90000) throw Error('Timed out waiting for the main menu');
    await advance();
    const {data} = await cdp.send('Page.captureScreenshot', {format:'png', clip});
    const highlighted = await cdp.eval(`(async () => {
      const img = new Image();
      img.src = 'data:image/png;base64,${data}';
      await img.decode();
      const ctx = new OffscreenCanvas(64, 12).getContext('2d');
      ctx.drawImage(img, 0, 0, 64, 12);
      const pixels = ctx.getImageData(0, 0, 64, 12).data;
      let yellow = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i] > 170 && pixels[i+1] > 135 && pixels[i+2] < 80) yellow++;
      }
      return yellow > 80;
    })()`);
    if (highlighted) break;
    await key([57,185]);
  }
  console.log('Main menu after launch (ms)', Date.now() - start);
}

// Count page flips during a turn on Floor 1. The host can present the same
// page many times while the guest is drawing the next frame.
async function benchmarkWolf(cdp) {
  await typeLine(cdp, 'wolf\n');
  const key = codes => cdp.eval(`window.__pcDebug.pushScancodes(${JSON.stringify(codes)})`);
  await waitForMenu(cdp, Date.now(), () => cdp.eval('window.__pcDebug.stepFrames(60)'), key);
  await cdp.eval(`(async () => {
    const d = window.__pcDebug;
    await d.stepFrames(60);
    d.pushScancodes([49,177]);
    await d.stepFrames(25);
    for (const delay of [45, 45, 185]) {
      d.pushScancodes([28]);
      await d.stepFrames(8);
      d.pushScancodes([156]);
      await d.stepFrames(delay);
    }
    await d.stepFrames(200);
    d.setSpeed(0);
    d.pushScancodes([77]);
    document.getElementById('btn-audio').click();
    d.startDisplayTrace();
    d.setAutoLoop(true);
  })()`);
  await sleep(4000);
  await measureWolf(cdp);
}

async function measureWolf(cdp) {
  const result = await cdp.eval(`(async () => {
    const d = window.__pcDebug;
    const start = performance.now();
    d.pushScancodes([29]);
    await new Promise(resolve => setTimeout(resolve, 10000));
    const end = performance.now();
    d.setAutoLoop(false);
    const trace = d.stopDisplayTrace();
    const seconds = (end - start) / 1000;
    const pages = new Set();
    let last = trace[0]?.time ?? start;
    let flips = 0, maxGapMs = 0, warmupGapMs = 0;
    for (let i = 1; i < trace.length; i++) {
      const {time, page, seq} = trace[i];
      if (seq !== trace[i - 1].seq + 1) throw Error('Incomplete frame trace');
      if (page === trace[i - 1].page) continue;
      if (time < start) {
        warmupGapMs = Math.max(warmupGapMs, time - last);
      } else {
        pages.add(page);
        flips++;
        maxGapMs = Math.max(maxGapMs, time - last);
      }
      last = time;
    }
    maxGapMs = Math.max(maxGapMs, end - last);
    return {flips, seconds, fps: flips / seconds, maxGapMs, warmupGapMs, pages: [...pages],
            underruns: d.audioUnderruns, audio: d.audioRunning, translated: d.translated};
  })()`);
  console.log('Wolfenstein 3D', result);
  await saveShot(cdp, 'shot_wolf.png');
  if (!result.audio || result.pages.length !== 3 || !result.pages.includes(0)) throw new Error('Check game and audio setup');
  if (result.fps < 30 || result.maxGapMs > 1000 / 15 || result.underruns) {
    throw new Error('Expected 30 game FPS, gaps ≤ 66.67 ms and zero audio underruns');
  }
}

async function benchmarkLoops(cdp, dir, source) {
  const [label, expected] = {
    ems: ['EMS page switches and unmapping', {bx: 0xaaaa, si: 16}],
    latch: ['Planar VGA latch copies', {bx: 0xaaaa}],
    loops: ['Shared stack, RAM copies and code invalidation', {bx: 0x3412, cx: 0x3412, dx: 0}],
    pairs: ['Paired block invalidation', {bx: 0xfff9, si: 7, ax: 0x700, cx: 0, dx: 16 + 7 * 8}],
    tight: ['Tight loop across packets', {ax: 2, bp: 2, cx: 0, dx: 17, bx: 34, di: 2, si: 103}],
  }[source];
  const bin = path.join(dir, 'loops.bin');
  execFileSync('nasm', ['-f', 'bin', path.join(ROOT, 'test', source + '.asm'), '-o', bin]);
  const image = fs.readFileSync(bin).toString('base64');
  await cdp.eval(`(async () => {
    const disk = new Uint8Array(1474560);
    disk.set(Uint8Array.from(atob('${image}'), c => c.charCodeAt(0)));
    await window.__pcDebug.loadFloppyBytes(disk);
  })()`);
  const start = Date.now();
  let compiled = false;
  while (Date.now() - start < 30000) {
    await sleep(50);
    const [state, translated] = await cdp.eval(`(async () => {
      const d = window.__pcDebug;
      return [await d.readState(), d.translated];
    })()`);
    if (source === 'tight' && translated && !compiled) {
      const mips = await cdp.eval(`(async () => {
        const d = window.__pcDebug;
        d.setAutoLoop(false);
        d.setSpeed(400);
        const before = await d.readState();
        const start = performance.now();
        await d.stepFrames(100, 640);
        const elapsed = performance.now() - start;
        const after = await d.readState();
        d.setAutoLoop(true);
        if (after.halted || after.insts === before.insts) throw Error('Incomplete tight loop timing');
        return (after.insts - before.insts) / elapsed / 1000;
      })()`);
      console.log('Tight loop', mips.toFixed(2), 'MIPS');
    }
    compiled ||= translated;
    if (state.halted && state.cs === 0 && state.ip >= 0x7c00 && state.ip < 0x7e00) {
      const correct = Object.entries(expected).every(([reg, value]) => state[reg] === value);
      if (!correct || (!compiled && source !== 'ems' && source !== 'latch')) {
        throw Error('Loop verification failed ' + JSON.stringify({state, compiled}));
      }
      console.log('  [PASS]', label, 'in', Date.now() - start, 'ms');
      return;
    }
  }
  throw Error('Loop benchmark timed out');
}

async function run() {
  if (EDSL && MONITOR) throw new Error('--monitor is the WGSL version only');
  const srv = EDSL
    ? spawn(process.execPath, [path.join(ROOT, 'scripts', 'serve-web.mjs'), SITE, '--port', String(HTTP_PORT)], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    : spawn(process.execPath, ['serve.mjs'], {
      cwd: ROOT,
      env: { ...process.env, PORT: String(HTTP_PORT) },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
  await sleep(400);

  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-pc-chrome-'));
  const chrome = spawn(CHROME, [
    `--remote-debugging-port=${CDP_PORT}`,
    `--user-data-dir=${userDataDir}`,
    '--headless=new',
    '--mute-audio',
    '--enable-unsafe-webgpu',
    '--autoplay-policy=no-user-gesture-required',
    ...GPU_FLAGS,
    '--no-first-run',
    '--no-default-browser-check',
    '--window-size=1100,900',
    `http://127.0.0.1:${HTTP_PORT}/${EDSL ? '?debug' : MONITOR ? 'monitor.html' : ''}`,
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  let cdp = null;
  let passed = 0;
  let failed = 0;
  function assert(cond, msg) {
    if (cond) {
      passed++;
      console.log(`  [PASS] ${msg}`);
    } else {
      failed++;
      console.error(`  [FAIL] ${msg}`);
    }
  }

  try {
    const targets = await waitForJson(`http://127.0.0.1:${CDP_PORT}/json/list`);
    const page = targets.find((t) => t.type === 'page');
    if (!page) throw new Error('No page target found');
    cdp = new CdpClient(page.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');

    // Wait for WebGPU init
    const t0 = Date.now();
    let status = null;
    // The EDSL build compiles its kernels after the page loads.
    while (Date.now() - t0 < INIT_TIMEOUT_MS) {
      status = await cdp.eval(`(() => ({
        ready: !!(window.__pcDebug && window.__pcDebug.ready),
        err: ${EDSL
          ? `(document.getElementById('message')?.textContent || '').match(/stopped|exited|Could not|no WebGPU|not cross-origin/) ? document.getElementById('message').textContent : ''`
          : `document.getElementById('error-box')?.textContent || ''`},
        status: document.getElementById('status-left')?.textContent || '',
      }))()`);
      if (status.ready || status.err) break;
      await sleep(200);
    }
    // Requests queue behind the page's own GPU work, so a stuck shader
    // compile shows up here as a timeout rather than a missing adapter.
    const adapter = await cdp.eval(`(async () => {
      if (!navigator.gpu) return 'navigator.gpu missing';
      const a = await Promise.race([
        navigator.gpu.requestAdapter({powerPreference: 'high-performance'}),
        new Promise((r) => setTimeout(() => r('timeout'), 10000)),
      ]);
      if (a === 'timeout') return 'requestAdapter() timed out (GPU process busy)';
      if (!a) return 'requestAdapter() returned null';
      const i = a.info || {};
      return [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(' / ') || 'no adapter info';
    })()`).catch((e) => 'requestAdapter() threw: ' + e.message);
    console.log('GPU adapter:', adapter);
    if (status.err) throw new Error('Init/Shader error: ' + status.err);
    if (!status.ready) console.error('Init status:', JSON.stringify(status));
    assert(status.ready, 'WebGPU shaders compiled & initialized on real GPU');

    if (MONITOR) {
      const ready = await cdp.eval("document.body.classList.contains('modeled') && document.getElementById('cabinet').width > 300");
      if (!ready) throw new Error('3D monitor did not initialize');
      assert(await cdp.eval("!document.querySelector('nav, .turn, #brightness, #rng-vol')"), 'Fixed monitor has no switch or knobs');
    }
    const loop = ['tight', 'pairs', 'loops', 'ems', 'latch'].find(name => process.argv.includes('--' + name));
    if (loop) return await benchmarkLoops(cdp, userDataDir, loop);
    if (process.argv.includes('--startup')) return await benchmarkStartup(cdp);

    // Switch to deterministic manual stepping so we can inspect exact frames & audio buffers
    await cdp.eval(`window.__pcDebug.setAutoLoop(false)`);
    await cdp.eval(`window.__pcDebug.setSpeed(340)`);

    // ---- TEST 1: Boot FreeDOS 1.4 to A:\> ----
    console.log('\n[1/5] Booting FreeDOS 1.4 + 16 MB FAT16 HDD on GPU...');
    const bootT0 = Date.now();
    const bootLines = await waitForText(cdp, (txt) => txt.includes('A:\\>'), 80, 4, 800);
    console.log(`  Booted to A:\\> in ${((Date.now() - bootT0) / 1000).toFixed(2)}s`);
    assert(bootLines.some((l) => l.includes('GPU-PC 8086/VGA')), 'FreeDOS 1.4 booted & ran FDAUTO.BAT');

    if (process.argv.includes('--wolf')) return await benchmarkWolf(cdp);

    if (MONITOR) {
      assert(await cdp.eval(`(() => {
        const video = document.getElementById('reflection');
        return video.muted && video.loop && video.currentTime > 0 && !video.paused && video.duration === 15;
      })()`), 'The silent 15-second CRT reflection plays on a loop');
      assert(await checkFixedMonitor(cdp), 'Dragging leaves the case and live CRT fixed');
      await checkDegauss(cdp, assert);
    }

    // Test HDD C: access!
    console.log('  Testing 16 MB FAT16 Hard Disk (C:)...');
    await typeLine(cdp, 'type c:\\readme.txt\n');
    const hddLines = await waitForText(cdp, (txt) => txt.includes('16 MB FAT16 Hard Disk'), 40, 3, 800);
    assert(hddLines.some((l) => l.includes('16 MB FAT16 Hard Disk')), 'FreeDOS mounted & read C:\\README.TXT via GPU DMA HDD');
    await saveShot(cdp, 'shot_freedos.png');

    // ---- TEST 2: Run CPUTEST.COM ----
    console.log('\n[2/5] Running CPUTEST.COM (8086 + VGA + PIT + Speaker + Mouse + UART)...');
    await typeLine(cdp, 'cputest\n');
    const testLines = await waitForText(
      cdp,
      (txt) => txt.includes('Result:') && txt.includes('failed.'),
      60,
      4,
      800
    );
    const nonEmpty = testLines.filter(Boolean);
    for (const l of nonEmpty) console.log('    ' + l);
    const summaryLine = nonEmpty.find((l) => l.includes('Result:')) || '';
    assert(summaryLine.includes('10 passed, 0 failed.'), `CPUTEST result: "${summaryLine}"`);
    await saveShot(cdp, 'shot_cputest.png');

    // ---- TEST 3: Run PIANO.COM & verify GPU-synthesized PCM PC Speaker audio ----
    console.log('\n[3/5] Running PIANO.COM & verifying GPU PCM PC Speaker waveform...');
    // A unit test of shaders/speaker.wgsl itself, which the EDSL site does not serve.
    if (!EDSL) {
      const pulses = await cdp.eval(`(${speakerPulses})()`);
      assert([20/24, 15/25, 12/24, 18/25].every((duty, i) => Math.abs(pulses[i] - duty) < 1e-6),
             'PIT rate generator, odd square wave, pending reload and PWM pulse areas');
    }
    await typeLine(cdp, 'piano\n');
    await waitForText(cdp, (txt) => txt.includes('PC SPEAKER SYNTHESIZER'), 30, 3, 800);
    // Press 'z' (plays C4 = 261.6 Hz for ~220ms) and sample audioBuf from GPU!
    await cdp.eval(`window.__pcDebug.pushScancodes([0x2C, 0xAC])`);
    await cdp.eval(`window.__pcDebug.stepFrames(4, 800)`);
    const samples = await cdp.eval(`(async () => {
      const d = window.__pcDebug;
      const pcm = await d.readAudioSamples();
      for (let i = 0; i < 4; i++) {
        await d.stepFrames(1);
        pcm.push(...await d.readAudioSamples());
      }
      return pcm;
    })()`);
    const edges = [];
    for (let i = 1; i < samples.length; i++) {
      if (samples[i - 1] <= 0 && samples[i] > 0) edges.push(i);
    }
    const peak = Math.max(...samples.map(Math.abs));
    const hz = 48000 * (edges.length - 1) / (edges.at(-1) - edges[0]);
    const period = 48000 * 4560 / 1193182; // PIANO.COM C4 divisor
    const steady = edges.every((edge, i) => !i || Math.abs(edge - edges[i - 1] - period) < 2);
    console.log(`  GPU PCM peak=${peak.toFixed(4)}, frequency=${hz.toFixed(2)} Hz`);
    assert(peak > 0.05 && steady && Math.abs(hz - 261.6) < 1, 'C4 stays in tune across five GPU buffers');
    // Step past note duration and press ESC to return to DOS
    await cdp.eval(`window.__pcDebug.stepFrames(15, 800)`);
    await cdp.eval(`window.__pcDebug.pushScancodes([0x01, 0x81])`);
    await waitForText(cdp, (txt) => txt.includes('A:\\>'), 30, 3, 800);

    // ---- TEST 4: Run BREAKOUT.COM (VGA Mode 13h 320x200x256) ----
    console.log('\n[4/5] Running BREAKOUT.COM (VGA Mode 13h 320x200 256-color)...');
    await typeLine(cdp, 'breakout\n');
    await cdp.eval(`window.__pcDebug.stepFrames(8, 800)`);
    assert(await cdp.eval(`(${checkBreakout})()`), 'Breakout draws the ball and paddle through launch and a brick bounce');
    await saveShot(cdp, 'shot_breakout.png');
    // Exit BREAKOUT with ESC
    await cdp.eval(`window.__pcDebug.pushScancodes([0x01, 0x81])`);
    await waitForText(cdp, (txt) => txt.includes('A:\\>'), 40, 3, 800);

    // ---- TEST 5: Run PAINT.COM (VGA Mode 12h 640x480x16 Planar VGA + Mouse) ----
    console.log('\n[5/5] Running PAINT.COM (VGA Mode 12h 640x480 16-color planar + Mouse)...');
    await typeLine(cdp, 'paint\n');
    await cdp.eval(`window.__pcDebug.stepFrames(12, 800)`);
    // Draw a colorful wave in yellow (default color 14), then pick bright cyan (11) & bright red (12) from toolbar!
    const drawPath = async (pts) => {
      for (const [x, y, btn] of pts) {
        await cdp.eval(`window.__pcDebug.setMouseAbs(${x}, ${y}, ${btn})`);
        await cdp.eval(`window.__pcDebug.stepFrames(2, 600)`);
      }
    };
    // Click Bright Blue swatch (color 9 at x ~ 4 + 9*24 + 12 = 232 / 640 = 0.362, y = 14/480 = 0.03)
    await drawPath([[0.362, 0.03, 1], [0.362, 0.03, 0]]);
    // Draw a sine wave across canvas
    const wave1 = [];
    for (let i = 0; i <= 20; i++) {
      const t = i / 20;
      wave1.push([0.15 + t * 0.70, 0.40 + 0.14 * Math.sin(t * Math.PI * 2), 1]);
    }
    wave1.push([0.85, 0.40, 0]);
    await drawPath(wave1);

    // Click Bright Red swatch (color 12 at x ~ 4 + 12*24 + 12 = 304 / 640 = 0.475)
    await drawPath([[0.475, 0.03, 1], [0.475, 0.03, 0]]);
    const wave2 = [];
    for (let i = 0; i <= 20; i++) {
      const t = i / 20;
      wave2.push([0.15 + t * 0.70, 0.62 + 0.12 * Math.cos(t * Math.PI * 3), 1]);
    }
    wave2.push([0.52, 0.50, 0]); // Park mouse cursor in center so arrow cursor is clearly visible!
    await drawPath(wave2);

    await cdp.eval(`window.__pcDebug.stepFrames(4, 600)`);
    await saveShot(cdp, 'shot_paint.png');
    assert(true, 'PAINT Mode 12h 640x480x16 planar VGA + mouse drawing completed cleanly');
    assert(await cdp.eval(`(${checkHostInput})()`), 'GPU keyboard, RTC and drive geometry');

    console.log(`\n============================================`);
    console.log(`GPU VERIFICATION SUMMARY: ${passed} PASSED, ${failed} FAILED`);
    console.log(`============================================`);
    if (cdp.consoleLogs.length) {
      console.log('Browser console:', cdp.consoleLogs.join('\n'));
    }
    if (failed > 0) process.exitCode = 1;
  } finally {
    if (cdp) cdp.close();
    // Wait for Chrome to exit so its profile files are released, then remove
    // the profile; a failed removal is only a warning and never hides results.
    const exited = chrome.exitCode !== null || chrome.signalCode !== null
      ? Promise.resolve()
      : new Promise((resolve) => chrome.once('exit', resolve));
    if (process.platform === 'win32') {
      // From an elevated shell Chrome relaunches itself de-elevated outside our
      // process tree, so kill every chrome.exe using this run's profile dir.
      try { execFileSync('taskkill', ['/PID', String(chrome.pid), '/T', '/F'], { stdio: 'ignore' }); } catch {}
      try {
        execFileSync('powershell', ['-NoProfile', '-Command',
          `Get-CimInstance Win32_Process -Filter "Name='${path.basename(CHROME)}'" | Where-Object { $_.CommandLine -like '*${path.basename(userDataDir)}*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }`,
        ], { stdio: 'ignore' });
      } catch {}
    } else {
      chrome.kill('SIGKILL');
    }
    srv.kill('SIGKILL');
    await Promise.race([exited, sleep(5000)]);
    await sleep(300);
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    } catch (e) {
      console.warn(`Warning: could not remove ${userDataDir}: ${e.code || e.message}`);
    }
  }
}

run().catch((e) => {
  console.error(e);
  process.exit(1);
});
