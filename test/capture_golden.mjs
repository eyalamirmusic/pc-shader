// Deterministic golden capture for native parity tests (see test/golden/README.md).
//
//   node test/capture_golden.mjs                 # capture every scenario into test/golden/
//   node test/capture_golden.mjs --check         # replay test/golden inputs and compare
//   node test/capture_golden.mjs --repeat        # capture twice and report divergence
//   node test/capture_golden.mjs --only dos,tight --mode interp
//   node test/capture_golden.mjs --translated-empty --only bios,dos   # test/golden-translated-empty
//
// Each packet's 64 input words come from this script, never from the wall clock or
// host pacing. The page runs with ?capture, which starts paused and only steps on request.
import { execFileSync, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const arg = name => process.argv.includes('--' + name);
// --translated-empty: interpreter runs with the translated fast_exec and no blocks in place of
// the base fast_main (index.html?capture&translated-empty), the configuration of the native
// PCSHADER_TRANSLATED_EMPTY=1. They go to test/golden-translated-empty, never test/golden.
const TRANSLATED_EMPTY = arg('translated-empty');
const GOLDEN = path.join(ROOT, 'test', TRANSLATED_EMPTY ? 'golden-translated-empty' : 'golden');
const BOOT_SECTORS = path.join(ROOT, 'test', 'golden');
const HTTP_PORT = 18087;
const CDP_PORT = 19224;
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const option = name => {
  const i = process.argv.indexOf('--' + name);
  return i < 0 ? null : process.argv[i + 1];
};
const NASM = process.env.NASM || 'nasm';

// Fixed host values. The RTC is frozen: the guest's own PIT ticks still advance DOS time.
const CLOCK = { year: 2025, month: 1, day: 1, weekday: 3, hour: 12, minute: 0, second: 0 };
const CPS = 340;      // cycles per 48 kHz sample, as verify_gpu.mjs uses for manual stepping
const SAMPLES = 800;  // PCM samples per packet (16.67 ms)
const FLOPPY_1440 = 1474560;

const SC = {
  a: 0x1E, b: 0x30, c: 0x2E, d: 0x20, e: 0x12, f: 0x21, g: 0x22, h: 0x23, i: 0x17, j: 0x24,
  k: 0x25, l: 0x26, m: 0x32, n: 0x31, o: 0x18, p: 0x19, q: 0x10, r: 0x13, s: 0x1F, t: 0x14,
  u: 0x16, v: 0x2F, w: 0x11, x: 0x2D, y: 0x15, z: 0x2C, '1': 0x02, '2': 0x03, '3': 0x04,
  '4': 0x05, '5': 0x06, '6': 0x07, '7': 0x08, '8': 0x09, '9': 0x0A, '0': 0x0B,
  ' ': 0x39, '\n': 0x1C, '.': 0x34, '\\': 0x2B, '-': 0x0C,
};
function scancodes(text) {
  const out = [];
  for (const ch of text) {
    if (ch === ':') { out.push(0x2A, 0x27, 0xA7, 0xAA); continue; }
    const sc = SC[ch.toLowerCase()];
    if (sc !== undefined) out.push(sc, sc | 0x80);
  }
  return out;
}

const screen = text => r => r.text.some(line => line.includes(text));
const haltedInBootSector = r => r.regs[14] && r.regs[9] === 0 && r.regs[12] >= 0x7c00 && r.regs[12] < 0x7e00;

// Steps: run N packets, type (4 scancodes then 2 packets, as verify_gpu.mjs does),
// keys (raw codes in the next packet), mouse (absolute position and buttons, then 2 packets),
// until (poll every 4 packets, then run `after` more), checkpoint (full snapshot).
const DOS_SCRIPT = [
  { until: screen('A:\\>'), max: 400, after: 8, label: 'A:\\> prompt' },
  { checkpoint: 'dos-prompt' },
  { type: 'type c:\\readme.txt\n' },
  { until: screen('16 MB FAT16 Hard Disk'), max: 160, after: 4 },
  { checkpoint: 'readme' },
  { type: 'cputest\n' },
  { until: screen('failed.'), max: 400, after: 8 },
  { checkpoint: 'cputest' },
  { type: 'piano\n' },
  { until: screen('PC SPEAKER SYNTHESIZER'), max: 120, after: 4 },
  { keys: [0x2C, 0xAC] },
  { run: 20 },
  { checkpoint: 'piano-c4' },
  { keys: [0x01, 0x81] },
  { until: screen('A:\\>'), max: 120, after: 4 },
  { type: 'paint\n' },
  { run: 12 },
  { mouse: [[0.362, 0.03, 1], [0.362, 0.03, 0]] },
  { mouse: [...Array(21).keys()].map(i => [0.15 + i / 20 * 0.7, 0.40 + 0.14 * Math.sin(i / 20 * Math.PI * 2), 1]).concat([[0.85, 0.40, 0]]) },
  { mouse: [[0.475, 0.03, 1], [0.475, 0.03, 0]] },
  { mouse: [...Array(21).keys()].map(i => [0.15 + i / 20 * 0.7, 0.62 + 0.12 * Math.cos(i / 20 * Math.PI * 3), 1]).concat([[0.52, 0.50, 0]]) },
  { run: 4 },
  { checkpoint: 'paint' },
];

const ASM_EXPECT = {
  ems: { bx: 0xaaaa, si: 16 },
  latch: { bx: 0xaaaa },
  loops: { bx: 0x3412, cx: 0x3412, dx: 0 },
  pairs: { bx: 0xfff9, si: 7, ax: 0x700, cx: 0, dx: 16 + 7 * 8 },
  tight: { ax: 2, bp: 2, cx: 0, dx: 17, bx: 34, di: 2, si: 103 },
};
const REG = { ax: 0, cx: 1, dx: 2, bx: 3, sp: 4, bp: 5, si: 6, di: 7 };

const SCENARIOS = [
  { name: 'bios', floppy: 'disks/freedos.img', steps: [{ run: 30 }, { checkpoint: 'post' }],
    about: 'BIOS POST and the start of the FreeDOS floppy boot' },
  { name: 'dos', floppy: 'disks/freedos.img',
    steps: DOS_SCRIPT, about: 'FreeDOS boot, C:\\README.TXT, CPUTEST, PIANO C4 and PAINT mouse input' },
  ...Object.keys(ASM_EXPECT).map(name => ({
    name, asm: `test/${name}.asm`, expect: ASM_EXPECT[name],
    steps: [{ until: haltedInBootSector, max: 3000, every: 1, after: 2 }, { checkpoint: 'halt' }],
    about: `Boot sector test/${name}.asm until HLT`,
  })),
];

const SOURCES = [...fs.readdirSync(path.join(ROOT, 'shaders')).sort().map(f => 'shaders/' + f), 'main.js', 'translator.js'];

function sha256(bytes) { return crypto.createHash('sha256').update(bytes).digest('hex'); }

// The 64 input words of one packet (InputFrame in shaders/pc_cpu.wgsl).
function inputWords(host, { keys = [], reset = false }) {
  const w = new Uint32Array(64);
  const f = new Float32Array(w.buffer);
  w[0] = keys.length;
  keys.forEach((k, i) => { w[1 + i] = k; });
  w[33] = 0; w[34] = 0;                       // relative mouse deltas (unused: absolute mode)
  w[35] = host.buttons; w[36] = host.absX; w[37] = host.absY;
  w[38] = 0;                                  // absolute mouse mode
  w[39] = host.hasMove; host.hasMove = 0;
  w[40] = CLOCK.year; w[41] = CLOCK.month; w[42] = CLOCK.day;
  w[43] = CPS; w[44] = SAMPLES; w[45] = 0; w[46] = CLOCK.weekday;
  w[47] = 1; w[48] = reset ? 1 : 0; w[49] = 0; // first dispatch, reset, boot drive A:
  w[50] = host.floppyBytes; w[51] = host.hddBytes;
  w[52] = CLOCK.hour; w[53] = CLOCK.minute; w[54] = CLOCK.second;
  w[55] = 5;                                  // host phase 5 = no JIT pacing; the page overrides it in JIT mode
  w[56] = 0; w[57] = 0; w[58] = 0;            // audio off, not low, no drop
  f[59] = 0; f[60] = 0; w[61] = 0; f[62] = 0; // host timing feedback
  w[63] = 0;                                  // reset_speed
  return w;
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function waitForJson(url, timeoutMs = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try { const res = await fetch(url); if (res.ok) return await res.json(); } catch {}
    await sleep(150);
  }
  throw new Error(`Timeout waiting for ${url}`);
}

class Cdp {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.logs = [];
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    this.ws.addEventListener('message', ev => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message)); else resolve(msg.result);
      } else if (msg.method === 'Runtime.consoleAPICalled') {
        this.logs.push(`[${msg.params.type}] ` + msg.params.args.map(a => a.value ?? a.description ?? '').join(' '));
      } else if (msg.method === 'Runtime.exceptionThrown') {
        this.logs.push('[EXCEPTION] ' + msg.params.exceptionDetails.text);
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
  async eval(expression) {
    const res = await this.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    return res.result.value;
  }
}

function assemble(source, dir) {
  const out = path.join(dir, path.basename(source, '.asm') + '.bin');
  execFileSync(NASM, ['-f', 'bin', path.join(ROOT, source), '-o', out]);
  return fs.readFileSync(out);
}

// Boot sectors are committed under test/golden so replay needs no assembler.
function bootSector(scenario, dir) {
  const stored = path.join(BOOT_SECTORS, scenario.name, 'boot.bin');
  if (!arg('assemble') && fs.existsSync(stored)) return fs.readFileSync(stored);
  return assemble(scenario.asm, dir);
}

// --records DIR (JIT runs): writes every translator generate pass's op table and micro-op
// records to DIR/<scenario>.<packet>.bin, the packet whose report requested it, in the layout
// the native PCSHADER_JIT_RECORDS=DIR replay writes (shaders/translate_records.md).
// --records-only also installs no translation, as the native translator, so with --check
// --mode jit every request matches the native replay of the same jit.inputs.bin.
const RECORDS = option('records');

async function openPage(cdp) {
  const records = RECORDS ? arg('records-only') ? '&jit-records-only' : '&jit-records' : '';
  const query = (TRANSLATED_EMPTY ? 'capture&translated-empty' : 'capture') + records;
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${HTTP_PORT}/index.html?${query}` });
  const t0 = Date.now();
  while (Date.now() - t0 < 30000) {
    const status = await cdp.eval(`({ready: !!window.__pcDebug?.capture, err: document.getElementById('error-box')?.textContent || ''})`)
      .catch(() => ({}));
    if (status.err) throw new Error('Init error: ' + status.err);
    if (status.ready) return;
    await sleep(100);
  }
  throw new Error('Capture page did not initialize');
}

// Run one scenario in one mode. With `replay`, the input words come from a previous run.
async function runScenario(cdp, scenario, mode, dir, replay = null) {
  await openPage(cdp);
  const host = { buttons: 0, absX: 32768, absY: 32768, hasMove: 0,
                 floppyBytes: FLOPPY_1440, hddBytes: Math.min(16 << 20, Math.ceil(fs.statSync(path.join(ROOT, 'disks/hdd.img')).size / 4) * 4) };
  let floppy;
  if (scenario.asm) {
    floppy = Buffer.alloc(FLOPPY_1440);
    bootSector(scenario, dir).copy(floppy);
    await cdp.eval(`(async () => {
      const disk = Uint8Array.from(atob('${floppy.toString('base64')}'), c => c.charCodeAt(0));
      await window.__pcDebug.loadFloppyBytes(disk);
    })()`);
  } else {
    floppy = fs.readFileSync(path.join(ROOT, scenario.floppy));
  }
  const jit = mode === 'jit';
  const inputs = [], trace = [], pcm = [], checkpoints = [];
  const step = async words => {
    const r = await cdp.eval(`window.__pcDebug.capture.packet(${JSON.stringify([...words])}, ${jit})`);
    const recorded = Uint32Array.from(words);
    recorded[55] = r.phase;
    if (RECORDS && jit) {
      const passes = await cdp.eval('window.__pcDebug.capture.takeRecords()');
      fs.mkdirSync(RECORDS, { recursive: true });
      passes.forEach((b64, n) => fs.writeFileSync(
        path.join(RECORDS, `${scenario.name}.${trace.length}${n ? '-' + n : ''}.bin`), Buffer.from(b64, 'base64')));
    }
    inputs.push(Buffer.from(recorded.buffer));
    pcm.push(Buffer.from(r.pcm, 'base64'));
    trace.push({ i: trace.length, phase: r.phase, report: r.report, regs: r.regs,
                 state: r.state.slice(0, 16), ram: r.ram.slice(0, 16), vram: r.vram.slice(0, 16), pcm: r.pcmHash.slice(0, 16) });
    return r;
  };
  const snapshot = async name => {
    const s = await cdp.eval('window.__pcDebug.capture.snapshot()');
    const png = Buffer.from(s.png, 'base64');
    delete s.png;
    checkpoints.push({ name, packet: trace.length, ...s, pngBytes: png });
  };

  if (replay) {
    const marks = new Map(replay.checkpoints.map(c => [c.packet, c.name]));
    for (let i = 0; i < replay.inputs.length; i++) {
      if (marks.has(i)) await snapshot(marks.get(i));
      await step(replay.inputs[i]);
    }
    if (marks.has(replay.inputs.length)) await snapshot(marks.get(replay.inputs.length));
  } else {
    let first = true;
    const packet = (keys = []) => {
      const w = inputWords(host, { keys, reset: first });
      first = false;
      return step(w);
    };
    let last = null;
    for (const s of scenario.steps) {
      if (s.run) for (let i = 0; i < s.run; i++) last = await packet();
      if (s.keys) last = await packet(s.keys);
      if (s.type) {
        const codes = scancodes(s.type);
        for (let i = 0; i < codes.length; i += 4) {
          last = await packet(codes.slice(i, i + 4));
          last = await packet();
        }
      }
      if (s.mouse) {
        for (const [x, y, b] of s.mouse) {
          host.absX = Math.round(Math.max(0, Math.min(1, x)) * 65535);
          host.absY = Math.round(Math.max(0, Math.min(1, y)) * 65535);
          host.buttons = b;
          host.hasMove = 1;
          last = await packet();
          last = await packet();
        }
      }
      if (s.until) {
        const every = s.every ?? 4;
        let n = 0;
        while (!last || !s.until(last)) {
          for (let i = 0; i < every; i++) last = await packet();
          n += every;
          if (n > s.max) {
            throw new Error(`${scenario.name}/${mode}: timed out waiting for ${s.label || s.until}\n` + last.text.filter(Boolean).join('\n'));
          }
        }
        for (let i = 0; i < (s.after ?? 0); i++) last = await packet();
      }
      if (s.checkpoint) await snapshot(s.checkpoint);
    }
  }
  return { inputs, trace, pcm: Buffer.concat(pcm), checkpoints, floppy };
}

function verifyExpectations(scenario, run) {
  const problems = [];
  const final = run.checkpoints.at(-1);
  if (scenario.expect) {
    for (const [reg, value] of Object.entries(scenario.expect)) {
      if (final.regs[REG[reg]] !== value) problems.push(`${reg}=${final.regs[REG[reg]].toString(16)} expected ${value.toString(16)}`);
    }
  }
  if (scenario.name === 'dos') {
    const cpu = run.checkpoints.find(c => c.name === 'cputest');
    if (!cpu.text.some(l => l.includes('10 passed, 0 failed.'))) problems.push('CPUTEST did not report 10 passed, 0 failed');
    const piano = run.checkpoints.find(c => c.name === 'piano-c4');
    const pcm = new Float32Array(run.pcm.buffer, run.pcm.byteOffset, run.pcm.length / 4);
    // The key goes in 21 packets before the checkpoint. Like verify_gpu.mjs, measure five buffers from its fourth.
    const tone = pcm.subarray((piano.packet - 18) * SAMPLES, (piano.packet - 13) * SAMPLES);
    const edges = [];
    for (let i = 1; i < tone.length; i++) if (tone[i - 1] <= 0 && tone[i] > 0) edges.push(i);
    const hz = 48000 * (edges.length - 1) / (edges.at(-1) - edges[0]);
    if (!(Math.abs(hz - 261.6) < 1)) problems.push(`PIANO C4 measured ${hz.toFixed(2)} Hz`);
  }
  return problems;
}

function firstDivergence(a, b) {
  const n = Math.max(a.trace.length, b.trace.length);
  for (let i = 0; i < n; i++) {
    const x = a.trace[i], y = b.trace[i];
    if (!x || !y) return { packet: i, field: 'length', a: a.trace.length, b: b.trace.length };
    for (const k of ['phase', 'report', 'regs', 'state', 'ram', 'vram', 'pcm']) {
      if (JSON.stringify(x[k]) !== JSON.stringify(y[k])) return { packet: i, field: k, a: x[k], b: y[k] };
    }
  }
  for (const c of a.checkpoints) {
    const d = b.checkpoints.find(e => e.name === c.name);
    for (const k of ['state', 'ram', 'ems', 'vram', 'floppy', 'hdd', 'frame']) {
      if (!d || c[k] !== d[k]) return { checkpoint: c.name, field: k, a: c[k], b: d?.[k] };
    }
  }
  return null;
}

const gz = data => zlib.gzipSync(data, { level: 9 });
const gunzip = file => zlib.gunzipSync(fs.readFileSync(file));
const jsonl = trace => Buffer.from(trace.map(t => JSON.stringify(t)).join('\n') + '\n');

// Files written in this invocation, so a JIT run can reference identical interpreter output.
const written = new Map();
function store(rel, bytes) {
  const key = sha256(bytes);
  if (written.has(key)) return written.get(key);
  fs.writeFileSync(path.join(GOLDEN, rel), bytes);
  written.set(key, rel);
  return rel;
}

function writeGolden(scenario, mode, run, dir) {
  const out = path.join(GOLDEN, scenario.name);
  fs.mkdirSync(out, { recursive: true });
  for (const f of fs.readdirSync(out)) if (f.startsWith(mode + '.')) fs.rmSync(path.join(out, f));
  if (scenario.asm) fs.writeFileSync(path.join(out, 'boot.bin'), bootSector(scenario, dir));
  const rel = name => `${scenario.name}/${mode}.${name}`;
  return {
    mode, packets: run.trace.length,
    inputs: store(rel('inputs.bin.gz'), gz(Buffer.concat(run.inputs))),
    trace: store(rel('trace.jsonl.gz'), gz(jsonl(run.trace))),
    pcm: store(rel('pcm.f32.gz'), gz(run.pcm)), pcmSha256: sha256(run.pcm),
    jitInstalled: run.checkpoints.at(-1).translated,
    checkpoints: run.checkpoints.map(({ pngBytes, pngFile, ...c }) => ({ ...c, png: store(rel(c.name + '.png'), pngBytes) })),
  };
}

function loadGolden(scenario, mode, entry) {
  const raw = gunzip(path.join(GOLDEN, entry.inputs));
  const inputs = [];
  for (let i = 0; i < raw.length; i += 256) inputs.push(new Uint32Array(raw.buffer.slice(raw.byteOffset + i, raw.byteOffset + i + 256)));
  const trace = gunzip(path.join(GOLDEN, entry.trace)).toString().trim().split('\n').map(l => JSON.parse(l));
  return { inputs, trace, checkpoints: entry.checkpoints };
}

async function main() {
  const tmp = fs.mkdtempSync('/tmp/pc-golden-');
  const srv = spawn(process.execPath, ['serve.mjs'], { cwd: ROOT, env: { ...process.env, PORT: String(HTTP_PORT) }, stdio: 'ignore' });
  const chrome = spawn(CHROME, [
    `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${tmp}/chrome`, '--headless=new', '--mute-audio',
    '--enable-unsafe-webgpu', '--use-gl=angle', '--use-angle=metal', '--enable-features=Vulkan,UseSkiaRenderer',
    '--no-first-run', '--no-default-browser-check', '--window-size=1100,900', 'about:blank',
  ], { stdio: 'ignore' });
  let failed = 0;
  try {
    const targets = await waitForJson(`http://127.0.0.1:${CDP_PORT}/json/list`);
    const cdp = new Cdp(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    const only = option('only')?.split(',');
    const modes = option('mode') ? [option('mode')] : TRANSLATED_EMPTY ? ['interp'] : ['interp', 'jit'];
    if (TRANSLATED_EMPTY && modes.includes('jit')) throw new Error('--translated-empty has interpreter runs only');
    fs.mkdirSync(GOLDEN, { recursive: true });
    const manifestPath = path.join(GOLDEN, 'manifest.json');
    const old = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath)) : null;
    const manifest = {
      format: 1,
      capturedWith: { chrome: await cdp.eval('navigator.userAgent'), platform: process.platform },
      host: { clock: CLOCK, cyclesPerSample: CPS, samplesPerPacket: SAMPLES, jitSlots: 30, frame: [640, 480] },
      // The emulator sources and images the goldens came from. If these change, recapture.
      files: Object.fromEntries([...SOURCES, 'bios/bios.bin', 'disks/freedos.img', 'disks/hdd.img'].map(f => [f, sha256(fs.readFileSync(path.join(ROOT, f)))])),
      scenarios: { ...(old?.scenarios ?? {}) },
    };
    for (const scenario of SCENARIOS) {
      if (only && !only.includes(scenario.name)) continue;
      if (scenario.asm && !arg('assemble') && !fs.existsSync(path.join(GOLDEN, scenario.name, 'boot.bin'))) {
        try { execFileSync(NASM, ['-v']); } catch {
          console.log(`SKIP ${scenario.name}: no committed boot.bin and no nasm (set NASM=/path/to/nasm)`);
          continue;
        }
      }
      const entry = arg('check') ? old?.scenarios[scenario.name] : {
        about: scenario.about,
        floppy: scenario.asm ? { boot: `${scenario.name}/boot.bin`, bytes: FLOPPY_1440 } : { file: scenario.floppy, bytes: fs.statSync(path.join(ROOT, scenario.floppy)).size },
        hdd: { file: 'disks/hdd.img' },
        expect: scenario.expect, runs: {},
      };
      for (const mode of modes) {
        const t0 = Date.now();
        if (arg('check')) {
          const golden = loadGolden(scenario, mode, entry.runs[mode]);
          const run = await runScenario(cdp, scenario, mode, tmp, golden);
          const diff = firstDivergence(golden, run);
          const pcmOk = sha256(run.pcm) === entry.runs[mode].pcmSha256;
          console.log(`${diff || !pcmOk ? 'FAIL' : 'PASS'} ${scenario.name}/${mode} ${run.trace.length} packets in ${Date.now() - t0} ms`,
            diff ? JSON.stringify(diff) : pcmOk ? '' : 'PCM differs');
          if (diff || !pcmOk) failed++;
          continue;
        }
        const run = await runScenario(cdp, scenario, mode, tmp);
        const problems = verifyExpectations(scenario, run);
        let note = '';
        if (arg('repeat')) {
          const again = await runScenario(cdp, scenario, mode, tmp, { inputs: run.inputs.map(b => new Uint32Array(b.buffer, b.byteOffset, 64)), checkpoints: run.checkpoints });
          const diff = firstDivergence(run, again);
          const pcmSame = run.pcm.equals(again.pcm);
          note = diff || !pcmSame ? `NONDETERMINISTIC ${JSON.stringify(diff ?? 'pcm')}` : 'deterministic x2';
          if (diff || !pcmSame) failed++;
        }
        if (problems.length) failed++;
        console.log(`${problems.length ? 'FAIL' : 'OK'} ${scenario.name}/${mode}: ${run.trace.length} packets, ${Date.now() - t0} ms, jit installed=${run.checkpoints.at(-1).translated} ${note} ${problems.join('; ')}`);
        if (!arg('dry')) entry.runs[mode] = writeGolden(scenario, mode, run, tmp);
      }
      if (!arg('check') && !arg('dry')) manifest.scenarios[scenario.name] = { ...(old?.scenarios[scenario.name] ?? {}), ...entry,
        runs: { ...(old?.scenarios[scenario.name]?.runs ?? {}), ...entry.runs } };
    }
    if (!arg('check') && !arg('dry')) fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 1) + '\n');
    if (cdp.logs.length) console.log('Browser console:\n' + cdp.logs.join('\n'));
  } finally {
    chrome.kill('SIGKILL');
    srv.kill('SIGKILL');
    await sleep(300);
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
  if (failed) { console.log(`${failed} failure(s)`); process.exitCode = 1; }
}

main().catch(e => { console.error(e); process.exit(1); });
