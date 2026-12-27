// Replays a golden run (test/golden) through the native app's GPU core and compares what
// it produced with the goldens, by the pass criteria in test/golden/README.md.
//
//   node test/replay_native.mjs --app <PcShader executable> [--scenario bios|dos] [--keep DIR]
//                               [--dxc-args "<DXC arguments>"]   (Windows)
//                               [--golden test/golden-translated-empty]
//                               [--mode interp|jit]
//
// --mode jit replays the JIT run (runs.jit) instead of the interpreter run, on the native
// JIT, whose translator phase replaces the recorded one. The app gets PCSHADER_JIT=1 for it
// and 0 for the interpreter run, unless the environment sets PCSHADER_JIT; with
// PCSHADER_JIT_RECORDS set it is 0 as well (records only). Checked: every packet's PcState words 0..18 and 20-byte report,
// every PCM sample (bit-exact, or max |delta| <= 1e-6 with a warning), and at each
// checkpoint the full SHA-256 of state, ram, ems, vram, floppy and hdd, the frame
// (identical, or <= 1 per channel with a warning) and the 80x25 text.
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const option = (name, fallback = null) => {
  const i = process.argv.indexOf('--' + name);
  return i < 0 ? fallback : process.argv[i + 1];
};
// --golden DIR picks another golden set, e.g. test/golden-translated-empty (captured with
// capture_golden.mjs --translated-empty, replayed with PCSHADER_TRANSLATED_EMPTY=1).
const GOLDEN = path.resolve(ROOT, option('golden', path.join('test', 'golden')));

const app = option('app');
const scenario = option('scenario', 'bios');
if (!app) {
  console.error('usage: node test/replay_native.mjs --app <PcShader> [--scenario bios|dos] [--keep DIR]');
  process.exit(2);
}

const manifest = JSON.parse(fs.readFileSync(path.join(GOLDEN, 'manifest.json'), 'utf8'));
const mode = option('mode', 'interp');
const run = manifest.scenarios[scenario]?.runs?.[mode];
if (!run) {
  console.error(`no ${mode} run for scenario ${scenario}`);
  process.exit(2);
}

const keep = option('keep');
const out = keep ?? fs.mkdtempSync(path.join(os.tmpdir(), `pc-replay-${scenario}-`));
fs.mkdirSync(out, { recursive: true });
const gunzip = file => zlib.gunzipSync(fs.readFileSync(path.join(GOLDEN, file)));
const inputsPath = path.join(out, 'inputs.bin');
fs.writeFileSync(inputsPath, gunzip(run.inputs));

const checkpoints = run.checkpoints;
const started = Date.now();
const jit = mode === 'jit' && !process.env.PCSHADER_JIT_RECORDS ? '1' : '0';
const env = { ...process.env, PCSHADER_JIT: process.env.PCSHADER_JIT || jit };
try {
  const dxcArgs = option('dxc-args');
  execFileSync(app, ['--headless', '--replay', inputsPath, '--replay-out', out,
    '--replay-checkpoints', checkpoints.map(c => c.packet).join(','),
    ...(dxcArgs ? ['--dxc-args', dxcArgs] : [])], { stdio: 'inherit', env });
} catch (e) {
  console.error(`the app failed: ${e.message}`);
  process.exit(1);
}
console.log(`replayed ${run.packets} packets in ${((Date.now() - started) / 1000).toFixed(1)} s`);

let failures = 0, warnings = 0;
const fail = msg => { failures++; console.log('FAIL ' + msg); };
const warn = msg => { warnings++; console.log('warn ' + msg); };

// Per packet: regs, report, PCM.
const record = 24 * 4 + 800 * 4;
const packets = fs.readFileSync(path.join(out, 'packets.bin'));
const trace = gunzip(run.trace).toString('utf8').trim().split('\n').map(line => JSON.parse(line));
const goldenPcm = new Float32Array(new Uint8Array(gunzip(run.pcm)).buffer);
if (packets.length !== run.packets * record) fail(`packets.bin holds ${packets.length / record} packets, expected ${run.packets}`);

let firstRegs = null, firstReport = null, pcmBitsDiffer = 0, pcmMaxDelta = 0, firstPcm = null;
for (let i = 0; i < Math.min(run.packets, packets.length / record); i++) {
  const words = new Uint32Array(packets.buffer.slice(packets.byteOffset + i * record, packets.byteOffset + i * record + 96));
  const pcm = new Float32Array(packets.buffer.slice(packets.byteOffset + i * record + 96, packets.byteOffset + (i + 1) * record));
  const t = trace[i];
  const regs = Array.from(words.slice(0, 19));
  const report = Array.from(words.slice(19, 24));
  if (firstRegs === null) {
    const k = regs.findIndex((v, j) => v !== t.regs[j]);
    if (k >= 0) firstRegs = `packet ${i} regs[${k}] = ${regs[k]}, golden ${t.regs[k]} (all: ${regs.join(',')} vs ${t.regs.join(',')})`;
  }
  if (firstReport === null) {
    const k = report.findIndex((v, j) => v !== t.report[j]);
    if (k >= 0) firstReport = `packet ${i} report[${k}] = ${report[k]}, golden ${t.report[k]}`;
  }
  for (let s = 0; s < 800; s++) {
    const a = pcm[s], b = goldenPcm[i * 800 + s];
    if (Object.is(a, b) || (a === b)) continue;
    pcmBitsDiffer++;
    const d = Math.abs(a - b);
    if (!(d <= pcmMaxDelta)) pcmMaxDelta = Number.isNaN(d) ? Infinity : d;
    if (firstPcm === null) firstPcm = `packet ${i} sample ${s}: ${a} vs golden ${b}`;
  }
}
if (firstRegs) fail(firstRegs); else console.log(`regs: all ${run.packets} packets match`);
if (firstReport) fail(firstReport); else console.log(`report: all ${run.packets} packets match`);
const peak = goldenPcm.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
if (pcmBitsDiffer === 0) console.log(`pcm: ${goldenPcm.length} samples bit-exact (golden peak ${peak.toFixed(4)})`);
else if (pcmMaxDelta <= 1e-6) warn(`pcm: ${pcmBitsDiffer} samples differ, max |delta| ${pcmMaxDelta} (first: ${firstPcm})`);
else fail(`pcm: ${pcmBitsDiffer} samples differ, max |delta| ${pcmMaxDelta} (first: ${firstPcm})`);

// A PNG's RGBA8 pixels (8-bit RGBA, non-interlaced, as capture_golden writes them).
function decodePng(bytes) {
  let pos = 8, width = 0, height = 0;
  const idat = [];
  while (pos < bytes.length) {
    const len = bytes.readUInt32BE(pos);
    const type = bytes.toString('latin1', pos + 4, pos + 8);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') { width = data.readUInt32BE(0); height = data.readUInt32BE(4); }
    if (type === 'IDAT') idat.push(data);
    pos += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const stride = width * 4, px = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x++) {
      const v = raw[y * (stride + 1) + 1 + x];
      const a = x >= 4 ? px[y * stride + x - 4] : 0;
      const b = y > 0 ? px[(y - 1) * stride + x] : 0;
      const c = x >= 4 && y > 0 ? px[(y - 1) * stride + x - 4] : 0;
      let p = 0;
      if (filter === 1) p = a;
      else if (filter === 2) p = b;
      else if (filter === 3) p = (a + b) >> 1;
      else if (filter === 4) {
        const e = a + b - c, pa = Math.abs(e - a), pb = Math.abs(e - b), pc = Math.abs(e - c);
        p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      px[y * stride + x] = (v + p) & 255;
    }
  }
  return px;
}

const sha = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
for (const cp of checkpoints) {
  const base = path.join(out, `cp${cp.packet}`);
  if (!fs.existsSync(base + '.state')) { fail(`checkpoint ${cp.name}: not written`); continue; }
  const bad = ['state', 'ram', 'ems', 'vram', 'floppy', 'hdd'].filter(k => sha(`${base}.${k}`) !== cp[k]);
  if (bad.length) fail(`checkpoint ${cp.name}@${cp.packet}: ${bad.join(', ')} differ`);
  const frame = fs.readFileSync(base + '.frame');
  if (crypto.createHash('sha256').update(frame).digest('hex') !== cp.frame) {
    const png = cp.png ? path.join(GOLDEN, cp.png) : path.join(GOLDEN, scenario, `interp.${cp.name}.png`);
    let maxDiff = 256;
    if (fs.existsSync(png)) {
      const golden = decodePng(fs.readFileSync(png));
      maxDiff = 0;
      for (let i = 0; i < Math.min(golden.length, frame.length); i++) maxDiff = Math.max(maxDiff, Math.abs(golden[i] - frame[i]));
      if (golden.length !== frame.length) maxDiff = 256;
    }
    if (maxDiff <= 1) warn(`checkpoint ${cp.name}: frame within 1 per channel`);
    else fail(`checkpoint ${cp.name}: frame differs (max ${maxDiff} per channel)`);
  }
  const text = fs.readFileSync(base + '.txt', 'utf8').split('\n').slice(0, 25).map(l => l.trimEnd());
  const want = cp.text.map(l => l.trimEnd());
  const row = want.findIndex((l, r) => l !== (text[r] ?? ''));
  if (row >= 0) fail(`checkpoint ${cp.name}: text row ${row} is "${text[row]}", golden "${want[row]}"`);
  if (!bad.length && row < 0) console.log(`checkpoint ${cp.name}@${cp.packet}: memory, disks, state and text match`);
  if (cp.name === 'cputest') console.log(`  ${want.find(l => l.includes('Result')) ?? ''} | native: ${text.find(l => l.includes('Result')) ?? '(no result line)'}`);
}

if (!keep) fs.rmSync(out, { recursive: true, force: true });
console.log(`${scenario}: ${failures ? 'FAILED' : 'passed'} (${failures} failures, ${warnings} warnings)`);
process.exit(failures ? 1 : 0);
