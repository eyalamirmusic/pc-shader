// Captures the WGSL goldens in headless Chrome (WebGPU on Metal), the same way
// test/verify_gpu.mjs drives the emulator: node capture.mjs, on the Studio.
// Writes native/Parity/data/golden/*.bin and native/Parity/goldens.txt (the
// FNV-1a 64 hashes of inputs and outputs, which is what gets committed).
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..', '..');
const PARITY = path.resolve(HERE, '..');
const GOLDEN = path.join(PARITY, 'data', 'golden');
const HTTP_PORT = 18097;
const CDP_PORT = 19237;
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function fnv1a64(bytes) {
  let h = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (const b of bytes) h = ((h ^ BigInt(b)) * prime) & mask;
  return h.toString(16).padStart(16, '0');
}

const MIME = { '.html': 'text/html', '.mjs': 'text/javascript', '.json': 'application/json' };
fs.mkdirSync(GOLDEN, { recursive: true });
const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  if (req.method === 'POST' && url.startsWith('/golden/')) {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      fs.writeFileSync(path.join(GOLDEN, path.basename(url)), Buffer.concat(chunks));
      res.end('ok');
    });
    return;
  }
  const file = path.resolve(ROOT, '.' + url);
  if (!file.startsWith(ROOT) || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
server.listen(HTTP_PORT);

const userDataDir = `/tmp/wgsl-parity-chrome-${Date.now()}`;
const chrome = spawn(CHROME, [
  `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${userDataDir}`, '--headless=new',
  '--enable-unsafe-webgpu', '--use-gl=angle', '--use-angle=metal', '--no-first-run',
  '--no-default-browser-check', `http://127.0.0.1:${HTTP_PORT}/native/Parity/reference/reference.html`,
], { stdio: 'ignore' });

async function json(url) {
  for (let i = 0; i < 100; i++) {
    try { const r = await fetch(url); if (r.ok) return await r.json(); } catch {}
    await sleep(150);
  }
  throw Error('timeout ' + url);
}

let id = 0;
try {
  const page = (await json(`http://127.0.0.1:${CDP_PORT}/json/list`)).find((t) => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r));
  const pending = new Map();
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    if (msg.method === 'Runtime.consoleAPICalled') console.log('  [page]', msg.params.args.map((a) => a.value).join(' '));
  });
  const send = (method, params) => new Promise((r) => { const n = ++id; pending.set(n, r); ws.send(JSON.stringify({ id: n, method, params })); });
  await send('Runtime.enable', {});
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.result?.exceptionDetails) throw Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text);
    return r.result?.result?.value;
  };
  for (let i = 0; i < 100 && !(await evaluate('!!window.ready')); i++) await sleep(100);
  const about = await evaluate('window.capture()');
  const listing = JSON.parse(fs.readFileSync(path.join(PARITY, 'data', 'scenarios.json')));
  const hash = (file) => fnv1a64(fs.readFileSync(file));
  const lines = [
    '# FNV-1a 64 of the parity inputs and of the WGSL outputs captured by reference/capture.mjs.',
    `# ${about.userAgent}`, `# adapter: ${about.adapter}`,
    `speaker_in.bin ${hash(path.join(PARITY, 'data', 'speaker_in.bin'))}`,
    `speaker_golden.bin ${hash(path.join(GOLDEN, 'speaker_golden.bin'))}`,
  ];
  for (const s of listing.vga) {
    for (const part of ['state', 'vram']) lines.push(`vga_${s.name}.${part}.bin ${hash(path.join(PARITY, 'data', `vga_${s.name}.${part}.bin`))}`);
    lines.push(`vga_${s.name}.golden.bin ${hash(path.join(GOLDEN, `vga_${s.name}.golden.bin`))}`);
  }
  for (const part of ['trace', 'state', 'ram', 'vram'])
    lines.push(`pccpu_spin.${part}.bin ${hash(path.join(GOLDEN, `pccpu_spin.${part}.bin`))}`);
  // The per-packet register trace is committed, so a failing run names the
  // first packet that differs.
  fs.copyFileSync(path.join(GOLDEN, 'pccpu_spin.trace.bin'), path.join(PARITY, 'data', 'pccpu_spin.trace.bin'));
  fs.writeFileSync(path.join(PARITY, 'goldens.txt'), lines.join('\n') + '\n');
  console.log(lines.join('\n'));
  ws.close();
} finally {
  chrome.kill();
  server.close();
}
