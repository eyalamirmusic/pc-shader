// The WGSL side of `pc-spike --generated --spin --trace`: runs pc_cpu.wgsl
// main (interp.html's setup) on the spin boot sector in headless Chrome and
// prints PcState words 0..19 after every packet, fixed clock 2025-01-01
// 12:00:00, in the same format, so the two can be diffed:
//   node native/Spike/web/trace.mjs [normal|nofast] [cps] [samples] [packets] > wgsl.txt
//   pc-spike --generated --spin --trace --cps 20 --samples 1 --packets 2000 > edsl.txt
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const [VARIANT = 'normal', CPS = '20', SAMPLES = '1', PACKETS = '2000'] = process.argv.slice(2);
const HTTP_PORT = 18297, CDP_PORT = 19434;
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitForJson(url) { for (let i = 0; i < 100; i++) { try { const r = await fetch(url); if (r.ok) return await r.json(); } catch {} await sleep(150); } throw Error('cdp'); }
const srv = spawn(process.execPath, [path.join(ROOT, 'serve.mjs')], {env: {...process.env, PORT: String(HTTP_PORT)}, stdio: 'ignore'});
const udd = `/tmp/pctrace-chrome-${Date.now()}`;
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${udd}`, '--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check', 'about:blank'], {stdio: 'ignore'});
let id = 1; const pend = new Map(); let ws;
const send = (method, params = {}) => new Promise((a, b) => { const i = id++; pend.set(i, {a, b}); ws.send(JSON.stringify({id: i, method, params})); });
const ev = async e => { const r = await send('Runtime.evaluate', {expression: e, awaitPromise: true, returnByValue: true}); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
const TRACE = `async (C, N, P) => {
  const {device} = G; const U = GPUBufferUsage, S = U.STORAGE | U.COPY_SRC | U.COPY_DST;
  const SZ = {state: 16384, mem: 3*1024*1024 + 4*1024*1024 + 16384, vram: 256*1024, disk: 19*1024*1024, audio: 4096*4, input: 256};
  const BOOT = [0xB9,0x34,0x12,0x01,0xC8,0x31,0xC2,0x43,0xA3,0x00,0x05,0x49,0x75,0xF5,0xEB,0xF0];
  const mk = (size, usage = S) => device.createBuffer({size, usage});
  const b = {0: mk(SZ.state), 1: mk(SZ.mem), 2: mk(SZ.vram), 3: mk(SZ.disk), 5: mk(SZ.audio), 6: mk(SZ.input)};
  device.queue.writeBuffer(b[1], 0xF0000, G.bios);
  const disk = new Uint8Array(1474560); disk.set(BOOT); disk[510] = 0x55; disk[511] = 0xAA;
  device.queue.writeBuffer(b[3], 0, disk);
  const pipeline = G[window.VAR];
  const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: Object.entries(b).map(([k, buf]) => ({binding: +k, resource: {buffer: buf}}))});
  const stg = device.createBuffer({size: 80, usage: U.MAP_READ | U.COPY_DST});
  const inp = new Uint32Array(64); const out = [];
  for (let p = 0; p < P; p++) {
    inp.fill(0); inp[36] = 32768; inp[37] = 32768; inp[40] = 2025; inp[41] = 1; inp[42] = 1;
    inp[43] = C; inp[44] = N; inp[46] = 3; inp[47] = 1; inp[48] = p === 0 ? 1 : 0; inp[50] = 1474560;
    inp[52] = 12; inp[53] = 0; inp[54] = 0; inp[55] = 5;
    device.queue.writeBuffer(b[6], 0, inp);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); pass.end();
    enc.copyBufferToBuffer(b[0], 0, stg, 0, 80);
    device.queue.submit([enc.finish()]);
    await stg.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(stg.getMappedRange()).slice(); stg.unmap();
    out.push(p + ' ' + Array.from(u, x => x.toString(16)).join(' '));
  }
  return out.join('\\n');
}`;
try {
  await sleep(500);
  const t = (await waitForJson(`http://127.0.0.1:${CDP_PORT}/json/list`)).find(x => x.type === 'page');
  ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise(r => ws.addEventListener('open', r));
  ws.addEventListener('message', m => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { const p = pend.get(d.id); pend.delete(d.id); d.error ? p.b(Error(d.error.message)) : p.a(d.result); } });
  await send('Page.navigate', {url: `http://127.0.0.1:${HTTP_PORT}/native/Spike/web/interp.html`});
  await sleep(1500);
  await ev('setup()');
  await ev(`makePipeline('${VARIANT}')`);
  await ev(`window.VAR = '${VARIANT}'`);
  console.log(await ev(`(${TRACE})(${CPS}, ${SAMPLES}, ${PACKETS})`));
} catch (e) {
  console.error('FAILED', e.message);
} finally {
  chrome.kill('SIGTERM'); srv.kill('SIGTERM'); await sleep(1000);
  try { process.kill(chrome.pid, 0); chrome.kill('SIGKILL'); } catch {}
  (await import('node:fs')).rmSync(udd, {recursive: true, force: true});
  process.exit(0);
}
