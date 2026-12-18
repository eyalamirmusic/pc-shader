// Runs native/Spike/web/interp.html in headless Chrome (WebGPU over Metal)
// and prints the web interpreter's instruction rate on the spin boot sector.
//   node native/Spike/web/interp_drive.mjs [cps ...]      (from the repo root)
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const HTTP_PORT = 18197, CDP_PORT = 19334;
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const CPS = process.argv.slice(2).map(Number).filter(Boolean);
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitForJson(url) { for (let i = 0; i < 100; i++) { try { const r = await fetch(url); if (r.ok) return await r.json(); } catch {} await sleep(150); } throw Error('cdp'); }

const srv = spawn(process.execPath, [path.join(ROOT, 'serve.mjs')], {env: {...process.env, PORT: String(HTTP_PORT)}, stdio: 'ignore'});
const udd = `/tmp/pcperf-chrome-${Date.now()}`;
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${udd}`, '--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check', 'about:blank'], {stdio: 'ignore'});
let id = 1; const pend = new Map(); let ws;
const send = (method, params = {}) => new Promise((a, b) => { const i = id++; pend.set(i, {a, b}); ws.send(JSON.stringify({id: i, method, params})); });
const ev = async e => { const r = await send('Runtime.evaluate', {expression: e, awaitPromise: true, returnByValue: true}); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
try {
  await sleep(500);
  const t = (await waitForJson(`http://127.0.0.1:${CDP_PORT}/json/list`)).find(x => x.type === 'page');
  ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise(r => ws.addEventListener('open', r));
  ws.addEventListener('message', m => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { const p = pend.get(d.id); pend.delete(d.id); d.error ? p.b(Error(d.error.message)) : p.a(d.result); } });
  console.log((await send('Browser.getVersion')).product);
  await send('Page.navigate', {url: `http://127.0.0.1:${HTTP_PORT}/native/Spike/web/interp.html`});
  await sleep(1500);
  console.log('setup', JSON.stringify(await ev('setup()')));
  for (const v of ['nofast', 'normal']) {
    console.log('pipeline', v, JSON.stringify(await ev(`makePipeline('${v}')`)));
    for (const C of CPS.length ? CPS : [80, 800, 2000]) {
      try { console.log('RESULT', JSON.stringify(await ev(`runBench('${v}', ${C})`))); }
      catch (e) { console.log('ERROR', v, C, e.message); }
    }
  }
} catch (e) {
  console.log('FAILED', e.message);
} finally {
  chrome.kill('SIGTERM'); srv.kill('SIGTERM'); await sleep(1000);
  try { process.kill(chrome.pid, 0); chrome.kill('SIGKILL'); } catch {}
  (await import('node:fs')).rmSync(udd, {recursive: true, force: true});
  process.exit(0);
}
