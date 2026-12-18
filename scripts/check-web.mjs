// Headless check of the EDSL web build (scripts/build-web.sh): serves the
// site cross-origin isolated, opens it in headless Chrome with WebGPU, and
// for a few seconds prints the page title (the app's "N Hz, M MHz" status),
// the console, and at the end a screenshot. Local testing only.
//
//   node scripts/check-web.mjs [site dir] [--seconds N] [--shot out.png]
//                               [--chrome path] [--arg <app argument>]...
//                               [--wgsl] [--probe <JS expression>]
//                               [--type <text>]
//
// --type focuses the canvas halfway through the run and types the text as
// key presses (letters, digits, space, \n for Enter), e.g. --type $'ver\n'.
//
// --probe evaluates an expression in the page every second and prints it as
// JSON (e.g. the audio contexts: "Object.values(EmAudio).map(c => c.state)").
// --wgsl runs the existing WGSL web version (the repo root, serve.mjs)
// instead, printing its status line ("N Hz · M MHz"): the Phase 6 baseline
// under the same headless conditions.
//
// Exits 0 when the app ran (the title reached "Hz") and the console showed
// no WebGPU error or abort, 1 otherwise. Chrome and the server are its own
// children and are stopped by PID at the end.

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
let site = path.join(repo, 'native', 'build-web', 'site');
let seconds = 20;
let shot = '';
let chromePath = process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
  : 'google-chrome';
const appArgs = [];
let wgsl = false;
let probe = '';
let typeText = '';

// Key events for --type: letters, digits, space and \n (Enter).
function keyFor(ch) {
  if (ch === '\n') return { key: 'Enter', code: 'Enter', keyCode: 13, text: '\r' };
  if (ch === ' ') return { key: ' ', code: 'Space', keyCode: 32, text: ' ' };
  if (/[a-z]/i.test(ch)) {
    const upper = ch.toUpperCase();
    return { key: ch.toLowerCase(), code: `Key${upper}`, keyCode: upper.charCodeAt(0), text: ch.toLowerCase() };
  }
  if (/[0-9]/.test(ch)) return { key: ch, code: `Digit${ch}`, keyCode: ch.charCodeAt(0), text: ch };
  return null;
}

async function typeInto(cdp, text) {
  await cdp.eval("document.getElementById('canvas')?.focus()");
  for (const ch of text) {
    const k = keyFor(ch);
    if (!k) continue;
    const base = { key: k.key, code: k.code, windowsVirtualKeyCode: k.keyCode, nativeVirtualKeyCode: k.keyCode };
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', text: k.text, ...base });
    await sleep(60);
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...base });
    await sleep(60);
  }
}

for (let i = 0; i < argv.length; ++i) {
  if (argv[i] === '--wgsl') wgsl = true;
  else if (argv[i] === '--seconds') seconds = Number(argv[++i]);
  else if (argv[i] === '--shot') shot = path.resolve(argv[++i]);
  else if (argv[i] === '--chrome') chromePath = argv[++i];
  else if (argv[i] === '--arg') appArgs.push(argv[++i]);
  else if (argv[i] === '--probe') probe = argv[++i];
  else if (argv[i] === '--type') typeText = argv[++i];
  else site = path.resolve(argv[i]);
}

const httpPort = 18096;
const cdpPort = 19296;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitForJson(url, timeoutMs = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch {}
    await sleep(150);
  }
  throw new Error(`timed out waiting for ${url}`);
}

class Cdp {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.id = 1;
    this.pending = new Map();
    this.logs = [];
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
        const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        this.log(`[${msg.params.type}] ${text}`);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        const d = msg.params.exceptionDetails;
        this.log(`[exception] ${d.exception?.description || d.text}`);
      } else if (msg.method === 'Log.entryAdded') {
        this.log(`[${msg.params.entry.level}] ${msg.params.entry.text}`);
      }
    });
  }
  log(line) {
    this.logs.push(line);
    console.log(`  console ${line}`);
  }
  async send(method, params = {}) {
    await this.ready;
    const id = this.id++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const res = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    return res.result?.value;
  }
}

const server = wgsl
  ? spawn(process.execPath, [path.join(repo, 'serve.mjs')],
    { stdio: ['ignore', 'inherit', 'inherit'], env: { ...process.env, PORT: String(httpPort) } })
  : spawn(process.execPath, [path.join(repo, 'scripts', 'serve-web.mjs'), site, '--port', String(httpPort)],
    { stdio: ['ignore', 'inherit', 'inherit'] });
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pcshader-web-chrome-'));
let chrome = null;
let ok = false;

try {
  await sleep(400);
  const query = appArgs.map((a) => `arg=${encodeURIComponent(a)}`).join('&');

  chrome = spawn(chromePath, [
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${profile}`,
    '--headless=new',
    '--mute-audio',
    '--enable-unsafe-webgpu',
    '--autoplay-policy=no-user-gesture-required',
    '--no-first-run',
    '--no-default-browser-check',
    '--window-size=1024,768',
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'ignore'] });

  const targets = await waitForJson(`http://127.0.0.1:${cdpPort}/json/list`);
  const page = targets.find((t) => t.type === 'page');
  const cdp = new Cdp(page.webSocketDebuggerUrl);
  await cdp.send('Runtime.enable');
  await cdp.send('Log.enable');
  await cdp.send('Page.enable');
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${httpPort}/${query ? '?' + query : ''}` });

  const titles = [];
  const t0 = Date.now();

  let typed = !typeText;

  while (Date.now() - t0 < seconds * 1000) {
    await sleep(1000);

    if (!typed && Date.now() - t0 >= seconds * 500) {
      typed = true;
      console.log(`typing ${JSON.stringify(typeText)}`);
      await typeInto(cdp, typeText);
    }

    const state = await cdp.eval(`(() => ({
      title: ${wgsl ? "document.getElementById('status-left')?.textContent || ''" : 'document.title'},
      isolated: self.crossOriginIsolated,
      message: document.getElementById('message')?.textContent || '',
      probe: ${probe ? `(() => { try { return JSON.stringify(${probe}); } catch (e) { return String(e); } })()` : "''"},
    }))()`);
    const line = `${((Date.now() - t0) / 1000).toFixed(0)}s title="${state?.title}"`
      + (state?.message ? ` message="${state.message}"` : '')
      + (state?.probe ? ` probe=${state.probe}` : '');
    titles.push(state?.title || '');
    console.log(line);
  }

  if (shot) {
    const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(shot, Buffer.from(data, 'base64'));
    console.log(`screenshot: ${shot}`);
  }

  const ran = titles.some((t) => / Hz/.test(t));
  const errors = cdp.logs.filter((l) => /WebGPU: |\[exception\]|abort|Aborted/i.test(l));
  console.log(`check-web: ${ran ? 'ran' : 'did not run'}, ${errors.length} error lines`);
  ok = ran && errors.length === 0;
  cdp.ws.close();
} catch (err) {
  console.error(`check-web: ${err.message}`);
} finally {
  // Browser.close takes Chrome's helpers down with it; a signal to the main
  // process alone can leave its renderers running.
  if (chrome) {
    try {
      const { webSocketDebuggerUrl } = await waitForJson(`http://127.0.0.1:${cdpPort}/json/version`, 2000);
      const browser = new Cdp(webSocketDebuggerUrl);
      await Promise.race([browser.send('Browser.close'), sleep(2000)]);
    } catch {}
    const exited = new Promise((resolve) => chrome.once('exit', resolve));
    if (chrome.exitCode === null) await Promise.race([exited, sleep(3000)]);
    if (chrome.exitCode === null) chrome.kill('SIGKILL');
  }
  server.kill('SIGTERM');
  await sleep(500);
  fs.rmSync(profile, { recursive: true, force: true });
}

process.exit(ok ? 0 : 1);
