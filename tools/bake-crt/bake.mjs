#!/usr/bin/env node
// Bakes the textures the native CRT scene (native/App/Crt*) uses in place of
// the web version's live Canvas2D and video:
//
//   crt-panel.png          the front panel's screen printing (panelPrint)
//   crt-hint-capture.png   the hint strip, mouse free
//   crt-hint-captured.png  the hint strip, mouse captured
//   crt-room.jpg           the room behind the monitor (#room in panel.css)
//   crt-reflection.png     one frame of reflection.mp4, the room seen in the glass
//
// Needs Google Chrome (headless) and ffmpeg. Usage: node tools/bake-crt/bake.mjs
// [chrome binary]. Writes into native/App/CrtAssets.

import {execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '../..');
const out = join(repo, 'native/App/CrtAssets');
const chrome = process.argv[2] ??
  (process.platform === 'darwin'
    ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    : 'google-chrome');

const scratch = mkdtempSync(join(tmpdir(), 'bake-crt-'));
const headless = [
  '--headless=new', '--disable-gpu', '--hide-scrollbars', '--allow-file-access-from-files',
  '--force-device-scale-factor=1', `--user-data-dir=${join(scratch, 'profile')}`,
];

try {
  // Panel printing and the two hint strips, drawn by monitor-model.js itself.
  const dom = execFileSync(chrome, [...headless, '--virtual-time-budget=5000', '--dump-dom',
    pathToFileURL(join(here, 'panel.html')).href],
    {maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'ignore']}).toString();
  const json = dom.match(/<pre id="out">([^<]*)<\/pre>/)?.[1];
  if (!json) throw new Error('panel.html printed nothing');
  const decoded = json.replaceAll('&quot;', '"').replaceAll('&amp;', '&');
  for (const [name, url] of Object.entries(JSON.parse(decoded))) {
    writeFileSync(join(out, name), Buffer.from(url.split(',')[1], 'base64'));
    console.log('wrote', name);
  }

  // The room, at the aspect #room keeps, then JPEG for size.
  const shot = join(scratch, 'room.png');
  execFileSync(chrome, [...headless, '--window-size=1672,941', `--screenshot=${shot}`,
    pathToFileURL(join(here, 'room.html')).href], {stdio: 'ignore'});
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', shot, '-q:v', '3', join(out, 'crt-room.jpg')]);
  console.log('wrote crt-room.jpg');

  // The pre-blurred reflection loop, one frame of it.
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-ss', '2', '-i', join(repo, 'reflection.mp4'),
    '-frames:v', '1', '-pix_fmt', 'rgb24', join(out, 'crt-reflection.png')]);
  console.log('wrote crt-reflection.png');
} finally {
  rmSync(scratch, {recursive: true, force: true});
}
