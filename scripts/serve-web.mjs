// Serves the EDSL web build (scripts/build-web.sh) on localhost, cross-origin
// isolated: the app is an eacp THREADS executable (SharedArrayBuffer, the
// AudioWorklet), which a browser allows only with COOP/COEP on every response.
// Local testing only; nothing here deploys.
//
//   node scripts/serve-web.mjs [site dir] [--port N]
//
// The site dir defaults to native/build-web/site. Prints the URL and serves
// until interrupted. Listens on 127.0.0.1 only.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
let port = Number(process.env.PORT || 8086);
let root = path.join(repo, 'native', 'build-web', 'site');

for (let i = 0; i < argv.length; ++i) {
  if (argv[i] === '--port') port = Number(argv[++i]);
  else root = path.resolve(argv[i]);
}

if (!fs.existsSync(path.join(root, 'index.html'))) {
  console.error(`serve-web: no index.html in ${root}; run scripts/build-web.sh first`);
  process.exit(1);
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
};

const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'Cache-Control': 'no-store',
};

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
  const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
  const full = path.resolve(root, rel);

  if (!full.startsWith(root + path.sep)) {
    res.writeHead(403, isolation);
    res.end('Forbidden');
    return;
  }

  fs.readFile(full, (err, data) => {
    if (err) {
      res.writeHead(404, isolation);
      res.end('Not found');
      return;
    }

    res.writeHead(200, {
      ...isolation,
      'Content-Type': MIME[path.extname(full)] || 'application/octet-stream',
    });
    res.end(data);
  });
});

server.listen(port, '127.0.0.1', () => {
  console.log(`serve-web: http://127.0.0.1:${port}/ (cross-origin isolated) from ${root}`);
});
