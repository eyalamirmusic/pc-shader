// Compares translator micro-op record dumps (shaders/translate_records.md), web against native:
//
//   node test/compare_jit_records.mjs <web dir> <scenario> <native dir>
//
// <web dir>/<scenario>.<packet>.bin comes from test/capture_golden.mjs --check --mode jit
// --records <web dir> [--records-only]; <native dir>/jit.<packet>.bin from a native replay of
// the same jit.inputs.bin with PCSHADER_JIT_RECORDS=<native dir>. Only the parts in use are
// compared: the header, the op table and the op, block, case and preload records.
import fs from 'node:fs';
import path from 'node:path';

const [webDir, scenario, nativeDir] = process.argv.slice(2);
const MAX_OPS = 704, OUT = 1, HEADER = 4 + 5 * MAX_OPS, REC = OUT + HEADER;
const R_OPS = 8, R_BLOCKS = R_OPS + 5 * MAX_OPS, R_CASES = R_BLOCKS + 8 * MAX_OPS, R_LOADS = R_CASES + MAX_OPS;
const words = file => { const b = fs.readFileSync(file); return new Uint32Array(b.buffer, b.byteOffset, b.length / 4); };

function used(w) {
  const r = i => w[REC + i];
  const ops = r(1), blocks = r(2), cases = r(5), pool = r(6);
  return [
    ['request', 0, 1], ['out header', OUT, 4], ['op table', OUT + 4, 5 * ops], ['records header', REC, 8],
    ['op records', REC + R_OPS, 5 * ops], ['block records', REC + R_BLOCKS, 8 * blocks],
    ['cases', REC + R_CASES, cases], ['preloads', REC + R_LOADS, pool],
  ];
}

const passes = fs.readdirSync(webDir).filter(f => f.startsWith(scenario + '.') && f.endsWith('.bin'))
  .map(f => +f.slice(scenario.length + 1, -4).split('-')[0]).sort((a, b) => a - b);
let same = 0, differ = 0;
for (const packet of passes) {
  const web = words(path.join(webDir, `${scenario}.${packet}.bin`));
  const nativeFile = path.join(nativeDir, `jit.${packet}.bin`);
  const h = w => `ops ${w[REC + 1]} blocks ${w[REC + 2]} cases ${w[REC + 5]} selected ${w[REC + 3]} compact ${w[REC + 4]}`;
  if (!fs.existsSync(nativeFile)) { console.log(`packet ${packet} request ${web[0]}: no native pass (web ${h(web)})`); differ++; continue; }
  const native = words(nativeFile);
  let mismatch = null;
  for (const [name, start, count] of used(web)) {
    for (let i = start; i < start + count && !mismatch; i++) {
      if (web[i] !== native[i]) mismatch = `${name}[${i - start}] web 0x${web[i].toString(16)} native 0x${native[i].toString(16)}`;
    }
  }
  if (mismatch) differ++; else same++;
  console.log(`packet ${packet} request ${web[0]}: ${mismatch ? 'DIFFER ' + mismatch : 'same'} (${h(web)})`);
}
const extra = fs.readdirSync(nativeDir).filter(f => /^jit\.\d+\.bin$/.test(f)).length - passes.length;
console.log(`${scenario}: ${same} same, ${differ} differ, ${passes.length} web passes, native passes ${passes.length + extra}`);
process.exitCode = differ ? 1 : 0;
