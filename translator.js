// Intern WGSL fragments once. The GPU returns shader text for createShaderModule.
// `onRecords` (capture only, main.js ?capture&jit-records) receives each generate
// pass's op table and micro-op records (shaders/translate_records.md).
export async function createTranslator(device, ram, cache, source, generator, bindGroup, install, onRecords = null) {
  const literals = [];
  const code = generator.replace(/emit\("([^"]*)"\);/g, (_, s) => {
    let id = literals.indexOf(s);
    if (id < 0) id = literals.push(s) - 1;
    return 'put(' + id + 'u);';
  });
  const encoder = new TextEncoder();
  const words = new Array(literals.length + 1);
  literals.forEach((s, i) => {
    words[i] = words.length;
    for (const byte of encoder.encode(s)) words.push(byte);
  });
  words[literals.length] = words.length;
  const dictionary = device.createBuffer({
    size: words.length * 4, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  new Uint32Array(dictionary.getMappedRange()).set(words);
  dictionary.unmap();
  const decoder = new TextDecoder();
  const templates = [false, true].map(compact => source
    .replace('const TRANSLATED = false;', 'const TRANSLATED = true;')
    .replace('const COMPACT = false;', 'const COMPACT = ' + compact + ';')
    .split('// TRANSLATED_BLOCKS'));
  const module = device.createShaderModule({ code, label: 'translate.wgsl' });
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) throw Error(errors.map(m => m.lineNum + ' ' + m.message).join('\n'));

  const HEAT = 3 * 1024 * 1024;
  // META stores visits, mode, translated instructions and total instructions.
  const META = HEAT + 4 * 1024 * 1024;
  const TABLE = META + 64;
  const header = 4 + 5 * 704;
  const size = 512 * 1024;
  const output = device.createBuffer({size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
  const text = device.createBuffer({size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  const staging = device.createBuffer({size: size + 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
  const pipelines = [];
  const capacity = 3;
  const nextSlot = 4 * header * capacity;
  const tables = device.createBuffer({size: nextSlot + 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC});
  const masks = device.createBuffer({size: 128 * 1024, usage: GPUBufferUsage.STORAGE});
  // R_WORDS in translate.wgsl.
  const recordBytes = 4 * (8 + 5 * 704 + 8 * 704 + 704 + 704);
  const records = device.createBuffer({size: recordBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
  const buffers = [ram, cache, output, masks, tables, dictionary, text, records];
  function kernel(entryPoint, bindings) {
    const pipeline = device.createComputePipeline({layout: 'auto', compute: {module, entryPoint}});
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map(binding => ({binding, resource: {buffer: buffers[binding]}})),
    });
    return (pass, count) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(count);
    };
  }
  const scan = kernel('scan', [0,3]);
  const generate = kernel('generate', [0,1,2,3,4,7]);
  const expand = kernel('expand', [2,5,6]);

  // Phases and requests are shared with profile_request in pc_cpu.wgsl.
  const IDLE = 0, PROFILE = 1, BUSY = 2, FULL = 3, COMPACT = 4;
  const START = 1, EARLY = 2, REBUILD = 4;
  let phase = IDLE, epoch = 0, confirmed = false;
  // A paused run can still have a compilation in flight. Queue its successor.
  let compiler, pending = Promise.resolve();
  function precompile(shader) {
    const job = pending.then(() => new Promise((resolve, reject) => {
      compiler ??= new Worker(new URL('./precompile.js', import.meta.url));
      compiler.onmessage = ({data}) => data ? reject(Error(data)) : resolve();
      compiler.onerror = event => {
        compiler.terminate();
        compiler = null;
        reject(Error(event.message));
      };
      compiler.postMessage(shader);
    }));
    pending = job.catch(() => {});
    return job;
  }

  function activate({pipeline, group, compact, index}, save = false) {
    const enc = device.createCommandEncoder();
    if (save) {
      enc.copyBufferToBuffer(output, 0, tables, index * header * 4, header * 4);
      enc.copyBufferToBuffer(output, 8, tables, nextSlot, 4);
    }
    enc.copyBufferToBuffer(tables, index * header * 4, ram, TABLE, header * 4);
    device.queue.submit([enc.finish()]);
    device.queue.writeBuffer(ram, META+4, new Uint32Array([compact ? 2 : 0, 0, 0]));
    install(pipeline, group);
    phase = compact ? COMPACT : FULL;
  }

  function update(request, ready) {
    confirmed = !!ready;
    if (!request) return;
    epoch++;
    if (request === START) {
      install();
      phase = PROFILE;
      const enc = device.createCommandEncoder();
      enc.clearBuffer(ram, HEAT, META - HEAT + 16);
      device.queue.submit([enc.finish()]);
      device.queue.writeBuffer(ram, META+4, new Uint32Array([1]));
    } else {
      phase = BUSY;
      const id = epoch;
      finish(request, id).catch(console.warn).finally(() => {
        if (epoch === id && phase === BUSY) phase = request === EARLY ? PROFILE : IDLE;
      });
    }
  }

  async function finish(request, version) {
    if (request !== EARLY) {
      device.queue.writeBuffer(ram, META+4, new Uint32Array([request === REBUILD ? 3 : 0]));
    }
    const enc = device.createCommandEncoder();
    enc.clearBuffer(text);
    const pass = enc.beginComputePass();
    scan(pass, 320);
    generate(pass, 1);
    expand(pass, 1);
    pass.end();
    enc.copyBufferToBuffer(output, 0, staging, 0, 16);
    enc.copyBufferToBuffer(text, 0, staging, 16, size);
    let dump = null;
    if (onRecords) {
      // [request, out[0 .. header), records]: the layout native PCSHADER_JIT_RECORDS dumps.
      dump = device.createBuffer({size: 4 + header * 4 + recordBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      enc.copyBufferToBuffer(output, 0, dump, 4, header * 4);
      enc.copyBufferToBuffer(records, 0, dump, 4 + header * 4, recordBytes);
    }
    device.queue.submit([enc.finish()]);
    if (dump) {
      await dump.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(dump.getMappedRange()).slice();
      dump.destroy();
      words[0] = request;
      // True: compile and install nothing, as the native translator (JIT step 2).
      if (onRecords(words)) {
        await staging.mapAsync(GPUMapMode.READ);
        staging.unmap();
        return;
      }
    }
    await staging.mapAsync(GPUMapMode.READ);
    const data = staging.getMappedRange();
    const [ops, , selected, compact, bytes] = new Uint32Array(data, 0, 5);
    const body = bytes && bytes <= size - 4 ? decoder.decode(new Uint8Array(data, 20, bytes)) : '';
    staging.unmap();
    if (version !== epoch) return;
    if (!selected) return;
    const index = selected - 1;
    if (!ops) return activate(pipelines[index]);
    if (!body) return;
    const shader = templates[compact].join(body);
    if (navigator.vendor.startsWith('Apple')) {
      await precompile(shader);
      if (version !== epoch) return;
    }
    const module = device.createShaderModule({label:'translated blocks',code:shader});
    const pipeline = await device.createComputePipelineAsync({
      label:'translated blocks',layout:'auto',compute:{module,entryPoint:'fast_main'},
    }).catch(async error => {
      const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
      if (errors.length) throw Error(errors.map(m => m.lineNum + ':' + m.linePos + ' ' + m.message).join('\n'));
      throw error;
    });
    if (version !== epoch) return;
    const group = bindGroup(pipeline);
    pipelines[index] = {pipeline, group, compact, index};
    activate(pipelines[index], true);
  }

  function pause() {
    epoch++;
    if (phase === PROFILE || phase === BUSY) {
      phase = IDLE;
      device.queue.writeBuffer(ram, META+4, new Uint32Array([0]));
    }
  }

  return {
    update, pause,
    get epoch() { return epoch; },
    get phase() { return phase; },
    get busy() { return phase === PROFILE || phase === BUSY; },
    get compact() { return phase === COMPACT; },
    get installed() { return confirmed; },
  };
}
