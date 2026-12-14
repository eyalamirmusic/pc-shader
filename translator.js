// WebGPU needs a host string for createShaderModule. Intern shader literals
// before dispatch, then expand the GPU's token stream without interpreting it.
export async function createTranslator(device, ram, cache, source, bindGroup, install, onCoverage) {
  const response = await fetch('shaders/translate.wgsl');
  if (!response.ok) throw Error('Could not load block compiler');
  const generator = await response.text();
  const literals = [];
  const code = generator.replace(/emit\("([^"]*)"\);/g, (_, s) => {
    let id = literals.indexOf(s);
    if (id < 0) id = literals.push(s) - 1;
    return 'put(' + id + 'u);';
  });
  const module = device.createShaderModule({ code, label: 'translate.wgsl' });
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) throw Error(errors.map(m => m.lineNum + ' ' + m.message).join('\n'));

  const HEAT = 3 * 1024 * 1024;
  // META stores visits, mode, translated instructions and total instructions.
  // Modes shared with the execution and translation shaders.
  const IDLE = 0, PROFILE = 1, COMPACT = 2, REBUILD = 3;
  const META = HEAT + 4 * 1024 * 1024;
  const TABLE = META + 64;
  const header = 4 + 5 * 704;
  const size = 512 * 1024;
  const output = device.createBuffer({size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
  const staging = device.createBuffer({size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
  const pipelines = [];
  const capacity = 3;
  let slot = 0;
  const tables = device.createBuffer({size: 4 * header * capacity,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  const masks = device.createBuffer({size: 128 * 1024, usage: GPUBufferUsage.STORAGE});
  function kernel(entryPoint, bindings) {
    const pipeline = device.createComputePipeline({layout: 'auto', compute: {module, entryPoint}});
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map(binding => ({binding, resource: {buffer: [ram, cache, output, masks, tables][binding]}})),
    });
    return (pass, count) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(count);
    };
  }
  const scan = kernel('scan', [0,3]);
  const generate = kernel('generate', [0,1,2,3,4]);
  // Confirm coverage before shortening dispatches or raising the clock.
  let busy = false;
  // Probe concentrated loops after 12, 24 and 48 updates. A miss keeps
  // collecting samples for the full 96-update profile.
  const profileLength = 96;
  const probes = new Set([12, 24, 48]);
  let profileFrames = 0;
  let active = false;
  let checking = false;
  let lowCoverage = false;
  let compact = false;
  let forceFull = false;
  let confirmed = false;
  let retry = 0;
  function activate(pipeline, group, table) {
    device.queue.writeBuffer(ram, TABLE, table);
    compact = table[3] !== 0;
    device.queue.writeBuffer(ram, META+4, new Uint32Array([compact ? COMPACT : IDLE, 0, 0]));
    install(pipeline, group);
    active = true;
    confirmed = lowCoverage = false;
    retry = compact ? 3 : 6;
  }
  const stats = device.createBuffer({size: 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
  async function check() {
    checking = true;
    try {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(ram, META+8, stats, 0, 8);
      enc.clearBuffer(ram, META+8, 8);
      device.queue.submit([enc.finish()]);
      await stats.mapAsync(GPUMapMode.READ);
      const [translated,total] = new Uint32Array(stats.getMappedRange());
      stats.unmap();
      const low = translated === 0 || translated < total / 2;
      if (!low && !confirmed) {
        confirmed = true;
        onCoverage();
      }
      // Give brief workload changes a chance to return to the current blocks.
      if (low && lowCoverage) {
        // A stale translation adds validation overhead and evicts decoded
        // stack pages even when the guest has moved to unrelated code.
        install();
        forceFull = !confirmed;
        active = confirmed = false;
        start();
      } else if (low) retry = compact ? 6 : 15;
      lowCoverage = low && !busy;
    } finally {
      checking = false;
    }
  }
  function update() {
    if (profileFrames > 0) {
      if (checking) return;
      profileFrames--;
      if (!profileFrames || (!forceFull && probes.has(profileLength - profileFrames))) {
        finish(profileFrames > 0).catch(console.warn);
      }
    } else if (!busy && !checking && --retry <= 0) {
      retry = active ? (compact ? 10 : 30) : 24;
      if (active) check().catch(console.warn);
      else start();
    }
  }
  function start() {
    busy = true;
    profileFrames = profileLength;
    const enc = device.createCommandEncoder();
    enc.clearBuffer(ram, HEAT, META - HEAT + 16);
    device.queue.submit([enc.finish()]);
    device.queue.writeBuffer(ram, META+4, new Uint32Array([PROFILE]));
  }
  async function finish(early) {
    checking = true;
    try {
      if (!early) {
        device.queue.writeBuffer(ram, META+4, new Uint32Array([forceFull ? REBUILD : IDLE]));
        forceFull = false;
      }
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      scan(pass, 320);
      generate(pass, 1);
      pass.end();
      enc.copyBufferToBuffer(output, 0, staging, 0, size);
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const result = new Uint32Array(staging.getMappedRange());
      const data = result.slice(0, result[0] ? Math.max(header, result[1]) : 4);
      staging.unmap();
      const [ops, end, reuse] = data;
      if (!reuse && (!ops || end > data.length)) return;
      if (early) {
        if (!profileFrames) return;
        profileFrames = 0;
        device.queue.writeBuffer(ram, META+4, new Uint32Array([IDLE]));
      }
      if (reuse) {
        const {pipeline, group, table} = pipelines[reuse - 1];
        activate(pipeline, group, table);
        return;
      }
      const body = Array.from(data.subarray(header,end), v =>
        v >= 0x80000000 ? String(v & 0x7fffffff) : literals[v]).join('');
      const shader = source.replace('const TRANSLATED = false;', 'const TRANSLATED = true;')
        .replace('const COMPACT = false;', 'const COMPACT = ' + !!data[3] + ';')
        .replace('// TRANSLATED_BLOCKS', body);
      const module = device.createShaderModule({label:'translated blocks',code:shader});
      const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
      if (errors.length) throw Error(errors.map(m => m.lineNum + ':' + m.linePos + ' ' + m.message).join('\n'));
      const pipeline = await device.createComputePipelineAsync({
        label:'translated blocks',layout:'auto',compute:{module,entryPoint:'fast_main'},
      });
      const group = bindGroup(pipeline);
      const table = data.slice(0,header);
      pipelines[slot] = {pipeline, group, table};
      device.queue.writeBuffer(tables, slot * header * 4, table);
      slot = (slot + 1) % capacity;
      activate(pipeline, group, table);
    } finally {
      checking = false;
      busy = profileFrames > 0;
    }
  }
  function pause() {
    if (profileFrames) {
      device.queue.writeBuffer(ram, META+4, new Uint32Array([IDLE]));
      profileFrames = retry = 0;
      busy = checking;
    }
  }
  return {
    update, pause,
    get busy() { return busy; },
    get compact() { return active && compact; },
    get installed() { return confirmed; },
  };
}
