// Runs the original WGSL (shaders/speaker.wgsl with the parity probe appended,
// shaders/vga_render.wgsl, and pc_cpu.wgsl's main on a BIOS boot) on the
// inputs make_inputs.py wrote, and posts
// the raw outputs back to capture.mjs, which stores them as the goldens.
const log = (s) => { document.getElementById('log').textContent += s + '\n'; console.log(s); };
const text = async (path) => (await fetch(path)).text();
const bytes = async (path) => new Uint8Array(await (await fetch(path)).arrayBuffer());
const post = (name, data) => fetch('/golden/' + name, { method: 'POST', body: data });

async function compiled(device, code, label) {
  const module = device.createShaderModule({ code, label });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw Error(label + ': ' + errors.map((m) => `${m.lineNum}: ${m.message}`).join('\n'));
  return module;
}

function storage(device, data, usage = 0) {
  const buffer = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | usage });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

async function readBuffer(device, buffer, size) {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = new Uint8Array(staging.getMappedRange()).slice();
  staging.unmap();
  return copy;
}

async function speaker(device, cases) {
  const code = (await text('/shaders/speaker.wgsl')) + '\n' + (await text('/native/Parity/wgsl/speaker_probe.wgsl'));
  const module = await compiled(device, code, 'speaker_probe');
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'speaker_probe' } });
  const input = storage(device, await bytes('/native/Parity/data/speaker_in.bin'));
  const outSize = cases * 16;
  const output = device.createBuffer({ size: outSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }] });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(cases / 64);
  pass.end();
  device.queue.submit([encoder.finish()]);
  await post('speaker_golden.bin', await readBuffer(device, output, outSize));
  log('speaker: ' + cases + ' cases');
}

async function vga(device, scenarios) {
  const module = await compiled(device, await text('/shaders/vga_render.wgsl'), 'vga_render');
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs_main' },
    fragment: { module, entryPoint: 'fs_main', targets: [{ format: 'rgba32float' }] },
    primitive: { topology: 'triangle-list' },
  });
  for (const s of scenarios) {
    const st = storage(device, await bytes(`/native/Parity/data/vga_${s.name}.state.bin`));
    const vram = storage(device, await bytes(`/native/Parity/data/vga_${s.name}.vram.bin`));
    const view = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const u = new ArrayBuffer(16);
    new Float32Array(u, 0, 2).set([s.width, s.height]);
    new Uint32Array(u, 8, 2).set([s.crt_effect, 0]);
    device.queue.writeBuffer(view, 0, u);
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: st } }, { binding: 1, resource: { buffer: vram } },
      { binding: 2, resource: { buffer: view } }] });
    const target = device.createTexture({ size: [s.width, s.height], format: 'rgba32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const bytesPerRow = s.width * 16;
    const size = bytesPerRow * s.height;
    const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(),
      clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow }, [s.width, s.height]);
    device.queue.submit([encoder.finish()]);
    await post(`vga_${s.name}.golden.bin`, await readBuffer(device, readback, size));
    log('vga: ' + s.name);
  }
}

// pc_cpu.wgsl `main` (+ speaker.wgsl, as main.js builds it) booting bios.bin
// into a spin-loop boot sector, one dispatch per packet with a fixed clock.
// The schedule is PcCpuParity.cpp's: `fine` packets of 1 sample at 20 cycles
// (a few instructions each), then `coarse` packets of 800 samples at 80.
// Posts PcState words 0..19 after every packet, then the final state, the
// first 1 MiB of memory and VRAM.
const SPIN_BOOT = [0xB9, 0x34, 0x12, 0x01, 0xC8, 0x31, 0xC2, 0x43, 0xA3, 0x00, 0x05, 0x49, 0x75, 0xF5, 0xEB, 0xF0];
async function pcCpu(device, schedule) {
  const code = (await text('/shaders/pc_cpu.wgsl')) + '\n' + (await text('/shaders/speaker.wgsl'));
  const module = await compiled(device, code, 'pc_cpu');
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const make = (size) => device.createBuffer({ size, usage: S });
  const b = { 0: make(16384), 1: make(3 * 1024 * 1024 + 4 * 1024 * 1024 + 16384), 2: make(256 * 1024),
    3: make(19 * 1024 * 1024), 5: make(4096 * 4), 6: make(256) };
  device.queue.writeBuffer(b[1], 0xF0000, await bytes('/bios/bios.bin'));
  const disk = new Uint8Array(1474560);
  disk.set(SPIN_BOOT);
  disk[510] = 0x55; disk[511] = 0xAA;
  device.queue.writeBuffer(b[3], 0, disk);
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: Object.entries(b).map(([k, buffer]) => ({ binding: +k, resource: { buffer } })) });
  const packets = schedule.fine + schedule.coarse;
  const trace = new Uint8Array(packets * 80);
  const input = new Uint32Array(64);
  for (let p = 0; p < packets; p++) {
    const fine = p < schedule.fine;
    input.fill(0);
    input[36] = 32768; input[37] = 32768;
    input[40] = 2025; input[41] = 1; input[42] = 1; input[46] = 3; input[52] = 12;
    input[43] = fine ? 20 : 80; input[44] = fine ? 1 : 800;
    input[47] = 1; input[48] = p === 0 ? 1 : 0; input[50] = disk.length; input[55] = 5;
    device.queue.writeBuffer(b[6], 0, input);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([encoder.finish()]);
    trace.set(await readBuffer(device, b[0], 80), p * 80);
  }
  await post('pccpu_spin.trace.bin', trace);
  await post('pccpu_spin.state.bin', await readBuffer(device, b[0], 16384));
  await post('pccpu_spin.ram.bin', await readBuffer(device, b[1], 1024 * 1024));
  await post('pccpu_spin.vram.bin', await readBuffer(device, b[2], 256 * 1024));
  log('pc_cpu: ' + packets + ' packets');
}

window.capture = async () => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize } });
  device.addEventListener('uncapturederror', (e) => log('WebGPU error: ' + e.error.message));
  const listing = await (await fetch('/native/Parity/data/scenarios.json')).json();
  await speaker(device, listing.speaker_cases);
  await vga(device, listing.vga);
  await pcCpu(device, { fine: 1000, coarse: 30 });
  const info = adapter.info || {};
  return { userAgent: navigator.userAgent, adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') };
};
window.ready = true;
