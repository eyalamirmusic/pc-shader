// WebKit serializes compilation with other GPU work from the same thread.
// Populate the shared Metal shader cache without blocking the emulation queue.
let device;
self.onmessage = async ({data: code}) => {
  try {
    if (!device) {
      const adapter = await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
      device = await adapter.requestDevice();
      device.lost.then(() => { device = null; });
    }
    const module = device.createShaderModule({code});
    await device.createComputePipelineAsync({layout:'auto', compute:{module, entryPoint:'fast_main'}});
    self.postMessage(null);
  } catch (error) {
    self.postMessage(error.message);
  }
};
