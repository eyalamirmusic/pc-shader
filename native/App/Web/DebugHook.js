// window.__pcDebug for the EDSL web build: the test hook main.js gives the
// WGSL version, over the app's pcdbg_* exports (DebugHook.cpp), so
// test/verify_gpu.mjs --edsl runs the same checks. Linked as a --post-js
// (Web.cmake), so it sees the module's exports and wasmMemory. Installed only
// on the page itself (not in the pthread or AudioWorklet scopes) and only when
// the URL asks for it: index.html?debug.
//
// Differences from main.js's hook:
//   - stepFrames keeps fewer packets in flight than GpuCore's ring, waiting
//     for readbacks between them (the web cannot wait for a full ring);
//   - `translated` is always true: the EDSL build has no WGSL translator
//     (translator.js), so there is nothing to wait for;
//   - no display trace (startDisplayTrace/stopDisplayTrace) and no golden
//     capture.

if (typeof document === 'object' && typeof window === 'object'
    && new URLSearchParams(location.search).has('debug')) {
  (() => {
    const VGA_VRAM_BYTES = 256 * 1024;
    const STATE_BYTES = 16384;
    const MEM_BYTES = 1024 * 1024;
    const Buffers = { State: 0, Mem: 1, VgaVram: 2, Audio: 4 };

    // A yield that is not clamped like a nested setTimeout(0).
    const channel = new MessageChannel();
    const waiters = [];
    channel.port1.onmessage = () => waiters.shift()?.();
    const tick = () => new Promise((resolve) => {
      waiters.push(resolve);
      channel.port2.postMessage(0);
    });

    const bytesAt = (ptr, n) => new Uint8Array(wasmMemory.buffer, ptr, n).slice();

    // One read at a time: the C side holds a single readback.
    let queue = Promise.resolve();
    function readBuffer(buffer, offset, bytes) {
      const run = async () => {
        if (!_pcdbg_read(buffer, offset, bytes)) throw new RangeError('pcdbg_read refused');
        let status;
        while ((status = _pcdbg_read_status()) === 0) await tick();
        if (status < 0) throw new Error('GPU readback failed');
        return bytesAt(_pcdbg_read_data(), bytes);
      };
      const result = queue.then(run, run);
      queue = result.catch(() => {});
      return result;
    }

    const words = async (buffer, offset, bytes) => new Uint32Array((await readBuffer(buffer, offset, bytes)).buffer);
    const index = (which) => _pcdbg_state_index(which);

    window.__pcDebug = {
      get ready() {
        try { return !!_pcdbg_ready(); } catch { return false; }
      },
      get translated() { return true; },
      setAutoLoop(v) { _pcdbg_set_auto_loop(v ? 1 : 0); },
      setSpeed(cps) { _pcdbg_set_speed(cps >>> 0); },
      async stepFrames(count = 1, samplesPerFrame = 800) {
        if (!Number.isInteger(samplesPerFrame) || samplesPerFrame < 1 || samplesPerFrame > 4096) {
          throw new RangeError('Invalid PCM frame size');
        }
        const cap = _pcdbg_ring_size() - 1;
        for (let i = 0; i < count; i++) {
          while (_pcdbg_pending() >= cap) await tick();
          if (!_pcdbg_step(samplesPerFrame)) throw new Error('The GPU core is not running');
        }
        while (_pcdbg_pending() > 0) await tick();
      },
      pushScancodes(arr) {
        for (const b of arr) _pcdbg_push_event(b & 0xFF);
      },
      setMouse(dx, dy, buttons) { _pcdbg_set_mouse(dx, dy, buttons); },
      setMouseAbs(nx, ny, buttons) { _pcdbg_set_mouse_abs(nx, ny, buttons); },
      async loadFloppyBytes(uint8Array) {
        const ptr = _pcdbg_disk_buffer(uint8Array.length);
        new Uint8Array(wasmMemory.buffer, ptr, uint8Array.length).set(uint8Array);
        if (!_pcdbg_load_floppy()) throw new Error('Could not mount the floppy');
      },
      async readState() {
        const u = await words(Buffers.State, 0, 256);
        return {
          ax: u[0], cx: u[1], dx: u[2], bx: u[3], sp: u[4], bp: u[5], si: u[6], di: u[7],
          es: u[8], cs: u[index(0)], ss: u[10], ds: u[11], ip: u[index(1)], flags: u[13],
          halted: u[index(2)], cycles: u[index(3)], insts: u[index(4)],
        };
      },
      readVram(sz = VGA_VRAM_BYTES) { return words(Buffers.VgaVram, 0, sz); },
      async readTextScreen(rows = 25, cols = 80) {
        const u = await this.readVram(rows * cols * 4);
        const lines = [];
        for (let r = 0; r < rows; r++) {
          let s = '';
          for (let c = 0; c < cols; c++) {
            const ch = u[r * cols + c] & 0xFF;
            s += (ch >= 32 && ch < 127) ? String.fromCharCode(ch) : ' ';
          }
          lines.push(s.trimEnd());
        }
        return lines;
      },
      async readAudioSamples(count = 800) {
        return Array.from(new Float32Array((await readBuffer(Buffers.Audio, 0, count * 4)).buffer));
      },
      readDebugPort() { return words(Buffers.State, 0, STATE_BYTES); },
      async readMem(addr, len = 64) {
        const a0 = addr & ~3;
        const sz = Math.ceil(((addr - a0) + len) / 4) * 4;
        if (addr < 0 || addr + len > MEM_BYTES + 4 * 1024 * 1024) throw new RangeError('Address out of range');
        const b = await readBuffer(Buffers.Mem, a0, sz);
        return Array.from(b.slice(addr - a0, addr - a0 + len));
      },
      get audioUnderruns() { return _pcdbg_audio_underruns(); },
      get audioRunning() { return !!_pcdbg_audio_running(); },
      async displayChanges() { return (await this.readDebugPort())[908]; },
      edsl: true,
    };
  })();
}
