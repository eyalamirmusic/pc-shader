#pragma once

// The web build's test hook: the C side of window.__pcDebug (DebugHook.js),
// the EDSL counterpart of main.js's __pcDebug, so test/verify_gpu.mjs --edsl
// can step the emulator, set its speed and read its state, screen, memory
// and PCM. The page installs window.__pcDebug only when its URL asks for it
// (?debug); without that nothing calls in here. Emscripten only.
//
// The exported functions (extern "C", pcdbg_*) are listed in DebugHook.cpp.

#ifdef __EMSCRIPTEN__

namespace PcShader
{
class AudioOutput;
class GpuCore;
class Machine;

namespace WebDebug
{
// The app's current Machine and GPU core (nullptr while the kernels are
// still being built, or when FakeCore runs: the hook then reports not ready).
void attach(Machine* machine, GpuCore* gpu, AudioOutput* audio);
} // namespace WebDebug
} // namespace PcShader

#endif
