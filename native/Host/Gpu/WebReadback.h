#pragma once

// The web's (Emscripten, WebGPU) non-blocking readback, for GpuCore.
//
// eacp's reads (Buffer::read, CommandBuffer::read) wait for a WebGPU map,
// which a page can only do through JSPI and only on main()'s stack: in an
// animation frame, where the Machine runs its packets, they are refused and
// leave the destination as it was. So on the web each GpuCore slot has one of
// these: after the packet's command buffer is submitted, request() puts a copy
// of the slot's readback buffer into a mappable buffer on the same queue (so
// behind the packet) and asks for it to be mapped; ready() turns true once the
// browser has mapped it, and read() copies out of the mapping.
//
// It reaches under eacp's Buffer for the wgpu::Buffer (Buffer::nativeBuffer,
// eacp's WebGPUBufferData): eacp has no asynchronous read of its own yet.

#ifdef __EMSCRIPTEN__

#include <eacp/GPU/GPU.h>

#include <cstdint>
#include <functional>
#include <memory>

namespace PcShader
{
class WebReadback
{
public:
    WebReadback(eacp::GPU::Device& device, std::int64_t capacity);
    ~WebReadback();

    WebReadback(const WebReadback&) = delete;
    WebReadback& operator=(const WebReadback&) = delete;

    // Copies `bytes` of `source` from `sourceOffset` (both rounded to words)
    // once everything already on the queue has run, and maps the copy. A
    // mapping still held from before is released first.
    void request(const eacp::GPU::Buffer& source, std::int64_t bytes, std::int64_t sourceOffset = 0);

    // Whether the requested copy is mapped (or its map failed: then read()
    // leaves the destination alone). False when nothing was requested.
    bool ready() const;

    // Copies `bytes` at `offset` of the mapped copy into dst; false when
    // the map failed or nothing is ready.
    bool read(void* dst, std::int64_t bytes, std::int64_t offset) const;

    // Unmaps, so the buffer can take the next request.
    void release();

    // Called on the page's thread as soon as a requested copy is mapped (or
    // its map failed), from the browser's callback: GpuCore delivers the
    // packet then, so its completion time is the GPU's and not the next
    // animation frame's (main.js reads its readbacks the same way). Never
    // called once this WebReadback is gone.
    void setOnReady(std::function<void()> callback);

private:
    struct State;
    std::shared_ptr<State> state;
};
} // namespace PcShader

#endif
