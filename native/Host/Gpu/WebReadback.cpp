#include "WebReadback.h"

#ifdef __EMSCRIPTEN__

#include <eacp/GPU/WebGPU/WebGPUContext.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace PcShader
{
struct WebReadback::State
{
    wgpu::Device device;
    wgpu::Buffer mappable;
    std::uint64_t capacity = 0;
    std::uint64_t length = 0;
    std::uint64_t generation = 0;
    bool requested = false;
    bool done = false;
    bool mapped = false;
    const std::uint8_t* bytes = nullptr; // the mapped range, once taken
    std::function<void()> onReady;
};

namespace
{
std::uint64_t roundToWord(std::int64_t bytes)
{
    return (static_cast<std::uint64_t>(std::max<std::int64_t>(bytes, 0)) + 3u) & ~std::uint64_t {3};
}
} // namespace

static wgpu::Buffer makeMappable(const wgpu::Device& device, std::uint64_t capacity)
{
    auto descriptor = wgpu::BufferDescriptor {};
    descriptor.size = capacity;
    descriptor.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    descriptor.label = "pc-shader web readback";
    return device.CreateBuffer(&descriptor);
}

WebReadback::WebReadback(eacp::GPU::Device& device, std::int64_t capacity)
    : state(std::make_shared<State>())
{
    state->device = eacp::GPU::getWebGPUContext(device).getDevice();
    state->capacity = roundToWord(capacity);
    state->mappable = makeMappable(state->device, state->capacity);
}

WebReadback::~WebReadback()
{
    state->onReady = nullptr;
    release();
}

void WebReadback::setOnReady(std::function<void()> callback)
{
    state->onReady = std::move(callback);
}

void WebReadback::request(const eacp::GPU::Buffer& source, std::int64_t bytes, std::int64_t sourceOffset)
{
    release();

    // A map still pending (a packet delivered without its data) keeps that
    // buffer: the next request takes a fresh one, and the old map's answer is
    // ignored (the generation).
    if (state->requested)
    {
        state->mappable = makeMappable(state->device, state->capacity);
        state->requested = false;
    }

    auto generation = ++state->generation;

    auto* data = static_cast<eacp::GPU::WebGPUBufferData*>(source.nativeBuffer());
    auto length = std::min({roundToWord(bytes), state->capacity});

    if (data == nullptr || data->buffer == nullptr || state->mappable == nullptr || length == 0)
        return;

    auto start = static_cast<std::uint64_t>(std::max<std::int64_t>(sourceOffset, 0)) & ~std::uint64_t {3};
    auto available = (data->size & ~std::uint64_t {3});
    length = std::min(length, available > start ? available - start : 0);

    if (length == 0)
        return;

    auto encoder = state->device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(data->buffer, start, state->mappable, 0, length);
    auto commands = encoder.Finish();
    state->device.GetQueue().Submit(1, &commands);

    state->length = length;
    state->requested = true;
    state->done = false;
    state->mapped = false;

    // The callback holds the state, so a WebReadback destroyed before the
    // browser answers is never written through.
    auto shared = state;
    state->mappable.MapAsync(wgpu::MapMode::Read,
                             0,
                             static_cast<std::size_t>(length),
                             wgpu::CallbackMode::AllowSpontaneous,
                             [shared, generation](wgpu::MapAsyncStatus status, wgpu::StringView why)
                             {
                                 if (shared->generation != generation)
                                     return;

                                 static auto reported = false;

                                 if (status != wgpu::MapAsyncStatus::Success && !reported)
                                 {
                                     reported = true;
                                     std::fprintf(stderr, "pc-shader: web readback map failed (%d): %.*s\n",
                                                  static_cast<int>(status),
                                                  static_cast<int>(why.length == WGPU_STRLEN ? 0 : why.length),
                                                  why.data ? why.data : "");
                                 }

                                 shared->mapped = status == wgpu::MapAsyncStatus::Success;
                                 shared->done = true;

                                 // A copy: the callback may replace it.
                                 if (auto ready = shared->onReady)
                                     ready();
                             });
}

bool WebReadback::ready() const
{
    return state->requested && state->done;
}

bool WebReadback::read(void* dst, std::int64_t bytes, std::int64_t offset) const
{
    if (!ready() || !state->mapped || dst == nullptr || bytes <= 0 || offset < 0)
        return false;

    auto start = static_cast<std::uint64_t>(offset);
    auto count = static_cast<std::uint64_t>(bytes);

    if (start + count > state->length)
        return false;

    // WebGPU hands out a mapped range once: a second getMappedRange over the
    // same bytes fails. So the whole copy is taken on the first read.
    if (state->bytes == nullptr)
        state->bytes = static_cast<const std::uint8_t*>(
            state->mappable.GetConstMappedRange(0, static_cast<std::size_t>(state->length)));

    if (state->bytes == nullptr)
        return false;

    std::memcpy(dst, state->bytes + start, static_cast<std::size_t>(count));
    return true;
}

void WebReadback::release()
{
    if (state->requested && state->done && state->mapped)
        state->mappable.Unmap();

    state->bytes = nullptr;

    // A map still pending is left to finish, and stays `requested`: the next
    // request() then takes a fresh buffer rather than map this one twice.
    if (state->done || !state->requested)
    {
        state->requested = false;
        state->done = false;
        state->mapped = false;
    }
}
} // namespace PcShader

#endif
