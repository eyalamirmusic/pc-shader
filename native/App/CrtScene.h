#pragma once

// The monitor scene (monitor.js on the web): the beige case, cached in a 4x
// multisampled, depth-tested texture and redrawn only when it changes; the
// tube drawn over it every frame from the emulator's framebuffer; and the room
// behind both. The bezel keys are hit-tested here, against the same projection
// the shaders use; what a key does is the app's business (PcView::onButton).
//
// The full-screen ("flat") view drops the case and the room and fills the view
// with the tube, as the web version does when the screen well is full screen.

#include "CrtModel.h"
#include "CrtShaders.h"
#include "ScreenShader.h"

#include <eacp/GPU/GPU.h>
#include <eacp/Graphics/Primitives/Primitives.h>

#include <array>
#include <optional>
#include <vector>

namespace PcShader
{
// What the tube shows: the emulator's framebuffer as a texture, with its size.
// The GPU core's vga_render draws into CrtScene::vgaTarget(); a CPU core's
// Framebuffer is uploaded into a texture of its own (PcView).
struct CrtSource
{
    const eacp::GPU::Texture* texture = nullptr;
    int width = 0;
    int height = 0;
};

class CrtScene
{
public:
    // The format and size vga_render draws into when drawn for the scene
    // (RenderUniform::crtEffect = 2): alpha carries the active rows / 510.
    static constexpr auto vgaFormat = eacp::GPU::TextureFormat::RGBA8Unorm;
    static constexpr int vgaWidth = 640;
    static constexpr int vgaHeight = 480;

    explicit CrtScene(int drawableSampleCount);

    void render(eacp::GPU::Frame& frame, const CrtSource& source, double nowSeconds);

    // The render target vga_render draws the guest's screen into.
    const eacp::GPU::Texture& vgaTarget();

    // Hit-testing, in view points against a view of `viewSize` points.
    std::optional<CrtButton> buttonAt(eacp::Graphics::Point point, eacp::Graphics::Point viewSize) const;
    bool screenContains(eacp::Graphics::Point point, eacp::Graphics::Point viewSize) const;

    // A key held down sinks; it comes back up no sooner than 85 ms later, so a
    // quick tap still shows.
    void press(CrtButton button, double nowSeconds);
    void release();

    void setMuted(bool muted);
    void setCaptured(bool captured); // which hint the panel prints
    void setFlat(bool flat);
    bool isFlat() const { return flat; }
    void setReducedMotion(bool reduced) { motion = reduced ? 0.f : 1.f; }

    void degauss(double nowSeconds);
    bool isDegaussing(double nowSeconds) const;

private:
    struct Camera
    {
        float c = 1, s = 0, ct = 1, st = 0;
        std::array<float, 4> bounds {};
        float unitsPerPixel = 1;
    };

    Camera camera(float width, float height) const;
    eacp::Graphics::Point project(const Camera& camera, float x, float y, float z) const;
    eacp::Graphics::Point toScene(const Camera& camera, eacp::Graphics::Point point,
                                  eacp::Graphics::Point viewSize) const;
    void prepare(eacp::GPU::TextureFormat drawableFormat);
    void drawCase(eacp::GPU::Frame& frame, const Camera& camera, int width, int height);

    int drawableSampleCount;
    int caseSamples = 4;
    std::optional<eacp::GPU::TextureFormat> preparedFormat;

    CaseShader caseShader;
    CaseBlitShader blit;
    TubeShader tube;
    BackdropShader backdrop;

    std::vector<std::uint8_t> hintCapture, hintCaptured; // premultiplied 1024 x 64 strips
    std::optional<eacp::GPU::Texture> panel, room, reflection, black, caseTarget, vga;

    bool caseDirty = true;
    bool flat = false;
    bool muted = false;
    bool captured = false;
    float motion = 1.f;
    int pressedMaterial = -1;
    double pressTime = 0;
    bool releasePending = false;
    double degaussStart = -1;
};
} // namespace PcShader
