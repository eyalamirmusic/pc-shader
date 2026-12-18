#include "CrtScene.h"
#include "Assets.h"

#include <eacp/Graphics/Image/Image.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace PcShader
{
using namespace eacp;

namespace
{
// The web layout (panel.css, "Monitor"): the view is 1063.83 case units tall
// (the case is 0.94 of it) when the window is no wider than 1672:941, and its
// centre sits 22.75 units below the panel's centre line. The room is twice the
// view's height at 1672:941, centred on the view.
constexpr float viewUnits = 1000.f / .94f;
constexpr float viewCentreY = 22.75f;
constexpr float roomAspect = 1672.f / 941.f;

// The hint strip's place in the panel texture (monitor.js re-uploads it there).
constexpr int hintX = 512, hintY = 172, hintW = 1024, hintH = 64;

std::vector<std::uint8_t> decodeAsset(const char* name, int& width, int& height, bool premultiply)
{
    auto bytes = Assets::get(name);
    auto error = std::string {};
    auto image = Graphics::Image::decode(bytes.data(), int(bytes.size()), &error);

    if (bytes.empty() || !image)
    {
        std::fprintf(stderr, "pc-shader: %s is missing or does not decode (%s)\n", name, error.c_str());
        width = height = 1;
        return {0, 0, 0, 0};
    }

    width = image.width();
    height = image.height();
    auto& pixels = image.pixels();
    auto rgba = std::vector<std::uint8_t>(pixels.data(), pixels.data() + pixels.size());

    if (premultiply)
        for (std::size_t i = 0; i < rgba.size(); i += 4)
            for (int c = 0; c < 3; ++c)
                rgba[i + c] = std::uint8_t((rgba[i + c] * rgba[i + 3] + 127) / 255);

    return rgba;
}

GPU::Texture makeTexture(const std::vector<std::uint8_t>& rgba, int width, int height)
{
    auto descriptor = GPU::TextureDescriptor {};
    descriptor.width = width;
    descriptor.height = height;
    return GPU::Device::shared().makeTexture(descriptor, rgba.data());
}

GPU::Texture loadTexture(const char* name, bool premultiply = false)
{
    int width = 0, height = 0;
    auto rgba = decodeAsset(name, width, height, premultiply);
    return makeTexture(rgba, width, height);
}

std::vector<TubeVertex> tubeGrid()
{
    auto grid = std::vector<TubeVertex> {};
    const int corner[6][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 0}, {0, 1}, {1, 1}};

    for (int row = 0; row < tubeRows; ++row)
        for (int column = 0; column < tubeColumns; ++column)
            for (auto& c: corner)
                grid.push_back({{float(column + c[0]) / tubeColumns, float(row + c[1]) / tubeRows}});

    return grid;
}

GPU::BlendState behind()
{
    // Only what is not already covered shows: the bezel masks the glass at
    // oblique angles, and the room shows only around the case.
    auto blend = GPU::BlendState {};
    blend.enabled = true;
    blend.sourceColor = GPU::BlendFactor::OneMinusDestinationAlpha;
    blend.destinationColor = GPU::BlendFactor::One;
    blend.sourceAlpha = GPU::BlendFactor::OneMinusDestinationAlpha;
    blend.destinationAlpha = GPU::BlendFactor::One;
    return blend;
}
} // namespace

CrtScene::CrtScene(int drawableSampleCountToUse)
    : drawableSampleCount(drawableSampleCountToUse)
{
    auto mesh = buildCaseMesh();
    caseShader.setVertices(mesh.vertices.data(), int(mesh.vertices.size()));
    caseShader.setIndices(mesh.indices.data(), int(mesh.indices.size()));

    blit.setVertices(crtFullScreen);
    backdrop.setVertices(crtFullScreen);
    tube.setVertices(tubeGrid());

    panel.emplace(loadTexture("crt-panel.png", true));
    room.emplace(loadTexture("crt-room.jpg"));
    reflection.emplace(loadTexture("crt-reflection.png"));
    black.emplace(makeTexture({0, 0, 0, 255}, 1, 1));

    int w = 0, h = 0;
    hintCapture = decodeAsset("crt-hint-capture.png", w, h, true);
    if (w != hintW || h != hintH)
        hintCapture.clear();
    hintCaptured = decodeAsset("crt-hint-captured.png", w, h, true);
    if (w != hintW || h != hintH)
        hintCaptured.clear();

    caseShader.panel = *panel;
    backdrop.room = *room;
    tube.room = *reflection;

    if (!GPU::Device::shared().supportsSampleCount(caseSamples))
        caseSamples = 1;
}

void CrtScene::prepare(GPU::TextureFormat drawableFormat)
{
    if (preparedFormat == drawableFormat)
        return;

    preparedFormat = drawableFormat;

    auto caseDescriptor = GPU::RenderPipelineDescriptor {};
    caseDescriptor.sampleCount = caseSamples;
    caseDescriptor.depth = true;
    caseDescriptor.depthCompare = GPU::DepthCompare::Less;
    // The shell's inside must not show through the tube's opening.
    // monitor.js's frontFace 'cw', which is clockwise in clip space here.
    caseDescriptor.cullMode = GPU::CullMode::Back;
    caseDescriptor.frontFace = GPU::Winding::Clockwise;
    caseDescriptor.colorFormat = GPU::pixelFormatFor(GPU::TextureFormat::RGBA8Unorm);
    caseShader.prepare(caseDescriptor);

    auto onView = GPU::RenderPipelineDescriptor {};
    onView.sampleCount = drawableSampleCount;
    onView.colorFormat = GPU::pixelFormatFor(drawableFormat);
    blit.prepare(onView);

    onView.blend = behind();
    tube.prepare(onView);
    backdrop.prepare(onView);
}

const GPU::Texture& CrtScene::vgaTarget()
{
    if (!vga)
    {
        auto descriptor = GPU::TextureDescriptor {};
        descriptor.width = vgaWidth;
        descriptor.height = vgaHeight;
        descriptor.format = vgaFormat;
        descriptor.renderTarget = true;
        vga.emplace(GPU::Device::shared().makeTexture(descriptor));
    }

    return *vga;
}

CrtScene::Camera CrtScene::camera(float width, float height) const
{
    auto cam = Camera {};
    auto angle = flat ? 0.f : -.113f;
    auto tilt = flat ? 0.f : .096f;
    cam.c = std::cos(angle);
    cam.s = std::sin(angle);
    cam.ct = std::cos(tilt);
    cam.st = std::sin(tilt);
    width = std::max(width, 1.f);
    height = std::max(height, 1.f);

    if (flat)
    {
        // The tube's 870 x 652.5 face, letterboxed into the view.
        auto scale = std::max(870.f / width, 652.5f / height);
        cam.unitsPerPixel = scale;
        cam.bounds = {-width * scale / 2, -height * scale / 2, width * scale, height * scale};
        return cam;
    }

    auto viewHeight = std::min(height, width / roomAspect);
    auto scale = viewUnits / viewHeight;
    cam.unitsPerPixel = scale;
    cam.bounds = {-width * scale / 2, viewCentreY - height * scale / 2, width * scale, height * scale};
    return cam;
}

Graphics::Point CrtScene::project(const Camera& cam, float x, float y, float z) const
{
    auto depth = z * cam.c - x * cam.s;
    auto w = 1 - (depth * cam.ct - y * cam.st) / 3400;
    return {(x * cam.c + z * cam.s) / w, (y * cam.ct + depth * cam.st) / w};
}

Graphics::Point CrtScene::toScene(const Camera& cam, Graphics::Point point, Graphics::Point viewSize) const
{
    auto& b = cam.bounds;
    return {b[0] + point.x / std::max(viewSize.x, 1.f) * b[2], b[1] + point.y / std::max(viewSize.y, 1.f) * b[3]};
}

std::optional<CrtButton> CrtScene::buttonAt(Graphics::Point point, Graphics::Point viewSize) const
{
    if (flat)
        return std::nullopt;

    auto cam = camera(viewSize.x, viewSize.y);
    auto p = toScene(cam, point, viewSize);

    for (auto& control: caseControls)
    {
        auto centre = project(cam, control.x, buttonRowY, buttonHeight);
        // As monitor.js sizes the key's hit area: at least 36 points wide.
        auto size = std::max(control.width * cam.c, std::min(86.f, 36.f * cam.unitsPerPixel));

        if (std::abs(p.x - centre.x) <= size / 2 && std::abs(p.y - centre.y) <= 33.f)
            return control.button;
    }

    return std::nullopt;
}

bool CrtScene::screenContains(Graphics::Point point, Graphics::Point viewSize) const
{
    if (flat)
        return true;

    auto cam = camera(viewSize.x, viewSize.y);
    auto p = toScene(cam, point, viewSize);
    auto left = 1e9f, top = 1e9f, right = -1e9f, bottom = -1e9f;

    for (auto [x, y]: {std::pair {-457.f, -382.f}, {457.f, -382.f}, {457.f, 312.f}, {-457.f, 312.f}})
    {
        auto corner = project(cam, x, y, -42.f);
        left = std::min(left, corner.x);
        right = std::max(right, corner.x);
        top = std::min(top, corner.y);
        bottom = std::max(bottom, corner.y);
    }

    return p.x >= left - 8 && p.x <= right + 8 && p.y >= top - 8 && p.y <= bottom + 8;
}

void CrtScene::press(CrtButton button, double now)
{
    pressedMaterial = materialOf(button);
    pressTime = now;
    releasePending = false;
    caseDirty = true;
}

void CrtScene::release()
{
    releasePending = pressedMaterial >= 0;
}

void CrtScene::setMuted(bool shouldBeMuted)
{
    if (muted != shouldBeMuted)
        caseDirty = true;

    muted = shouldBeMuted;
}

void CrtScene::setCaptured(bool isCaptured)
{
    if (captured == isCaptured)
        return;

    captured = isCaptured;
    auto& strip = captured ? hintCaptured : hintCapture;

    if (!strip.empty())
    {
        panel->update(Graphics::Rect {float(hintX), float(hintY), float(hintW), float(hintH)}, strip.data());
        caseDirty = true;
    }
}

void CrtScene::setFlat(bool shouldBeFlat)
{
    if (flat != shouldBeFlat)
        caseDirty = true;

    flat = shouldBeFlat;
}

void CrtScene::degauss(double now)
{
    if (!isDegaussing(now))
        degaussStart = now;
}

bool CrtScene::isDegaussing(double now) const
{
    return degaussStart >= 0 && now - degaussStart < 1.5;
}

void CrtScene::drawCase(GPU::Frame& frame, const Camera& cam, int width, int height)
{
    if (!caseTarget || caseTarget->width() != width || caseTarget->height() != height)
    {
        auto descriptor = GPU::TextureDescriptor {};
        descriptor.width = width;
        descriptor.height = height;
        descriptor.format = GPU::TextureFormat::RGBA8Unorm;
        descriptor.renderTarget = true;
        descriptor.depth = true;
        descriptor.sampleCount = caseSamples;
        descriptor.clearColor = Graphics::Color {0.f, 0.f, 0.f, 0.f};
        caseTarget.emplace(GPU::Device::shared().makeTexture(descriptor));
        blit.image = *caseTarget;
        caseDirty = true;
    }

    if (!caseDirty)
        return;

    caseShader.angles = std::array<float, 4> {cam.c, cam.s, cam.ct, cam.st};
    caseShader.bounds = cam.bounds;
    caseShader.pressed = float(pressedMaterial);
    caseShader.muted = muted ? 1.f : 0.f;

    auto clear = GPU::RenderPassDescriptor {};
    clear.clearColor = Graphics::Color {0.f, 0.f, 0.f, 0.f};
    auto pass = frame.beginPass(*caseTarget, clear);
    pass.draw(caseShader);
    caseDirty = false;
}

void CrtScene::render(GPU::Frame& frame, const CrtSource& source, double now)
{
    prepare(frame.drawableFormat());

    if (releasePending && now - pressTime >= .085)
    {
        pressedMaterial = -1;
        releasePending = false;
        caseDirty = true;
    }

    auto size = frame.pixelSize();
    auto width = std::max(1, int(size.x));
    auto height = std::max(1, int(size.y));
    auto cam = camera(float(width), float(height));

    if (!flat)
        drawCase(frame, cam, width, height);

    auto angles = std::array<float, 4> {cam.c, cam.s, cam.ct, cam.st};
    tube.angles = angles;
    tube.bounds = cam.bounds;
    tube.pulse = isDegaussing(now) ? float(std::max(.001, now - degaussStart)) : 0.f;
    tube.motion = motion;

    if (source.texture && source.width > 0 && source.height > 0)
    {
        tube.source = *source.texture;
        tube.sourceSize = std::array<float, 2> {float(source.width), float(source.height)};
    }
    else
    {
        tube.source = *black;
        tube.sourceSize = std::array<float, 2> {1.f, 1.f};
    }

    auto roomHeight = 2 * viewUnits;
    auto roomWidth = roomHeight * roomAspect;
    backdrop.bounds = cam.bounds;
    backdrop.viewSize = std::array<float, 2> {float(width), float(height)};
    backdrop.roomRect = std::array<float, 4> {-roomWidth / 2, viewCentreY - roomHeight / 2, roomWidth, roomHeight};
    backdrop.flat = flat ? 1.f : 0.f;

    auto clear = GPU::RenderPassDescriptor {};
    clear.clearColor = Graphics::Color {0.f, 0.f, 0.f, 0.f};
    auto pass = frame.beginPass(clear);

    if (!flat)
        pass.draw(blit);

    pass.draw(tube);
    pass.draw(backdrop);
}
} // namespace PcShader
