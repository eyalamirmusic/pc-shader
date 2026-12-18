#include "Assets.h"

#include <ResEmbed/ResEmbed.h>

namespace PcShader::Assets
{
std::span<const std::uint8_t> get(const char* name)
{
    auto data = ResEmbed::get(name, "PcShader");

    if (!data)
        return {};

    return {data.data(), data.size()};
}
} // namespace PcShader::Assets
