#include "PcReset.h"

#include <ctime>

namespace PcShader
{
namespace
{
unsigned bcd(unsigned value)
{
    return ((value / 10u) << 4u) | (value % 10u);
}
} // namespace

ResetConfig resetConfigNow(unsigned floppyBytes, unsigned hddBytes, unsigned bootDrive)
{
    auto now = std::time(nullptr);
    auto local = *std::localtime(&now);

    auto config = ResetConfig {};
    config.floppyBytes = floppyBytes;
    config.hddBytes = hddBytes;
    config.bootDrive = bootDrive;
    config.year = (unsigned) local.tm_year + 1900u;
    config.month = (unsigned) local.tm_mon + 1u;
    config.day = (unsigned) local.tm_mday;
    config.weekday = (unsigned) local.tm_wday;
    config.hour = (unsigned) local.tm_hour;
    config.minute = (unsigned) local.tm_min;
    config.second = (unsigned) local.tm_sec;
    return config;
}

std::vector<std::uint32_t> resetState(const ResetConfig& config)
{
    auto st = std::vector<std::uint32_t>((std::size_t) (stateBytes / 4), 0u);

    st[St::sregs + 1] = 0xF000u;
    st[St::ip] = 0xFFF0u;
    st[St::flags] = FLAGS_FIXED_ON;

    st[St::picVecBase] = 0x08u;
    st[St::pic2Imr] = 0xFFu;
    st[St::pic2VecBase] = 0x70u;

    for (auto c = 0u; c < 3u; ++c)
    {
        st[St::pitReload + c] = 65536u;
        st[St::pitCount + c] = 65536u;
        st[St::pitMode + c] = 3u;
        st[St::pitAccess + c] = 3u;
        st[St::pitOut + c] = 1u;
    }
    st[St::pit2Period] = 65536u;
    st[St::port64Status] = 0x14u;
    st[St::uartLsr] = 0x60u;

    st[St::floppySectors] = config.floppyBytes / 512u;
    st[St::floppyHeads] = 2u;
    st[St::floppyCyls] = st[St::floppySectors] == 720u ? 40u : 80u;
    switch (st[St::floppySectors])
    {
        case 720u:
        case 1440u:
            st[St::floppySpt] = 9u;
            break;
        case 2400u:
            st[St::floppySpt] = 15u;
            break;
        case 5760u:
            st[St::floppySpt] = 36u;
            break;
        default:
            st[St::floppySpt] = 18u;
    }

    st[St::hddSectors] = config.hddBytes / 512u;
    st[St::hddSpt] = 63u;
    st[St::hddHeads] = 16u;
    st[St::hddCyls] = st[St::hddSectors] > 0u
                          ? (st[St::hddSectors] / (63u * 16u) > 1u ? st[St::hddSectors] / (63u * 16u) : 1u)
                          : 0u;
    st[St::bootDrive] = config.bootDrive;

    st[St::rtcYmd] = (bcd(config.year / 100u) << 24u) | (bcd(config.year % 100u) << 16u)
                     | (bcd(config.month) << 8u) | bcd(config.day);
    st[St::rtcHms] = (bcd(config.hour) << 16u) | (bcd(config.minute) << 8u) | bcd(config.second);
    st[St::rtcDow] = config.weekday + 1u;

    st[St::vgaMiscOut] = 0x67u;
    st[St::vgaSr + 0] = 0x03u;
    st[St::vgaSr + 2] = 0x03u;
    st[St::vgaSr + 4] = 0x02u;
    st[St::vgaGc + 5] = 0x10u;
    st[St::vgaGc + 6] = 0x0Eu;
    st[St::vgaGc + 8] = 0xFFu;
    st[St::vgaCr + 0x01] = 79u;
    st[St::vgaCr + 0x07] = 0x1Fu;
    st[St::vgaCr + 0x09] = 0x4Fu;
    st[St::vgaCr + 0x0A] = 0x0Du;
    st[St::vgaCr + 0x0B] = 0x0Eu;
    st[St::vgaCr + 0x12] = 0x8Fu;
    st[St::vgaCr + 0x13] = 40u;
    st[St::vgaCr + 0x17] = 0xA3u;
    st[St::vgaCr + 0x18] = 0xFFu;
    for (auto i = 0u; i < 16u; ++i)
        st[St::vgaAc + i] = i;
    st[St::vgaAc + 0x10] = 0x0Cu;
    st[St::vgaAc + 0x12] = 0x0Fu;
    st[St::vgaDacMask] = 0xFFu;
    st[St::vgaCgaMode] = 0x29u;
    st[St::vgaCgaColor] = 0x30u;
    st[St::vgaStatus1] = 750u;

    return st;
}
} // namespace PcShader
