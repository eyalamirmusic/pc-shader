#include <DiskImages.h>

#include <NanoTest/NanoTest.h>

using namespace nano;
using namespace PcShader;

auto diskimageFloppy = test("Disk/floppyKeepsItsLengthPaddedToWords") = []
{
    auto raw = std::vector<std::uint8_t>(1474561, 7);
    auto image = prepareImage(raw, DriveTarget::A);
    check(image.drive == Drive::A);
    check(image.byteOffset == 0);
    check(image.bytes.size() == 1474564);
    check(image.bytes.back() == 0);
    check(image.reportedBytes == 1474561);
};

auto diskimageAuto = test("Disk/largeDropsGoToC") = []
{
    auto raw = std::vector<std::uint8_t>(floppyBufBytes + 1, 1);
    auto image = prepareImage(raw, DriveTarget::Auto);
    check(image.drive == Drive::C);
    check(image.byteOffset == hddByteOffset);
    check(image.reportedBytes == floppyBufBytes + 4);

    auto small = std::vector<std::uint8_t>(512, 1);
    check(prepareImage(small, DriveTarget::Auto).drive == Drive::A);
};

auto diskimageCaps = test("Disk/imagesAreCappedToTheirBuffers") = []
{
    auto raw = std::vector<std::uint8_t>(hddBufBytes + 4096, 1);
    auto image = prepareImage(raw, DriveTarget::C);
    check(image.bytes.size() == hddBufBytes);
    check(image.reportedBytes == hddBufBytes);

    auto floppy = prepareImage(raw, DriveTarget::A);
    check(floppy.bytes.size() == floppyBufBytes);
    check(floppy.reportedBytes == floppyBufBytes);
};

auto diskimageSave = test("Disk/savesWholeSectorsOnly") = []
{
    check(savableBytes(1474560) == 1474560);
    check(savableBytes(1000) == 512);
    check(savableBytes(511) == 0);
};
