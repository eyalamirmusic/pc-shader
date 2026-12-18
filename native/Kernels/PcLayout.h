#pragma once

// Word layout of the emulator's GPU buffers, shared by the EDSL kernels and the
// C++ host. The WGSL version declares `struct PcState` and a workgroup
// `HotState`; the EDSL has no storage-buffer struct with arrays in it, so both
// are flattened into u32 arrays and each field is a word offset here.
//
// Only the fields the spike's chipset subset touches are present. Fields are
// chained (each offset is the previous one plus its size), so adding one is a
// one-line change.

#include <cstdint>

namespace PcShader
{
// --- PcState: the persistent machine state in a storage buffer -------------
namespace St
{
inline constexpr unsigned regs = 0; // 8: AX CX DX BX SP BP SI DI
inline constexpr unsigned sregs = regs + 8; // 4: ES CS SS DS
inline constexpr unsigned ip = sregs + 4;
inline constexpr unsigned flags = ip + 1;
inline constexpr unsigned halted = flags + 1;
inline constexpr unsigned inhibitIrq = halted + 1;
inline constexpr unsigned cyclesLo = inhibitIrq + 1;
inline constexpr unsigned cyclesHi = cyclesLo + 1;
inline constexpr unsigned instLo = cyclesHi + 1;
inline constexpr unsigned instHi = instLo + 1;

inline constexpr unsigned picIrr = instHi + 1;
inline constexpr unsigned picIsr = picIrr + 1;
inline constexpr unsigned picImr = picIsr + 1;
inline constexpr unsigned picIcwStep = picImr + 1;
inline constexpr unsigned picIcw4Needed = picIcwStep + 1;
inline constexpr unsigned picVecBase = picIcw4Needed + 1;
inline constexpr unsigned picReadIsr = picVecBase + 1;
inline constexpr unsigned pic2Imr = picReadIsr + 1;
inline constexpr unsigned pic2VecBase = pic2Imr + 1;
inline constexpr unsigned pic2IcwStep = pic2VecBase + 1;

inline constexpr unsigned pitReload = pic2IcwStep + 1; // 3
inline constexpr unsigned pitCount = pitReload + 3; // 3
inline constexpr unsigned pitLatch = pitCount + 3; // 3
inline constexpr unsigned pitLatched = pitLatch + 3; // 3
inline constexpr unsigned pitMode = pitLatched + 3; // 3
inline constexpr unsigned pitAccess = pitMode + 3; // 3
inline constexpr unsigned pitReadHi = pitAccess + 3; // 3
inline constexpr unsigned pitWriteHi = pitReadHi + 3; // 3
inline constexpr unsigned pitOut = pitWriteHi + 3; // 3
inline constexpr unsigned pitAcc = pitOut + 3;
inline constexpr unsigned pit2Period = pitAcc + 1;

inline constexpr unsigned port60 = pit2Period + 1;
inline constexpr unsigned port61 = port60 + 1;
inline constexpr unsigned port64Status = port61 + 1;
inline constexpr unsigned kbdCmd = port64Status + 1;
inline constexpr unsigned kbdFifo = kbdCmd + 1; // 64
inline constexpr unsigned kbdHead = kbdFifo + 64;
inline constexpr unsigned kbdTail = kbdHead + 1;
inline constexpr unsigned kbdIrqPending = kbdTail + 1;
inline constexpr unsigned kbdDelay = kbdIrqPending + 1;

inline constexpr unsigned uartLsr = kbdDelay + 1;
inline constexpr unsigned uartRxHead = uartLsr + 1;
inline constexpr unsigned uartRxTail = uartRxHead + 1;

inline constexpr unsigned diskDrive = uartRxTail + 1;
inline constexpr unsigned diskLbaLo = diskDrive + 1;
inline constexpr unsigned diskLbaHi = diskLbaLo + 1;
inline constexpr unsigned diskCount = diskLbaHi + 1;
inline constexpr unsigned diskDmaSeg = diskCount + 1;
inline constexpr unsigned diskDmaOff = diskDmaSeg + 1;
inline constexpr unsigned diskStatus = diskDmaOff + 1;
inline constexpr unsigned diskResA = diskStatus + 1;
inline constexpr unsigned diskResB = diskResA + 1;
inline constexpr unsigned diskResC = diskResB + 1;
inline constexpr unsigned diskResD = diskResC + 1;
inline constexpr unsigned floppySectors = diskResD + 1;
inline constexpr unsigned floppySpt = floppySectors + 1;
inline constexpr unsigned floppyHeads = floppySpt + 1;
inline constexpr unsigned floppyCyls = floppyHeads + 1;
inline constexpr unsigned hddSectors = floppyCyls + 1;
inline constexpr unsigned hddSpt = hddSectors + 1;
inline constexpr unsigned hddHeads = hddSpt + 1;
inline constexpr unsigned hddCyls = hddHeads + 1;
inline constexpr unsigned bootDrive = hddCyls + 1;

inline constexpr unsigned cmosIdx = bootDrive + 1;
inline constexpr unsigned rtcYmd = cmosIdx + 1;
inline constexpr unsigned rtcHms = rtcYmd + 1;
inline constexpr unsigned rtcDow = rtcHms + 1;

inline constexpr unsigned vgaMiscOut = rtcDow + 1;
inline constexpr unsigned vgaSeqIdx = vgaMiscOut + 1;
inline constexpr unsigned vgaSr = vgaSeqIdx + 1; // 8
inline constexpr unsigned vgaGcIdx = vgaSr + 8;
inline constexpr unsigned vgaGc = vgaGcIdx + 1; // 16
inline constexpr unsigned vgaCrtcIdx = vgaGc + 16;
inline constexpr unsigned vgaCr = vgaCrtcIdx + 1; // 32
inline constexpr unsigned vgaAcIdx = vgaCr + 32;
inline constexpr unsigned vgaAcFlipFlop = vgaAcIdx + 1;
inline constexpr unsigned vgaAc = vgaAcFlipFlop + 1; // 32
inline constexpr unsigned vgaDacMask = vgaAc + 32;
inline constexpr unsigned vgaDacReadIdx = vgaDacMask + 1;
inline constexpr unsigned vgaDacReadSub = vgaDacReadIdx + 1;
inline constexpr unsigned vgaDacWriteIdx = vgaDacReadSub + 1;
inline constexpr unsigned vgaDacWriteSub = vgaDacWriteIdx + 1;
inline constexpr unsigned vgaDacState = vgaDacWriteSub + 1;
inline constexpr unsigned vgaDac = vgaDacState + 1; // 256
inline constexpr unsigned vgaLatch = vgaDac + 256;
inline constexpr unsigned vgaCgaMode = vgaLatch + 1;
inline constexpr unsigned vgaCgaColor = vgaCgaMode + 1;
inline constexpr unsigned vgaStatus1 = vgaCgaColor + 1;
inline constexpr unsigned vgaFrameCounter = vgaStatus1 + 1;
inline constexpr unsigned vgaScanlinePhase = vgaFrameCounter + 1;
inline constexpr unsigned vgaPortDebug = vgaScanlinePhase + 1;

inline constexpr unsigned dbgHead = vgaPortDebug + 1;
inline constexpr unsigned dbgBuf = dbgHead + 1; // 256

// The per-packet report the host reads back (the web version's 20 bytes).
inline constexpr unsigned report = dbgBuf + 256; // 5
inline constexpr unsigned reportWords = 5;

inline constexpr unsigned words = report + reportWords;
} // namespace St

// --- HotState: the per-dispatch working copy in workgroup memory -----------
// Mirrors `var<workgroup> h: HotState` in pc_cpu.wgsl; loaded from St at the
// start of a packet and saved at the end.
namespace Hot
{
inline constexpr unsigned regs = 0; // 8
inline constexpr unsigned sregs = regs + 8; // 4
inline constexpr unsigned sbase = sregs + 4; // 4: segment << 4
inline constexpr unsigned ip = sbase + 4;
inline constexpr unsigned flags = ip + 1;
inline constexpr unsigned halted = flags + 1;
inline constexpr unsigned inhibitIrq = halted + 1;
inline constexpr unsigned cyclesLo = inhibitIrq + 1;
inline constexpr unsigned cyclesHi = cyclesLo + 1;
inline constexpr unsigned instLo = cyclesHi + 1;
inline constexpr unsigned instHi = instLo + 1;
inline constexpr unsigned picIrr = instHi + 1;
inline constexpr unsigned picIsr = picIrr + 1;
inline constexpr unsigned picImr = picIsr + 1;
inline constexpr unsigned picVecBase = picImr + 1;
inline constexpr unsigned pitAcc = picVecBase + 1;
inline constexpr unsigned pitC0 = pitAcc + 1;
inline constexpr unsigned pitR0 = pitC0 + 1;
inline constexpr unsigned pitC1 = pitR0 + 1;
inline constexpr unsigned pitR1 = pitC1 + 1;
inline constexpr unsigned pitC2 = pitR1 + 1;
inline constexpr unsigned pitR2 = pitC2 + 1;
inline constexpr unsigned pitM2 = pitR2 + 1;
inline constexpr unsigned pitO2 = pitM2 + 1;
inline constexpr unsigned pit2Period = pitO2 + 1;
inline constexpr unsigned port61 = pit2Period + 1;
inline constexpr unsigned port64Status = port61 + 1;
inline constexpr unsigned kbdHead = port64Status + 1;
inline constexpr unsigned kbdTail = kbdHead + 1;
inline constexpr unsigned kbdDelay = kbdTail + 1;
inline constexpr unsigned uartLsr = kbdDelay + 1;
inline constexpr unsigned uartRxHead = uartLsr + 1;
inline constexpr unsigned uartRxTail = uartRxHead + 1;
inline constexpr unsigned ioSync = uartRxTail + 1;
inline constexpr unsigned resetReq = ioSync + 1;
inline constexpr unsigned diskCmdReq = resetReq + 1;
inline constexpr unsigned modrmMod = diskCmdReq + 1;
inline constexpr unsigned modrmReg = modrmMod + 1;
inline constexpr unsigned modrmRm = modrmReg + 1;
inline constexpr unsigned eaBase = modrmRm + 1;
inline constexpr unsigned eaOff = eaBase + 1;
inline constexpr unsigned segOverride = eaOff + 1; // noSegment when none
inline constexpr unsigned vgaBeam = segOverride + 1;
inline constexpr unsigned polls3da = vgaBeam + 1;
inline constexpr unsigned idlePolls = polls3da + 1;
// Instruction-fetch window (not in the WGSL): two memory words from
// fetchWord, so most fetches skip the device load. Any store to those words
// invalidates it (noFetchWord).
inline constexpr unsigned fetchWord = idlePolls + 1;
inline constexpr unsigned fetchW0 = fetchWord + 1;
inline constexpr unsigned fetchW1 = fetchW0 + 1;

inline constexpr unsigned words = fetchW1 + 1;

// Far from every word index, so (index - noFetchWord) is never < 2.
inline constexpr unsigned noFetchWord = 0xFFF00000u;

inline constexpr unsigned noSegment = 0xFFFFFFFFu;
} // namespace Hot

// --- The input packet the host writes before each dispatch -----------------
// The web version's InputFrame (pc_cpu.wgsl, Host/Layouts.h InputPacket): 64
// words, of which the kernel reads these. Same word indices as the host's
// packet, so the app binds its input buffer to the kernel as it is.
namespace In
{
inline constexpr unsigned cyclesPerSample = 43;
inline constexpr unsigned dispatchSamples = 44;
inline constexpr unsigned words = 64;
} // namespace In

// --- Buffer sizes ------------------------------------------------------------
// (Names distinct from Host/Layouts.h's, which the app's adapter includes too.)
inline constexpr std::int64_t stateBytes = 16384;
static_assert(St::words * 4 <= stateBytes);
inline constexpr std::int64_t memBytes = 1024 * 1024; // 1 MB address space
inline constexpr std::int64_t vramBytes = 256 * 1024; // 4 planes x 64 KB, packed
inline constexpr unsigned hddWordOffset = 786432u; // C: at 3 MB into the disk buffer
inline constexpr std::int64_t biosAddress = 0xF0000;
inline constexpr std::int64_t biosRomBytes = 65536;

inline constexpr int textWidth = 640;
inline constexpr int textHeight = 400;

// x86 flag bits
inline constexpr unsigned F_CF = 0x0001u;
inline constexpr unsigned F_PF = 0x0004u;
inline constexpr unsigned F_AF = 0x0010u;
inline constexpr unsigned F_ZF = 0x0040u;
inline constexpr unsigned F_SF = 0x0080u;
inline constexpr unsigned F_TF = 0x0100u;
inline constexpr unsigned F_IF = 0x0200u;
inline constexpr unsigned F_DF = 0x0400u;
inline constexpr unsigned F_OF = 0x0800u;
inline constexpr unsigned FLAGS_FIXED_ON = 0x0002u;
inline constexpr unsigned FLAGS_VALID_MASK = 0x0FD5u;
} // namespace PcShader
