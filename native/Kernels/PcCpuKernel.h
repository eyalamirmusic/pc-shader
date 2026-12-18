#pragma once

// The emulator's interpreter packet as an EACP shader-EDSL compute kernel: a
// port of the `main` entry of shaders/pc_cpu.wgsl (the pure interpreter loop,
// without the JIT fast path or the speaker) with the chipset subset the BIOS
// needs to reach its first screen.
//
// One thread runs the whole machine, as in WGSL (@workgroup_size(1)). Each
// dispatch runs `In::dispatchSamples` 48 kHz samples of emulated time at
// `In::cyclesPerSample` CPU cycles per sample.
//
// The WGSL is split into one member function per area, each recording the
// WGSL `fn`s of that area as EDSL functions (Memory.cpp, Chipset.cpp,
// Cpu.cpp); define() records them in dependency order and then the packet
// loop. The function handles are members so later areas can call earlier
// ones.

#include "PcHelpers.h"
#include "PcLayout.h"

#include <eacp/GPU/GPU.h>

#include <memory>
#include <vector>

namespace PcShader
{
using namespace eacp::GPU;

// Where the HotState words live. WGSL keeps them in workgroup memory (Apple
// tile memory) on purpose; Private puts them in a module-scope private array
// (WGSL var<private>, a `thread` array on Metal) to compare. Split keeps the
// words the code indexes at run time (registers, segments, PIT counters) in
// workgroup memory and turns every other word into its own module-scope
// private scalar, which the shader compiler can keep in a register.
enum class HotStorage
{
    Workgroup,
    Private,
    Split
};

// The fastest storage per platform, measured with pc-spike --spin
// (native/Spike/RESULTS.md): Split nearly doubles the rate on Metal and adds
// ~25% on D3D12 (DXC, RTX 5070 Ti) but is slower on Vulkan (Mesa on Apple
// M1); the web build is unmeasured. Elsewhere it stays Workgroup.
#if defined(__APPLE__) || defined(_WIN32)
inline constexpr HotStorage defaultHotStorage = HotStorage::Split;
#else
inline constexpr HotStorage defaultHotStorage = HotStorage::Workgroup;
#endif

struct PcCpuKernel final : ComputeProgram
{
    explicit PcCpuKernel(HotStorage storage = defaultHotStorage);

    void define() override;

    Uniform<UIntOutputBuffer> st; // PcState words (St::)
    Uniform<UIntOutputBuffer> mem; // 1 MB address space, 4 bytes a word
    Uniform<UIntOutputBuffer> vram; // 4 planes interleaved, one byte each
    Uniform<UIntOutputBuffer> disk; // floppy at 0, hard disk at 3 MB
    Uniform<UIntInputBuffer> input; // the packet's input words (In::)
    EACP_SHADER(st, mem, vram, disk, input)

private:
    void defineMemory();
    void defineChipset();
    void defineCpu();
    void defineCpuStep();
    void definePacket(const UInt& thread);

    // --- Recording helpers: spellings the WGSL has and the EDSL does not ---
    UInt u(unsigned value) { return unsignedInteger(value); }

    // ShaderAuthoring has constant() and unsignedInteger() but no Bool or
    // Int literal (ShaderBuilder::boolean/integer are not exposed).
    Bool boolean(bool value) { return value ? u(0u) == 0u : u(0u) != 0u; }

    // WGSL's `let`: a snapshot. An EDSL handle is an expression that is
    // evaluated where it is used, so a read of state that is later written
    // must be pinned in a variable to keep its old value.
    UInt let(const UInt& value) { return var(value).get(); }
    Int let(const Int& value) { return var(value).get(); }
    Bool let(const Bool& value) { return var(value).get(); }

    // Split: the words that become private scalars. A word indexed at run
    // time (hot(UInt), setHot(UInt, ...): registers, segments, PIT counters)
    // must stay out of this set. Two more stay in workgroup memory, measured
    // on the M4 Max (native/Spike/RESULTS.md): as a scalar, segOverride makes
    // the Metal compiler (AGXMetalG16X) die with XPC_ERROR_CONNECTION_INTERRUPTED
    // after ~3 minutes, and eaOff makes the kernel slower (1.43 vs 1.56 MIPS).
    static constexpr bool isScalarWord(unsigned index)
    {
        return index >= Hot::ip && !(index >= Hot::pitC0 && index <= Hot::pitR2)
               && index != Hot::segOverride && index != Hot::eaOff;
    }
    bool inScalar(unsigned index) const
    {
        return hotStorage == HotStorage::Split && index < hotScalars.size()
               && hotScalars[index] != nullptr;
    }

    UInt hot(unsigned index)
    {
        if (inScalar(index))
            return hotScalars[index]->value.get();
        return hotStorage == HotStorage::Private ? hotPrivate->value[(int) index] : h[index];
    }
    UInt hot(const UInt& index)
    {
        return hotStorage == HotStorage::Private ? hotPrivate->value[index] : h[index];
    }
    void setHot(unsigned index, const UInt& value)
    {
        if (inScalar(index))
            hotScalars[index]->value = value;
        else if (hotStorage == HotStorage::Private)
            hotPrivate->value.set((int) index, value);
        else
            write(h, u(index), value);
    }
    void setHot(unsigned index, unsigned value) { setHot(index, u(value)); }
    void setHot(const UInt& index, const UInt& value)
    {
        if (hotStorage == HotStorage::Private)
            hotPrivate->value.set(index, value);
        else
            write(h, index, value);
    }

    UInt state(unsigned index) { return st[index]; }
    UInt state(const UInt& index) { return st[index]; }
    void setState(unsigned index, const UInt& value) { write(st, index, value); }
    void setState(unsigned index, unsigned value) { write(st, index, value); }
    void setState(const UInt& index, const UInt& value) { write(st, index, value); }

    // Named HotState fields, as the WGSL spells h.p_regs[i], h.p_ip, ...
    UInt reg(const UInt& index) { return hot(index); }
    UInt reg(unsigned index) { return hot(index); }
    void setReg(const UInt& index, const UInt& value) { setHot(index, value); }
    void setReg(unsigned index, const UInt& value) { setHot(index, value); }
    UInt sbase(unsigned index) { return hot(Hot::sbase + index); }
    UInt sreg(unsigned index) { return hot(Hot::sregs + index); }
    UInt flags() { return hot(Hot::flags); }
    void setFlagsWord(const UInt& value) { setHot(Hot::flags, value); }
    void setFlags(const UInt& value)
    {
        setFlagsWord((value & FLAGS_VALID_MASK) | FLAGS_FIXED_ON);
    }
    UInt ip() { return hot(Hot::ip); }
    void setIp(const UInt& value) { setHot(Hot::ip, value); }
    UInt modrmMod() { return hot(Hot::modrmMod); }
    UInt modrmReg() { return hot(Hot::modrmReg); }
    UInt modrmRm() { return hot(Hot::modrmRm); }
    UInt eaBase() { return hot(Hot::eaBase); }
    UInt eaOff() { return hot(Hot::eaOff); }

    // The data segment base, or the overriding segment's when a prefix set
    // one (DS for most instructions).
    UInt dataSegmentBase()
    {
        auto override = hot(Hot::segOverride);
        return hot(u(Hot::sbase) + select(override != Hot::noSegment, override, u(3u)));
    }

    // A store to memory word `index`: drop the fetch window if it holds it.
    bool fetchWindow() const { return hotStorage == HotStorage::Split; }
    void storedMemWord(const UInt& index)
    {
        if (!fetchWindow())
            return;
        auto window = hot(Hot::fetchWord);
        setHot(Hot::fetchWord, select(index - window < 2u, u(Hot::noFetchWord), window));
    }

    static constexpr unsigned noIrq = 0xFFFFFFFFu;

    // A Var or PrivateArray can be neither copied nor moved, so one made by
    // moduleArray() is held through a factory constructor (guaranteed copy
    // elision) to be kept as a member.
    template <typename T>
    struct Held
    {
        template <typename Make>
        explicit Held(Make&& make)
            : value(make())
        {
        }

        T value;
    };

    HotStorage hotStorage;
    Shared<UInt> h; // HotState words (Hot::) in workgroup memory
    std::unique_ptr<Held<PrivateArray<UInt, (int) Hot::words>>> hotPrivate;
    std::vector<std::unique_ptr<Held<Var<UInt>>>> hotScalars; // Split: by Hot:: index

    // --- Memory.cpp ---
    ShaderFunction<UInt(UInt)> vgaMemR8;
    ShaderFunction<void(UInt, UInt)> vgaMemW8;
    ShaderFunction<UInt(UInt)> physR8;
    ShaderFunction<void(UInt, UInt)> physW8;
    ShaderFunction<UInt(UInt, UInt)> memR8;
    ShaderFunction<void(UInt, UInt, UInt)> memW8;
    ShaderFunction<UInt(UInt, UInt)> memR16;
    ShaderFunction<void(UInt, UInt, UInt)> memW16;

    // --- Chipset.cpp ---
    ShaderFunction<void(UInt)> picRaiseIrq;
    ShaderFunction<void(UInt)> picLowerIrq;
    ShaderFunction<UInt()> picPendingIrq; // noIrq when none
    ShaderFunction<void(UInt)> kbdPush;
    ShaderFunction<UInt(UInt)> ioIn8;
    ShaderFunction<UInt(UInt)> ioIn16;
    ShaderFunction<void(UInt, UInt)> ioOut8;
    ShaderFunction<void(UInt, UInt)> ioOut16;
    ShaderFunction<void(UInt)> diskExecCmd;
    ShaderFunction<void()> pitStepSample;

    // --- Cpu.cpp ---
    ShaderFunction<void(UInt, UInt)> setSreg;
    ShaderFunction<UInt(UInt)> getR8;
    ShaderFunction<void(UInt, UInt)> setR8;
    ShaderFunction<UInt()> fetch8;
    ShaderFunction<UInt()> fetch16;
    ShaderFunction<void(UInt)> push16;
    ShaderFunction<UInt()> pop16;
    ShaderFunction<void(UInt, Bool)> setSzp;
    ShaderFunction<void(UInt, Bool)> setFlagBit;
    ShaderFunction<void(UInt)> doInt;
    ShaderFunction<void()> decodeModrm;
    ShaderFunction<UInt()> readRm8;
    ShaderFunction<void(UInt)> writeRm8;
    ShaderFunction<UInt()> readRm16;
    ShaderFunction<void(UInt)> writeRm16;
    ShaderFunction<UInt(UInt, UInt, UInt, Bool)> aluOp;
    ShaderFunction<UInt(UInt, UInt, UInt, Bool)> shiftOp;
    ShaderFunction<Bool(UInt)> evalCc;
    ShaderFunction<UInt()> cpuStep;

    // --- PcCpuKernel.cpp ---
    ShaderFunction<void()> loadHotState;
    ShaderFunction<void()> saveHotState;
};
} // namespace PcShader
