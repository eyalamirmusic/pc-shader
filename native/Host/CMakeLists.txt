# pcshader-host: host logic with no GPU and no audio device, unit-tested in
# Tests/. It links eacp-graphics only for the KeyCode constants (KeyMap.cpp).
add_library(pcshader-host STATIC
        Layouts.h
        KeyMap.h KeyMap.cpp
        InputState.h InputState.cpp
        Pacer.h Pacer.cpp
        Translator.h Translator.cpp
        JitProgram.h JitProgram.cpp TranslateLiterals.h
        PcmRing.h PcmRing.cpp
        DiskImages.h DiskImages.cpp
        SoundEffects.h SoundEffects.cpp
        EmulatorCore.h
        Machine.h Machine.cpp
        FakeCore.h FakeCore.cpp
        LoadingCore.h LoadingCore.cpp)

target_include_directories(pcshader-host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(pcshader-host PUBLIC cxx_std_20)
target_link_libraries(pcshader-host PUBLIC eacp-graphics)

# pcshader-host-gpu: the buffer set, the kernel interface and the GPU core.
if (EACP_HAS_GPU)
    add_library(pcshader-host-gpu STATIC
            Gpu/GpuBuffers.h Gpu/GpuBuffers.cpp
            Gpu/InterpreterKernels.h
            Gpu/JitStats.h Gpu/JitStats.cpp
            Gpu/GpuCore.h Gpu/GpuCore.cpp)

    target_include_directories(pcshader-host-gpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(pcshader-host-gpu PUBLIC pcshader-host eacp-gpu)

    # The web's readback without waiting (Gpu/WebReadback.h), on the WebGPU
    # C++ API of emdawnwebgpu, which eacp-gpu compiles with privately.
    if (EMSCRIPTEN)
        target_sources(pcshader-host-gpu PRIVATE Gpu/WebReadback.h Gpu/WebReadback.cpp)
        target_compile_options(pcshader-host-gpu PRIVATE --use-port=emdawnwebgpu)
    endif ()
endif ()

foreach (target pcshader-host pcshader-host-gpu)
    if (NOT TARGET ${target})
        continue()
    endif ()

    if (MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else ()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wshadow)
    endif ()

    if (WIN32)
        target_compile_definitions(${target} PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    endif ()
endforeach ()
