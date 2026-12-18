# The emulator's EDSL kernels: one library the spike runner and the native app
# link. Inside the native build (where Host/ defines pcshader-host-gpu) it also
# carries makeInterpreterKernels(), the adapter the app's GPU core runs: the
# generated kernels (Generated/, wgsl2edsl translations of ../../shaders).
# The hand-written interpreter (PcCpuKernel and its parts, PcReset,
# TextModeKernel) is the spike's only (`pc-spike` without --generated).
add_library(pcshader-kernels STATIC
        Memory.cpp
        Chipset.cpp
        Cpu.cpp
        CpuStep.cpp
        PcCpuKernel.cpp
        PcReset.h PcReset.cpp
        TextModeBody.h
        TextModeKernel.cpp)

target_include_directories(pcshader-kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(pcshader-kernels PUBLIC eacp-gpu)

# The generated kernels (Generated/PcCpu.h) exceed COFF's default section count.
if (MSVC)
    target_compile_options(pcshader-kernels PRIVATE /bigobj)
endif ()

if (TARGET pcshader-host-gpu)
    target_sources(pcshader-kernels PRIVATE InterpreterKernels.cpp JitFastExec.h JitFastExec.cpp
            JitCompiler.h JitCompiler.cpp)
    target_link_libraries(pcshader-kernels PUBLIC pcshader-host-gpu)

    # On Windows the generated kernels are compiled to DXIL at build time
    # (KernelShaderSet.cpp lists them) and embedded in this library, so every
    # executable linking it (the app, the E2E tests) loads them instead of
    # running DXC at launch (~20 s per launch, plus the download on a first
    # one). DXIL only: FXC cannot build the CPU kernel in reasonable time. A
    # kernel whose blob is missing or stale compiles from source as before.
    # The tool links only the headers: linking pcshader-kernels itself would
    # make the library depend on its own blobs.
    if (WIN32)
        add_library(pcshader-kernel-sources INTERFACE)
        target_include_directories(pcshader-kernel-sources INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(pcshader-kernel-sources INTERFACE eacp-gpu)

        eacp_add_precompiled_shaders(pcshader-kernels
                SOURCES KernelShaderSet.cpp
                LINK pcshader-kernel-sources
                BACKENDS dxil)

        if (TARGET pcshader-kernels-shaders)
            target_compile_options(pcshader-kernels-shaders PRIVATE /bigobj)
        endif ()
    endif ()
endif ()

set_default_target_setting(pcshader-kernels)
