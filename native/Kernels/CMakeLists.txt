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

if (TARGET pcshader-host-gpu)
    target_sources(pcshader-kernels PRIVATE InterpreterKernels.cpp)
    target_link_libraries(pcshader-kernels PUBLIC pcshader-host-gpu)
endif ()

set_default_target_setting(pcshader-kernels)
