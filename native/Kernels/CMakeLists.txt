# The emulator's EDSL kernels: one library the spike runner (and later the
# native app and its tests) link.
add_library(pc-shader-kernels STATIC
        Memory.cpp
        Chipset.cpp
        Cpu.cpp
        CpuStep.cpp
        PcCpuKernel.cpp
        TextModeKernel.cpp)

target_include_directories(pc-shader-kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(pc-shader-kernels PUBLIC eacp-gpu)
set_default_target_setting(pc-shader-kernels)
