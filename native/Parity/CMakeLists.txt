# Parity between the original WGSL shaders and the EDSL kernels tools/wgsl2edsl
# generates from them (native/Kernels/Generated). Standalone: configure this
# directory on its own, the way QuakeEACP consumes eacp.
cmake_minimum_required(VERSION 3.31)
project(PcShaderParity VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (APPLE)
    enable_language(OBJCXX)
    set(CMAKE_XCODE_ATTRIBUTE_CLANG_LINK_OBJC_RUNTIME NO)
endif ()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMake")
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(eacp REQUIRED)

if (PROJECT_IS_TOP_LEVEL)
    eacp_default_setup()
endif ()

find_package(NanoTest REQUIRED)
set(NANO_TEST_GROUP_BY PREFIX)

# nano_add_executable discovers the tests for ctest; that needs testing on.
enable_testing()

nano_add_executable(PcShaderParity
        SOURCES ParityTests.cpp
        TARGETS eacp-gpu eacp-test-support)

target_include_directories(PcShaderParity PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../Kernels/Generated")
target_compile_definitions(PcShaderParity PRIVATE
        PARITY_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
set_default_target_setting(PcShaderParity)

# Compile-only check of the generated pc_cpu kernel (the dry run in
# tools/wgsl2edsl): configure with -DPARITY_COMPILE_PC_CPU=ON.
option(PARITY_COMPILE_PC_CPU "Build the generated pc_cpu kernel and emit its sources" OFF)
if (PARITY_COMPILE_PC_CPU)
    nano_add_executable(PcCpuCompile
            SOURCES PcCpuCompile.cpp
            TARGETS eacp-gpu eacp-gpu-dxc)
    target_include_directories(PcCpuCompile PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../Kernels/Generated")
    set_default_target_setting(PcCpuCompile)

    # Runs the generated pc_cpu main on a BIOS boot and compares it with the
    # WGSL's per-packet trace (data/pccpu_spin.trace.bin). PARITY_DXC=1 on Windows.
    nano_add_executable(PcCpuParity
            SOURCES PcCpuParity.cpp
            TARGETS eacp-gpu eacp-gpu-dxc)
    target_include_directories(PcCpuParity PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../Kernels/Generated")
    target_compile_definitions(PcCpuParity PRIVATE
            PARITY_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
            PC_SHADER_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../..")
    set_default_target_setting(PcCpuParity)

    # Generated/PcCpu.h exceeds COFF's default section count.
    if (MSVC)
        target_compile_options(PcCpuCompile PRIVATE /bigobj)
        target_compile_options(PcCpuParity PRIVATE /bigobj)
    endif ()
endif ()
