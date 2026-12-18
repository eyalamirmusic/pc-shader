# pc-shader, native: the emulator on EACP (window, GPU, input) and MakeASound
# (audio). See ../plan.md. The web version (../main.js and ../shaders/*.wgsl)
# stays the source of truth for every data layout here until Phase 6.
#
# Layout:
#   cmake/    CPM and the package finders (eacp, MakeASound, NanoTest)
#   Host/     pcshader-host: the host logic, no GPU and no device - layouts,
#             the input packet, the report, the PCM ring, pacing, disks,
#             the key table and the sound effects. Host/Tests tests it.
#   Host/Gpu/ pcshader-host-gpu: the GPU buffer set and the interface the
#             EDSL interpreter kernels plug into (InterpreterKernels.h)
#   App/      PcShader, the app: window, GPU view, MakeASound output, menus
#   Kernels/  (another branch) the EDSL kernels. Picked up when present; see
#             the hook below.

cmake_minimum_required(VERSION 3.31)

project(PcShader VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (APPLE)
    enable_language(OBJCXX)
    set(CMAKE_XCODE_ATTRIBUTE_CLANG_LINK_OBJC_RUNTIME NO)
endif ()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# eacp first: MakeASound depends on it, and CPM dedupes by package name.
find_package(eacp REQUIRED)
find_package(MakeASound REQUIRED)

if (PROJECT_IS_TOP_LEVEL)
    eacp_default_setup()
endif ()

# The repository root: the BIOS, the disks and the sound assets are shared
# with the web version and embedded from there.
get_filename_component(PCSHADER_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_subdirectory(Host)

# ---- Kernel hook -----------------------------------------------------------
# The EDSL kernels live in Kernels/ (written on another branch). When that
# directory exists it is added, and if it defines a `pcshader-kernels` target
# the app links it and runs the GPU core (Host/Gpu/GpuCore.h) on the
# InterpreterKernels it provides (Host/Gpu/InterpreterKernels.h:
# PcShader::makeInterpreterKernels). Without it the app runs FakeCore, the CPU
# stand-in, so audio, pacing and input still run end to end.
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Kernels/CMakeLists.txt")
    add_subdirectory(Kernels)
endif ()

if (TARGET pcshader-kernels)
    set(PCSHADER_HAS_KERNELS ON)
else ()
    set(PCSHADER_HAS_KERNELS OFF)
endif ()
message(STATUS "pc-shader: EDSL kernels ${PCSHADER_HAS_KERNELS}")

# The spike (Spike/) is a headless runner for the kernels: build it on its own
# with `cmake -S native/Spike`, or here with -DPCSHADER_BUILD_SPIKE=ON (it
# reuses the kernels target this build already defined).
option(PCSHADER_BUILD_SPIKE "Add the EDSL spike (Spike/) to this build" OFF)

if (PCSHADER_BUILD_SPIKE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Spike/CMakeLists.txt")
    add_subdirectory(Spike)
endif ()

if (EACP_HAS_GPU)
    add_subdirectory(App)
endif ()

option(PCSHADER_BUILD_TESTS "Build the host unit tests" ON)

if (PCSHADER_BUILD_TESTS)
    enable_testing()
    add_subdirectory(Host/Tests)

    # The end-to-end suite (verify_gpu.mjs's checks) on the real GPU core.
    if (PCSHADER_HAS_KERNELS AND EACP_HAS_GPU)
        add_subdirectory(Tests/E2E)
    endif ()

    # The golden replays (test/replay_native.mjs): the BIOS run is short and
    # runs by default; the DOS one (402 packets) is labelled `long`.
    find_program(PCSHADER_NODE node)

    if (PCSHADER_NODE AND TARGET PcShader AND PCSHADER_HAS_KERNELS)
        foreach (scenario bios dos)
            add_test(NAME GoldenReplay.${scenario}
                     COMMAND "${PCSHADER_NODE}" "${PCSHADER_REPO_ROOT}/test/replay_native.mjs"
                             --app "$<TARGET_FILE:PcShader>" --scenario ${scenario})
        endforeach ()

        set_tests_properties(GoldenReplay.dos PROPERTIES LABELS long TIMEOUT 3600)
        set_tests_properties(GoldenReplay.bios PROPERTIES TIMEOUT 1800)
    endif ()
endif ()
