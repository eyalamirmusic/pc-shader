# Standalone build of the EDSL spike: the kernels library and a headless
# runner. eacp comes through CPM, as in QuakeEACP and Mario-EACP; build a
# local checkout instead with -DCPM_eacp_SOURCE=$HOME/Code/eacp.
cmake_minimum_required(VERSION 3.31)
project(PcShaderSpike VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if (APPLE)
    enable_language(OBJCXX)
    set(CMAKE_XCODE_ATTRIBUTE_CLANG_LINK_OBJC_RUNTIME NO)
endif ()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMake")
include(CPM)

# develop at #528: functions that use shared memory and module variables,
# storageBarrier, workgroupUniformLoad and runtime switch case lists.
set(EACP_GIT_TAG "17d1b8b9d9a5265822aba962dda694f40fd76344"
    CACHE STRING "The eacp branch, tag or commit to build against")

CPMAddPackage(
        NAME eacp
        GITHUB_REPOSITORY eyalamirmusic/eacp
        GIT_TAG ${EACP_GIT_TAG}
        EXCLUDE_FROM_ALL YES
        OPTIONS
            "EACP_BUILD_WEBVIEW OFF")

if (PROJECT_IS_TOP_LEVEL)
    eacp_default_setup()
endif ()

# Inside the native build (native/CMakeLists.txt) the kernels are already there.
if (NOT TARGET pcshader-kernels)
    add_subdirectory(../Kernels Kernels)
endif ()

add_executable(pc-spike Main.cpp)
target_link_libraries(pc-spike PRIVATE pcshader-kernels)
# --generated runs the wgsl2edsl translation of pc_cpu.wgsl.
target_include_directories(pc-spike PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../Kernels/Generated")
if (WIN32)
    target_link_libraries(pc-spike PRIVATE eacp-gpu-dxc) # --dxc
endif ()
target_compile_definitions(pc-spike PRIVATE
        PC_SHADER_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../..")
set_default_target_setting(pc-spike)
