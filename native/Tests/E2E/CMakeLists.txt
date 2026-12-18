# PcShaderE2E: test/verify_gpu.mjs's end-to-end checks, run natively on the GPU
# core (Harness.h, Main.cpp lists the scenarios and their pass criteria).
#
#   ctest --test-dir <build> -L e2e              every end-to-end test
#   ctest --test-dir <build> -L e2e -LE slow     the quick ones
#   ctest --test-dir <build> -LE "perf|slow"     host tests + functional e2e
#
# Labels: e2e on all; asm on the test/*.asm programs; perf on tests whose
# criteria are wall-clock speeds (they fail while the interpreter is slower
# than the web version's JIT); slow on tests that run minutes even on a fast
# box; mouse and speaker on those that need the guest mouse or PC speaker PCM.
#
# Each test is its own process and prepares the kernels again: about 1 s on
# Windows with the kernels' DXIL embedded (Kernels/CMakeLists.txt), about 10 s
# when they fall back to runtime DXC (150 s cold), milliseconds elsewhere.
#
# bin/*.bin are test/*.asm assembled with `nasm -f bin` (NASM 3.02), committed
# because nasm is only on some boxes. Where nasm is found, e2e.asm-up-to-date
# checks they still match the sources.

add_executable(PcShaderE2E Main.cpp Harness.h Harness.cpp)
target_link_libraries(PcShaderE2E PRIVATE pcshader-host pcshader-host-gpu pcshader-kernels eacp-gpu)
target_compile_definitions(PcShaderE2E PRIVATE
        PCSHADER_REPO_ROOT="${PCSHADER_REPO_ROOT}"
        PCSHADER_E2E_BIN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/bin")

if (WIN32 AND TARGET eacp-gpu-dxc)
    target_link_libraries(PcShaderE2E PRIVATE eacp-gpu-dxc)
    target_compile_definitions(PcShaderE2E PRIVATE PCSHADER_E2E_DXC=1)
    set(PCSHADER_E2E_ARGS --dxc)
else ()
    target_compile_definitions(PcShaderE2E PRIVATE PCSHADER_E2E_DXC=0)
    set(PCSHADER_E2E_ARGS)
endif ()

set_default_target_setting(PcShaderE2E)

function(pcshader_e2e name timeout labels)
    add_test(NAME e2e.${name} COMMAND PcShaderE2E ${ARGN} ${PCSHADER_E2E_ARGS})
    set_tests_properties(e2e.${name} PROPERTIES
            LABELS "e2e;${labels}"
            TIMEOUT ${timeout}
            RUN_SERIAL TRUE)
endfunction()

pcshader_e2e(boot 1200 "" boot)
pcshader_e2e(cputest 1800 "" cputest)
pcshader_e2e(pcm 1800 "speaker" pcm)
pcshader_e2e(breakout 1800 "mouse" breakout)
pcshader_e2e(startup 300 "perf" startup)
pcshader_e2e(wolf 1500 "perf;slow" wolf)

foreach (program ems latch loops pairs tight)
    pcshader_e2e(asm.${program} 300 "asm" asm ${program})
endforeach ()

find_program(PCSHADER_NASM nasm)

if (PCSHADER_NASM)
    add_test(NAME e2e.asm-up-to-date
            COMMAND ${CMAKE_COMMAND}
                -DNASM=${PCSHADER_NASM}
                -DSOURCES=${PCSHADER_REPO_ROOT}/test
                -DBINS=${CMAKE_CURRENT_SOURCE_DIR}/bin
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/asm
                -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckAsm.cmake)
    set_tests_properties(e2e.asm-up-to-date PROPERTIES LABELS "e2e;asm")
endif ()
