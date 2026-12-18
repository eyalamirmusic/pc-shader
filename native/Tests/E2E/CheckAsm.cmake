# cmake -DNASM= -DSOURCES= -DBINS= -DWORK= -P CheckAsm.cmake: assembles every
# SOURCES/*.asm and fails unless it matches the committed BINS/*.bin.
file(MAKE_DIRECTORY "${WORK}")
file(GLOB sources "${SOURCES}/*.asm")
set(stale "")

foreach (source ${sources})
    get_filename_component(name "${source}" NAME_WE)
    execute_process(COMMAND "${NASM}" -f bin "${source}" -o "${WORK}/${name}.bin" RESULT_VARIABLE result)

    if (NOT result EQUAL 0)
        message(FATAL_ERROR "nasm failed on ${source}")
    endif ()

    execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files "${WORK}/${name}.bin" "${BINS}/${name}.bin"
            RESULT_VARIABLE differs)

    if (NOT differs EQUAL 0)
        list(APPEND stale ${name})
    endif ()
endforeach ()

if (stale)
    message(FATAL_ERROR "Rebuild native/Tests/E2E/bin from test/*.asm: ${stale}")
endif ()
