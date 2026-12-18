# PcShader in the browser (Emscripten): link options and the site. Included
# from App/CMakeLists.txt under EMSCRIPTEN only, after eacp_add_app made the
# target a THREADS eacp_web_executable (eacp's Docs/Web.md).
#
# The app runs on the page's thread, its frames stepped from the GPUView's
# requestAnimationFrame; the GPU core's packets are read back asynchronously
# (Host/Gpu/WebReadback.h), since a WebGPU map cannot be waited for there. Being a
# THREADS executable, MakeASound plays from an AudioWorklet (its
# Lib/Devices.cmake reads the target's EACP_WEB_THREADS) and the page needs
#   Cross-Origin-Opener-Policy: same-origin
#   Cross-Origin-Embedder-Policy: require-corp
# which scripts/serve-web.mjs sends.

# After eacp's options, so these win (its stack is 1 MB): building the EDSL
# kernels recurses deeply, and the embedded disks (18 MB) and the GPU core's
# host buffers want room from the start.
target_link_options(PcShader PRIVATE
        -sSTACK_SIZE=8MB
        -sINITIAL_MEMORY=256MB
        -sMAXIMUM_MEMORY=2GB)

# The test hook (DebugHook.h): window.__pcDebug for test/verify_gpu.mjs
# --edsl, installed only on index.html?debug.
if (PCSHADER_HAS_KERNELS)
    target_sources(PcShader PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/DebugHook.h"
            "${CMAKE_CURRENT_LIST_DIR}/DebugHook.cpp")
    target_compile_definitions(PcShader PRIVATE PCSHADER_WEB_DEBUG_HOOK=1)
    target_link_options(PcShader PRIVATE
            "SHELL:--post-js \"${CMAKE_CURRENT_LIST_DIR}/DebugHook.js\"")
    set_property(TARGET PcShader APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/DebugHook.js")
endif ()

# The site: <build>/site holds what a static server serves - the page
# (Web/index.html), PcShader.js, PcShader.wasm.
set(PCSHADER_WEB_SITE_DIR "${CMAKE_BINARY_DIR}/site" CACHE INTERNAL "")

add_custom_command(TARGET PcShader POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${PCSHADER_WEB_SITE_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_LIST_DIR}/index.html"
            "$<TARGET_FILE:PcShader>"
            "$<TARGET_FILE_DIR:PcShader>/$<TARGET_FILE_BASE_NAME:PcShader>.wasm"
            "${PCSHADER_WEB_SITE_DIR}"
        COMMENT "Laying out the web site in ${PCSHADER_WEB_SITE_DIR}"
        VERBATIM)

set_property(TARGET PcShader APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/index.html")
