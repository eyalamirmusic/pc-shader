# PcShader, the app (PcApp.h).

# On the web (Emscripten) the app is an eacp THREADS executable, so
# MakeASound's device callback runs on an AudioWorklet thread; the page must
# then be cross-origin isolated (Web/Web.cmake, scripts/build-web.sh).
# Elsewhere THREADS is ignored.
set(PCSHADER_WEB_APP_OPTIONS "")

if (EMSCRIPTEN)
    set(PCSHADER_WEB_APP_OPTIONS THREADS)
endif ()

eacp_add_app(PcShader ${PCSHADER_WEB_APP_OPTIONS}
        Main.cpp
        Headless.h Headless.cpp
        PcApp.h PcApp.cpp
        PcView.h PcView.cpp
        AudioOutput.h AudioOutput.cpp
        Assets.h Assets.cpp
        ScreenShader.h
        CrtModel.h CrtModel.cpp
        CrtShaders.h
        CrtScene.h CrtScene.cpp
        BUNDLE_ID com.eyalamir.pcshader
        DISPLAY_NAME "pc-shader"
        DESCRIPTION "An IBM PC/XT with VGA, emulated on the GPU.")

target_link_libraries(PcShader PRIVATE
        pcshader-host
        pcshader-host-gpu
        eacp-gpu
        eacp-gpu-dxc
        MakeASound)

if (PCSHADER_HAS_KERNELS)
    target_link_libraries(PcShader PRIVATE pcshader-kernels)
    target_sources(PcShader PRIVATE
            KernelLoader.h KernelLoader.cpp
            DxcForJit.h DxcForJit.cpp
            Replay.h Replay.cpp)
    target_compile_definitions(PcShader PRIVATE PCSHADER_HAS_KERNELS=1)
else ()
    target_compile_definitions(PcShader PRIVATE PCSHADER_HAS_KERNELS=0)
endif ()

# The web version's files, embedded as they are (ResEmbed keys by basename).
res_embed_add(PcShader
        FILES
            "${PCSHADER_REPO_ROOT}/bios/bios.bin"
            "${PCSHADER_REPO_ROOT}/disks/freedos.img"
            "${PCSHADER_REPO_ROOT}/disks/hdd.img"
            "${PCSHADER_REPO_ROOT}/degauss.bin"
            "${PCSHADER_REPO_ROOT}/buttons.bin"
            # The monitor scene's baked textures (tools/bake-crt).
            "${CMAKE_CURRENT_SOURCE_DIR}/CrtAssets/crt-panel.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/CrtAssets/crt-hint-capture.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/CrtAssets/crt-hint-captured.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/CrtAssets/crt-room.jpg"
            "${CMAKE_CURRENT_SOURCE_DIR}/CrtAssets/crt-reflection.png"
        NAMESPACE PcAssets
        CATEGORY PcShader)

set_target_properties(PcShader PROPERTIES MACOSX_BUNDLE TRUE)

if (EMSCRIPTEN)
    include(Web/Web.cmake)
endif ()

eacp_set_gui_subsystem(PcShader)
set_default_target_setting(PcShader)
