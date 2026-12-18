# MakeASound: the audio device (48 kHz output for the PC speaker and the
# monitor's sound effects). Device I/O only, as QuakeEACP uses it.
#
# Fetched after eacp (find_package(eacp) in the root CMakeLists.txt): CPM keys
# packages by name, so MakeASound's own find_package(eacp) reuses the pinned
# copy rather than fetching a second one.
#
# Pinned to develop at 609d466c (#170, the Web's AudioWorklet backend), the
# commit QuakeEACP builds against. -DPCSHADER_MAKEASOUND_GIT_TAG=<...> or
# -DCPM_MakeASound_SOURCE=<path> to change it.

include(CPM)

set(PCSHADER_MAKEASOUND_GIT_TAG "609d466c54f588ab385174f320b9b1ac2a974221" CACHE STRING
    "The MakeASound branch, tag or commit to build against")

CPMAddPackage(
        NAME MakeASound
        GITHUB_REPOSITORY eyalamirmusic/MakeASound
        GIT_TAG ${PCSHADER_MAKEASOUND_GIT_TAG}
        EXCLUDE_FROM_ALL YES
        OPTIONS
        "MAKEASOUND_BUILD_DEVICES ON"
        "MAKEASOUND_BUILD_MSAMPLER OFF"
        "MAKEASOUND_BUILD_OGG_VORBIS OFF"
        "MAKEASOUND_BUILD_ALL OFF"
        "MAKEASOUND_BUILD_APPS OFF"
        "MAKEASOUND_BUILD_TESTS OFF"
        "MAKEASOUND_BUILD_EXAMPLES OFF"
        "MAKEASOUND_BUILD_PLUGIN OFF"
        "MAKEASOUND_BUILD_HOSTING OFF"
        "MAKEASOUND_BUILD_VALIDATOR OFF"
        "MAKEASOUND_BUILD_STRESSOR OFF"
        "MAKEASOUND_MIDI_BACKEND Null")

if (NOT TARGET MakeASound)
    message(FATAL_ERROR "MakeASound was added but defines no MakeASound target")
endif ()
