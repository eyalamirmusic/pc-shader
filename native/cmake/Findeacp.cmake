# eacp: window, app loop, input, GPU (and the shader EDSL), threads, files.
#
# Pinned to develop at 17d1b8b9 (#528): shared state in EDSL functions,
# storageBarrier and workgroupUniformLoad. It also carries #526 (switchOn over a
# case list built at run time, for JIT kernels) and #525 (DXC downloaded in the
# background on Windows). See plan.md, "Phase 0".
#
# -DPCSHADER_EACP_GIT_TAG=<branch|tag|commit> fetches something else, and
# -DCPM_eacp_SOURCE=$HOME/Code/eacp builds a local checkout instead.

include(CPM)

set(PCSHADER_EACP_GIT_TAG "17d1b8b9d9a5265822aba962dda694f40fd76344" CACHE STRING
    "The eacp branch, tag or commit to build against")

CPMAddPackage(
        NAME eacp
        GITHUB_REPOSITORY eyalamirmusic/eacp
        GIT_TAG ${PCSHADER_EACP_GIT_TAG}
        # Only the eacp targets this project links are built.
        EXCLUDE_FROM_ALL YES
        OPTIONS
            "EACP_BUILD_WEBVIEW OFF")

if (NOT TARGET eacp-gpu)
    message(FATAL_ERROR "eacp was added but defines no eacp-gpu target")
endif ()
