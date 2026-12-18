include(CPM)

# Pinned to the same eacp commit as native/cmake/Findeacp.cmake (develop at
# 17d1b8b9, #528). -DPCSHADER_EACP_GIT_TAG=<ref> fetches something else, and
# -DCPM_eacp_SOURCE=$HOME/Code/eacp builds a local checkout instead.
set(PCSHADER_EACP_GIT_TAG "17d1b8b9d9a5265822aba962dda694f40fd76344" CACHE STRING
    "The eacp branch, tag or commit to build against")

CPMAddPackage(
        NAME eacp
        GITHUB_REPOSITORY eyalamirmusic/eacp
        GIT_TAG ${PCSHADER_EACP_GIT_TAG}
        EXCLUDE_FROM_ALL YES
        OPTIONS
            "EACP_BUILD_WEBVIEW OFF")
