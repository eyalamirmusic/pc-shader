include(CPM)

# -DCPM_eacp_SOURCE=$HOME/Code/eacp builds a local checkout instead.
CPMAddPackage(
        NAME eacp
        GITHUB_REPOSITORY eyalamirmusic/eacp
        GIT_TAG develop
        EXCLUDE_FROM_ALL YES
        OPTIONS
            "EACP_BUILD_WEBVIEW OFF")
