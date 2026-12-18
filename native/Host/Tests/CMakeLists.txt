# Unit tests for the host logic: NanoTest, as eacp's own suites
# (eacp Docs/Consuming.md, "Tests"). `ctest --test-dir <build>` runs them.
find_package(NanoTest REQUIRED)

set(NANO_TEST_GROUP_BY PREFIX)

nano_add_executable(PcShaderHostTests
        SOURCES
            LayoutTests.cpp
            KeyMapTests.cpp
            InputStateTests.cpp
            PacerTests.cpp
            TranslatorTests.cpp
            JitProgramTests.cpp
            PcmRingTests.cpp
            DiskImageTests.cpp
            SoundEffectTests.cpp
            FakeCoreTests.cpp
            MachineTests.cpp
        TARGETS pcshader-host)
