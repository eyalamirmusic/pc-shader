#!/bin/sh
# Regenerates native/Kernels/Generated from the WGSL in shaders/.
# Speaker and vga_render must translate fully; pc_cpu is translated with
# --keep-going (stubs for what fails); those are only compiled (PcCpuCompile).
# A kernel binding more than eacp's portable eight storage buffers (exit 3)
# fails the script even with --keep-going.
set -e
cd "$(dirname "$0")"
S=../../shaders
G=../../native/Kernels/Generated
mkdir -p "$G"
python3 -m wgsl2edsl --report --module SpeakerProbe --support "$G" --out "$G/SpeakerProbe.h" \
    "$S/speaker.wgsl" ../../native/Parity/wgsl/speaker_probe.wgsl
python3 -m wgsl2edsl --report --module VgaRender --out "$G/VgaRender.h" "$S/vga_render.wgsl"
python3 -m wgsl2edsl --report --keep-going --module PcCpu --out "$G/PcCpu.h" \
    "$S/pc_cpu.wgsl" "$S/speaker.wgsl" || [ $? -ne 3 ]
# fast_exec also as the web JIT's translated kernel: FastExecVariant<TRANSLATED,
# COMPACT>, with the JIT's blocks recorded by a subclass at TRANSLATED_BLOCKS.
python3 -m wgsl2edsl --report --keep-going --module FastExec --out "$G/FastExec.h" \
    --variant TRANSLATED --variant COMPACT --hook TRANSLATED_BLOCKS \
    "$S/fast_exec.wgsl" "$S/speaker.wgsl" || [ $? -ne 3 ]
python3 -m wgsl2edsl --report --keep-going --module UopCompile --out "$G/UopCompile.h" \
    "$S/uop_compile.wgsl" || [ $? -ne 3 ]
python3 -m wgsl2edsl --report --keep-going --intern-emit --module Translate --out "$G/Translate.h" \
    --literal-lengths ../../native/Host/TranslateLiterals.h \
    "$S/translate.wgsl" || [ $? -ne 3 ]
