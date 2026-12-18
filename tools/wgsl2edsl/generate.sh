#!/bin/sh
# Regenerates native/Kernels/Generated from the WGSL in shaders/.
# Speaker and vga_render must translate fully; pc_cpu is translated with
# --keep-going (stubs for what fails); those are only compiled (PcCpuCompile).
set -e
cd "$(dirname "$0")"
S=../../shaders
G=../../native/Kernels/Generated
mkdir -p "$G"
python3 -m wgsl2edsl --report --module SpeakerProbe --support "$G" --out "$G/SpeakerProbe.h" \
    "$S/speaker.wgsl" ../../native/Parity/wgsl/speaker_probe.wgsl
python3 -m wgsl2edsl --report --module VgaRender --out "$G/VgaRender.h" "$S/vga_render.wgsl"
python3 -m wgsl2edsl --report --keep-going --module PcCpu --out "$G/PcCpu.h" \
    "$S/pc_cpu.wgsl" "$S/speaker.wgsl" || true
python3 -m wgsl2edsl --report --keep-going --module FastExec --out "$G/FastExec.h" \
    "$S/fast_exec.wgsl" "$S/speaker.wgsl" || true
python3 -m wgsl2edsl --report --keep-going --module UopCompile --out "$G/UopCompile.h" \
    "$S/uop_compile.wgsl" || true
python3 -m wgsl2edsl --report --keep-going --intern-emit --module Translate --out "$G/Translate.h" \
    "$S/translate.wgsl" || true
