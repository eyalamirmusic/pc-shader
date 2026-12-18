#!/usr/bin/env python3
"""Deterministic parity inputs, written to native/Parity/data/.

speaker_in.bin   4096 cases of speaker_step's seven u32 arguments.
vga_<name>.state.bin / .vram.bin   a PcState (vga_render.wgsl's layout) and
                 256 KB of VGA memory for each display mode in scenarios.json.

The browser reference (reference/capture.mjs) and the native harness read
the same files, so both run the shaders on identical bytes.
"""

import json
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "wgsl2edsl"))

from wgsl2edsl.translate import Translator  # noqa: E402
from wgsl2edsl.types import align_size_words, struct_offsets  # noqa: E402

DATA = os.path.join(HERE, "data")
SPEAKER_CASES = 4096


def speaker_cases():
    rng = random.Random(0x5EA4E8)
    words = []
    interesting = [0, 1, 2, 3, 4, 5, 7, 8, 31, 32, 33, 63, 64, 65, 100, 1193, 0x8000, 0xFFFF, 0x10000]
    for i in range(SPEAKER_CASES):
        pick = lambda: rng.choice(interesting) if rng.random() < 0.4 else rng.randrange(0, 0x10001)
        ticks = rng.choice([1, 2, 3, 24, 25, 37, 64, 1000]) if rng.random() < 0.5 else rng.randrange(1, 200)
        control = i & 3 if i < 64 else rng.randrange(0, 4)
        mode = rng.choice([0, 1, 2, 3, 3, 3, 2, 4, 5, 6, 7])
        reload = pick()
        count = pick()
        if rng.random() < 0.3:
            count = max(0, ticks + rng.randrange(-3, 4))
        period = pick()
        level = rng.randrange(0, 2)
        words += [ticks, control, mode, reload, count, period, level]
    return struct.pack(f"<{len(words)}I", *words)


def pcstate_layout():
    path = os.path.join(ROOT, "shaders", "vga_render.wgsl")
    t = Translator([(path, open(path).read())], "vga_render")
    t.collect()
    st = t.struct_types["PcState"]
    fields = {name: (off, ty) for name, ty, off in struct_offsets(st)}
    return fields, align_size_words(st)[1]


EGA_PALETTE = [0, 1, 2, 3, 4, 5, 0x14, 7, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F]


def dac_table(rng):
    table = []
    for i in range(256):
        if i < 64:
            r = ((i >> 2) & 1) * 0x2A + ((i >> 5) & 1) * 0x15
            g = ((i >> 1) & 1) * 0x2A + ((i >> 4) & 1) * 0x15
            b = (i & 1) * 0x2A + ((i >> 3) & 1) * 0x15
        else:
            r, g, b = rng.randrange(64), rng.randrange(64), rng.randrange(64)
        table.append((r << 16) | (g << 8) | b)
    return table


class State:
    def __init__(self, fields, words):
        self.fields = fields
        self.w = [0] * words

    def set(self, name, value, index=0):
        off, ty = self.fields[name]
        stride = 1
        self.w[off + index * stride] = value & 0xFFFFFFFF

    def bytes(self):
        return struct.pack(f"<{len(self.w)}I", *self.w)


def base_state(fields, words, rng):
    s = State(fields, words)
    for i, v in enumerate(EGA_PALETTE):
        s.set("vga_ac", v, i)
    s.set("vga_ac", 0x0F, 0x12)
    s.set("vga_ac", 0x00, 0x13)
    s.set("vga_ac", 0x00, 0x14)
    s.set("vga_dac_mask", 0xFF)
    for i, v in enumerate(dac_table(rng)):
        s.set("vga_dac", v, i)
    s.set("mouse_shown", -1)
    s.set("mouse_max_x", 639)
    s.set("mouse_max_y", 199)
    s.set("vga_cr", 0xFF, 0x18)
    s.set("vga_cr", 0x10 | 0x02, 0x07)
    return s


def vram(rng, kind):
    words = []
    for i in range(65536):
        if kind == "text":
            ch = rng.randrange(256)
            attr = rng.randrange(256)
            font = rng.randrange(256)
            words.append(ch | (attr << 8) | (font << 16) | (rng.randrange(256) << 24))
        else:
            words.append(rng.getrandbits(32))
    return struct.pack("<65536I", *words)


def scenarios(fields, words):
    out = []

    def text(name, w, h, crt, blink_frame, mouse, cursor):
        rng = random.Random(name)
        s = base_state(fields, words, rng)
        s.set("vga_ac", 0x0C, 0x10)       # text, blink enabled
        s.set("vga_gc", 0x10, 5)
        s.set("vga_gc", 0x0E, 6)
        s.set("vga_cr", 79, 0x01)
        s.set("vga_cr", 0x4F, 0x09)       # 16-line cells, line compare bit 9
        s.set("vga_cr", 0x8F, 0x12)
        s.set("vga_cr", 0x1F, 0x07)       # v_end 400
        s.set("vga_cr", 40, 0x13)
        s.set("vga_cr", 0x0D if cursor else 0x2D, 0x0A)
        s.set("vga_cr", 0x0E, 0x0B)
        s.set("vga_cr", 0x01, 0x0C)
        s.set("vga_cr", 0x23, 0x0D)
        s.set("vga_cr", 0x01, 0x0E)
        s.set("vga_cr", 0x47, 0x0F)
        s.set("vga_sr", 0x04 if name.endswith("fonts") else 0, 3)
        s.set("vga_frame_counter", blink_frame)
        if mouse:
            s.set("mouse_shown", 0)
            s.set("mouse_x", 312)
            s.set("mouse_y", 97)
        out.append((name, w, h, crt, s, vram(rng, "text")))

    def gfx(name, w, h, crt, setup, mouse=None):
        rng = random.Random(name)
        s = base_state(fields, words, rng)
        setup(s)
        if mouse:
            s.set("mouse_shown", 0)
            s.set("mouse_x", mouse[0])
            s.set("mouse_y", mouse[1])
            s.set("mouse_max_x", mouse[2])
            s.set("mouse_max_y", mouse[3])
        out.append((name, w, h, crt, s, vram(rng, "gfx")))

    def mode13(s):
        s.set("vga_ac", 0x41, 0x10)
        s.set("vga_cr", 79, 0x01)
        s.set("vga_cr", 0x41, 0x09)
        s.set("vga_cr", 0x8F, 0x12)
        s.set("vga_cr", 0x1F, 0x07)
        s.set("vga_cr", 40, 0x13)
        s.set("vga_cr", 0x40, 0x14)
        s.set("vga_ac", 0x02, 0x13)

    def modex_split(s):
        mode13(s)
        s.set("vga_cr", 0x00, 0x14)       # unchained
        s.set("vga_cr", 0x7F, 0x18)       # line compare at 127
        s.set("vga_cr", 0x0F, 0x07)
        s.set("vga_cr", 0x01, 0x09)
        s.set("vga_cr", 0x12, 0x0C)

    def cga4(s):
        s.set("vga_ac", 0x01, 0x10)
        s.set("vga_gc", 0x30, 5)
        s.set("vga_cga_color", 0x30 | 0x01)

    def cga4_pal0(s):
        cga4(s)
        s.set("vga_cga_color", 0x04)

    def cga2(s):
        s.set("vga_ac", 0x01, 0x10)
        s.set("vga_gc", 0x00, 5)
        s.set("vga_gc", 0x0D, 6)
        s.set("vga_cga_color", 0x0B)

    def mode12(s):
        s.set("vga_ac", 0x01, 0x10)
        s.set("vga_gc", 0x00, 5)
        s.set("vga_gc", 0x05, 6)
        s.set("vga_cr", 79, 0x01)
        s.set("vga_cr", 0x40, 0x09)
        s.set("vga_cr", 0xDF, 0x12)
        s.set("vga_cr", 0x3E, 0x07)       # v_end 480
        s.set("vga_cr", 40, 0x13)
        s.set("vga_ac", 0x03, 0x13)

    def mode0d(s):
        s.set("vga_ac", 0x01, 0x10)
        s.set("vga_gc", 0x00, 5)
        s.set("vga_gc", 0x05, 6)
        s.set("vga_cr", 39, 0x01)
        s.set("vga_cr", 0xC0, 0x09)       # double scan
        s.set("vga_cr", 0x8F, 0x12)
        s.set("vga_cr", 0x1F, 0x07)
        s.set("vga_cr", 20, 0x13)
        s.set("vga_ac", 0x08, 0x14)       # colour select bits 2..3
        s.set("vga_ac", 0x81, 0x10)       # graphics, P5/P4 from colour select

    text("text80", 640, 400, 0, 0, False, True)
    text("text80_blink_mouse", 640, 400, 0, 32 | 0, True, True)
    # Canvas sizes are whole multiples of the source mode: at 720 or 800x600 some
    # pixel centres land exactly on a source texel edge, and which side
    # u32(uv * size) picks then depends on the GPU's varying interpolation.
    text("text80_fonts", 1280, 800, 0, 16, False, False)
    text("text80_crt", 1280, 800, 1, 0, False, True)
    text("text80_tube", 640, 400, 2, 0, True, True)
    gfx("mode13", 640, 400, 0, mode13, (150, 90, 639, 199))
    gfx("modex_split", 640, 400, 0, modex_split)
    gfx("cga4", 640, 400, 0, cga4)
    gfx("cga4_pal0", 640, 400, 0, cga4_pal0)
    gfx("cga2", 640, 400, 0, cga2)
    gfx("mode12", 640, 480, 0, mode12, (400, 300, 639, 479))
    gfx("mode0d", 640, 400, 0, mode0d, (80, 50, 639, 199))
    return out


def main():
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "speaker_in.bin"), "wb") as f:
        f.write(speaker_cases())
    fields, words = pcstate_layout()
    listing = []
    for name, w, h, crt, state, mem in scenarios(fields, words):
        with open(os.path.join(DATA, f"vga_{name}.state.bin"), "wb") as f:
            f.write(state.bytes())
        with open(os.path.join(DATA, f"vga_{name}.vram.bin"), "wb") as f:
            f.write(mem)
        listing.append({"name": name, "width": w, "height": h, "crt_effect": crt})
    with open(os.path.join(DATA, "scenarios.json"), "w") as f:
        json.dump({"pcstate_words": words, "speaker_cases": SPEAKER_CASES, "vga": listing}, f, indent=1)
    with open(os.path.join(DATA, "scenarios.txt"), "w") as f:
        for s in listing:
            f.write(f"{s['name']} {s['width']} {s['height']} {s['crt_effect']}\n")
    print(f"wrote {len(listing)} VGA scenarios and {SPEAKER_CASES} speaker cases to {DATA}")


if __name__ == "__main__":
    main()
