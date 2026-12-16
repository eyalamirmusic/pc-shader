# PC Shader

An IBM PC emulator that runs entirely in WebGPU shaders. The GPU executes x86 instructions, draws VGA pixels, reads disks and synthesizes the PC speaker. It also [compiles hot loops into WGSL](shaders/translate.wgsl).

**[Play in your browser](https://schani.github.io/pc-shader/monitor.html)** · **[Read PC-Shader Magazine](https://schani.github.io/pc-shader/magazine/)**

[![Wolfenstein 3D running on PC Shader’s curved CRT](docs/screenshot.png)](https://schani.github.io/pc-shader/monitor.html)

## Run it

You need Node.js and a browser with WebGPU enabled.

```sh
git clone https://github.com/schani/pc-shader.git
cd pc-shader
node serve.mjs
```

Open [the CRT](http://127.0.0.1:8085/monitor.html) or [Studio](http://127.0.0.1:8085/studio.html). At the FreeDOS prompt, type `WOLF`, `KEEN`, `BREAKOUT`, `PAINT` or `PIANO` and press Enter.

- Click the glass for sound and mouse capture. Press Esc to release the mouse.
- Press **Full** on the bezel to fill the window with the CRT.
- Press **Degauss** to hear the coil buzz and watch the picture wobble.
- Drop a disk image onto the screen to boot your own software.

The disk includes the shareware editions of Wolfenstein 3D and Commander Keen 4: Secret of the Oracle.

[Architecture, disk images and GPU tests](docs/technical.md)
