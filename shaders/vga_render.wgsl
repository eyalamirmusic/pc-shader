// ============================================================================
// IBM PC VGA / EGA / CGA / MDA CRT Rasterizer — GPU Fragment Shader (WGSL)
// ============================================================================
// Renders directly from 256 KB 4-plane VGA VRAM + live VGA hardware registers.
// Zero CPU framebuffer conversion!
// ============================================================================

struct PcState {
    regs: array<u32, 8>,
    sregs: array<u32, 4>,
    ip: u32,
    flags: u32,
    halted: u32,
    inhibit_irq: u32,
    cycles_lo: u32,
    cycles_hi: u32,
    inst_count_lo: u32,
    inst_count_hi: u32,

    pic_irr: u32,
    pic_isr: u32,
    pic_imr: u32,
    pic_icw_step: u32,
    pic_icw4_needed: u32,
    pic_vec_base: u32,
    pic_read_isr: u32,
    pic2_imr: u32,
    pic2_vec_base: u32,
    pic2_icw_step: u32,

    pit_reload: array<u32, 3>,
    pit_count: array<u32, 3>,
    pit_latch: array<u32, 3>,
    pit_latched: array<u32, 3>,
    pit_mode: array<u32, 3>,
    pit_access: array<u32, 3>,
    pit_r_hi: array<u32, 3>,
    pit_w_hi: array<u32, 3>,
    pit_out: array<u32, 3>,
    pit_acc: u32,
    pit2_period: u32,

    port60: u32,
    port61: u32,
    port64_status: u32,
    kbd_cmd: u32,
    kbd_fifo: array<u32, 64>,
    kbd_head: u32,
    kbd_tail: u32,
    kbd_irq_pending: u32,
    kbd_delay: u32,

    spk_lp: f32,
    spk_hp_x: f32,
    spk_hp_y: f32,
    spk_last_level: f32,

    uart_rbr: u32,
    uart_ier: u32,
    uart_iir: u32,
    uart_lcr: u32,
    uart_mcr: u32,
    uart_lsr: u32,
    uart_msr: u32,
    uart_scr: u32,
    uart_dll: u32,
    uart_dlm: u32,
    uart_rx_fifo: array<u32, 64>,
    uart_rx_head: u32,
    uart_rx_tail: u32,
    uart_prev_rts: u32,

    mouse_x: i32,
    mouse_y: i32,
    mouse_min_x: i32,
    mouse_max_x: i32,
    mouse_min_y: i32,
    mouse_max_y: i32,
    mouse_buttons: u32,
    mouse_prev_buttons: u32,
    mouse_mickey_x: i32,
    mouse_mickey_y: i32,
    mouse_press_cnt: array<u32, 3>,
    mouse_press_x: array<i32, 3>,
    mouse_press_y: array<i32, 3>,
    mouse_rel_cnt: array<u32, 3>,
    mouse_rel_x: array<i32, 3>,
    mouse_rel_y: array<i32, 3>,
    mouse_shown: i32,
    mouse_event_mask: u32,

    disk_drive: u32,
    disk_lba_lo: u32,
    disk_lba_hi: u32,
    disk_count: u32,
    disk_dma_seg: u32,
    disk_dma_off: u32,
    disk_status: u32,
    disk_res_a: u32,
    disk_res_b: u32,
    disk_res_c: u32,
    disk_res_d: u32,
    floppy_sectors: u32,
    floppy_spt: u32,
    floppy_heads: u32,
    floppy_cyls: u32,
    hdd_sectors: u32,
    hdd_spt: u32,
    hdd_heads: u32,
    hdd_cyls: u32,
    boot_drive: u32,

    cmos_idx: u32,
    rtc_ymd: u32,
    rtc_hms: u32,
    rtc_dow: u32,

    vga_misc_out: u32,
    vga_seq_idx: u32,
    vga_sr: array<u32, 8>,
    vga_gc_idx: u32,
    vga_gc: array<u32, 16>,
    vga_crtc_idx: u32,
    vga_cr: array<u32, 32>,
    vga_ac_idx: u32,
    vga_ac_ff: u32,
    vga_ac: array<u32, 32>,
    vga_dac_mask: u32,
    vga_dac_r_idx: u32,
    vga_dac_r_sub: u32,
    vga_dac_w_idx: u32,
    vga_dac_w_sub: u32,
    vga_dac_state: u32,
    vga_dac: array<u32, 256>,
    vga_latch: u32,
    vga_cga_mode: u32,
    vga_cga_color: u32,
    vga_status1: u32,
    vga_frame_counter: u32,
    vga_scanline_phase: u32,
    vga_port_debug: u32,

    dbg_head: u32,
    dbg_buf: array<u32, 256>,
}

struct RenderUniform {
    canvas_w: f32,
    canvas_h: f32,
    crt_effect: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> st: PcState;
@group(0) @binding(1) var<storage, read> vga_vram: array<u32>;
@group(0) @binding(2) var<uniform> view: RenderUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VsOut;
    let xy = p[vid];
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = vec2<f32>((xy.x + 1.0) * 0.5, (1.0 - xy.y) * 0.5);
    return out;
}

fn dac_rgb(idx_in: u32) -> vec3<f32> {
    let idx = (idx_in & st.vga_dac_mask) & 0xFFu;
    let c = st.vga_dac[idx];
    return vec3<f32>(
        f32((c >> 16u) & 0x3Fu) / 63.0,
        f32((c >> 8u) & 0x3Fu) / 63.0,
        f32(c & 0x3Fu) / 63.0
    );
}

fn attr_rgb(idx4: u32) -> vec3<f32> {
    var pal = st.vga_ac[idx4 & 0x0Fu] & 0x3Fu;
    let csel = st.vga_ac[0x14];
    if ((st.vga_ac[0x10] & 0x80u) != 0u) {
        pal = (pal & 0x0Fu) | ((csel & 0x03u) << 4u);
    }
    let dac_idx = pal | ((csel & 0x0Cu) << 4u);
    return dac_rgb(dac_idx);
}

fn cga_std_rgb(idx4: u32) -> vec3<f32> {
    // Authentic IBM 5153 CGA 16-color RGBI palette (including authentic dark yellow -> brown!)
    let i = idx4 & 0x0Fu;
    if (i == 6u) { return vec3<f32>(0.667, 0.333, 0.0); }
    let hi = select(0.0, 0.333, (i & 8u) != 0u);
    let r = select(0.0, 0.667, (i & 4u) != 0u) + hi;
    let g = select(0.0, 0.667, (i & 2u) != 0u) + hi;
    let b = select(0.0, 0.667, (i & 1u) != 0u) + hi;
    return vec3<f32>(r, g, b);
}

// 11x14 DOS Arrow Mouse Cursor bitmap (2 bits per pixel: 0=transparent, 1=black border, 2=white fill)
fn sample_arrow_cursor(dx: i32, dy: i32) -> u32 {
    if (dx < 0 || dx >= 11 || dy < 0 || dy >= 14) { return 0u; }
    var mask_b = array<u32, 14>(
        0x400u, 0x600u, 0x700u, 0x780u, 0x7C0u, 0x7E0u, 0x7F0u,
        0x7F8u, 0x7FCu, 0x7C0u, 0x6C0u, 0x460u, 0x060u, 0x030u
    );
    var mask_w = array<u32, 14>(
        0x000u, 0x200u, 0x300u, 0x380u, 0x3C0u, 0x3E0u, 0x3F0u,
        0x3F8u, 0x3C0u, 0x300u, 0x240u, 0x020u, 0x020u, 0x000u
    );
    let bit = 1u << u32(10 - dx);
    if ((mask_w[dy] & bit) != 0u) { return 2u; }
    if ((mask_b[dy] & bit) != 0u) { return 1u; }
    return 0u;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var uv = in.uv;
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let is_gfx = (st.vga_ac[0x10] & 0x01u) != 0u;
    let is_256 = (st.vga_ac[0x10] & 0x40u) != 0u;
    let is_cga4 = (st.vga_gc[5] & 0x20u) != 0u;
    let map_sel = (st.vga_gc[6] >> 2u) & 3u;
    let start_addr = ((st.vga_cr[0x0C] & 0xFFu) << 8u) | (st.vga_cr[0x0D] & 0xFFu);
    let v_end = (st.vga_cr[0x12]
        | ((st.vga_cr[0x07] & 0x02u) << 7u)
        | ((st.vga_cr[0x07] & 0x40u) << 3u)) + 1u;
    // Pack one sample per scanline for the curved tube. The spare alpha
    // channel carries the active height in pairs of rows to the beam shader.
    let rows = (clamp(v_end, 200u, 480u) + 1u) & ~1u;
    if (view.crt_effect == 2u) {
        uv.y = in.pos.y / f32(rows);
        if (uv.y >= 1.0) { return vec4f(0.0); }
    }
    let line_cmp = st.vga_cr[0x18]
        | ((st.vga_cr[0x07] & 0x10u) << 4u)
        | ((st.vga_cr[0x09] & 0x40u) << 3u);

    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    var scan_y_norm: f32 = uv.y * 400.0;

    if (!is_gfx) {
        // ==================== VGA / MDA / CGA TEXT MODE ====================
        let cols = clamp(st.vga_cr[0x01] + 1u, 40u, 80u);
        let char_h = clamp((st.vga_cr[0x09] & 0x1Fu) + 1u, 8u, 32u);
        let screen_w = cols * 8u;
        let screen_h = clamp(v_end, 200u, 480u);
        let px = min(u32(uv.x * f32(screen_w)), screen_w - 1u);
        let py = min(u32(uv.y * f32(screen_h)), screen_h - 1u);
        scan_y_norm = f32(py);

        let col = px / 8u;
        let row = py / char_h;
        let gx = px % 8u;
        let gy = py % char_h;
        let stride = max(st.vga_cr[0x13] * 2u, cols);
        let cell_idx = (start_addr + row * stride + col) & 0x7FFFu;
        let cell = vga_vram[cell_idx];
        let ch = cell & 0xFFu;
        let attr = (cell >> 8u) & 0xFFu;

        // Plane 2 character map select (SR[3])
        let sr3 = st.vga_sr[3];
        let map_sel_idx = select(
            (sr3 & 3u) | ((sr3 & 0x10u) >> 2u),
            ((sr3 >> 2u) & 3u) | ((sr3 & 0x20u) >> 3u),
            (attr & 8u) != 0u
        );
        var font_bases = array<u32, 8>(
            0x0000u, 0x4000u, 0x8000u, 0xC000u,
            0x2000u, 0x6000u, 0xA000u, 0xE000u
        );
        let font_base = font_bases[map_sel_idx & 7u];
        let glyph_row = (vga_vram[(font_base + ch * 32u + gy) & 0xFFFFu] >> 16u) & 0xFFu;
        var lit = ((glyph_row >> (7u - gx)) & 1u) != 0u;

        var fg = attr & 0x0Fu;
        var bg = (attr >> 4u) & 0x0Fu;
        if ((st.vga_ac[0x10] & 0x08u) != 0u) {
            // Blink attribute enabled
            if ((attr & 0x80u) != 0u && (st.vga_frame_counter & 32u) != 0u) {
                lit = false;
            }
            bg = bg & 0x07u;
        }

        // Hardware blinking text cursor
        let cur_disabled = (st.vga_cr[0x0A] & 0x20u) != 0u;
        if (!cur_disabled && (st.vga_frame_counter & 16u) == 0u) {
            let cur_pos = ((st.vga_cr[0x0E] & 0xFFu) << 8u) | (st.vga_cr[0x0F] & 0xFFu);
            let cur_start = st.vga_cr[0x0A] & 0x1Fu;
            let cur_end = st.vga_cr[0x0B] & 0x1Fu;
            if (cell_idx == cur_pos && gy >= cur_start && gy <= cur_end) {
                lit = true;
            }
        }

        // DOS INT 33h text-mode software cursor (reverse-video block)
        if (st.mouse_shown >= 0) {
            let mcol = u32(clamp(st.mouse_x / 8, 0, i32(cols) - 1));
            let rows = max(screen_h / char_h, 25u);
            let mrow = u32(clamp((st.mouse_y * i32(rows)) / max(st.mouse_max_y + 1, 1), 0, i32(rows) - 1));
            if (col == mcol && row == mrow) {
                fg = fg ^ 0x0Fu;
                bg = bg ^ 0x07u;
            }
        }

        rgb = attr_rgb(select(bg, fg, lit));
    } else if (is_256) {
        // ==================== VGA 256-COLOR (MODE 13h & MODE X) ====================
        let screen_w = clamp((st.vga_cr[0x01] + 1u) * 4u, 160u, 640u);
        let max_scan = st.vga_cr[0x09] & 0x1Fu;
        let scan_div = select(max_scan + 1u, 2u, (st.vga_cr[0x09] & 0x80u) != 0u && max_scan == 0u);
        let eff_v_end = clamp(v_end, 200u, 480u);
        let raw_y = min(u32(uv.y * f32(eff_v_end)), eff_v_end - 1u);
        scan_y_norm = f32(raw_y);
        let px = min(u32(uv.x * f32(screen_w)), screen_w - 1u);

        var line_start = start_addr;
        var py = raw_y / max(scan_div, 1u);
        if (raw_y > line_cmp) {
            line_start = 0u;
            py = (raw_y - line_cmp - 1u) / max(scan_div, 1u);
        }

        let stride = max(st.vga_cr[0x13] * 2u, 40u);
        let pan = (st.vga_ac[0x13] >> 1u) & 3u;
        let pxp = px + pan;
        let crtc_addr = (line_start + py * stride + (pxp >> 2u)) & 0xFFFFu;
        let voff = select(crtc_addr, (crtc_addr << 2u) & 0xFFFCu, (st.vga_cr[0x14] & 0x40u) != 0u);
        let c = (vga_vram[voff] >> ((pxp & 3u) * 8u)) & 0xFFu;
        rgb = dac_rgb(c);

        if (st.mouse_shown >= 0) {
            let mx = (st.mouse_x * i32(screen_w)) / max(st.mouse_max_x + 1, 1);
            let my = (st.mouse_y * i32(eff_v_end / max(scan_div, 1u))) / max(st.mouse_max_y + 1, 1);
            let cur = sample_arrow_cursor(i32(px) - mx, i32(raw_y / max(scan_div, 1u)) - my);
            if (cur == 1u) { rgb = vec3<f32>(0.0, 0.0, 0.0); }
            else if (cur == 2u) { rgb = vec3<f32>(1.0, 1.0, 1.0); }
        }
    } else if (is_cga4) {
        // ==================== CGA 320x200 4-COLOR (MODES 04h / 05h) ====================
        let px = min(u32(uv.x * 320.0), 319u);
        let py = min(u32(uv.y * 200.0), 199u);
        scan_y_norm = f32(py) * 2.0;

        let bank = (py & 1u) * 0x2000u;
        let baddr = (bank + (py >> 1u) * 80u + (px >> 2u)) & 0x3FFFu;
        let bv = (vga_vram[baddr >> 1u] >> ((baddr & 1u) * 8u)) & 0xFFu;
        let pix = (bv >> (6u - (px & 3u) * 2u)) & 3u;
        if (pix == 0u) {
            rgb = cga_std_rgb(st.vga_cga_color & 0x0Fu);
        } else {
            let bright = select(0u, 8u, (st.vga_cga_color & 0x10u) != 0u);
            let pal1 = (st.vga_cga_color & 0x20u) != 0u;
            var ci: u32 = 0u;
            if (pal1) {
                // Cyan (3), Magenta (5), White (7)
                ci = select(select(3u, 5u, pix == 2u), 7u, pix == 3u) | bright;
            } else {
                // Green (2), Red (4), Brown/Yellow (6)
                ci = select(select(2u, 4u, pix == 2u), 6u, pix == 3u) | bright;
            }
            rgb = cga_std_rgb(ci);
        }
    } else if (map_sel == 3u) {
        // ==================== CGA 640x200 2-COLOR (MODE 06h) ====================
        let px = min(u32(uv.x * 640.0), 639u);
        let py = min(u32(uv.y * 200.0), 199u);
        scan_y_norm = f32(py) * 2.0;

        let bank = (py & 1u) * 0x2000u;
        let baddr = (bank + (py >> 1u) * 80u + (px >> 3u)) & 0x3FFFu;
        let bv = (vga_vram[baddr >> 1u] >> ((baddr & 1u) * 8u)) & 0xFFu;
        let bit = (bv >> (7u - (px & 7u))) & 1u;
        let fg_idx = select(st.vga_cga_color & 0x0Fu, 15u, (st.vga_cga_color & 0x0Fu) == 0u);
        rgb = select(vec3<f32>(0.0), cga_std_rgb(fg_idx), bit != 0u);
    } else {
        // ==================== EGA / VGA PLANAR (0Dh, 0Eh, 10h, 11h, 12h) ====================
        let screen_w = clamp((st.vga_cr[0x01] + 1u) * 8u, 320u, 640u);
        let max_scan = st.vga_cr[0x09] & 0x1Fu;
        let scan_div = select(max_scan + 1u, 2u, (st.vga_cr[0x09] & 0x80u) != 0u && max_scan == 0u);
        let eff_v_end = clamp(v_end, 200u, 480u);
        let raw_y = min(u32(uv.y * f32(eff_v_end)), eff_v_end - 1u);
        scan_y_norm = f32(raw_y);
        let px = min(u32(uv.x * f32(screen_w)), screen_w - 1u);

        var line_start = start_addr;
        var py = raw_y / max(scan_div, 1u);
        if (raw_y > line_cmp) {
            line_start = 0u;
            py = (raw_y - line_cmp - 1u) / max(scan_div, 1u);
        }

        let stride = max(st.vga_cr[0x13] * 2u, 40u);
        let pan = st.vga_ac[0x13] & 7u;
        let pxp = px + pan;
        let voff = (line_start + py * stride + (pxp >> 3u)) & 0xFFFFu;
        let p = vga_vram[voff];
        let bit = 7u - (pxp & 7u);
        let c = (((p >> bit) & 1u)
            | (((p >> (8u + bit)) & 1u) << 1u)
            | (((p >> (16u + bit)) & 1u) << 2u)
            | (((p >> (24u + bit)) & 1u) << 3u)) & (st.vga_ac[0x12] & 0x0Fu);
        rgb = attr_rgb(c);

        if (st.mouse_shown >= 0) {
            let screen_h = eff_v_end / max(scan_div, 1u);
            let mx = (st.mouse_x * i32(screen_w)) / max(st.mouse_max_x + 1, 1);
            let my = (st.mouse_y * i32(screen_h)) / max(st.mouse_max_y + 1, 1);
            let cur = sample_arrow_cursor(i32(px) - mx, i32(raw_y / max(scan_div, 1u)) - my);
            if (cur == 1u) { rgb = vec3<f32>(0.0, 0.0, 0.0); }
            else if (cur == 2u) { rgb = vec3<f32>(1.0, 1.0, 1.0); }
        }
    }

    if (view.crt_effect == 2u) { return vec4f(rgb, f32(rows) / 510.0); }

    // Optional subtle CRT scanline + phosphor vignette effect
    if (view.crt_effect != 0u) {
        let scan = 0.94 + 0.06 * cos(scan_y_norm * 6.2831853);
        let d = (uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let vig = clamp(1.0 - dot(d, d) * 0.10, 0.78, 1.0);
        rgb = rgb * scan * vig;
    }

    return vec4<f32>(rgb, 1.0);
}
