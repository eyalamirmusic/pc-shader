// ============================================================================
// GPU-PC Stage 2A: Tier-1 128-bit Horizontal VLIW Super-Engine (v8)
// ============================================================================
// Engineered from Apple Silicon AGX single-thread GPU physics:
//   - ZERO `switch` on the hot path! Eliminates SIMT divergence/dispatch overhead.
//   - Fixed 5-stage horizontal VLIW pipeline executes 1..5 x86 instructions per
//     ~720 ns iteration: [LD] -> [ALU1+Flags/LEA] -> [ALU2] -> [ST] -> [JMP/Jcc].
//   - Pure scalar hardware registers r0..r7, r9, s0..s3 (zero private array traffic).
//   - A combined guard for code fetch and data access. The slow path
//     handles page compilation, dual cached write pages (safe_wr_pg + safe_stk_pg),
//     all bounds/SMC checks atomically BEFORE any side effects, and rare ops
//     (SHL/SHR/SAR, PUSH 1x/2x/prolog, POP 1x/2x, CALL, RET/RETF/epilog,
//      CBW/CWD/XCHG/SREG, LOOP/JCXZ, LES/LDS, SHL+RCL, 32-bit load, rm16).
//   - Eager boolean guards keep the shader control flow small for runtime compilation.
//   - Spin-wait detection on short backward branches.
//   - Post-loop PIT & speaker audio synthesis with exact samples-to-IRQ0 budget.
//   - Strictly 7 storage buffers (compatible with Firefox/wgpu & Safari).
// ============================================================================

struct PcState {
    regs: array<u32, 8>,
    sregs: array<u32, 4>,
    ip: u32, flags: u32, halted: u32, inhibit_irq: u32,
    cycles_lo: u32, cycles_hi: u32, inst_count_lo: u32, inst_count_hi: u32,
    pic_irr: u32, pic_isr: u32, pic_imr: u32, pic_icw_step: u32,
    pic_icw4_needed: u32, pic_vec_base: u32, pic_read_isr: u32,
    pic2_imr: u32, pic2_vec_base: u32, pic2_icw_step: u32,
    pit_reload: array<u32, 3>, pit_count: array<u32, 3>, pit_latch: array<u32, 3>,
    pit_latched: array<u32, 3>, pit_mode: array<u32, 3>, pit_access: array<u32, 3>,
    pit_r_hi: array<u32, 3>, pit_w_hi: array<u32, 3>, pit_out: array<u32, 3>,
    pit_acc: u32, pit2_period: u32,
    port60: u32, port61: u32, port64_status: u32, kbd_cmd: u32,
    kbd_fifo: array<u32, 64>, kbd_head: u32, kbd_tail: u32, kbd_irq_pending: u32, kbd_delay: u32,
    spk_lp: f32, spk_hp_x: f32, spk_hp_y: f32, spk_last_level: f32,
    uart_rbr: u32, uart_ier: u32, uart_iir: u32, uart_lcr: u32, uart_mcr: u32,
    uart_lsr: u32, uart_msr: u32, uart_scr: u32, uart_dll: u32, uart_dlm: u32,
    uart_rx_fifo: array<u32, 64>, uart_rx_head: u32, uart_rx_tail: u32, uart_prev_rts: u32,
    mouse_x: i32, mouse_y: i32, mouse_min_x: i32, mouse_max_x: i32,
    mouse_min_y: i32, mouse_max_y: i32, mouse_buttons: u32, mouse_prev_buttons: u32,
    mouse_mickey_x: i32, mouse_mickey_y: i32,
    mouse_press_cnt: array<u32, 3>, mouse_press_x: array<i32, 3>, mouse_press_y: array<i32, 3>,
    mouse_rel_cnt: array<u32, 3>, mouse_rel_x: array<i32, 3>, mouse_rel_y: array<i32, 3>,
    mouse_shown: i32, mouse_event_mask: u32,
    disk_drive: u32, disk_lba_lo: u32, disk_lba_hi: u32, disk_count: u32,
    disk_dma_seg: u32, disk_dma_off: u32, disk_status: u32,
    disk_res_a: u32, disk_res_b: u32, disk_res_c: u32, disk_res_d: u32,
    floppy_sectors: u32, floppy_spt: u32, floppy_heads: u32, floppy_cyls: u32,
    hdd_sectors: u32, hdd_spt: u32, hdd_heads: u32, hdd_cyls: u32, boot_drive: u32,
    cmos_idx: u32, rtc_ymd: u32, rtc_hms: u32, rtc_dow: u32,
    vga_misc_out: u32, vga_seq_idx: u32, vga_sr: array<u32, 8>,
    vga_gc_idx: u32, vga_gc: array<u32, 16>,
    vga_crtc_idx: u32, vga_cr: array<u32, 32>,
    vga_ac_idx: u32, vga_ac_ff: u32, vga_ac: array<u32, 32>,
    vga_dac_mask: u32, vga_dac_r_idx: u32, vga_dac_r_sub: u32,
    vga_dac_w_idx: u32, vga_dac_w_sub: u32, vga_dac_state: u32,
    vga_dac: array<u32, 256>, vga_latch: u32, vga_cga_mode: u32, vga_cga_color: u32,
    vga_status1: u32, vga_frame_counter: u32, vga_scanline_phase: u32, vga_port_debug: u32,
    dbg_head: u32, dbg_buf: array<u32, 256>,
    page_valid: array<u32, 8>,
    comp_page: u32,
    fs_s: u32,
    fs_num_samples: u32,
    fs_audio_base: u32,
    fs_cps: u32,
    fs_state: u32,
    fs_block_rem_cyc: u32,
    fs_block_samples: u32,
    fs_block_cyc_done: u32,
    fs_bitbang: u32,
    fs_orig_p61: u32,
    smc_addr: u32, smc_byte: u32,
    display_start: u32, display_changes: u32,
    code_end: array<u32, 256>,
    ems_slot_page: array<u32, 4>,
    ems_handle_active: array<u32, 16>,
    ems_page_owner: array<u32, 128>,
    ems_page_logical: array<u32, 128>,
    ems_saved_map: array<u32, 64>,
    ems_saved_valid: array<u32, 16>,
    ems_arg_ax: u32,
    ems_arg_bx: u32,
    ems_arg_cx: u32,
    ems_arg_dx: u32,
    ems_res_ax: u32,
    ems_res_bx: u32,
    ems_res_cx: u32,
    ems_res_dx: u32,
}

struct CompFinArgs {
    comp_x: u32, comp_y: u32, comp_z: u32,
    fin_x: u32,  fin_y: u32,  fin_z: u32,
}

struct DispatchArgs {
    x: u32, y: u32, z: u32, pad: u32,
}

@group(0) @binding(0) var<storage, read_write> st: PcState;
@group(0) @binding(1) var<storage, read_write> mem: array<u32, 0x1c1000>;
@group(0) @binding(2) var<storage, read> uops: array<vec4<u32>, 0x200000>;
@group(0) @binding(3) var<storage, read_write> audio_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> ind_cf: CompFinArgs;
@group(0) @binding(6) var<storage, read_write> ind_cold: DispatchArgs;
@group(0) @binding(7) var<storage, read_write> vga_vram: array<u32, 65536>;

const F_CF: u32 = 0x0001u;
const F_PF: u32 = 0x0004u;
const F_AF: u32 = 0x0010u;
const F_ZF: u32 = 0x0040u;
const F_SF: u32 = 0x0080u;
const F_TF: u32 = 0x0100u;
const F_IF: u32 = 0x0200u;
const F_DF: u32 = 0x0400u;
const F_OF: u32 = 0x0800u;

struct PitState {
    acc: u32, c0: u32, r0: u32, c1: u32, r1: u32,
    c2: u32, r2: u32, m2: u32, o2: u32, period: u32,
    port61: u32, pic_irr: u32,
    spk_lp: f32, spk_hp_x: f32, spk_hp_y: f32,
    vga_mode: u32, vga_mm32: u32, vga_hb: u32, polls_3da: u32,
}
var<private> w_pit: PitState;

fn plane_mask(mm:u32) -> u32 {
    return select(0u, 0x000000FFu, (mm & 1u) != 0u)
                   | select(0u, 0x0000FF00u, (mm & 2u) != 0u)
                   | select(0u, 0x00FF0000u, (mm & 4u) != 0u)
                   | select(0u, 0xFF000000u, (mm & 8u) != 0u);
}

fn update_vga_fast_mode() {
    let sr4 = st.vga_sr[4];
    let gc5 = st.vga_gc[5];
    let mm = st.vga_sr[2] & 0x0Fu;
    w_pit.vga_mm32 = plane_mask(mm);
    let map_sel = (st.vga_gc[6] >> 2u) & 3u;
    var m: u32 = 0u;
    if (map_sel <= 1u) {
        if ((sr4 & 0x08u) != 0u) {
            if (mm == 0x0Fu) { m = 1u; }
        } else if (((gc5 & 0x10u) == 0u) & ((sr4 & 0x04u) != 0u)) {
            let wm = gc5 & 3u;
            if wm == 1u { m = 3u; }
            if ((wm == 0u) & ((st.vga_gc[3] & 0x1Fu) == 0u) & ((st.vga_gc[1] & 0x0Fu) == 0u) & ((st.vga_gc[8] & 0xFFu) == 0xFFu)) { m = 2u; }
        }
    } else if ((map_sel == 3u) & ((sr4 & 0x08u) == 0u) & (((gc5 & 0x10u) != 0u) | ((sr4 & 0x04u) == 0u)) & ((mm & 3u) == 3u)) {
        m = 4u;
    }
    w_pit.vga_mode = m;
}

fn m_r8(p: u32) -> u32 {
    return (mem[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFu;
}

fn m_w8(p: u32, v: u32) {
    let wi = p >> 2u; let sh = (p & 3u) * 8u;
    mem[wi] = (mem[wi] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
}

fn m_r16a(p: u32) -> u32 {
    return (mem[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFFFu;
}

fn m_w16a(p: u32, v: u32) {
    let wi = p >> 2u; let sh = (p & 3u) * 8u;
    mem[wi] = (mem[wi] & ~(0xFFFFu << sh)) | ((v & 0xFFFFu) << sh);
}

fn m_r16(p: u32) -> u32 {
    let wi = p >> 2u; let bp = p & 3u;
    if (bp <= 2u) { return (mem[wi] >> (bp * 8u)) & 0xFFFFu; }
    return (mem[wi] >> 24u) | ((mem[wi + 1u] & 0xFFu) << 8u);
}

fn m_w16(p: u32, v: u32) {
    let wi = p >> 2u; let bp = p & 3u;
    if (bp <= 2u) {
        let sh = bp * 8u;
        mem[wi] = (mem[wi] & ~(0xFFFFu << sh)) | ((v & 0xFFFFu) << sh);
    } else {
        mem[wi] = (mem[wi] & 0x00FFFFFFu) | ((v & 0xFFu) << 24u);
        mem[wi + 1u] = (mem[wi + 1u] & 0xFFFFFF00u) | ((v >> 8u) & 0xFFu);
    }
}

fn m_w32(p: u32, v: u32) {
    let i = p >> 2u;
    let shift = (p & 3u) * 8u;
    if (shift == 0u) { mem[i] = v; return; }
    let mask = ~0u << shift;
    mem[i] = (mem[i] & ~mask) | (v << shift);
    mem[i + 1u] = (mem[i + 1u] & mask) | (v >> (32u - shift));
}

// Both addresses advance together. Aligned copies can move a packed word
// at a time, including forward overlap at distances of four bytes or more.
fn copy_ram(src: u32, dst: u32, bytes: u32, size: u32) {
    var i = 0u;
    if ((src | dst) & 3u) == 0u {
        for (; i + 4u <= bytes; i += 4u) {
            mem[(dst + i) >> 2u] = mem[(src + i) >> 2u];
        }
    }
    for (; i < bytes; i += size) {
        if size == 2u { m_w16(dst + i, m_r16(src + i)); }
        else { m_w8(dst + i, m_r8(src + i)); }
    }
}

fn planar_pixel(src:u32, dst:u32, base:u32, offset:u32, mask:u32) -> vec3u {
    let byte = m_r8(src + ((base + sxt8_16(offset & 255u)) & 65535u));
    let p = dst & 65535u;
    return vec3u(p, (vga_vram[p] & ~mask) | ((byte * 0x01010101u) & mask), byte);
}

fn planar_seven(src:u32, d:u32, stride:u32, base:u32, packed:u32, mask:u32) -> u32 {
    // Issue independent reads together. Even when destinations repeat,
    // each write replaces the same planes and the last byte wins.
    let p0 = planar_pixel(src, d, base, packed, mask);
    let p1 = planar_pixel(src, d + stride, base, packed + ((packed >> 8u) & 15u), mask);
    let p2 = planar_pixel(src, d + stride * 2u, base, packed + ((packed >> 12u) & 15u), mask);
    let p3 = planar_pixel(src, d + stride * 3u, base, packed + ((packed >> 16u) & 15u), mask);
    let p4 = planar_pixel(src, d + stride * 4u, base, packed + ((packed >> 20u) & 15u), mask);
    let p5 = planar_pixel(src, d + stride * 5u, base, packed + ((packed >> 24u) & 15u), mask);
    let p6 = planar_pixel(src, d + stride * 6u, base, packed + ((packed >> 28u) & 15u), mask);
    vga_vram[p0.x] = p0.y;
    vga_vram[p1.x] = p1.y;
    vga_vram[p2.x] = p2.y;
    vga_vram[p3.x] = p3.y;
    vga_vram[p4.x] = p4.y;
    vga_vram[p5.x] = p5.y;
    vga_vram[p6.x] = p6.y;
    return p6.z;
}

fn vga13_w8(off: u32, v: u32) {
    let voff = off & 0xFFFCu; let sh = (off & 3u) * 8u;
    vga_vram[voff] = (vga_vram[voff] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
}

fn vga13_w16(off: u32, v: u32) {
    let voff = off & 0xFFFCu; let bp = off & 3u;
    if (bp <= 2u) {
        let sh = bp * 8u;
        vga_vram[voff] = (vga_vram[voff] & ~(0xFFFFu << sh)) | ((v & 0xFFFFu) << sh);
    } else {
        vga_vram[voff] = (vga_vram[voff] & 0x00FFFFFFu) | ((v & 0xFFu) << 24u);
        let nvo = (voff + 4u) & 0xFFFCu;
        vga_vram[nvo] = (vga_vram[nvo] & 0xFFFFFF00u) | ((v >> 8u) & 0xFFu);
    }
}

fn sxt8_16(b: u32) -> u32 {
    return select(b, b | 0xFF00u, (b & 0x80u) != 0u);
}

fn is_code_range(p: u32, nb: u32) -> bool {
    if (p + nb <= 0x600u) { return false; }
    let pg0 = p >> 12u; let pg1 = (p + nb - 1u) >> 12u;
    var hit = (((st.page_valid[pg0 >> 5u] >> (pg0 & 31u)) | (st.page_valid[pg1 >> 5u] >> (pg1 & 31u))) & 1u) != 0u;
    if (!hit & ((p & 0xFFFu) < 16u) & (pg0 > 0u)) {
        let pp = pg0 - 1u;
        hit = ((st.page_valid[pp >> 5u] >> (pp & 31u)) & 1u) != 0u;
    }
    return hit;
}

fn stk_bad(sp_p: u32, safe_pg: u32, safe_min: u32) -> bool {
    return ((sp_p >> 12u) != safe_pg) | ((sp_p & 0xFFFu) < safe_min);
}

fn g9(i: u32, r0: u32, r1: u32, r2: u32, r3: u32, r4: u32, r5: u32, r6: u32, r7: u32) -> u32 {
    let lo = select(select(r0, r1, (i & 1u) != 0u), select(r2, r3, (i & 1u) != 0u), (i & 2u) != 0u);
    let hi = select(select(r4, r5, (i & 1u) != 0u), select(r6, r7, (i & 1u) != 0u), (i & 2u) != 0u);
    return select(select(lo, hi, (i & 4u) != 0u), 0u, i >= 8u);
}

fn g10b(i: u32, is8: bool, r0: u32, r1: u32, r2: u32, r3: u32, r4: u32, r5: u32, r6: u32, r7: u32, r9: u32) -> u32 {
    let bi = select(i, i & 3u, is8 & (i < 8u));
    let lo = select(select(r0, r1, (bi & 1u) != 0u), select(r2, r3, (bi & 1u) != 0u), (bi & 2u) != 0u);
    let hi = select(select(r4, r5, (bi & 1u) != 0u), select(r6, r7, (bi & 1u) != 0u), (bi & 2u) != 0u);
    let v = select(select(lo, hi, (bi & 4u) != 0u), select(0u, r9, i == 9u), bi >= 8u);
    return select(v, (v >> select(0u, 8u, (i & 4u) != 0u)) & 0xFFu, is8);
}

fn g14(i: u32, r0: u32, r1: u32, r2: u32, r3: u32, r4: u32, r5: u32, r6: u32, r7: u32, s0: u32, s1: u32, s2: u32, s3: u32) -> u32 {
    let lo = select(select(r0, r1, (i & 1u) != 0u), select(r2, r3, (i & 1u) != 0u), (i & 2u) != 0u);
    let hi = select(select(r4, r5, (i & 1u) != 0u), select(r6, r7, (i & 1u) != 0u), (i & 2u) != 0u);
    let g = select(lo, hi, (i & 4u) != 0u);
    let si = i - 10u;
    let sv = select(select(s0, s1, (si & 1u) != 0u), select(s2, s3, (si & 1u) != 0u), (si & 2u) != 0u);
    return select(g, sv, i >= 10u);
}

fn eval_cc(cc: u32, f: u32) -> bool {
    let cf = (f & F_CF) != 0u;
    let zf = (f & F_ZF) != 0u;
    let sf = (f & F_SF) != 0u;
    let of_f = (f & F_OF) != 0u;
    let pf = (f & F_PF) != 0u;
    let grp = (cc >> 1u) & 7u;
    let s_ne_o = sf != of_f;
    let c0 = select(of_f, cf, (grp & 1u) != 0u);
    let c1 = select(zf, cf || zf, (grp & 1u) != 0u);
    let c2 = select(sf, pf, (grp & 1u) != 0u);
    let c3 = select(s_ne_o, zf || s_ne_o, (grp & 1u) != 0u);
    let res = select(select(c0, c1, (grp & 2u) != 0u), select(c2, c3, (grp & 2u) != 0u), (grp & 4u) != 0u);
    return select(res, !res, (cc & 1u) != 0u);
}

fn alu_flags(aop: u32, a: u32, b: u32, res: u32, cf_in: u32, mask: u32, sign: u32, fm: u32, old_f: u32) -> u32 {
    let is_add = ((aop == 0u) | (aop == 2u));
    let is_sub = ((aop == 3u) | (aop == 5u) | (aop == 7u));
    let is_arith = is_add | is_sub;
    let is_sh = ((aop == 10u) | (aop == 11u));
    let wid = select(16u, 8u, mask == 0xFFu);
    let sc = clamp(b & 0x1Fu, 1u, wid - 1u);
    let add_cf = (a + b + select(0u, cf_in, aop == 2u)) > mask;
    let sub_cf = (a < b) | ((aop == 3u) & (a == b) & (cf_in != 0u));
    let sh_cf = select(((a >> (sc - 1u)) & 1u) != 0u, ((a >> (wid - sc)) & 1u) != 0u, aop == 10u);
    let new_cf = select(select(false, select(sub_cf, add_cf, is_add), is_arith), sh_cf, is_sh);
    let sh_of = select((sc == 1u) && ((a & sign) != 0u), ((res & sign) != 0u) != sh_cf, aop == 10u);
    let new_of = select(select(false, select((((a ^ b) & (a ^ res)) & sign) != 0u, (((a ^ res) & (b ^ res)) & sign) != 0u, is_add), is_arith), sh_of, is_sh);
    let new_af = is_arith & (((a ^ b ^ res) & 0x10u) != 0u);
    let cf_bit = select(select(0u, F_CF, new_cf), old_f & F_CF, fm == 2u);
    return (old_f & ~(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF))
         | select(0u, F_SF, (res & sign) != 0u)
         | select(0u, F_ZF, res == 0u)
         | select(0u, F_PF, (countOneBits(res & 0xFFu) & 1u) == 0u)
         | cf_bit
         | select(0u, F_OF, new_of)
         | select(0u, F_AF, new_af);
}

fn alu_calc(aop: u32, a: u32, b: u32, cf_in: u32, mask: u32) -> u32 {
    let v0 = select(a + b, a | b, aop == 1u);
    let v1 = select(a + b + cf_in, a - b - cf_in, aop == 3u);
    let v2 = select(a & b, a - b, aop == 5u);
    let v3 = select(a ^ b, a - b, aop == 7u);
    return select(select(select(v0, v1, aop >= 2u), select(v2, v3, aop >= 6u), aop >= 4u), b, aop == 8u) & mask;
}

fn pit_step_one() -> f32 {
    let a1 = w_pit.acc + 41182u;
    let carry = a1 >= 48000u;
    w_pit.acc = a1 - select(0u, 48000u, carry);
    let pit_ticks = select(24u, 25u, carry);
    if (w_pit.c0 <= pit_ticks) {
        let r0 = max(w_pit.r0, 1u);
        w_pit.c0 = r0 - ((pit_ticks - w_pit.c0) % r0);
        w_pit.pic_irr = w_pit.pic_irr | 1u;
    } else { w_pit.c0 = w_pit.c0 - pit_ticks; }
    if (w_pit.c1 <= pit_ticks) {
        let r1 = max(w_pit.r1, 1u);
        w_pit.c1 = r1 - ((pit_ticks - w_pit.c1) % r1);
    } else { w_pit.c1 = w_pit.c1 - pit_ticks; }
    let pulse = speaker_step(pit_ticks, w_pit.port61, w_pit.m2, w_pit.r2,
                             w_pit.c2, w_pit.period, w_pit.o2);
    w_pit.c2 = pulse.count;
    w_pit.period = pulse.period;
    w_pit.o2 = pulse.level;
    let raw_sample = pulse.sample;
    let centered = (raw_sample - 0.5) * 0.65;
    let hp = centered - w_pit.spk_hp_x + 0.996 * w_pit.spk_hp_y;
    w_pit.spk_hp_x = centered; w_pit.spk_hp_y = hp;
    let lp = w_pit.spk_lp + 0.35 * (hp - w_pit.spk_lp);
    w_pit.spk_lp = lp;
    return clamp(lp, -0.95, 0.95);
}

const HEAT = 0xc0000u;
const META = 0x1c0000u;
const TRACE_TABLE = META+16u;

const TRANSLATED = false;
const COMPACT = false;
// One workgroup validates the cached translation against the live uOp cache.
// Jcc conditions can be patched in place and are read at the branch.
// One bit per possible block entry in the translation table.
var<workgroup> mismatch: array<atomic<u32>, 22>;
// Resolve collisions in a second table indexed by the low address bits.
var<workgroup> heads: array<atomic<u32>, select(1u, 1024u, TRANSLATED)>;
var<workgroup> extra: array<atomic<u32>, select(1u, 1024u, TRANSLATED)>;

fn block_slot(pc:u32) -> u32 { return (pc*0x9e3779b9u)>>22u; }

// An outstanding byte edit only excludes generated code on its page.
var<workgroup> block_pages: array<atomic<u32>,8>;
fn patch_hits_block(addr:u32) -> bool {
    let page=addr>>12u;
    return (atomicLoad(&block_pages[(page>>5u)&7u])&(1u<<(page&31u)))!=0u;
}
const VALIDATION_LANES = 128u;
fn validate(lane:u32, n:u32) {
    for (var k=lane;k<n;k+=VALIDATION_LANES) {
        let i=TRACE_TABLE+4u+5u*k;
        let pc=mem[i]&0xfffffu;
        let u=uops[pc];
        let x=mem[i+1u];
        let z=mem[i+3u];
        let dynamic=((x&0x80080000u)==0x80000u) & (((z&0x20000000u)!=0u) | ((x&0x7000fu)==7u));
        let delta=select(0u,0xf00000u,dynamic);
        let pg=pc>>12u;
        atomicOr(&block_pages[pg>>5u],1u<<(pg&31u));
        if ((((st.page_valid[pg>>5u]>>(pg&31u))&1u)==0u) | (((u.x^x)&~delta)!=0u) | (u.y!=mem[i+2u])
            | (((u.z^z)&~select(0u,0x20000000u,dynamic))!=0u) | (u.w!=mem[i+4u])) {
            let entry=mem[i]>>20u;
            atomicOr(&mismatch[entry>>5u],1u<<(entry&31u));
        }
    }
}

// Recognize a MOV byte load and matching ES store on a cache miss.
// The stream executor verifies the instruction bytes before using the hint.
fn stream_hint(pc:u32) -> vec4u {
    let load=m_r16(pc);
    // A timer boundary can split off the last ES stores or the far return.
    if (load & 255u) == 0xCBu { return vec4u(0x80000017u, 0u, 0x00611000u, 0u); }
    if load == 0x8826u {
        let m = m_r8(pc + 2u);
        let rm = m & 7u;
        let mode = m >> 6u;
        if mode == 3u || rm < 4u || rm == 6u { return vec4u(); }
        let base = select(rm + 2u, 3u, rm == 7u);
        let disp = select(select(0u, sxt8_16(m_r8(pc + 3u)), mode == 1u), m_r16(pc + 3u), mode == 2u);
        return vec4u(0x80000020u | (((m >> 3u) & 7u) << 8u) | (base << 12u),
                     disp, 0x00410000u | ((mode + 3u) << 12u), 0u);
    }
    let src=(load>>8u)&7u;
    let reg=(load>>11u)&7u;
    let pos=pc+2u+(load>>14u);
    let modrm=m_r8(pos+2u);
    let dst=modrm&7u;
    if ((load&0x80ffu)!=0x8au) | (m_r16(pos)!=0x8826u) | ((modrm&0xc0u)==0xc0u)
        | (((modrm>>3u)&7u)!=reg) | (src<4u) | (dst<4u) | (src==6u) | (dst==6u)
        | (((reg&3u)==3u) & ((src==7u) | (dst==7u))) { return vec4u(); }
    let si=select(src+2u,3u,src==7u);
    let di=select(dst+2u,3u,dst==7u);
    return vec4u(0x80000010u,load,si|(di<<4u),0x8826u|(modrm<<16u));
}

// Discard interpreted code pages aliasing SS before running generated
// stores. Keep the current instruction and any pending byte patch live.
fn claim_segment(seg:u32, pc:u32) -> bool {
    if (seg<256u) | (seg>0x9000u) {return false;}
    let first=(seg>>8u)-1u;
    let word=first>>5u;
    let shift=first&31u;
    let low=st.page_valid[word]>>shift;
    let high=select(st.page_valid[word+1u]<<(32u-shift),0u,shift==0u);
    let pages=(low|high)&0x3ffffu;
    if pages!=0u {
        if ((pc>>12u)-first<18u) | (st.smc_addr!=0xffffffffu) {return false;}
        st.dbg_buf[240]=0xffffffffu;
        st.dbg_buf[244]=0xffffffffu;
        st.page_valid[word]&=~(pages<<shift);
        if shift!=0u {st.page_valid[word+1u]&=~(pages>>(32u-shift));}
    }
    return true;
}

@compute @workgroup_size(select(1u, VALIDATION_LANES, TRANSLATED))
fn fast_main(@builtin(local_invocation_index) lane: u32) {
    var valid=false;
    if TRANSLATED {
        let running = (st.fs_s < st.fs_num_samples) & (st.fs_state == 1u);
        if !COMPACT && lane==0u && running {
            valid=claim_segment(st.sregs[2],((st.sregs[1]<<4u)+st.ip)&0xfffffu);
        }
        storageBarrier();
        // Later dispatches can arrive after the packet has finished.
        let n = select(0u, mem[TRACE_TABLE], running);
        validate(lane,n);
        workgroupBarrier();
        // Publish only complete blocks after all lanes have voted.
        for (var k=lane; k<n; k+=VALIDATION_LANES) {
            let i=TRACE_TABLE+4u+5u*k;
            let tag=mem[i];
            let id=tag>>20u;
            if (k==0u || mem[i-5u]>>20u!=id) && (atomicLoad(&mismatch[id>>5u]) & (1u<<(id&31u)))==0u {
                let pc=tag&0xfffffu;
                let slot=block_slot(pc);
                let prev=atomicMax(&heads[slot],tag);
                if prev!=0u {
                    let displaced=min(prev,tag);
                    atomicMax(&extra[displaced&1023u],displaced);
                }
            }
        }
        workgroupBarrier();
        if lane!=0u { return; }
    }
    if ((st.fs_s >= st.fs_num_samples) | (st.fs_state != 1u)) { return; }

    var r0 = st.regs[0]; var r1 = st.regs[1]; var r2 = st.regs[2]; var r3 = st.regs[3];
    var r4 = st.regs[4]; var r5 = st.regs[5]; var r6 = st.regs[6]; var r7 = st.regs[7];
    var r9: u32 = 0u;
    var s0 = st.sregs[0] & 0xFFFFu; var s1 = st.sregs[1] & 0xFFFFu;
    let s2 = st.sregs[2] & 0xFFFFu; var s3 = st.sregs[3] & 0xFFFFu;
    update_vga_fast_mode();
    w_pit.vga_hb = 0u; w_pit.polls_3da = 0u;

    var ip = st.ip;
    var flags = st.flags;
    var cs_base = s1 << 4u;
    let ss_base = s2 << 4u;

    let bitbang = (st.port61 & 3u) == 2u;
    let irq_ready = ((st.pic_irr & (~(st.pic_imr & 0xFFu) & 0xFFu)) != 0u) & ((flags & F_IF) != 0u);
    let has_io_q = (st.kbd_delay > 0u) | (st.kbd_tail != st.kbd_head)
                | (((st.uart_lsr & 1u) == 0u) & (st.uart_rx_tail != st.uart_rx_head));

    var exit_reason: u32 = 0u;
    var need_comp_pg: u32 = 0u;
    var tot_insts: u32 = 0u;
    var block: u32 = 0u;
    var blk_cyc: u32 = 0u;
    var excluded_cycles: u32 = 0u;
    var tgt_cyc: u32 = 0u;

    if ((st.halted != 0u) | (st.inhibit_irq != 0u) | ((flags & F_TF) != 0u) | bitbang | has_io_q | irq_ready) {
        exit_reason = 2u;
    } else {
        let rem = st.fs_num_samples - st.fs_s;
        let need_num = st.pit_count[0] * 48000u;
        let rem_num = select(0u, need_num - st.pit_acc, need_num > st.pit_acc);
        let to_irq0 = max(1u, (rem_num + 1193181u) / 1193182u);
        let full_blk = min(rem, select(rem, to_irq0, ((flags & F_IF) != 0u) & ((st.pic_imr & 1u) == 0u)));
        if (st.fs_block_rem_cyc > 0u) {
            let b0 = st.fs_block_samples;
            blk_cyc = st.fs_block_cyc_done;
            let extra = select(0u, full_blk - b0, full_blk > b0);
            block = b0 + extra;
            tgt_cyc = blk_cyc + st.fs_block_rem_cyc + extra * st.fs_cps;
            st.fs_block_rem_cyc = 0u;
        } else {
            block = full_blk;
            tgt_cyc = block * st.fs_cps;
        }
        excluded_cycles = blk_cyc;

        let sp0_pg = ((ss_base + ((r4 - 2u) & 0xFFFFu)) & 0xFFFFFu) >> 12u;
        let sp0_prev = sp0_pg - select(0u, 1u, sp0_pg > 0u);
        let sp0_prev_code = (sp0_pg > 0u) & (((st.page_valid[sp0_prev >> 5u] >> (sp0_prev & 31u)) & 1u) != 0u);
        let decoded = (st.page_valid[sp0_pg >> 5u] & (1u << (sp0_pg & 31u))) != 0u;
        let safe_stk_pg = select(0xFFFFFFFFu, sp0_pg, sp0_pg < 0xA0u);
        let safe_stk_min = select(select(0u, 16u, sp0_prev_code), st.code_end[sp0_pg], decoded);
        var cur_pg0: u32 = 0xFFFFFFFFu;
        var cur_pg1: u32 = 0xFFFFFFFFu;
        var cur_pg2: u32 = 0xFFFFFFFFu;
        var safe_wr_pg0: u32 = 0xFFFFFFFFu;
        var safe_wr_pg1: u32 = 0xFFFFFFFFu;
        var safe_wr_min0: u32 = 0u;
        var safe_wr_min1: u32 = 0u;
        var patch_addr = st.smc_addr;
        let eligible = valid || (COMPACT && s2<=0x9000u);
        var can_run = eligible && (patch_addr == 0xffffffffu || !patch_hits_block(patch_addr));
        var spin_ip: u32 = 0xFFFFFFFFu;
        var spin_h: u32 = 0u;
        var spin_cnt: u32 = 0u;

        let mode = mem[META+1u];
        let profiling = !TRANSLATED && mode == 1u;
        var expected = 0xffffffffu;
        var previous = 0u;
        var samples = 0u;
        var translated = 0u;
        while ((blk_cyc < tgt_cyc) & (ip < 0xFFF8u) & (spin_cnt < 8u)) {
            if can_run {
                let before = tot_insts;
                loop {
                    if (blk_cyc + 128u + u32(COMPACT) > tgt_cyc) | (ip >= 0xfe00u) | ((r4&1u)!=0u) { break; }
                    let key = cs_base + ip;
                    let slot=block_slot(key);
                    // Fetch both candidates without waiting for the primary tag.
                    let hit = atomicLoad(&heads[slot]);
                    let tag = select(atomicLoad(&extra[key&1023u]), hit, (hit&0xfffffu)==key);
                    if (tag==0u) | ((tag&0xfffffu)!=key) {break;}
                    // TRANSLATED_BLOCKS
                    break;
                }
                translated += tot_insts - before;
                if tot_insts != before { spin_ip = 0xffffffffu; spin_cnt = 0u; expected = 0xffffffffu; }
                if ip >= 0xfff8u { break; }
            }
            if COMPACT && blk_cyc + 64u >= tgt_cyc { break; }
            let pc = (cs_base + ip) & 0xFFFFFu;
            let pg = pc >> 12u;
            let u = uops[pc];
            let ux = u.x; let uy = u.y; let uz = u.z; let uw = u.w;

            if profiling && pc >= 0x600u && pc < 0xa0000u {
                // Use the unprofiled VGA range for branch target hints.
                if expected!=pc && previous!=0u { mem[HEAT+0xa0000u+(previous&0x1ffffu)]=pc; }
                previous=pc;
                // Low 24 bits count visits. High byte counts nonsequential entries.
                let prev=mem[HEAT+pc];
                mem[HEAT+pc]=prev+1u+select(0u,0x1000000u,expected!=pc && prev<0xff000000u);
                expected=pc+((uz>>12u)&15u);
                samples++;
            }
            let is_rare = (ux & 0x80000000u) != 0u;
            let overlap = patch_addr - pc < 15u;
            // Keep one fetch page live in the translated loop.
            let pg_bad = ((pg != cur_pg0) & (TRANSLATED | ((pg != cur_pg1) & (pg != cur_pg2)))) | (pc < 0x600u);
            let is8 = (ux & 0x40000000u) != 0u;
            let br = (ux >> 28u) & 3u;
            let ir = uz & 3u;
            let bv = select(select(0u, r3, br == 1u), r5, br == 2u);
            let iv = select(select(0u, r6, ir == 1u), r7, ir == 2u);
            let sr = (ux >> 26u) & 3u;
            let sv = select(select(s0, s1, (sr & 1u) != 0u), select(s2, s3, (sr & 1u) != 0u), (sr & 2u) != 0u);
            let ea = (bv + iv + (uy & 0xFFFFu)) & 0xFFFFu;
            let p = ((sv << 4u) + ea) & 0xFFFFFu;
            let spg = p >> 12u;

            let poff = p & 0xFFFu;
            let cached = ((spg == safe_wr_pg0) & (poff >= safe_wr_min0))
                       | ((spg == safe_wr_pg1) & (poff >= safe_wr_min1));
            let pg_ok = select(cached, valid && (sv == s2), TRANSLATED)
                      | ((spg == safe_stk_pg) & (poff >= safe_stk_min));
            let aop0 = ux & 15u;
            let video = (p - 0xA0000u) < 0x20000u;
            let split = !is8 & (((p & 3u) == 3u) | (ea == 0xFFFFu));
            let bad_ld = ((ux & 0x20000u) != 0u) & (video | split);
            let bad_st = ((ux & 0x40000u) != 0u) & (split | !pg_ok);
            let bad_sh = ((ux & 0x1000Eu) == 10u) & ((r1 & 0x1Fu) >= select(16u, 8u, is8));

            if COMPACT {
                // A packet can resume inside a block. Walk ordinary bundles
                // until the next entry instead of giving up for the whole packet.
                if is_rare | overlap | bad_ld | bad_st | bad_sh { break; }
                if pg_bad {
                    if pc < 0x600u || (pc >= 0x9fff8u && pc < 0xc0000u) || pc >= 0xffff8u ||
                       (st.page_valid[pg>>5u] & (1u<<(pg&31u)))==0u {break;}
                    cur_pg0=pg;
                }
            } else if (pg_bad | is_rare | overlap | bad_ld | bad_st | bad_sh) {
                var rare = u;
                if (overlap & (ux != 0x80000010u)) { exit_reason = 2u; break; }
                if (pg_bad) {
                    if ((pc < 0x600u) | ((pc >= 0x9FFF8u) & (pc < 0xC0000u)) | (pc >= 0xFFFF8u)) { exit_reason = 2u; break; }
                    if (((st.page_valid[pg >> 5u] >> (pg & 31u)) & 1u) == 0u) {
                        // Compile profiled streams for reuse unless SS would evict them.
                        // Decode cold streams directly from the live instruction bytes.
                        let overlaps_ss = valid & (pg - ((s2 >> 8u) - 1u) < 18u);
                        if !TRANSLATED | ((mem[HEAT + pc] != 0u) & !(overlaps_ss & (ux == 0x80000010u))) {
                            need_comp_pg = pg; exit_reason = 3u; break;
                        }
                        if ux != 0x80000010u {
                            rare = stream_hint(pc);
                            if rare.x == 0u { need_comp_pg = pg; exit_reason = 3u; break; }
                        }
                    } else { cur_pg2 = cur_pg1; cur_pg1 = cur_pg0; cur_pg0 = pg; }
                }
                if (rare.x & 0x80000000u) != 0u {
                    let ux = rare.x; let uy = rare.y; let uz = rare.z; let uw = rare.w;
                    let rop = ux & 15u;
                    let ilen = (uz >> 12u) & 15u;
                    var icnt = (uz >> 16u) & 15u;
                    var cyc = (uz >> 20u) & 63u;
                    let f4 = (ux >> 4u) & 15u;
                    let f8 = (ux >> 8u) & 15u;
                    let f12 = (ux >> 12u) & 15u;

                    switch (rop) {
                        case 0u: {
                            if (f4 == 1u) {
                                // Compare live opcodes and ModR/M bytes. Displacements can
                                // vary, and repeated stores reuse the last loaded byte.
                                let vm = w_pit.vga_mode;
                                if (((vm != 1u) & (vm != 2u)) | (s0 != 0xA000u) | ((s3 > 0x9000u) & ((s3 < 0xC000u) | (s3 > 0xF000u)))) {
                                    exit_reason = 2u; break;
                                }
                                let mm = w_pit.vga_mm32;
                                let load_op = uy;
                                let store_op = uw;
                                let src_mode = load_op >> 14u;
                                let load_len = 2u + src_mode;
                                let dst_mode = store_op >> 22u;
                                let store_len = 3u + dst_mode;
                                let reg = (load_op >> 11u) & 7u;
                                let src_base = g9(uz & 7u, r0,r1,r2,r3,r4,r5,r6,r7);
                                let dst_base = g9((uz >> 4u) & 7u, r0,r1,r2,r3,r4,r5,r6,r7);
                                let shift = load_len * 8u;
                                var value = 0u;
                                var cursor = pc;
                                for (var i = 0u; i < 256u; i++) {
                                    if ((ip >= 0xFFF8u) | (cursor >= 0x9FFF8u) | (blk_cyc + cyc >= tgt_cyc)) { break; }
                                    // Each descriptor stays on one page. A stream can span several.
                                    let page = cursor >> 12u;
                                    let v = uops[0x100000u + cursor];
                                    let groupLen = v.x & 255u;
                                    if ((v.x >> 16u) == load_op) & (patch_addr - cursor >= groupLen) & (uops[cursor].w == store_op)
                                        & (vm == 2u) & ((st.page_valid[page >> 5u] & (1u << (page & 31u))) != 0u)
                                        & (ip + 112u < 0xfff8u) & (blk_cyc + cyc + 98u <= tgt_cyc) {
                                        let d = dst_base + (v.y & 65535u);
                                        let stride = v.y >> 16u;
                                        let src = s3 << 4u;
                                        let n = (v.x >> 12u) & 15u;
                                        if n == 14u {
                                            planar_seven(src, d, stride, src_base, v.z, mm);
                                            value = planar_seven(src, d + stride * 7u, stride, src_base, v.w, mm);
                                        } else {
                                            for (var j = 0u; j < n; j++) {
                                                let packed = select(v.z, v.w, j >= 7u);
                                                let i = j % 7u;
                                                let delta = select((packed >> (4u + 4u * i)) & 15u, 0u, i == 0u);
                                                let pixel = planar_pixel(src, d + stride * j, src_base, packed + delta, mm);
                                                vga_vram[pixel.x] = pixel.y;
                                                value = pixel.z;
                                            }
                                        }
                                        ip += groupLen; cursor += groupLen;
                                        let loads = (v.x >> 8u) & 15u;
                                        icnt += n + loads; cyc += 4u * n + 3u * loads;
                                        continue;
                                    }
                                    let w = cursor >> 2u;
                                    let sh = (cursor & 3u) * 8u;
                                    let a = mem[w]; let b = mem[w + 1u]; let c = mem[w + 2u];
                                    let lo = select((a >> sh) | (b << (32u - sh)), a, sh == 0u);
                                    let hi = select((b >> sh) | (c << (32u - sh)), b, sh == 0u);
                                    let pair = (lo & 65535u) == load_op;
                                    let store = select(lo, (lo >> shift) | (hi << (32u - shift)), pair);
                                    if (((store & 0xFFFFFFu) != store_op) | (!pair & (icnt == 0u))) {
                                        if (((lo & 255u) == 0xCBu) & (icnt > 0u)) {
                                            let sp = (ss_base + r4) & 0xFFFFFu;
                                            if ((r4 <= 0xFFFCu) & ((sp & 1u) == 0u) & (sp <= 0x9FFFCu)) {
                                                ip = m_r16a(sp);
                                                s1 = m_r16a(sp + 2u); cs_base = s1 << 4u;
                                                r4 = (r4 + 4u) & 0xFFFFu;
                                                icnt++; cyc += 6u;
                                            }
                                        }
                                        break;
                                    }
                                    if (pair) {
                                        let d = select(0u, sxt8_16((lo >> 16u) & 255u), src_mode == 1u);
                                        value = m_r8((s3 << 4u) + ((src_base + d) & 65535u));
                                    }
                                    let disp = select((lo >> 24u) | (hi << 8u), hi >> (shift - 8u), pair);
                                    let d = select(select(0u, sxt8_16(disp & 255u), dst_mode == 1u), disp, dst_mode == 2u);
                                    let offset = (dst_base + d) & 65535u;
                                    if (vm == 1u) { vga13_w8(offset, value); }
                                    else { vga_vram[offset] = (vga_vram[offset] & ~mm) | ((value * 0x01010101u) & mm); }
                                    let len = store_len + select(0u, load_len, pair);
                                    ip += len; cursor += len;
                                    icnt += select(1u, 2u, pair); cyc += select(4u, 7u, pair);
                                }
                                if (icnt == 0u) {
                                    if (st.page_valid[pg >> 5u] & (1u << (pg & 31u)))==0u {need_comp_pg=pg;exit_reason=3u;break;}
                                    exit_reason = 2u; break;
                                }
                                let sh = (reg & 4u) * 2u;
                                let mask = ~(255u << sh);
                                r0 = select(r0, (r0 & mask) | (value << sh), (reg & 3u) == 0u);
                                r1 = select(r1, (r1 & mask) | (value << sh), (reg & 3u) == 1u);
                                r2 = select(r2, (r2 & mask) | (value << sh), (reg & 3u) == 2u);
                                r3 = select(r3, (r3 & mask) | (value << sh), (reg & 3u) == 3u);
                            } else if (f4 == 2u) {
                                let vm = w_pit.vga_mode;
                                if s0 != 0xA000u || (vm != 1u && vm != 2u) { exit_reason = 2u; break; }
                                let off = (g9(f12, r0,r1,r2,r3,r4,r5,r6,r7) + uy) & 65535u;
                                let byte = g10b(f8, true, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                                if vm == 1u { vga13_w8(off, byte); }
                                else {
                                    let mm = w_pit.vga_mm32;
                                    vga_vram[off] = (vga_vram[off] & ~mm) | ((byte * 0x01010101u) & mm);
                                }
                                ip = (ip + ilen) & 65535u;
                            } else if (f4 == 3u) {
                                // Batched REP MOVSB(0)/MOVSW(1)/STOSB(2)/STOSW(3)
                                if (r1 == 0u) {
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((flags & F_DF) != 0u) {
                                    exit_reason = 2u; break;
                                } else {
                                    let is_w = (f8 & 1u) != 0u;
                                    let sz = select(1u, 2u, is_w);
                                    let rem_c = select(1u, (tgt_cyc - blk_cyc + 2u) / 3u, tgt_cyc > blk_cyc);
                                    let batch = min(r1, min(rem_c, 256u));
                                    let nb = batch * sz;
                                    let dp0 = ((s0 << 4u) + r7) & 0xFFFFFu;
                                    let vm = w_pit.vga_mode;
                                    if (r7 + nb > 0x10000u) { exit_reason = 2u; break; }
                                    if (f8 < 2u) {
                                        let sp0 = ((sv << 4u) + r6) & 0xFFFFFu;
                                        // VGA write mode 1 transfers the four source latches.
                                        // Read in guest order so forward overlap propagates.
                                        if (vm == 3u) & !is_w & (r6 + nb <= 0x10000u)
                                            & (sp0 >= 0xA0000u) & (sp0 + nb <= 0xB0000u)
                                            & (dp0 >= 0xA0000u) & (dp0 + nb <= 0xB0000u) {
                                            let mm = w_pit.vga_mm32;
                                            var latch = 0u;
                                            for (var k = 0u; k < nb; k++) {
                                                latch = vga_vram[sp0 - 0xA0000u + k];
                                                let dst = dp0 - 0xA0000u + k;
                                                vga_vram[dst] = (vga_vram[dst] & ~mm) | (latch & mm);
                                            }
                                            st.vga_latch = latch;
                                            w_pit.polls_3da = 0u;
                                        } else if ((r6 + nb > 0x10000u) | ((sp0 + nb > 0xA0000u) & ((sp0 < 0xC0000u) | (sp0 + nb > 0x100000u)))) {
                                            exit_reason = 2u; break;
                                        } else if ((dp0 + nb <= 0xA0000u) | ((dp0 >= 0xD0000u) & (dp0 + nb <= 0xE0000u))) {
                                            if (is_code_range(dp0, nb)) { exit_reason = 2u; break; }
                                            copy_ram(sp0, dp0, nb, sz);
                                        } else if ((dp0 >= 0xA0000u) & (dp0 + nb <= 0xB0000u) & ((vm == 1u) | (vm == 2u))) {
                                            let base_v = dp0 - 0xA0000u; let mm = w_pit.vga_mm32;
                                            for (var k: u32 = 0u; k < nb; k = k + 1u) {
                                                let b = m_r8(sp0 + k);
                                                if (vm == 1u) { vga13_w8(base_v + k, b); }
                                                else { vga_vram[base_v + k] = (vga_vram[base_v + k] & ~mm) | ((b * 0x01010101u) & mm); }
                                            }
                                        } else { exit_reason = 2u; break; }
                                        r6 = (r6 + nb) & 0xFFFFu;
                                    } else {
                                        let al = r0 & 0xFFu; let ah = (r0 >> 8u) & 0xFFu;
                                        if ((dp0 + nb <= 0xA0000u) | ((dp0 >= 0xD0000u) & (dp0 + nb <= 0xE0000u))) {
                                            if (is_code_range(dp0, nb)) { exit_reason = 2u; break; }
                                            var k = 0u;
                                            if (dp0 & 3u) == 0u {
                                                let pair = select(al * 0x01010101u, (r0 & 0xffffu) * 0x10001u, is_w);
                                                for (; k + 4u <= nb; k += 4u) { mem[(dp0 + k) >> 2u] = pair; }
                                            }
                                            for (; k < nb; k += sz) {
                                                if (is_w) { m_w16(dp0 + k, r0); } else { m_w8(dp0 + k, al); }
                                            }
                                        } else if ((dp0 >= 0xA0000u) & (dp0 + nb <= 0xB0000u) & ((vm == 1u) | (vm == 2u))) {
                                            let base_v = dp0 - 0xA0000u; let mm = w_pit.vga_mm32; let nmm = ~mm;
                                            let s0v = (al * 0x01010101u) & mm;
                                            let s1v = (select(al, ah, is_w) * 0x01010101u) & mm;
                                            if ((vm == 2u) & (nmm == 0u)) {
                                                var k: u32 = 0u;
                                                for (; k + 16u <= nb; k += 16u) {
                                                    let d = base_v + k;
                                                    vga_vram[d + 0u] = s0v; vga_vram[d + 1u] = s1v;
                                                    vga_vram[d + 2u] = s0v; vga_vram[d + 3u] = s1v;
                                                    vga_vram[d + 4u] = s0v; vga_vram[d + 5u] = s1v;
                                                    vga_vram[d + 6u] = s0v; vga_vram[d + 7u] = s1v;
                                                    vga_vram[d + 8u] = s0v; vga_vram[d + 9u] = s1v;
                                                    vga_vram[d + 10u] = s0v; vga_vram[d + 11u] = s1v;
                                                    vga_vram[d + 12u] = s0v; vga_vram[d + 13u] = s1v;
                                                    vga_vram[d + 14u] = s0v; vga_vram[d + 15u] = s1v;
                                                }
                                                for (; k + 4u <= nb; k = k + 4u) {
                                                    vga_vram[base_v + k] = s0v;
                                                    vga_vram[base_v + k + 1u] = s1v;
                                                    vga_vram[base_v + k + 2u] = s0v;
                                                    vga_vram[base_v + k + 3u] = s1v;
                                                }
                                                for (; k < nb; k = k + sz) {
                                                    vga_vram[base_v + k] = s0v;
                                                    if (is_w) { vga_vram[base_v + k + 1u] = s1v; }
                                                }
                                            } else {
                                                for (var k: u32 = 0u; k < nb; k = k + sz) {
                                                    if (vm == 1u) {
                                                        if (is_w) { vga13_w16(base_v + k, r0 & 0xFFFFu); } else { vga13_w8(base_v + k, al); }
                                                    } else {
                                                        vga_vram[base_v + k] = (vga_vram[base_v + k] & nmm) | s0v;
                                                        if (is_w) { vga_vram[base_v + k + 1u] = (vga_vram[base_v + k + 1u] & nmm) | s1v; }
                                                    }
                                                }
                                            }
                                        } else { exit_reason = 2u; break; }
                                    }
                                    r7 = (r7 + nb) & 0xFFFFu;
                                    r1 = (r1 - batch) & 0xFFFFu;
                                    if (r1 == 0u) { ip = (ip + ilen) & 0xFFFFu; }
                                    icnt = batch; cyc = batch * 3u;
                                }
                            } else if (f4 == 4u) {
                                // Inline VGA OUT DX, AL (f8==0) / OUT DX, AX (f8==1)
                                let port = r2; let al = r0 & 0xFFu; let ah = (r0 >> 8u) & 0xFFu;
                                let is_ax = f8 != 0u;
                                if ((port == 0x3C4u) | ((port == 0x3C5u) & !is_ax)) {
                                    if (port == 0x3C4u) { st.vga_seq_idx = al & 7u; if (is_ax) { st.vga_sr[al & 7u] = ah; } }
                                    else { st.vga_sr[st.vga_seq_idx & 7u] = al; }
                                    update_vga_fast_mode();
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((port == 0x3CEu) | ((port == 0x3CFu) & !is_ax)) {
                                    if (port == 0x3CEu) { st.vga_gc_idx = al & 15u; if (is_ax & ((al & 15u) < 9u)) { st.vga_gc[al & 15u] = ah; } }
                                    else { let gi = st.vga_gc_idx & 15u; if (gi < 9u) { st.vga_gc[gi] = al; } }
                                    update_vga_fast_mode();
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((port == 0x3D4u) | (port == 0x3B4u) | (((port == 0x3D5u) | (port == 0x3B5u)) & !is_ax)) {
                                    if ((port == 0x3D4u) | (port == 0x3B4u)) { st.vga_crtc_idx = al & 0x1Fu; if (is_ax) { st.vga_cr[al & 0x1Fu] = ah; } }
                                    else { st.vga_cr[st.vga_crtc_idx & 0x1Fu] = al; }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((port == 0x3C0u) & !is_ax) {
                                    w_pit.polls_3da = 0u;
                                    if (st.vga_ac_ff == 0u) { st.vga_ac_idx = al & 0x3Fu; st.vga_ac_ff = 1u; }
                                    else { st.vga_ac[st.vga_ac_idx & 0x1Fu] = al; st.vga_ac_ff = 0u; }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if is_ax && port >= 0x530u && port <= 0x536u && (port & 1u) == 0u {
                                    // Stage EMS arguments here. Only the command port needs cold_step.
                                    if port == 0x530u { st.ems_arg_ax = r0; }
                                    else if port == 0x532u { st.ems_arg_bx = r0; }
                                    else if port == 0x534u { st.ems_arg_cx = r0; }
                                    else { st.ems_arg_dx = r0; }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((port == 0x3C7u) & !is_ax) {
                                    st.vga_dac_r_idx = al; st.vga_dac_r_sub = 0u; st.vga_dac_state = 3u;
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((port == 0x3C8u) & !is_ax) {
                                    w_pit.polls_3da = 0u;
                                    st.vga_dac_w_idx = al; st.vga_dac_w_sub = 0u; st.vga_dac_state = 0u;
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((port == 0x3C9u) & !is_ax) {
                                    w_pit.polls_3da = 0u;
                                    let idx = st.vga_dac_w_idx & 0xFFu;
                                    let sub = st.vga_dac_w_sub;
                                    let v6 = al & 0x3Fu;
                                    var c = st.vga_dac[idx];
                                    if (sub == 0u) { c = (c & 0x00FFFFu) | (v6 << 16u); st.vga_dac_w_sub = 1u; }
                                    else if (sub == 1u) { c = (c & 0xFF00FFu) | (v6 << 8u); st.vga_dac_w_sub = 2u; }
                                    else { c = (c & 0xFFFF00u) | v6; st.vga_dac_w_sub = 0u; st.vga_dac_w_idx = (idx + 1u) & 0xFFu; }
                                    st.vga_dac[idx] = c;
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else {
                                    exit_reason = 2u; break;
                                }
                            } else if (f4 == 5u) {
                                // IRET
                                let sp_p = (ss_base + r4) & 0xFFFFFu;
                                if ((r4 > 0xFFF9u) | ((sp_p & 1u) != 0u) | ((sp_p > 0x9FFFAu) & (sp_p < 0xC0000u)) | (sp_p > 0xFFFFAu)) { exit_reason = 2u; break; }
                                let nfl = (m_r16a(sp_p + 4u) & 0x0FD5u) | 0x0002u;
                                if (((nfl & F_TF) != 0u) | (((nfl & F_IF) != 0u) & ((st.pic_irr & (~(st.pic_imr & 0xFFu) & 0xFFu)) != 0u))) { exit_reason = 2u; break; }
                                ip = m_r16a(sp_p); let ncs = m_r16a(sp_p + 2u);
                                r4 = (r4 + 6u) & 0xFFFFu;
                                s1 = ncs; cs_base = ncs << 4u; flags = nfl;
                            } else if (f4 == 6u) {
                                // OUT 0x20, AL (PIC EOI)
                                if ((f8 == 1u) & ((uy & 0xFFu) == 0x20u) & ((r0 & 0xFFu) == 0x20u)) {
                                    let isr = st.pic_isr;
                                    if (isr != 0u) { st.pic_isr = isr & (isr - 1u); }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else {
                                    exit_reason = 2u; break;
                                }
                            } else if (f4 == 7u) {
                                // Single-step MOVSB(0), MOVSW(1), STOSB(2), STOSW(3), LODSB(4), LODSW(5)
                                let is_w = (f8 & 1u) != 0u;
                                let sz = select(1u, 2u, is_w);
                                let step_d = select(sz, (0x10000u - sz) & 0xFFFFu, (flags & F_DF) != 0u);
                                if (f8 >= 4u) {
                                    let sp0 = ((sv << 4u) + r6) & 0xFFFFFu;
                                    if ((is_w & (r6 == 0xFFFFu)) | ((sp0 + sz > 0xA0000u) & ((sp0 < 0xC0000u) | (sp0 + sz > 0x100000u)))) {
                                        exit_reason = 2u; break;
                                    }
                                    if (is_w) { r0 = m_r16(sp0); } else { r0 = (r0 & 0xFF00u) | m_r8(sp0); }
                                    r6 = (r6 + step_d) & 0xFFFFu;
                                } else {
                                    let dp0 = ((s0 << 4u) + r7) & 0xFFFFFu;
                                    let vm = w_pit.vga_mode;
                                    if (is_w & (r7 == 0xFFFFu)) { exit_reason = 2u; break; }
                                    var v: u32 = r0 & 0xFFFFu;
                                    if (f8 < 2u) {
                                        let sp0 = ((sv << 4u) + r6) & 0xFFFFFu;
                                        if ((is_w & (r6 == 0xFFFFu)) | ((sp0 + sz > 0xA0000u) & ((sp0 < 0xC0000u) | (sp0 + sz > 0x100000u)))) {
                                            exit_reason = 2u; break;
                                        }
                                        v = select(m_r8(sp0), m_r16(sp0), is_w);
                                    }
                                    if ((dp0 + sz <= 0xA0000u) | ((dp0 >= 0xD0000u) & (dp0 + sz <= 0xE0000u))) {
                                        if (is_code_range(dp0, sz)) { exit_reason = 2u; break; }
                                        if (is_w) { m_w16(dp0, v); } else { m_w8(dp0, v); }
                                    } else if ((dp0 >= 0xA0000u) & (dp0 + sz <= 0xB0000u) & ((vm == 1u) | (vm == 2u))) {
                                        let voff = dp0 - 0xA0000u;
                                        if (vm == 1u) {
                                            if (is_w) { vga13_w16(voff, v); } else { vga13_w8(voff, v); }
                                        } else {
                                            let mm = w_pit.vga_mm32; let nmm = ~mm;
                                            vga_vram[voff] = (vga_vram[voff] & nmm) | (((v & 0xFFu) * 0x01010101u) & mm);
                                            if (is_w) { vga_vram[voff + 1u] = (vga_vram[voff + 1u] & nmm) | ((((v >> 8u) & 0xFFu) * 0x01010101u) & mm); }
                                        }
                                    } else if ((dp0 >= 0xB8000u) & (dp0 + sz <= 0xC0000u) & (vm == 4u) & (!is_w | ((dp0 & 1u) == 0u))) {
                                        let voff = (dp0 - 0xB8000u) >> 1u;
                                        if (is_w) {
                                            vga_vram[voff] = (vga_vram[voff] & 0xFFFF0000u) | (v & 0xFFFFu);
                                        } else {
                                            let sh = (dp0 & 1u) * 8u;
                                            vga_vram[voff] = (vga_vram[voff] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
                                        }
                                    } else { exit_reason = 2u; break; }
                                    if (f8 < 2u) { r6 = (r6 + step_d) & 0xFFFFu; }
                                    r7 = (r7 + step_d) & 0xFFFFu;
                                }
                                ip = (ip + ilen) & 0xFFFFu;
                            } else if (f4 == 8u) {
                                // Inline INT imm8 (non-idle vectors: INT 33h, INT 1Ch, INT 34h..3Dh, INT 21h, etc.)
                                let nsp = (r4 - 6u) & 0xFFFFu;
                                let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if (r4 < 6u || sp_p + 6u > 0xA0000u || is_code_range(sp_p, 6u)) { exit_reason = 2u; break; }
                                m_w16(sp_p + 4u, (flags & 0x0FD5u) | 0x0002u);
                                m_w16(sp_p + 2u, s1);
                                m_w16(sp_p, (ip + ilen) & 0xFFFFu);
                                r4 = nsp;
                                flags = flags & ~(F_IF | F_TF);
                                let vec = uy & 0xFFu;
                                ip = m_r16(vec * 4u);
                                let ncs = m_r16(vec * 4u + 2u);
                                s1 = ncs; cs_base = ncs << 4u;
                            } else if (f4 == 9u) {
                                // Inline IN AL, DX (f8==0) / IN AX, DX (f8==1): VGA 0x3DA/0x3BA, gameport 0x201, AdLib 0x388, mouse 0x510..0x518, EMS 0x530..0x536
                                let port = r2;
                                if ((f8 == 0u) & ((port == 0x3DAu) | (port == 0x3BAu))) {
                                    st.vga_ac_ff = 0u;
                                    w_pit.vga_hb = w_pit.vga_hb + 1u;
                                    let cps_s = max(st.fs_cps, 1u);
                                    let beam = (st.vga_status1 + (blk_cyc / cps_s)) % 800u;
                                    let in_vs = beam >= 750u;
                                    let in_hb = select(0u, 1u, ((w_pit.vga_hb & 15u) >= 8u) | in_vs);
                                    r0 = (r0 & 0xFF00u) | select(0u, 8u, in_vs) | in_hb;
                                    ip = (ip + ilen) & 0xFFFFu;
                                    w_pit.polls_3da = w_pit.polls_3da + 1u;
                                    if (w_pit.polls_3da >= 16u) {
                                        let need_s = select(750u - beam, 800u - beam, in_vs);
                                        // Advance the PIT without charging idle retrace waits to Auto.
                                        let jump_c = min(tgt_cyc - blk_cyc, need_s * cps_s);
                                        excluded_cycles += jump_c;
                                        blk_cyc += jump_c;
                                        w_pit.polls_3da = 0u;
                                    }
                                } else if ((f8 == 0u) & (port == 0x3CFu)) {
                                    r0 = (r0 & 0xFF00u) | (st.vga_gc[st.vga_gc_idx & 15u] & 255u);
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((f8 == 0u) & (port == 0x3C9u)) {
                                    let idx = st.vga_dac_r_idx & 255u;
                                    let sub = st.vga_dac_r_sub;
                                    let channel = (st.vga_dac[idx] >> (16u - 8u * sub)) & 63u;
                                    r0 = (r0 & 0xFF00u) | channel;
                                    st.vga_dac_r_sub = select(sub + 1u, 0u, sub == 2u);
                                    if (sub == 2u) { st.vga_dac_r_idx = (idx + 1u) & 255u; }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((f8 == 0u) & ((port == 0x201u) | (port == 0x388u))) {
                                    r0 = (r0 & 0xFF00u) | 0xFFu;
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((f8 == 1u) & (port >= 0x510u) & (port <= 0x518u) & ((port & 1u) == 0u)) {
                                    if (port == 0x510u) { r0 = u32(st.mouse_x) & 0xFFFFu; }
                                    else if (port == 0x512u) { r0 = u32(st.mouse_y) & 0xFFFFu; }
                                    else if (port == 0x514u) { r0 = st.mouse_buttons & 0xFFFFu; }
                                    else if (port == 0x516u) { r0 = u32(st.mouse_mickey_x) & 0xFFFFu; st.mouse_mickey_x = 0; }
                                    else { r0 = u32(st.mouse_mickey_y) & 0xFFFFu; st.mouse_mickey_y = 0; }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else if ((f8 == 1u) & (port >= 0x530u) & (port <= 0x536u) & ((port & 1u) == 0u)) {
                                    if (port == 0x530u) { r0 = st.ems_res_ax & 0xFFFFu; }
                                    else if (port == 0x532u) { r0 = st.ems_res_bx & 0xFFFFu; }
                                    else if (port == 0x534u) { r0 = st.ems_res_cx & 0xFFFFu; }
                                    else { r0 = st.ems_res_dx & 0xFFFFu; }
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else {
                                    exit_reason = 2u; break;
                                }
                            } else if (f4 == 11u) {
                                // PUSHA saves the original SP. POPA skips its slot.
                                let sp = select(r4 - 16u, r4, f8 != 0u);
                                let base = (ss_base + sp) & 0xFFFFFu;
                                if (sp > 0xFFF0u) | ((sp & 1u) != 0u) | (base > 0x9FFF0u) {
                                    exit_reason = 2u; break;
                                }
                                if f8 == 0u {
                                    if is_code_range(base, 16u) { exit_reason = 2u; break; }
                                    m_w16a(base, r7);       m_w16a(base + 2u, r6);
                                    m_w16a(base + 4u, r5);  m_w16a(base + 6u, r4);
                                    m_w16a(base + 8u, r3);  m_w16a(base + 10u, r2);
                                    m_w16a(base + 12u, r1); m_w16a(base + 14u, r0);
                                    r4 = sp;
                                } else {
                                    r7 = m_r16a(base);       r6 = m_r16a(base + 2u);
                                    r5 = m_r16a(base + 4u);
                                    r3 = m_r16a(base + 8u);  r2 = m_r16a(base + 10u);
                                    r1 = m_r16a(base + 12u); r0 = m_r16a(base + 14u);
                                    r4 = (sp + 16u) & 0xFFFFu;
                                }
                                ip = (ip + ilen) & 0xFFFFu;
                            } else if (f4 == 10u) {
                                // Batched REPNE SCASB (f8==0) / REPE SCASB (f8==1)
                                if (r1 == 0u) {
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else {
                                    let es_base = s0 << 4u;
                                    let df_neg = (flags & F_DF) != 0u;
                                    let rem_c = max(1u, (tgt_cyc - blk_cyc) / 3u);
                                    let max_nw = select(0x10000u - r7, r7 + 1u, df_neg);
                                    let n = min(r1, min(min(rem_c, 256u), max_nw));
                                    let dp0 = (es_base + r7) & 0xFFFFFu;
                                    if (df_neg & (dp0 < (n - 1u))) { exit_reason = 2u; break; }
                                    let dp_lo = select(dp0, dp0 - (n - 1u), df_neg);
                                    let dp_hi = select(dp0 + (n - 1u), dp0, df_neg);
                                    if (((dp_lo < 0xA0000u) & (dp_hi >= 0xA0000u)) | ((dp_lo >= 0xA0000u) & (dp_lo < 0xC0000u)) | (dp_hi >= 0x100000u)) {
                                        exit_reason = 2u; break;
                                    }
                                    let al = r0 & 0xFFu;
                                    let stop_eq = (f8 == 0u);
                                    var done_n: u32 = 0u;
                                    var last_b: u32 = 0u;
                                    var stopped = false;
                                    var cur_p = dp0;
                                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                                        let b = m_r8(cur_p);
                                        last_b = b;
                                        done_n = k + 1u;
                                        if ((al == b) == stop_eq) { stopped = true; break; }
                                        cur_p = select(cur_p + 1u, cur_p - 1u, df_neg);
                                    }
                                    flags = alu_flags(5u, al, last_b, (al - last_b) & 0xFFu, 0u, 0xFFu, 0x80u, 1u, flags);
                                    r1 = (r1 - done_n) & 0xFFFFu;
                                    r7 = select((r7 + done_n) & 0xFFFFu, (r7 - done_n) & 0xFFFFu, df_neg);
                                    if (stopped | (r1 == 0u)) { ip = (ip + ilen) & 0xFFFFu; }
                                    icnt = done_n; cyc = done_n * 3u;
                                }
                            } else {
                                exit_reason = 2u;
                            }
                        }
                        case 1u, 2u, 3u: {
                            // SHL (1), SHR (2), SAR (3)
                            let ms = select(0xFFFFu, 0xFFu, is8);
                            let ss = select(0x8000u, 0x80u, is8);
                            let wid = select(16u, 8u, is8);
                            let cnt = select(r1 & 0x1Fu, uy & 0x1Fu, (ux & 0x10000u) != 0u);
                            if (cnt >= wid) { exit_reason = 2u; break; }
                            if (cnt != 0u) {
                                let v = g10b(f4, is8, r0, r1, r2, r3, r4, r5, r6, r7, r9);
                                let sfill = select(0u, ms << (wid - cnt), (rop == 3u) & ((v & ss) != 0u));
                                let res = select(((v >> cnt) | sfill) & ms, (v << cnt) & ms, rop == 1u);
                                let m8 = select(0xFF00u, 0x00FFu, (f4 & 4u) != 0u);
                                let v8 = select(res, res << 8u, (f4 & 4u) != 0u);
                                let bi = f4 & 3u;
                                r0 = select(r0, select(res, (r0 & m8) | v8, is8), select(f4 == 0u, bi == 0u && f4 < 8u, is8));
                                r1 = select(r1, select(res, (r1 & m8) | v8, is8), select(f4 == 1u, bi == 1u && f4 < 8u, is8));
                                r2 = select(r2, select(res, (r2 & m8) | v8, is8), select(f4 == 2u, bi == 2u && f4 < 8u, is8));
                                r3 = select(r3, select(res, (r3 & m8) | v8, is8), select(f4 == 3u, bi == 3u && f4 < 8u, is8));
                                r4 = select(r4, res, !is8 && f4 == 4u); r5 = select(r5, res, !is8 && f4 == 5u);
                                r6 = select(r6, res, !is8 && f4 == 6u); r7 = select(r7, res, !is8 && f4 == 7u);
                                if (((ux >> 24u) & 3u) != 0u) {
                                    let cf_b = select((v >> (cnt - 1u)) & 1u, (v >> (wid - cnt)) & 1u, rop == 1u);
                                    let of_b = select((rop == 2u) && (cnt == 1u) && ((v & ss) != 0u), (((res >> (wid - 1u)) ^ cf_b) & 1u) != 0u, rop == 1u);
                                    flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF))
                                          | select(0u, F_SF, (res & ss) != 0u) | select(0u, F_ZF, res == 0u)
                                          | select(0u, F_PF, (countOneBits(res & 0xFFu) & 1u) == 0u)
                                          | cf_b | select(0u, F_OF, of_b);
                                }
                            }
                            ip = (ip + ilen) & 0xFFFFu;
                        }
                        case 4u: {
                            // PUSH (0=1x r/sreg/imm, 1=2x PUSH, 2=Turbo C prologue, 3=PUSH r16 + CALL rel16)
                            spin_ip = 0xFFFFFFFFu;
                            if (f4 == 0u) {
                                let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                let pv = select(select(g14(f8, r0,r1,r2,r3,r4,r5,r6,r7, s0,s1,s2,s3), uy & 0xFFFFu, f8 == 14u), (flags & 0x0FD5u) | 0x0002u, f8 == 15u);
                                m_w16a(sp_p, pv); r4 = nsp;
                                ip = (ip + ilen) & 0xFFFFu;
                            } else if (f4 == 1u) {
                                let nsp = (r4 - 4u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((r4 < 4u) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > 0xFFCu) | ((sp_p & 1u) != 0u)) { exit_reason = 2u; break; }
                                let vA = g14(f8, r0,r1,r2,r3,r4,r5,r6,r7, s0,s1,s2,s3);
                                let vB = g14(f12, r0,r1,r2,r3,r4,r5,r6,r7, s0,s1,s2,s3);
                                if ((sp_p & 3u) == 0u) { mem[sp_p >> 2u] = (vB & 0xFFFFu) | ((vA & 0xFFFFu) << 16u); }
                                else { m_w16a(sp_p + 2u, vA); m_w16a(sp_p, vB); }
                                r4 = nsp;
                                ip = (ip + ilen) & 0xFFFFu;
                            } else if (f4 == 3u) {
                                let nsp = (r4 - 4u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((r4 < 4u) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > 0xFFCu) | ((sp_p & 1u) != 0u)) { exit_reason = 2u; break; }
                                let vA = g14(f8, r0,r1,r2,r3,r4,r5,r6,r7, s0,s1,s2,s3);
                                let ret_ip = (ip + ilen) & 0xFFFFu;
                                if ((sp_p & 3u) == 0u) { mem[sp_p >> 2u] = ret_ip | ((vA & 0xFFFFu) << 16u); }
                                else { m_w16a(sp_p + 2u, vA); m_w16a(sp_p, ret_ip); }
                                r4 = nsp;
                                ip = (ret_ip + (uy & 0xFFFFu)) & 0xFFFFu;
                            } else if (f4 == 4u) {
                                // 80186/286 ENTER imm16, 0
                                let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                m_w16a(sp_p, r5);
                                r5 = nsp; r4 = (nsp - (uy & 0xFFFFu)) & 0xFFFFu;
                                ip = (ip + ilen) & 0xFFFFu;
                            } else {
                                let has_p2 = (ux & 0x10000u) != 0u;
                                let need = select(2u, 4u, has_p2);
                                let nsp = (r4 - need) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((r4 < need) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > (0x1000u - need)) | ((sp_p & 1u) != 0u)) { exit_reason = 2u; break; }
                                let bp_new = (r4 - 2u) & 0xFFFFu; let old_bp = r5;
                                if (has_p2) {
                                    let vA = select(g9(f8, r0,r1,r2,r3,r4,r5,r6,r7), bp_new, f8 == 5u);
                                    if ((sp_p & 3u) == 0u) { mem[sp_p >> 2u] = (vA & 0xFFFFu) | ((old_bp & 0xFFFFu) << 16u); }
                                    else { m_w16a(sp_p + 2u, old_bp); m_w16a(sp_p, vA); }
                                } else { m_w16a(sp_p, old_bp); }
                                r5 = bp_new; r4 = nsp;
                                ip = (ip + ilen) & 0xFFFFu;
                            }
                        }
                        case 5u: {
                            // POP (0=1x r/ES/DS, 1=2x POP, 2=2x POP + CALL rel16, 3=LEAVE)
                            spin_ip = 0xFFFFFFFFu;
                            if (f4 == 0u) {
                                let sp_p = (ss_base + r4) & 0xFFFFFu;
                                if ((r4 == 0xFFFFu) | ((sp_p & 3u) == 3u) | ((sp_p >= 0x9FFFFu) & (sp_p < 0xC0000u)) | (sp_p >= 0xFFFFFu)) { exit_reason = 2u; break; }
                                let pv = m_r16a(sp_p); r4 = (r4 + 2u) & 0xFFFFu;
                                r0 = select(r0, pv, f8 == 0u); r1 = select(r1, pv, f8 == 1u); r2 = select(r2, pv, f8 == 2u); r3 = select(r3, pv, f8 == 3u);
                                r5 = select(r5, pv, f8 == 5u); r6 = select(r6, pv, f8 == 6u); r7 = select(r7, pv, f8 == 7u);
                                s0 = select(s0, pv, f8 == 10u); s3 = select(s3, pv, f8 == 13u);
                                ip = (ip + ilen) & 0xFFFFu;
                            } else if (f4 == 3u) {
                                // 80186/286 LEAVE
                                let sp0 = r5; let sp_p = (ss_base + sp0) & 0xFFFFFu;
                                if ((sp0 == 0xFFFFu) | ((sp_p & 3u) == 3u) | ((sp_p >= 0x9FFFFu) & (sp_p < 0xC0000u)) | (sp_p >= 0xFFFFFu)) { exit_reason = 2u; break; }
                                r5 = m_r16a(sp_p); r4 = (sp0 + 2u) & 0xFFFFu;
                                ip = (ip + ilen) & 0xFFFFu;
                            } else {
                                let sp_p = (ss_base + r4) & 0xFFFFFu;
                                if (f4 == 2u) {
                                    if ((r4 > 0xFFFCu) | ((sp_p & 1u) != 0u) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > 0xFFCu)) { exit_reason = 2u; break; }
                                } else {
                                    if ((r4 > 0xFFFCu) | ((sp_p & 1u) != 0u) | ((sp_p > 0x9FFFCu) & (sp_p < 0xC0000u)) | (sp_p > 0xFFFFCu)) { exit_reason = 2u; break; }
                                }
                                var vA: u32 = 0u; var vB: u32 = 0u;
                                if ((sp_p & 3u) == 0u) { let w = mem[sp_p >> 2u]; vA = w & 0xFFFFu; vB = w >> 16u; }
                                else { vA = m_r16a(sp_p); vB = m_r16a(sp_p + 2u); }
                                let ret_ip = (ip + ilen) & 0xFFFFu;
                                if (f4 == 2u) {
                                    m_w16a(sp_p + 2u, ret_ip);
                                    r4 = (r4 + 2u) & 0xFFFFu;
                                    ip = (ret_ip + (uy & 0xFFFFu)) & 0xFFFFu;
                                } else {
                                    r4 = (r4 + 4u) & 0xFFFFu;
                                    ip = ret_ip;
                                }
                                r0 = select(r0, vA, f8 == 0u); r1 = select(r1, vA, f8 == 1u); r2 = select(r2, vA, f8 == 2u); r3 = select(r3, vA, f8 == 3u);
                                r5 = select(r5, vA, f8 == 5u); r6 = select(r6, vA, f8 == 6u); r7 = select(r7, vA, f8 == 7u);
                                s0 = select(s0, vA, f8 == 10u); s3 = select(s3, vA, f8 == 13u);
                                r0 = select(r0, vB, f12 == 0u); r1 = select(r1, vB, f12 == 1u); r2 = select(r2, vB, f12 == 2u); r3 = select(r3, vB, f12 == 3u);
                                r5 = select(r5, vB, f12 == 5u); r6 = select(r6, vB, f12 == 6u); r7 = select(r7, vB, f12 == 7u);
                                s0 = select(s0, vB, f12 == 10u); s3 = select(s3, vB, f12 == 13u);
                            }
                        }
                        case 6u: {
                            // CALL rel16 (f4=0) / CALL FAR (f4=1) / JMP FAR (f4=2)
                            spin_ip = 0xFFFFFFFFu;
                            if (f4 == 0u) {
                                let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                let ret_ip = (ip + ilen) & 0xFFFFu;
                                m_w16a(sp_p, ret_ip); r4 = nsp;
                                ip = (ret_ip + (uy & 0xFFFFu)) & 0xFFFFu;
                            } else {
                                if (f4 == 1u) {
                                    let nsp = (r4 - 4u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                    if ((r4 < 4u) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > 0xFFCu) | ((sp_p & 1u) != 0u)) { exit_reason = 2u; break; }
                                    let ret_ip = (ip + ilen) & 0xFFFFu;
                                    if ((sp_p & 3u) == 0u) { mem[sp_p >> 2u] = ret_ip | (s1 << 16u); }
                                    else { m_w16a(sp_p + 2u, s1); m_w16a(sp_p, ret_ip); }
                                    r4 = nsp;
                                }
                                let ncs = uy >> 16u;
                                ip = uy & 0xFFFFu; s1 = ncs; cs_base = ncs << 4u;
                            }
                        }
                        case 7u: {
                            // RET / RETF [imm16] / Turbo C Epilogue
                            spin_ip = 0xFFFFFFFFu;
                            let is_far = (f4 & 1u) != 0u;
                            let pop_bp = (f4 & 2u) != 0u;
                            let mov_sp = (f4 & 4u) != 0u;
                            let sp0 = select(r4, r5, mov_sp);
                            let need = 2u + select(0u, 2u, is_far) + select(0u, 2u, pop_bp);
                            let sp_p = (ss_base + sp0) & 0xFFFFFu;
                            let al_bad = select((sp_p & 3u) == 3u, (sp_p & 1u) != 0u, need > 2u);
                            if ((sp0 > (0x10000u - need)) | al_bad | ((sp_p > (0xA0000u - need)) & (sp_p < 0xC0000u)) | (sp_p > (0x100000u - need))) { exit_reason = 2u; break; }
                            var cur_p = sp_p;
                            if (pop_bp) { r5 = m_r16a(cur_p); cur_p = cur_p + 2u; }
                            ip = m_r16a(cur_p);
                            if (is_far) { let ncs = m_r16a(cur_p + 2u); s1 = ncs; cs_base = ncs << 4u; }
                            r4 = (sp0 + need + (uy & 0xFFFFu)) & 0xFFFFu;
                        }
                        case 8u: {
                            // Misc Reg Ops: 0=XCHG AX,r; 1=CBW; 2=CWD; 3=MOV r,sr; 4=MOV sr,r; 5=CLC/STC/CLD/STD; 6=MOV+MOV sr; 7=2x MOV8
                            switch (f4) {
                                case 0u: {
                                    let tmp = r0; let vr = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                    r0 = vr;
                                    r1 = select(r1, tmp, f8 == 1u); r2 = select(r2, tmp, f8 == 2u); r3 = select(r3, tmp, f8 == 3u);
                                    r4 = select(r4, tmp, f8 == 4u); r5 = select(r5, tmp, f8 == 5u); r6 = select(r6, tmp, f8 == 6u); r7 = select(r7, tmp, f8 == 7u);
                                }
                                case 1u: { r0 = select(r0 & 0xFFu, (r0 & 0xFFu) | 0xFF00u, (r0 & 0x80u) != 0u); }
                                case 2u: { r2 = select(0u, 0xFFFFu, (r0 & 0x8000u) != 0u); }
                                case 3u: {
                                    let v = select(select(s0, s1, (f12 & 1u) != 0u), select(s2, s3, (f12 & 1u) != 0u), (f12 & 2u) != 0u);
                                    r0 = select(r0, v, f8 == 0u); r1 = select(r1, v, f8 == 1u); r2 = select(r2, v, f8 == 2u); r3 = select(r3, v, f8 == 3u);
                                    r4 = select(r4, v, f8 == 4u); r5 = select(r5, v, f8 == 5u); r6 = select(r6, v, f8 == 6u); r7 = select(r7, v, f8 == 7u);
                                }
                                case 4u: {
                                    let v = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                    s0 = select(s0, v, f12 == 0u); s3 = select(s3, v, f12 != 0u);
                                    spin_ip = 0xFFFFFFFFu;
                                }
                                case 5u: {
                                    if (f8 == 0u) { flags = flags & ~F_CF; }
                                    else if (f8 == 1u) { flags = flags | F_CF; }
                                    else if (f8 == 2u) { flags = flags & ~F_DF; }
                                    else if (f8 == 3u) { flags = flags | F_DF; }
                                    else if (f8 == 4u) { flags = flags & ~F_IF; }
                                    else if (f8 == 6u) { flags ^= F_CF; }
                                    else {
                                        if ((st.pic_irr & (~(st.pic_imr & 0xFFu) & 0xFFu)) != 0u) { exit_reason = 2u; break; }
                                        flags = flags | F_IF;
                                    }
                                }
                                case 6u: {
                                    let vB = g9(f12, r0,r1,r2,r3,r4,r5,r6,r7);
                                    r0 = select(r0, vB, f8 == 0u); r1 = select(r1, vB, f8 == 1u); r2 = select(r2, vB, f8 == 2u); r3 = select(r3, vB, f8 == 3u);
                                    r4 = select(r4, vB, f8 == 4u); r5 = select(r5, vB, f8 == 5u); r6 = select(r6, vB, f8 == 6u); r7 = select(r7, vB, f8 == 7u);
                                    let vC = g9(uy & 7u, r0,r1,r2,r3,r4,r5,r6,r7);
                                    let is_ds = (ux & 0x10000u) != 0u;
                                    s0 = select(vC, s0, is_ds); s3 = select(s3, vC, is_ds);
                                    spin_ip = 0xFFFFFFFFu;
                                }
                                case 7u: {
                                    let vB = g10b(f12, true, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                                    let mA = select(0xFF00u, 0x00FFu, (f8 & 4u) != 0u);
                                    let wA = select(vB, vB << 8u, (f8 & 4u) != 0u);
                                    let bA = f8 & 3u;
                                    r0 = select(r0, (r0 & mA) | wA, bA == 0u); r1 = select(r1, (r1 & mA) | wA, bA == 1u);
                                    r2 = select(r2, (r2 & mA) | wA, bA == 2u); r3 = select(r3, (r3 & mA) | wA, bA == 3u);
                                    let rC = (uy >> 8u) & 7u; let vC = uy & 0xFFu;
                                    let mC = select(0xFF00u, 0x00FFu, (rC & 4u) != 0u);
                                    let wC = select(vC, vC << 8u, (rC & 4u) != 0u);
                                    let bC = rC & 3u;
                                    r0 = select(r0, (r0 & mC) | wC, bC == 0u); r1 = select(r1, (r1 & mC) | wC, bC == 1u);
                                    r2 = select(r2, (r2 & mC) | wC, bC == 2u); r3 = select(r3, (r3 & mC) | wC, bC == 3u);
                                }
                                case 8u: {
                                    // MOV [ea], sreg
                                    if (ea == 0xFFFFu || !((p + 2u <= 0xA0000u) || (p >= 0xD0000u && p + 2u <= 0xE0000u)) || is_code_range(p, 2u)) { exit_reason = 2u; break; }
                                    let v = select(select(s0, s1, (f8 & 1u) != 0u), select(s2, s3, (f8 & 1u) != 0u), (f8 & 2u) != 0u);
                                    m_w16(p, v);
                                    spin_ip = 0xFFFFFFFFu;
                                }
                                default: { exit_reason = 2u; }
                            }
                            if (exit_reason == 0u) { ip = (ip + ilen) & 0xFFFFu; }
                        }
                        case 9u: {
                            // LOOP (f4==0) / JCXZ (f4==1)
                            var tk = false;
                            if (f4 == 0u) { r1 = (r1 - 1u) & 0xFFFFu; tk = (r1 != 0u); }
                            else { tk = (r1 == 0u); }
                            ip = (ip + select(ilen, uy >> 16u, tk)) & 0xFFFFu;
                        }
                        case 10u: {
                            // f4==0/1: LES/LDS; f4==2: MOV BX, f8 + MOV ES, f12 + MOV rD(uy&7), ES:[BX]; f4==3: MOV ES/DS, [ea]
                            spin_ip = 0xFFFFFFFFu;
                            if (f4 == 2u) {
                                let nbx = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                let nes = select(g9(f12, r0,r1,r2,r3,r4,r5,r6,r7), nbx, f12 == 3u);
                                let ep = ((nes << 4u) + nbx) & 0xFFFFFu;
                                let bad_e = select((nbx == 0xFFFFu) | ((ep & 3u) == 3u) | ((ep >= 0x9FFFFu) & (ep < 0xC0000u)) | (ep >= 0xFFFFFu), (ep >= 0xA0000u) & (ep < 0xC0000u),
                                    is8
                                );
                                if (bad_e) { exit_reason = 2u; break; }
                                let lv = (mem[ep >> 2u] >> ((ep & 3u) * 8u)) & select(0xFFFFu, 0xFFu, is8);
                                r3 = nbx; s0 = nes;
                                let rD = uy & 7u;
                                let lm8 = select(0xFF00u, 0x00FFu, (rD & 4u) != 0u);
                                let lv8 = select(lv, lv << 8u, (rD & 4u) != 0u);
                                let lbi = rD & 3u;
                                r0 = select(r0, select(lv, (r0 & lm8) | lv8, is8), select(rD == 0u, lbi == 0u, is8));
                                r1 = select(r1, select(lv, (r1 & lm8) | lv8, is8), select(rD == 1u, lbi == 1u, is8));
                                r2 = select(r2, select(lv, (r2 & lm8) | lv8, is8), select(rD == 2u, lbi == 2u, is8));
                                r3 = select(r3, select(lv, (r3 & lm8) | lv8, is8), select(rD == 3u, lbi == 3u, is8));
                                r4 = select(r4, lv, !is8 && rD == 4u); r5 = select(r5, lv, !is8 && rD == 5u);
                                r6 = select(r6, lv, !is8 && rD == 6u); r7 = select(r7, lv, !is8 && rD == 7u);
                            } else if (f4 == 3u) {
                                if ((ea == 0xFFFFu) | ((p >= 0x9FFFFu) & (p < 0xC0000u)) | (p >= 0xFFFFFu)) { exit_reason = 2u; break; }
                                let lv = m_r16(p);
                                s0 = select(s0, lv, f8 == 0u); s3 = select(s3, lv, f8 == 3u);
                            } else {
                                if ((ea >= 0xFFFDu) | ((p >= 0x9FFFDu) & (p < 0xC0000u)) | (p >= 0xFFFFDu)) { exit_reason = 2u; break; }
                                let lo = m_r16(p); let hi = m_r16((p + 2u) & 0xFFFFFu);
                                r0 = select(r0, lo, f8 == 0u); r1 = select(r1, lo, f8 == 1u); r2 = select(r2, lo, f8 == 2u); r3 = select(r3, lo, f8 == 3u);
                                r4 = select(r4, lo, f8 == 4u); r5 = select(r5, lo, f8 == 5u); r6 = select(r6, lo, f8 == 6u); r7 = select(r7, lo, f8 == 7u);
                                s0 = select(hi, s0, f4 != 0u); s3 = select(s3, hi, f4 != 0u);
                            }
                            ip = (ip + ilen) & 0xFFFFu;
                        }
                        case 11u: {
                            // f4==0: SHL rA,1 + RCL rB,1; f4==1: RCL rA,1; f4==2: RCR rA,1; f4==3: RCL rA,1 + RCL rB,1
                            let va = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                            if (f4 == 0u) {
                                let vb = g9(f12, r0,r1,r2,r3,r4,r5,r6,r7);
                                let cf1 = (va >> 15u) & 1u; let lo = (va << 1u) & 0xFFFFu;
                                let cf2 = (vb >> 15u) & 1u; let hi = ((vb << 1u) | cf1) & 0xFFFFu;
                                r0 = select(r0, lo, f8 == 0u); r1 = select(r1, lo, f8 == 1u); r2 = select(r2, lo, f8 == 2u); r3 = select(r3, lo, f8 == 3u);
                                r4 = select(r4, lo, f8 == 4u); r5 = select(r5, lo, f8 == 5u); r6 = select(r6, lo, f8 == 6u); r7 = select(r7, lo, f8 == 7u);
                                r0 = select(r0, hi, f12 == 0u); r1 = select(r1, hi, f12 == 1u); r2 = select(r2, hi, f12 == 2u); r3 = select(r3, hi, f12 == 3u);
                                r4 = select(r4, hi, f12 == 4u); r5 = select(r5, hi, f12 == 5u); r6 = select(r6, hi, f12 == 6u); r7 = select(r7, hi, f12 == 7u);
                                let of_v = (((hi >> 15u) ^ cf2) & 1u) != 0u;
                                flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF)) | select(0u, F_SF, (lo & 0x8000u) != 0u)
                                      | select(0u, F_ZF, lo == 0u) | select(0u, F_PF, (countOneBits(lo & 0xFFu) & 1u) == 0u) | cf2 | select(0u, F_OF, of_v);
                            } else if (f4 == 3u) {
                                let cf0 = flags & 1u;
                                let cf1 = (va >> 15u) & 1u; let lo = ((va << 1u) | cf0) & 0xFFFFu;
                                let vb = select(g9(f12, r0,r1,r2,r3,r4,r5,r6,r7), lo, f12 == f8);
                                let cf2 = (vb >> 15u) & 1u; let hi = ((vb << 1u) | cf1) & 0xFFFFu;
                                r0 = select(r0, lo, f8 == 0u); r1 = select(r1, lo, f8 == 1u); r2 = select(r2, lo, f8 == 2u); r3 = select(r3, lo, f8 == 3u);
                                r4 = select(r4, lo, f8 == 4u); r5 = select(r5, lo, f8 == 5u); r6 = select(r6, lo, f8 == 6u); r7 = select(r7, lo, f8 == 7u);
                                r0 = select(r0, hi, f12 == 0u); r1 = select(r1, hi, f12 == 1u); r2 = select(r2, hi, f12 == 2u); r3 = select(r3, hi, f12 == 3u);
                                r4 = select(r4, hi, f12 == 4u); r5 = select(r5, hi, f12 == 5u); r6 = select(r6, hi, f12 == 6u); r7 = select(r7, hi, f12 == 7u);
                                let of_v = (((hi >> 15u) ^ cf2) & 1u) != 0u;
                                flags = (flags & ~(F_CF | F_OF)) | cf2 | select(0u, F_OF, of_v);
                            } else if (f4 >= 4u) {
                                // SHL(4) / SHR(5) / SAR(6) [ea], imm/CL
                                let sz = select(2u, 1u, is8);
                                let wid = select(16u, 8u, is8);
                                let ms = select(0xFFFFu, 0xFFu, is8);
                                let ss = select(0x8000u, 0x80u, is8);
                                let cnt = select(r1 & 0x1Fu, (uy >> 16u) & 0x1Fu, (ux & 0x10000u) != 0u);
                                if (cnt >= wid || (!is8 && ea == 0xFFFFu) || !((p + sz <= 0xA0000u) || (p >= 0xD0000u && p + sz <= 0xE0000u)) || is_code_range(p, sz)) {
                                    exit_reason = 2u; break;
                                }
                                if (cnt != 0u) {
                                    let v = select(m_r16(p), m_r8(p), is8);
                                    let sfill = select(0u, ms << (wid - cnt), (f4 == 6u) & ((v & ss) != 0u));
                                    let res = select(((v >> cnt) | sfill) & ms, (v << cnt) & ms, f4 == 4u);
                                    if (is8) { m_w8(p, res); } else { m_w16(p, res); }
                                    let cf_b = select((v >> (cnt - 1u)) & 1u, (v >> (wid - cnt)) & 1u, f4 == 4u);
                                    let of_b = select((f4 == 5u) && (cnt == 1u) && ((v & ss) != 0u), (((res >> (wid - 1u)) ^ cf_b) & 1u) != 0u, f4 == 4u);
                                    flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF))
                                          | select(0u, F_SF, (res & ss) != 0u) | select(0u, F_ZF, res == 0u)
                                          | select(0u, F_PF, (countOneBits(res & 0xFFu) & 1u) == 0u)
                                          | cf_b | select(0u, F_OF, of_b);
                                }
                                spin_ip = 0xFFFFFFFFu;
                            } else {
                                let cf0 = flags & 1u;
                                let is_l = (f4 == 1u);
                                let cf1 = select(va & 1u, (va >> 15u) & 1u, is_l);
                                let res = select((va >> 1u) | (cf0 << 15u), ((va << 1u) | cf0) & 0xFFFFu, is_l);
                                r0 = select(r0, res, f8 == 0u); r1 = select(r1, res, f8 == 1u); r2 = select(r2, res, f8 == 2u); r3 = select(r3, res, f8 == 3u);
                                r4 = select(r4, res, f8 == 4u); r5 = select(r5, res, f8 == 5u); r6 = select(r6, res, f8 == 6u); r7 = select(r7, res, f8 == 7u);
                                let of_v = select((((res >> 15u) ^ ((res >> 14u) & 1u)) & 1u) != 0u, (((res >> 15u) ^ cf1) & 1u) != 0u, is_l);
                                flags = (flags & ~(F_CF | F_OF)) | cf1 | select(0u, F_OF, of_v);
                            }
                            ip = (ip + ilen) & 0xFFFFu;
                        }
                        case 12u: {
                            // f4==0: 32-bit load; f4==1: 32-bit store; f4==2: MOV f12,ES:[BX+2]+PUSH BX+MOV BX,ES:[BX]; f4==3: 32-bit load+CALL rel16
                            if (f4 == 1u) {
                                if ((ea > 0xFFFCu) | (p > 0x9FFFCu)) { exit_reason = 2u; break; }
                                let lo = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                let hi = g9(f12, r0,r1,r2,r3,r4,r5,r6,r7);
                                if (is_code_range(p,4u)) {
                                    if (m_r16(p)!=lo) | (m_r16(p+2u)!=hi) {exit_reason=2u;break;}
                                } else {m_w32(p,(lo & 0xffffu) | (hi << 16u));}
                                spin_ip = 0xFFFFFFFFu;
                                ip = (ip + ilen) & 0xFFFFu;
                            } else {
                                if ((ea >= 0xFFFDu) | ((p & 1u) != 0u) | ((p > 0x9FFFCu) & (p < 0xC0000u)) | (p > 0xFFFFCu)) { exit_reason = 2u; break; }
                                if (f4 >= 2u) {
                                    let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                    if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                    var lo: u32 = 0u; var hi: u32 = 0u;
                                    if ((p & 3u) == 0u) { let w = mem[p >> 2u]; lo = w & 0xFFFFu; hi = w >> 16u; }
                                    else { lo = m_r16a(p); hi = m_r16a(p + 2u); }
                                    let ret_ip = (ip + ilen) & 0xFFFFu;
                                    if (f4 == 2u) {
                                        m_w16a(sp_p, r3); r4 = nsp; spin_ip = 0xFFFFFFFFu;
                                        r3 = lo;
                                        r0 = select(r0, hi, f12 == 0u); r1 = select(r1, hi, f12 == 1u); r2 = select(r2, hi, f12 == 2u);
                                        r5 = select(r5, hi, f12 == 5u); r6 = select(r6, hi, f12 == 6u); r7 = select(r7, hi, f12 == 7u);
                                        ip = ret_ip;
                                    } else {
                                        m_w16a(sp_p, ret_ip); r4 = nsp; spin_ip = 0xFFFFFFFFu;
                                        r0 = select(r0, lo, f8 == 0u); r1 = select(r1, lo, f8 == 1u); r2 = select(r2, lo, f8 == 2u); r3 = select(r3, lo, f8 == 3u);
                                        r5 = select(r5, lo, f8 == 5u); r6 = select(r6, lo, f8 == 6u); r7 = select(r7, lo, f8 == 7u);
                                        r0 = select(r0, hi, f12 == 0u); r1 = select(r1, hi, f12 == 1u); r2 = select(r2, hi, f12 == 2u); r3 = select(r3, hi, f12 == 3u);
                                        r5 = select(r5, hi, f12 == 5u); r6 = select(r6, hi, f12 == 6u); r7 = select(r7, hi, f12 == 7u);
                                        ip = (ret_ip + (uy >> 16u)) & 0xFFFFu;
                                    }
                                } else {
                                    var lo: u32 = 0u; var hi: u32 = 0u;
                                    if ((p & 3u) == 0u) { let w = mem[p >> 2u]; lo = w & 0xFFFFu; hi = w >> 16u; }
                                    else { lo = m_r16a(p); hi = m_r16a(p + 2u); }
                                    r0 = select(r0, lo, f8 == 0u); r1 = select(r1, lo, f8 == 1u); r2 = select(r2, lo, f8 == 2u); r3 = select(r3, lo, f8 == 3u);
                                    r4 = select(r4, lo, f8 == 4u); r5 = select(r5, lo, f8 == 5u); r6 = select(r6, lo, f8 == 6u); r7 = select(r7, lo, f8 == 7u);
                                    r0 = select(r0, hi, f12 == 0u); r1 = select(r1, hi, f12 == 1u); r2 = select(r2, hi, f12 == 2u); r3 = select(r3, hi, f12 == 3u);
                                    r4 = select(r4, hi, f12 == 4u); r5 = select(r5, hi, f12 == 5u); r6 = select(r6, hi, f12 == 6u); r7 = select(r7, hi, f12 == 7u);
                                    ip = (ip + ilen) & 0xFFFFu;
                                }
                            }
                        }
                        case 13u: {
                            // CALL/JMP/PUSH/CALL-FAR r16 or [ea]
                            spin_ip = 0xFFFFFFFFu;
                            let kind = f4 & 3u;
                            let is_mem = (f4 & 4u) != 0u;
                            if (kind == 3u) {
                                if (!is_mem | (ea >= 0xFFFDu) | ((p >= 0x9FFFDu) & (p < 0xC0000u)) | (p >= 0xFFFFDu)) { exit_reason = 2u; break; }
                                let nsp = (r4 - 4u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if ((r4 < 4u) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > 0xFFCu) | ((sp_p & 1u) != 0u)) { exit_reason = 2u; break; }
                                let new_ip = m_r16(p);
                                let new_cs = m_r16((p + 2u) & 0xFFFFFu);
                                let ret_ip = (ip + ilen) & 0xFFFFu;
                                if ((sp_p & 3u) == 0u) { mem[sp_p >> 2u] = ret_ip | (s1 << 16u); }
                                else { m_w16a(sp_p + 2u, s1); m_w16a(sp_p, ret_ip); }
                                r4 = nsp; ip = new_ip; s1 = new_cs; cs_base = new_cs << 4u;
                            } else {
                                var val = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                if (is_mem) {
                                    if ((ea == 0xFFFFu) | ((p >= 0x9FFFFu) & (p < 0xC0000u)) | (p >= 0xFFFFFu)) { exit_reason = 2u; break; }
                                    val = m_r16(p);
                                }
                                if (kind == 2u) {
                                    let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                    if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                    m_w16a(sp_p, val); r4 = nsp;
                                    ip = (ip + ilen) & 0xFFFFu;
                                } else {
                                    if (kind == 0u) {
                                        let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                        if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                        m_w16a(sp_p, (ip + ilen) & 0xFFFFu); r4 = nsp;
                                    }
                                    ip = val;
                                }
                            }
                        }
                        case 14u: {
                            // f4==0: PUSH rA+POP rB; f4==1..3: POP ES/DS+PUSH CS+PUSH ES/DS[+MOV ES+XCHG];
                            // f4==4: POP BX+MOV ES:[BX],f8+MOV ES:[BX+2],f12+RETF; f4==5: POP r+PUSH CS+PUSH r
                            spin_ip = 0xFFFFFFFFu;
                            if (f4 == 4u) {
                                let sp_p = (ss_base + r4) & 0xFFFFFu;
                                if ((r4 > 0xFFFAu) | ((sp_p & 1u) != 0u) | ((sp_p > 0x9FFFAu) & (sp_p < 0xC0000u)) | (sp_p > 0xFFFFAu)) { exit_reason = 2u; break; }
                                let nbx = m_r16a(sp_p);
                                let ep = ((s0 << 4u) + nbx) & 0xFFFFFu;
                                let epg = ep >> 12u;
                                if ((nbx >= 0xFFFDu) | ((ep & 1u) != 0u) | ((ep & 0xFFFu) > 0xFFCu) | (epg >= 0xA0u) | (((st.page_valid[epg >> 5u] >> (epg & 31u)) & 1u) != 0u)) { exit_reason = 2u; break; }
                                let lo = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                let hi = g9(f12, r0,r1,r2,r3,r4,r5,r6,r7);
                                if ((ep & 3u) == 0u) { mem[ep >> 2u] = (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u); }
                                else { m_w16a(ep, lo); m_w16a(ep + 2u, hi); }
                                let ret_ip = m_r16a(sp_p + 2u);
                                let ret_cs = m_r16a(sp_p + 4u);
                                r3 = nbx; r4 = (r4 + 6u) & 0xFFFFu;
                                ip = ret_ip; s1 = ret_cs; cs_base = ret_cs << 4u;
                            } else {
                                let nsp = (r4 - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if (f4 != 0u) {
                                    if ((r4 < 2u) | (r4 == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) > 0xFFCu) | ((sp_p & 1u) != 0u)) { exit_reason = 2u; break; }
                                    let v = m_r16a(sp_p + 2u);
                                    if ((sp_p & 3u) == 0u) { mem[sp_p >> 2u] = (v & 0xFFFFu) | ((s1 & 0xFFFFu) << 16u); }
                                    else { m_w16a(sp_p + 2u, s1); m_w16a(sp_p, v); }
                                    r4 = nsp;
                                    if (f4 == 5u) {
                                        r0 = select(r0, v, f8 == 0u); r1 = select(r1, v, f8 == 1u); r2 = select(r2, v, f8 == 2u); r3 = select(r3, v, f8 == 3u);
                                        r5 = select(r5, v, f8 == 5u); r6 = select(r6, v, f8 == 6u); r7 = select(r7, v, f8 == 7u);
                                    } else if (f4 >= 2u) {
                                        s0 = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                                        if (f4 == 3u) {
                                            let tmp = r0;
                                            r0 = g9(f12, r0,r1,r2,r3,r4,r5,r6,r7);
                                            r1 = select(r1, tmp, f12 == 1u); r2 = select(r2, tmp, f12 == 2u); r3 = select(r3, tmp, f12 == 3u);
                                            r4 = select(r4, tmp, f12 == 4u); r5 = select(r5, tmp, f12 == 5u); r6 = select(r6, tmp, f12 == 6u); r7 = select(r7, tmp, f12 == 7u);
                                        }
                                    } else {
                                        s0 = select(s0, v, f8 == 0u); s3 = select(s3, v, f8 != 0u);
                                    }
                                } else {
                                    if ((nsp == 0xFFFFu) | (stk_bad(sp_p, safe_stk_pg, safe_stk_min)) | ((sp_p & 0xFFFu) >= 0xFFFu) | ((sp_p & 3u) == 3u)) { exit_reason = 2u; break; }
                                    let vA = g14(f8, r0,r1,r2,r3,r4,r5,r6,r7, s0,s1,s2,s3);
                                    m_w16a(sp_p, vA);
                                    r0 = select(r0, vA, f12 == 0u); r1 = select(r1, vA, f12 == 1u); r2 = select(r2, vA, f12 == 2u); r3 = select(r3, vA, f12 == 3u);
                                    r5 = select(r5, vA, f12 == 5u); r6 = select(r6, vA, f12 == 6u); r7 = select(r7, vA, f12 == 7u);
                                    s0 = select(s0, vA, f12 == 10u); s3 = select(s3, vA, f12 == 13u);
                                }
                                ip = (ip + ilen) & 0xFFFFu;
                            }
                        }
                        case 15u: {
                            // 16-bit MUL (0), IMUL (1), DIV (2), IDIV (3) on r16 (f4&4==0) or [ea] (f4&4!=0)
                            let opk = f4 & 3u;
                            var v = g9(f8, r0,r1,r2,r3,r4,r5,r6,r7);
                            if ((f4 & 4u) != 0u) {
                                if ((ea == 0xFFFFu) | ((p >= 0x9FFFFu) & (p < 0xC0000u)) | (p >= 0xFFFFFu)) { exit_reason = 2u; break; }
                                v = m_r16(p);
                            }
                            if (opk == 0u) {
                                let prod = r0 * v;
                                r0 = prod & 0xFFFFu; r2 = (prod >> 16u) & 0xFFFFu;
                                flags = (flags & ~(F_CF | F_OF)) | select(0u, F_CF | F_OF, r2 != 0u);
                            } else if (opk == 1u) {
                                let sa = i32((r0 & 0xFFFFu) ^ 0x8000u) - 32768;
                                let sb = i32((v & 0xFFFFu) ^ 0x8000u) - 32768;
                                let prod = sa * sb;
                                r0 = u32(prod) & 0xFFFFu; r2 = u32(prod >> 16) & 0xFFFFu;
                                flags = (flags & ~(F_CF | F_OF)) | select(0u, F_CF | F_OF, prod < -32768 || prod > 32767);
                            } else if (opk == 2u) {
                                let num = (r2 << 16u) | r0;
                                if (v == 0u || (num / v) > 0xFFFFu) { exit_reason = 2u; break; }
                                r0 = num / v; r2 = num % v;
                            } else {
                                let sden = i32((v & 0xFFFFu) ^ 0x8000u) - 32768;
                                let snum = bitcast<i32>((r2 << 16u) | r0);
                                if ((sden == 0) | ((snum == -2147483648) & (sden == -1))) { exit_reason = 2u; break; }
                                let q = snum / sden;
                                if ((q < -32768) | (q > 32767)) { exit_reason = 2u; break; }
                                let rem = snum - q * sden;
                                r0 = u32(q) & 0xFFFFu; r2 = u32(rem) & 0xFFFFu;
                            }
                            ip = (ip + ilen) & 0xFFFFu;
                        }
                        default: { exit_reason = 2u; }
                    }
                    if (exit_reason != 0u) { break; }
                    spin_ip = 0xFFFFFFFFu;
                    blk_cyc = blk_cyc + cyc; tot_insts = tot_insts + icnt;
                    continue;
                }
                if (bad_sh) { exit_reason = 2u; break; }
                var pg_ok_now = pg_ok;
                if (bad_st & !pg_ok_now) {
                    let spg_prev = spg - select(0u, 1u, spg > 0u);
                    let prev_code = (spg > 0u) & (((st.page_valid[spg_prev >> 5u] >> (spg_prev & 31u)) & 1u) != 0u);
                    let min_off = select(0u, 16u, prev_code);
                    if (((spg < 0xA0u) | ((spg >= 0xD0u) & (spg < 0xE0u))) & (((st.page_valid[spg >> 5u] >> (spg & 31u)) & 1u) == 0u)
                     & (poff >= min_off) & (is8 | ((ea < 0xFFFFu) & (poff < 0xFFFu)))) {
                        safe_wr_pg1 = safe_wr_pg0; safe_wr_min1 = safe_wr_min0;
                        safe_wr_pg0 = spg; safe_wr_min0 = min_off;
                        pg_ok_now = true;
                    }
                }
                if (!is8 & ((p & 3u) == 3u) & (bad_ld | bad_st)) {
                    let ld_ok = ((ux & 0x20000u) == 0u) | ((ea < 0xFFFFu) & ((p < 0x9FFFFu) | ((p >= 0xC0000u) & (p < 0xFFFFFu))));
                    let st_ok = ((ux & 0x40000u) == 0u) | ((ea < 0xFFFFu) & ((p + 2u <= 0x600u) | (pg_ok_now & (poff < 0xFFFu))));
                    if (ld_ok & st_ok) {
                        if ((ux & 0x20000u) != 0u) {
                            let lv = m_r16(p);
                            let li = (uz >> 4u) & 15u;
                            r0 = select(r0, lv, li == 0u); r1 = select(r1, lv, li == 1u);
                            r2 = select(r2, lv, li == 2u); r3 = select(r3, lv, li == 3u);
                            r4 = select(r4, lv, li == 4u); r5 = select(r5, lv, li == 5u);
                            r6 = select(r6, lv, li == 6u); r7 = select(r7, lv, li == 7u);
                            r9 = select(r9, lv, li == 9u);
                        }
                        let d1u = (ux >> 4u) & 15u;
                        let fmu = (ux >> 24u) & 3u;
                        let au = g10b((ux >> 8u) & 15u, false, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                        let imm1u = select(uy & 0xFFFFu, uw >> 16u, (uz & 0x40000000u) != 0u);
                        let bu = select(g10b((ux >> 12u) & 15u, false, r0,r1,r2,r3,r4,r5,r6,r7,r9), imm1u & 0xFFFFu, (ux & 0x10000u) != 0u);
                        let cfu = flags & F_CF;
                        let is_shu = ((aop0 == 10u) | (aop0 == 11u));
                        let sh_cntu = bu & 0x1Fu;
                        let sh_resu = select((au >> sh_cntu) & 0xFFFFu, (au << sh_cntu) & 0xFFFFu, aop0 == 10u);
                        let resu = select(select(alu_calc(aop0, au, bu, cfu, 0xFFFFu), ea, aop0 == 9u), sh_resu, is_shu);
                        r0 = select(r0, resu, d1u == 0u); r1 = select(r1, resu, d1u == 1u);
                        r2 = select(r2, resu, d1u == 2u); r3 = select(r3, resu, d1u == 3u);
                        r4 = select(r4, resu, d1u == 4u); r5 = select(r5, resu, d1u == 5u);
                        r6 = select(r6, resu, d1u == 6u); r7 = select(r7, resu, d1u == 7u);
                        r9 = select(r9, resu, d1u == 9u);
                        flags = select(flags, alu_flags(aop0, au, bu, resu, cfu, 0xFFFFu, 0x8000u, fmu, flags), fmu != 0u && (!is_shu || sh_cntu != 0u));
                        let d2u = (uw >> 3u) & 15u;
                        if (d2u < 8u) {
                            let a2u = g9((uw >> 7u) & 15u, r0,r1,r2,r3,r4,r5,r6,r7);
                            let b2u = select(g9((uw >> 11u) & 15u, r0,r1,r2,r3,r4,r5,r6,r7), uw >> 16u, (uw & 0x8000u) != 0u);
                            let res2u = alu_calc(uw & 7u, a2u, b2u, flags & F_CF, 0xFFFFu);
                            r0 = select(r0, res2u, d2u == 0u); r1 = select(r1, res2u, d2u == 1u);
                            r2 = select(r2, res2u, d2u == 2u); r3 = select(r3, res2u, d2u == 3u);
                            r4 = select(r4, res2u, d2u == 4u); r5 = select(r5, res2u, d2u == 5u);
                            r6 = select(r6, res2u, d2u == 6u); r7 = select(r7, res2u, d2u == 7u);
                        }
                        if ((ux & 0x40000u) != 0u) {
                            let sv2u = g10b((uz >> 8u) & 15u, false, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                            m_w16(p, sv2u);
                            spin_ip = 0xFFFFFFFFu;
                        }
                        let taku = select((uz & 0x80000000u) != 0u, eval_cc((ux >> 20u) & 15u, flags), (ux & 0x80000u) != 0u);
                        ip = (ip + select((uz >> 12u) & 15u, uy >> 16u, taku)) & 0xFFFFu;
                        blk_cyc = blk_cyc + ((uz >> 20u) & 63u);
                        tot_insts = tot_insts + ((uz >> 16u) & 15u);
                        continue;
                    }
                }
                if (bad_ld) {
                    let li = (uz >> 4u) & 15u;
                    if (is8 & ((ux & 0xC0000u) == 0u) & ((uz & 0x80000000u) == 0u) & (((ux >> 4u) & 15u) == 8u) & (((ux >> 24u) & 3u) == 0u)
                        & (((uw >> 3u) & 15u) == 8u) & (li < 8u) & (p >= 0xA0000u) & (p < 0xB0000u) & ((w_pit.vga_mode == 1u)
                        | (((w_pit.vga_mode == 2u) | (w_pit.vga_mode == 3u)) & ((st.vga_gc[5] & 0x08u) == 0u)))) {
                        let voff = p - 0xA0000u;
                        var lv: u32;
                        if (w_pit.vga_mode == 1u) {
                            lv = (vga_vram[voff & 0xFFFCu] >> ((voff & 3u) * 8u)) & 0xFFu;
                        } else {
                            let latched = vga_vram[voff & 0xFFFFu];
                            st.vga_latch = latched;
                            lv = (latched >> ((st.vga_gc[4] & 3u) * 8u)) & 0xFFu;
                        }
                        let lm8 = select(0xFF00u, 0x00FFu, (li & 4u) != 0u);
                        let lv8 = select(lv, lv << 8u, (li & 4u) != 0u);
                        let lbi = li & 3u;
                        r0 = select(r0, (r0 & lm8) | lv8, lbi == 0u);
                        r1 = select(r1, (r1 & lm8) | lv8, lbi == 1u);
                        r2 = select(r2, (r2 & lm8) | lv8, lbi == 2u);
                        r3 = select(r3, (r3 & lm8) | lv8, lbi == 3u);
                        ip = (ip + ((uz >> 12u) & 15u)) & 0xFFFFu;
                        blk_cyc = blk_cyc + ((uz >> 20u) & 63u);
                        tot_insts = tot_insts + ((uz >> 16u) & 15u);
                        continue;
                    }
                    exit_reason = 2u; break;
                }
                if (bad_st) {
                    if (pg_ok_now & (is8 | (((p & 3u) != 3u) & (ea < 0xFFFFu) & (poff < 0xFFFu)))) {
                        // Newly cached safe write page — fall through to hot Stage 1..4!
                    } else if ((p + select(2u, 1u, is8) <= 0x600u) & (is8 | (((p & 3u) != 3u) & (ea < 0xFFFFu)))) {
                        // Direct IVT/BDA write (< 0x600) — never contains compiled uOps!
                    } else if ((((p >= 0xA0000u) & (p < 0xB0000u) & ((w_pit.vga_mode == 1u) | (w_pit.vga_mode == 2u) | (w_pit.vga_mode == 3u)) & (is8 | ((ea < 0xFFFFu) & (p <= 0xAFFFEu))))
                             | ((p >= 0xB8000u) & (p < 0xC0000u) & (w_pit.vga_mode == 4u) & (is8 | ((ea < 0xFFFFu) & ((p & 1u) == 0u)))))
                            & ((ux & 0xA0000u) == 0u) & (((ux >> 24u) & 3u) == 0u)) {
                        // Execute VGA store (+ optional fused ALU1 imm->r9 / ALU2 / JMP) right here so hot Stage 3 has ZERO VGA branches!
                        let d1_v = (ux >> 4u) & 15u;
                        let si_v = (uz >> 8u) & 15u;
                        var vga_ok = false;
                        var sv2: u32 = 0u;
                        if (d1_v == 8u) {
                            sv2 = g10b(si_v, is8, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                            vga_ok = true;
                        } else if ((d1_v == 9u) & (si_v == 9u) & (aop0 == 8u) & ((ux & 0x10000u) != 0u)) {
                            sv2 = select(uy & 0xFFFFu, uw >> 16u, (uz & 0x40000000u) != 0u) & select(0xFFFFu, 0xFFu, is8);
                            vga_ok = true;
                        }
                        if (!vga_ok) { exit_reason = 2u; break; }
                        let d2_v = (uw >> 3u) & 15u;
                        if (d2_v < 8u) {
                            let aop2_v = uw & 7u;
                            let a2_v = g9((uw >> 7u) & 15u, r0,r1,r2,r3,r4,r5,r6,r7);
                            let b2_v = select(g9((uw >> 11u) & 15u, r0,r1,r2,r3,r4,r5,r6,r7), uw >> 16u, (uw & 0x8000u) != 0u);
                            let res2_v = alu_calc(aop2_v, a2_v, b2_v, flags & F_CF, 0xFFFFu);
                            r0 = select(r0, res2_v, d2_v == 0u); r1 = select(r1, res2_v, d2_v == 1u);
                            r2 = select(r2, res2_v, d2_v == 2u); r3 = select(r3, res2_v, d2_v == 3u);
                            r4 = select(r4, res2_v, d2_v == 4u); r5 = select(r5, res2_v, d2_v == 5u);
                            r6 = select(r6, res2_v, d2_v == 6u); r7 = select(r7, res2_v, d2_v == 7u);
                        }
                        if (w_pit.vga_mode == 4u) {
                            let voff = (p - 0xB8000u) >> 1u;
                            if (is8) {
                                let sh = (p & 1u) * 8u;
                                vga_vram[voff] = (vga_vram[voff] & ~(0xFFu << sh)) | ((sv2 & 0xFFu) << sh);
                            } else {
                                vga_vram[voff] = (vga_vram[voff] & 0xFFFF0000u) | (sv2 & 0xFFFFu);
                            }
                        } else {
                            let voff = p - 0xA0000u;
                            if (w_pit.vga_mode == 1u) {
                                if (is8) { vga13_w8(voff, sv2); } else { vga13_w16(voff, sv2); }
                            } else {
                                let mm = w_pit.vga_mm32;
                                // Write mode 1 copies the last planar read, ignoring the CPU byte.
                                let latched = w_pit.vga_mode == 3u;
                                let lo = select((sv2 & 0xFFu) * 0x01010101u, st.vga_latch, latched);
                                vga_vram[voff] = (vga_vram[voff] & ~mm) | (lo & mm);
                                if (!is8) {
                                    let hi = select(((sv2 >> 8u) & 0xFFu) * 0x01010101u, st.vga_latch, latched);
                                    vga_vram[voff + 1u] = (vga_vram[voff + 1u] & ~mm) | (hi & mm);
                                }
                            }
                        }
                        spin_ip = 0xFFFFFFFFu;
                        ip = (ip + select((uz >> 12u) & 15u, uy >> 16u, (uz & 0x80000000u) != 0u)) & 0xFFFFu;
                        blk_cyc = blk_cyc + ((uz >> 20u) & 63u);
                        tot_insts = tot_insts + ((uz >> 16u) & 15u);
                        continue;
                    } else if (is8 & (spg < 0xA0u)) {
                        let si = (uz >> 8u) & 15u;
                        let d1_chk = (ux >> 4u) & 15u;
                        let d2_chk = (uw >> 3u) & 15u;
                        var known_b = false;
                        var new_b: u32 = 0u;
                        if ((si == 8u) & ((ux & 0x20000u) == 0u)) {
                            known_b = true; new_b = 0u;
                        } else if ((si == 9u) & (d1_chk == 9u) & (aop0 == 8u) & ((ux & 0x10000u) != 0u)) {
                            known_b = true;
                            new_b = select(uy & 0xFFFFu, uw >> 16u, (uz & 0x40000000u) != 0u) & 0xFFu;
                        } else if (((ux & 0x20000u) == 0u) & (si < 8u) & ((d1_chk >= 8u) | ((d1_chk & 3u) != (si & 3u))) & ((d2_chk >= 8u) | (d2_chk != (si & 3u)))) {
                            known_b = true;
                            new_b = g10b(si, true, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                        }
                        // A live-decoded stream can tolerate a temporary byte edit.
                        // Guard overlapping cached instructions until restore or recompile.
                        if (!known_b) { exit_reason = 2u; break; }
                        let old_b = m_r8(p);
                        if (old_b != new_b) {
                            if ((patch_addr == p) & (new_b == st.smc_byte)) {
                                patch_addr = 0xFFFFFFFFu;
                            } else if ((patch_addr == 0xFFFFFFFFu) & (poff >= 15u) & (((st.page_valid[spg >> 5u] >> (spg & 31u)) & 1u) != 0u) & (uops[p].x == 0x80000010u)) {
                                patch_addr = p;
                                st.smc_byte = old_b;
                            } else { exit_reason = 2u; break; }
                            st.smc_addr = patch_addr;
                            can_run = eligible && (patch_addr == 0xffffffffu || !patch_hits_block(patch_addr));
                        }
                    } else {
                        exit_reason = 2u; break;
                    }
                }
            }

            // ================================================================
            // HOT 5-STAGE HORIZONTAL VLIW PIPELINE (~720 ns/iter, 1..5 insts!)
            // ================================================================
            let mask = select(0xFFFFu, 0xFFu, is8);
            let sign = select(0x8000u, 0x80u, is8);

            // Load and ALU writeback share one word-register index.
            if ((ux & 0x20000u) != 0u) {
                let lv = m_r16a(p) & mask;
                let li = (uz >> 4u) & 15u;
                let shift = (li & 4u) * 2u;
                let index = select(li, li & 3u, is8 & (li < 8u));
                let keep = select(0u, 0xFF00u >> shift, is8);
                let v = select(lv, lv << shift, is8);
                r0 = select(r0, (r0 & keep) | v, index == 0u); r1 = select(r1, (r1 & keep) | v, index == 1u);
                r2 = select(r2, (r2 & keep) | v, index == 2u); r3 = select(r3, (r3 & keep) | v, index == 3u);
                r4 = select(r4, lv, index == 4u); r5 = select(r5, lv, index == 5u);
                r6 = select(r6, lv, index == 6u); r7 = select(r7, lv, index == 7u);
                r9 = select(r9, lv, index == 9u);
            }

            // Skip the sink MOV used to pad bundles without a first ALU op.
            if ((ux & 255u) != 0x88u) {
                let d1 = (ux >> 4u) & 15u;
                let fm = (ux >> 24u) & 3u;
                let a = g10b((ux >> 8u) & 15u, is8, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                let imm1 = select(uy & 0xFFFFu, uw >> 16u, (uz & 0x40000000u) != 0u);
                let b = select(g10b((ux >> 12u) & 15u, is8, r0,r1,r2,r3,r4,r5,r6,r7,r9), imm1 & mask, (ux & 0x10000u) != 0u);
                let cf = flags & F_CF;
                let is_sh = aop0 >= 10u;
                let sh_cnt = b & 0x1Fu;
                let sh_res = select(a >> sh_cnt, (a << sh_cnt) & mask, aop0 == 10u);
                let res = select(select(alu_calc(aop0, a, b, cf, mask), ea, aop0 == 9u), sh_res, is_sh);
                let shift = (d1 & 4u) * 2u;
                let index = select(d1, d1 & 3u, is8 & (d1 < 8u));
                let keep = select(0u, 0xFF00u >> shift, is8);
                let v = select(res, res << shift, is8);
                r0 = select(r0, (r0 & keep) | v, index == 0u); r1 = select(r1, (r1 & keep) | v, index == 1u);
                r2 = select(r2, (r2 & keep) | v, index == 2u); r3 = select(r3, (r3 & keep) | v, index == 3u);
                r4 = select(r4, res, index == 4u); r5 = select(r5, res, index == 5u);
                r6 = select(r6, res, index == 6u); r7 = select(r7, res, index == 7u);
                r9 = select(r9, res, index == 9u);
                if ((fm != 0u) & (!is_sh | (sh_cnt != 0u))) {
                    flags = alu_flags(aop0, a, b, res, cf, mask, sign, fm, flags);
                }
            }

            // STAGE 2B: Optional 16-bit ALU2 with dead flags
            let d2 = (uw >> 3u) & 15u;
            if (d2 < 8u) {
                let aop2 = uw & 7u;
                let a2 = g9((uw >> 7u) & 15u, r0,r1,r2,r3,r4,r5,r6,r7);
                let b2 = select(g9((uw >> 11u) & 15u, r0,r1,r2,r3,r4,r5,r6,r7), uw >> 16u, (uw & 0x8000u) != 0u);
                let res2 = alu_calc(aop2, a2, b2, flags & F_CF, 0xFFFFu);
                r0 = select(r0, res2, d2 == 0u); r1 = select(r1, res2, d2 == 1u); r2 = select(r2, res2, d2 == 2u); r3 = select(r3, res2, d2 == 3u);
                r4 = select(r4, res2, d2 == 4u); r5 = select(r5, res2, d2 == 5u); r6 = select(r6, res2, d2 == 6u); r7 = select(r7, res2, d2 == 7u);
            }

            // STAGE 3: Pure RAM Memory Store (zero inner branches on hot path!)
            if ((ux & 0x40000u) != 0u) {
                let sv2 = g10b((uz >> 8u) & 15u, is8, r0,r1,r2,r3,r4,r5,r6,r7,r9);
                let wi = p >> 2u; let sh = (p & 3u) * 8u;
                let old_w = mem[wi];
                let new_w = (old_w & ~(mask << sh)) | ((sv2 & mask) << sh);
                mem[wi] = new_w;
                spin_ip = select(spin_ip, 0xFFFFFFFFu, new_w != old_w);
            }

            // STAGE 4: Next IP (JMP / Jcc / Fallthrough) + Spin-Wait Detection
            var taken = (uz & 0x80000000u) != 0u;
            if ((ux & 0x80000u) != 0u) { taken = eval_cc((ux >> 20u) & 15u, flags); }
            let delta = uy >> 16u;
            ip = (ip + select((uz >> 12u) & 15u, delta, taken)) & 0xFFFFu;
            let is_spin = taken & (delta >= 0xFF80u) & ((flags & F_IF) != 0u);
            if (is_spin) {
                let sh_v = (r0 + (r1 << 3u)) ^ (r2 + (r3 << 5u)) ^ (r4 + (r5 << 7u)) ^ (r6 + (r7 << 9u)) ^ flags;
                spin_cnt = select(1u, spin_cnt + 1u, ip == spin_ip && sh_v == spin_h);
                spin_ip = ip;
                spin_h = sh_v;
            }

            blk_cyc = blk_cyc + ((uz >> 20u) & 63u);
            tot_insts = tot_insts + ((uz >> 16u) & 15u);
        }
        if profiling { mem[META] += samples; }
        if TRANSLATED || mode == 2u {
            mem[META+2u] += translated;
            mem[META+3u] += tot_insts;
        }
        if ((exit_reason == 0u) & (spin_cnt >= 8u)) { exit_reason = 5u; }
        else if ((exit_reason == 0u) & (ip >= 0xFFF8u)) { exit_reason = 2u; }
    }

    // Resume in the base pipeline at the same point within this PIT block.
    if COMPACT {
        if block != 0u {
            st.fs_block_samples = block;
            st.fs_block_cyc_done = blk_cyc;
            st.fs_block_rem_cyc = tgt_cyc - blk_cyc;
        }
        if tot_insts == 0u { return; }
    }
    // Post-loop PIT & speaker audio synthesis (ZERO PIT registers live in hot CPU loop!)
    var s = st.fs_s;
    let num_samples = st.fs_num_samples;
    let audio_base = st.fs_audio_base;
    let cps = st.fs_cps;
    var pit_n: u32 = 0u;
    if (!COMPACT && block > 0u) {
        if ((exit_reason == 0u) | (exit_reason == 5u) | (blk_cyc >= tgt_cyc)) {
            pit_n = block;
        } else {
            let done_s = min(block, blk_cyc / max(cps, 1u));
            pit_n = done_s;
            let sub_cyc = blk_cyc - done_s * cps;
            st.fs_block_samples = 1u;
            st.fs_block_cyc_done = sub_cyc;
            st.fs_block_rem_cyc = max(1u, cps - sub_cyc);
        }
    }

    if (pit_n > 0u) {
        w_pit.acc = st.pit_acc;
        w_pit.c0 = st.pit_count[0]; w_pit.r0 = st.pit_reload[0];
        w_pit.c1 = st.pit_count[1]; w_pit.r1 = st.pit_reload[1];
        w_pit.c2 = st.pit_count[2]; w_pit.r2 = st.pit_reload[2];
        w_pit.m2 = st.pit_mode[2];  w_pit.o2 = st.pit_out[2];
        w_pit.period = st.pit2_period;
        w_pit.port61 = st.port61;
        w_pit.pic_irr = st.pic_irr;
        w_pit.spk_lp = st.spk_lp;
        w_pit.spk_hp_x = st.spk_hp_x;
        w_pit.spk_hp_y = st.spk_hp_y;
        for (var pk: u32 = 0u; pk < pit_n; pk = pk + 1u) {
            let smp = pit_step_one();
            let out_idx = audio_base + s + pk;
            if (out_idx < 4096u) { audio_out[out_idx] = smp; }
        }
        s = s + pit_n;
        st.pit_acc = w_pit.acc;
        st.pit_count[0] = w_pit.c0; st.pit_count[1] = w_pit.c1; st.pit_count[2] = w_pit.c2;
        st.pit_out[2] = w_pit.o2; st.pit2_period = w_pit.period;
        st.pic_irr = w_pit.pic_irr;
        st.spk_lp = w_pit.spk_lp; st.spk_hp_x = w_pit.spk_hp_x; st.spk_hp_y = w_pit.spk_hp_y;
        st.vga_status1 = (st.vga_status1 + pit_n) % 800u;
    }

    st.regs[0] = r0; st.regs[1] = r1; st.regs[2] = r2; st.regs[3] = r3;
    st.regs[4] = r4; st.regs[5] = r5; st.regs[6] = r6; st.regs[7] = r7;
    st.sregs[0] = s0; st.sregs[1] = s1; st.sregs[2] = s2; st.sregs[3] = s3;
    st.ip = ip; st.flags = flags;
    if (tot_insts > 0u) {
        let oi = st.inst_count_lo; st.inst_count_lo = oi + tot_insts;
        if (st.inst_count_lo < oi) { st.inst_count_hi = st.inst_count_hi + 1u; }
    }
    let tot_cyc = blk_cyc - excluded_cycles;
    if (tot_cyc > 0u) {
        let oc = st.cycles_lo; st.cycles_lo = oc + tot_cyc;
        if (st.cycles_lo < oc) { st.cycles_hi = st.cycles_hi + 1u; }
    }
    if COMPACT { return; }
    st.fs_s = s;

    if (s >= num_samples) {
        st.fs_state = 0u; st.fs_block_rem_cyc = 0u;
        ind_cf.comp_x = 0u; ind_cold.x = 0u; ind_cf.fin_x = 0u;
    } else if (exit_reason == 3u) {
        st.comp_page = need_comp_pg; st.fs_state = 3u;
        ind_cf.comp_x = 64u; ind_cold.x = 0u; ind_cf.fin_x = 1u;
    } else {
        st.fs_state = 2u;
        ind_cf.comp_x = 0u; ind_cold.x = 1u; ind_cf.fin_x = 1u;
    }
}
