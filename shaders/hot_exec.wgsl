// ============================================================================
// GPU-PC Stage 2: v4 Apple-AGX-Tuned Switch-Dispatched Hot uOp Executor (WGSL)
// ============================================================================
// Key AGX optimizations (verified via hardware latency microbenchmarks):
//   - Top-level switch(cls) + switch(sub) -> 1-hop dispatch (eliminates 5-12 serial ifs)
//   - ZERO top-of-loop page/IP-wrap checks (page-end COLD guard + jump-only check)
//   - Writes to compiled pages fall back to cold_step for invalidation.
//   - Dedicated PURE 16-bit Class 0 fast path (8-bit split into Class 5)
//   - Compile-time Dead-Flag Elimination (fm == 0 skips ALL 6-flag math)
//   - Private PIT, audio and segment state for the single executor.
//   - Rare MUL/IMUL/DIV offloaded to cold_step to keep register frame minimal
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
@group(0) @binding(1) var<storage, read_write> mem: array<u32>;
@group(0) @binding(2) var<storage, read_write> vga_vram: array<u32>;
@group(0) @binding(3) var<storage, read_write> uops: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> audio_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> ind_cf: CompFinArgs;
@group(0) @binding(6) var<storage, read_write> ind_cold: DispatchArgs;
@group(0) @binding(7) var<storage, read_write> ind_fast: DispatchArgs;

const F_CF: u32 = 0x0001u;
const F_PF: u32 = 0x0004u;
const F_AF: u32 = 0x0010u;
const F_ZF: u32 = 0x0040u;
const F_SF: u32 = 0x0080u;
const F_TF: u32 = 0x0100u;
const F_IF: u32 = 0x0200u;
const F_DF: u32 = 0x0400u;
const F_OF: u32 = 0x0800u;
const FLAGS_FIXED_ON: u32 = 0x0002u;
const FLAGS_VALID_MASK: u32 = 0x0FD5u;

struct PitState {
    acc: u32, c0: u32, r0: u32, c1: u32, r1: u32,
    c2: u32, r2: u32, m2: u32, o2: u32, period: u32,
    port61: u32, pic_irr: u32,
    spk_lp: f32, spk_hp_x: f32, spk_hp_y: f32,
    vga_beam: u32, vga_hb: u32, vga_mode: u32, vga_mm32: u32, vga_latch: u32,
    polls_3da: u32, polls_idle: u32,
    spin_ip: u32, spin_cnt: u32,
    s_r0: u32, s_r1: u32, s_r2: u32, s_r3: u32, s_fl: u32,
}
var<private> w_sregs: array<u32, 4>;
var<private> w_sbase: array<u32, 4>;
var<private> w_pit: PitState;

fn r8(r: ptr<function, array<u32, 10>>, idx: u32) -> u32 {
    if (idx >= 8u) { return 0u; }
    let v = (*r)[idx & 3u];
    return select(v & 0xFFu, (v >> 8u) & 0xFFu, idx >= 4u);
}

fn w8(r: ptr<function, array<u32, 10>>, idx: u32, val: u32) {
    if (idx >= 8u) { return; }
    let ri = idx & 3u;
    let cur = (*r)[ri];
    (*r)[ri] = select((cur & 0xFF00u) | (val & 0xFFu), (cur & 0x00FFu) | ((val & 0xFFu) << 8u), idx >= 4u);
}

fn m_r8(p: u32) -> u32 {
    return (mem[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFu;
}

fn m_w8(p: u32, v: u32) {
    let wi = p >> 2u; let sh = (p & 3u) * 8u;
    mem[wi] = (mem[wi] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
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

// 1-bit pre-write SMC guard: returns true ONLY if p..p_end overlaps a compiled code page.
// On hit, caller exits cleanly BEFORE modifying RAM so cold_step handles SMC + invalidation!
fn is_code_page1(p: u32) -> bool {
    if (p < 0x600u) { return false; }
    let pg = p >> 12u;
    var hit = ((st.page_valid[pg >> 5u] >> (pg & 31u)) & 1u) != 0u;
    if (!hit && (p & 0xFFFu) < 15u && pg > 0u) {
        let p0 = pg - 1u;
        hit = ((st.page_valid[p0 >> 5u] >> (p0 & 31u)) & 1u) != 0u;
    }
    return hit;
}

fn is_code_page2(p: u32, p_end: u32) -> bool {
    if (p_end < 0x600u) { return false; }
    let pg0 = p >> 12u; let pg1 = p_end >> 12u;
    var hit = (((st.page_valid[pg0 >> 5u] >> (pg0 & 31u)) | (st.page_valid[pg1 >> 5u] >> (pg1 & 31u))) & 1u) != 0u;
    if (!hit && (p & 0xFFFu) < 15u && pg0 > 0u) {
        let pp = pg0 - 1u;
        hit = ((st.page_valid[pp >> 5u] >> (pp & 31u)) & 1u) != 0u;
    }
    return hit;
}

// Transfer one EMS frame after the mapping instruction retires.
var<workgroup> remap: vec3u;

fn clear_smc_slots() {
    st.dbg_buf[240] = 0xFFFFFFFFu;
    st.dbg_buf[244] = 0xFFFFFFFFu;
}

// Temporarily replace an instruction with RETF.
// Patches both hot_exec and Tier-1 fast_exec uOps at p, splits/invalidates straddling uOps in [p-15..p-1]
// while saving them in dbg_buf[200..239], and restores everything verbatim when the original byte returns.
fn try_smc_patch8(p: u32, old_b: u32, new_b: u32) -> bool {
    if (p & 4095u) >= st.code_end[p >> 12u] { return false; }
    // In-place patches also invalidate overlapping strided copies.
    for (var d=0u;d<=min(p,111u);d++) { uops[0x180000u+p-d].x=0u; }
    let hi = 0x100000u + (p >> 1u);
    let odd = (p & 1u) != 0u;
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
        let base = 240u + s * 4u;
        if (st.dbg_buf[base] == p && st.dbg_buf[base + 1u] == new_b) {
            let ext = 200u + s * 20u;
            m_w8(p, new_b);
            let sux = st.dbg_buf[base + 2u];
            let suy = st.dbg_buf[base + 3u];
            if (odd) { uops[hi].z = sux; uops[hi].w = suy; }
            else     { uops[hi].x = sux; uops[hi].y = suy; }
            uops[p] = vec4<u32>(st.dbg_buf[ext], st.dbg_buf[ext + 1u], st.dbg_buf[ext + 2u], st.dbg_buf[ext + 3u]);
            for (var k: u32 = 0u; k < 3u; k = k + 1u) {
                let qb = ext + 4u + k * 5u;
                let qp = st.dbg_buf[qb];
                if (qp != 0xFFFFFFFFu) {
                    uops[qp] = vec4<u32>(st.dbg_buf[qb + 1u], st.dbg_buf[qb + 2u], st.dbg_buf[qb + 3u], st.dbg_buf[qb + 4u]);
                }
            }
            st.dbg_buf[base] = 0xFFFFFFFFu;
            return true;
        }
    }
    if (new_b == 0xCBu) {
        if (st.dbg_buf[240] != 0xFFFFFFFFu && st.dbg_buf[244] != 0xFFFFFFFFu) {
            clear_smc_slots();
            return false;
        }
        for (var s: u32 = 0u; s < 2u; s = s + 1u) {
            let sp = st.dbg_buf[240u + s * 4u];
            if (sp != 0xFFFFFFFFu && p + 16u > sp && p < sp + 16u) {
                clear_smc_slots();
                return false;
            }
        }
        let slot = select(0u, 1u, st.dbg_buf[240] != 0xFFFFFFFFu);
        let base = 240u + slot * 4u;
        let ext = 200u + slot * 20u;
        let old_ux = select(uops[hi].x, uops[hi].z, odd);
        let old_uy = select(uops[hi].y, uops[hi].w, odd);
        let old_v = uops[p];
        st.dbg_buf[base]      = p;
        st.dbg_buf[base + 1u] = old_b;
        st.dbg_buf[base + 2u] = old_ux;
        st.dbg_buf[base + 3u] = old_uy;
        st.dbg_buf[ext]       = old_v.x;
        st.dbg_buf[ext + 1u]  = old_v.y;
        st.dbg_buf[ext + 2u]  = old_v.z;
        st.dbg_buf[ext + 3u]  = old_v.w;
        st.dbg_buf[ext + 4u]  = 0xFFFFFFFFu;
        st.dbg_buf[ext + 9u]  = 0xFFFFFFFFu;
        st.dbg_buf[ext + 14u] = 0xFFFFFFFFu;

        m_w8(p, 0xCBu);
        // hot_exec Class 3 sub 8 (RETF, len=1): 3 | (8 << 3) | (1 << 26) = 0x04000043u
        if (odd) { uops[hi].z = 0x04000043u; uops[hi].w = 0u; }
        else     { uops[hi].x = 0x04000043u; uops[hi].y = 0u; }
        // Tier-1 fast_exec RETF (rop=7, f4=1, ilen=1, icnt=1, cyc=6)
        uops[p] = vec4<u32>(0x80000017u, 0u, 0x00611000u, 0u);

        var nsaved: u32 = 0u;
        let max_d = min(p, 15u);
        for (var d: u32 = 1u; d <= max_d; d = d + 1u) {
            let q = p - d;
            let qv = uops[q];
            let is_burst = (qv.x & 0x800000FFu) == 0x80000010u;
            let vlen = (qv.z >> 12u) & 15u;
            if (!is_burst && qv.x != 0x80000000u && (d < vlen || vlen == 0u)) {
                if (nsaved < 3u && (qv.x & 0x80000000u) == 0u) {
                    let qb = ext + 4u + nsaved * 5u;
                    st.dbg_buf[qb]      = q;
                    st.dbg_buf[qb + 1u] = qv.x;
                    st.dbg_buf[qb + 2u] = qv.y;
                    st.dbg_buf[qb + 3u] = qv.z;
                    st.dbg_buf[qb + 4u] = qv.w;
                    nsaved = nsaved + 1u;
                }
                uops[q] = vec4<u32>(0x80000000u, 0u, 0u, 0u);
            }
            let qhi = 0x100000u + (q >> 1u);
            let qodd = (q & 1u) != 0u;
            let qx = select(uops[qhi].x, uops[qhi].z, qodd);
            let hlen = (qx >> 26u) & 15u;
            if (qx != 0u && d < hlen) {
                if (qodd) { uops[qhi].z = 0u; uops[qhi].w = 0u; }
                else      { uops[qhi].x = 0u; uops[qhi].y = 0u; }
            }
        }
        return true;
    }
    if ((old_b & 0xF0u) == 0x70u && (new_b & 0xF0u) == 0x70u) {
        // Update the condition of a short branch in place.
        let old_cc = old_b & 15u;
        let new_cc = new_b & 15u;
        let px = select(uops[hi].x, uops[hi].z, odd);
        let pv = uops[p];
        let h_ok = ((px & 7u) == 0u) && (((px >> 3u) & 15u) == 14u) && (((px >> 26u) & 15u) == 2u) && (((px >> 22u) & 15u) == old_cc);
        let f_ok = ((pv.x & 0x80000000u) == 0u) && ((pv.x & 0x80000u) != 0u) && (((pv.z >> 12u) & 15u) == 2u) && (((pv.x >> 20u) & 15u) == old_cc);
        if (h_ok && f_ok) {
            m_w8(p, new_b);
            let npx = (px & ~(15u << 22u)) | (new_cc << 22u);
            if (odd) { uops[hi].z = npx; } else { uops[hi].x = npx; }
            uops[p].x = (pv.x & ~(15u << 20u)) | (new_cc << 20u);
            uops[p].z |= 0x20000000u;
            let max_d = min(p, 15u);
            for (var d: u32 = 1u; d <= max_d; d = d + 1u) {
                let q = p - d;
                let qv = uops[q];
                let vlen = (qv.z >> 12u) & 15u;
                if ((qv.x & 0x80000000u) == 0u && (qv.x & 0x80000u) != 0u && (d + 2u == vlen) && (((qv.x >> 20u) & 15u) == old_cc)) {
                    uops[q].x = (qv.x & ~(15u << 20u)) | (new_cc << 20u);
                    uops[q].z |= 0x20000000u;
                } else if (qv.x != 0x80000000u && (d < vlen || vlen == 0u)) {
                    uops[q] = vec4<u32>(0x80000000u, 0u, 0u, 0u);
                }
                let qhi = 0x100000u + (q >> 1u);
                let qodd = (q & 1u) != 0u;
                let qx = select(uops[qhi].x, uops[qhi].z, qodd);
                let hlen = (qx >> 26u) & 15u;
                if (qx != 0u && d < hlen) {
                    let qcls = qx & 7u;
                    if ((qcls == 0u || qcls == 5u) && ((qx & 0x200000u) != 0u || ((qx >> 3u) & 15u) == 14u) && (d + 2u == hlen) && (((qx >> 22u) & 15u) == old_cc)) {
                        let nqx = (qx & ~(15u << 22u)) | (new_cc << 22u);
                        if (qodd) { uops[qhi].z = nqx; } else { uops[qhi].x = nqx; }
                    } else {
                        if (qodd) { uops[qhi].z = 0u; uops[qhi].w = 0u; }
                        else      { uops[qhi].x = 0u; uops[qhi].y = 0u; }
                    }
                }
            }
            return true;
        }
    }
    clear_smc_slots();
    return false;
}

// Jump-only page transition check (zero cost on non-jumping instructions!)
fn check_pg(npc: u32, cur_pg: ptr<function, u32>, need_comp_pg: ptr<function, u32>) -> u32 {
    if (npc < 0x600u) { return 2u; }
    let npg = npc >> 12u;
    if (npg == *cur_pg) { return 0u; }
    if ((npc >= 0x9FFF8u && npc < 0xC0000u) || npc >= 0xFFFF8u) { return 2u; }
    if (((st.page_valid[npg >> 5u] >> (npg & 31u)) & 1u) == 0u) { *need_comp_pg = npg; return 3u; }
    *cur_pg = npg;
    return 0u;
}

// Provably-exact fixed-point spin-wait detector:
// If a read-only loop (zero RAM/stack/IO/sreg mutations) branches backward to the exact same IP
// with bitwise-identical GPRs & flags while IF=1, no CPU state can change until the next IRQ!
fn check_spin(new_ip: u32, r: ptr<function, array<u32, 10>>, flags: u32) -> bool {
    let h0 = (*r)[0] | ((*r)[1] << 16u);
    let h1 = (*r)[2] | ((*r)[3] << 16u);
    let h2 = (*r)[4] | ((*r)[5] << 16u);
    let h3 = (*r)[6] | ((*r)[7] << 16u);
    if (new_ip == w_pit.spin_ip && h0 == w_pit.s_r0 && h1 == w_pit.s_r1 && h2 == w_pit.s_r2 && h3 == w_pit.s_r3 && flags == w_pit.s_fl) {
        w_pit.spin_cnt = w_pit.spin_cnt + 1u;
        return w_pit.spin_cnt >= 4u;
    }
    w_pit.spin_ip = new_ip;
    w_pit.s_r0 = h0; w_pit.s_r1 = h1; w_pit.s_r2 = h2; w_pit.s_r3 = h3; w_pit.s_fl = flags;
    w_pit.spin_cnt = 1u;
    return false;
}

fn update_vga_fast_mode() {
    let sr4 = st.vga_sr[4];
    let gc5 = st.vga_gc[5];
    let mm = st.vga_sr[2] & 0x0Fu;
    w_pit.vga_mm32 = select(0u, 0x000000FFu, (mm & 1u) != 0u)
                   | select(0u, 0x0000FF00u, (mm & 2u) != 0u)
                   | select(0u, 0x00FF0000u, (mm & 4u) != 0u)
                   | select(0u, 0xFF000000u, (mm & 8u) != 0u);
    var m: u32 = 0u;
    if (((st.vga_gc[6] >> 2u) & 3u) <= 1u) {
        if ((sr4 & 0x08u) != 0u) {
            if (mm == 0x0Fu) { m = 1u; }
        } else if ((gc5 & 0x10u) == 0u && (sr4 & 0x04u) != 0u) {
            let wm = gc5 & 3u;
            if (wm == 1u) { m = 3u; }
            else if (wm == 0u && (st.vga_gc[3] & 0x1Fu) == 0u && (st.vga_gc[1] & 0x0Fu) == 0u && (st.vga_gc[8] & 0xFFu) == 0xFFu) { m = 2u; }
        }
    }
    w_pit.vga_mode = m;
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
    let lo = select(c0, c1, (grp & 2u) != 0u);
    let hi = select(c2, c3, (grp & 2u) != 0u);
    let res = select(lo, hi, (grp & 4u) != 0u);
    return select(res, !res, (cc & 1u) != 0u);
}

fn eval_fused_cc(aop: u32, cc: u32, a: u32, b: u32, res: u32, mask: u32, sign: u32) -> bool {
    let is_add = (aop == 0u);
    let is_sub = (aop == 5u || aop == 7u);
    let is_arith = is_add || is_sub;
    let cf = select(false, select((a < b), ((a + b) > mask), is_add), is_arith);
    let zf = (res == 0u);
    let sf = (res & sign) != 0u;
    let of_f = select(false, select((((a ^ b) & (a ^ res)) & sign) != 0u, (((a ^ res) & (b ^ res)) & sign) != 0u, is_add), is_arith);
    let grp = (cc >> 1u) & 7u;
    let s_ne_o = sf != of_f;
    let c0 = select(of_f, cf, (grp & 1u) != 0u);
    let c1 = select(zf, cf || zf, (grp & 1u) != 0u);
    let c3 = select(s_ne_o, zf || s_ne_o, (grp & 1u) != 0u);
    let out = select(select(c0, c1, (grp & 2u) != 0u), select(sf, c3, (grp & 2u) != 0u), (grp & 4u) != 0u);
    return select(out, !out, (cc & 1u) != 0u);
}

fn alu_flags(aop: u32, a: u32, b: u32, res: u32, cf_in: u32, mask: u32, sign: u32, fm: u32, old_f: u32) -> u32 {
    let is_add = (aop == 0u || aop == 2u);
    let is_sub = (aop == 3u || aop == 5u || aop == 7u);
    let is_arith = is_add || is_sub;
    let add_cf = (a + b + select(0u, cf_in, aop == 2u)) > mask;
    let sub_cf = (a < b) || (aop == 3u && a == b && cf_in != 0u);
    let new_cf = select(false, select(sub_cf, add_cf, is_add), is_arith);
    let new_of = select(false, select((((a ^ b) & (a ^ res)) & sign) != 0u, (((a ^ res) & (b ^ res)) & sign) != 0u, is_add), is_arith);
    let new_af = is_arith && (((a ^ b ^ res) & 0x10u) != 0u);
    let cf_bit = select(select(0u, F_CF, new_cf), cf_in, fm == 2u);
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
    let acc = w_pit.acc + 1193182u;
    let pit_ticks = acc / 48000u;
    w_pit.acc = acc - pit_ticks * 48000u;

    if (w_pit.c0 <= pit_ticks) {
        let r0 = max(w_pit.r0, 1u);
        w_pit.c0 = r0 - ((pit_ticks - w_pit.c0) % r0);
        w_pit.pic_irr = w_pit.pic_irr | 1u;
    } else {
        w_pit.c0 = w_pit.c0 - pit_ticks;
    }
    if (w_pit.c1 <= pit_ticks) {
        let r1 = max(w_pit.r1, 1u);
        w_pit.c1 = r1 - ((pit_ticks - w_pit.c1) % r1);
    } else {
        w_pit.c1 = w_pit.c1 - pit_ticks;
    }

    let pulse = speaker_step(pit_ticks, w_pit.port61, w_pit.m2, w_pit.r2,
                             w_pit.c2, w_pit.period, w_pit.o2);
    w_pit.c2 = pulse.count;
    w_pit.period = pulse.period;
    w_pit.o2 = pulse.level;
    let raw_sample = pulse.sample;
    let centered = (raw_sample - 0.5) * 0.65;
    let hp = centered - w_pit.spk_hp_x + 0.996 * w_pit.spk_hp_y;
    w_pit.spk_hp_x = centered;
    w_pit.spk_hp_y = hp;
    let lp = w_pit.spk_lp + 0.35 * (hp - w_pit.spk_lp);
    w_pit.spk_lp = lp;
    return clamp(lp, -0.95, 0.95);
}

fn execute_hot() {
    var s = st.fs_s;
    let num_samples = st.fs_num_samples;
    if (s >= num_samples || st.fs_state != 4u) { return; }

    var r: array<u32, 10>;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) { r[i] = st.regs[i]; }
    r[8] = 0u; r[9] = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let sv = st.sregs[i] & 0xFFFFu;
        w_sregs[i] = sv; w_sbase[i] = sv << 4u;
    }

    var ip = st.ip;
    var flags = st.flags;
    var cs_base = w_sbase[1];
    var ss_base = w_sbase[2];
    let pic_imr = st.pic_imr & 0xFFu;
    let audio_base = st.fs_audio_base;
    let cps = st.fs_cps;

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
    w_pit.vga_beam = st.vga_status1 % 800u;
    w_pit.vga_hb = st.vga_scanline_phase;
    w_pit.vga_latch = st.vga_latch;
    w_pit.polls_3da = 0u;
    w_pit.polls_idle = 0u;
    update_vga_fast_mode();

    let has_io_q = (st.kbd_delay > 0u) || (st.kbd_tail != st.kbd_head)
                || ((st.uart_lsr & 1u) == 0u && st.uart_rx_tail != st.uart_rx_head);

    var tot_cyc: u32 = 0u;
    var tot_insts: u32 = 0u;
    var exit_reason: u32 = 0u;
    var need_comp_pg: u32 = 0u;
    var cur_pg: u32 = ((cs_base + ip) & 0xFFFFFu) >> 12u;
    var resuming_block = (st.fs_block_rem_cyc > 0u);
    var non_vga_blks: u32 = 0u;

    while (s < num_samples) {
        let bitbang = (w_pit.port61 & 3u) == 2u;
        if (st.halted != 0u || st.inhibit_irq != 0u || (flags & F_TF) != 0u || bitbang || has_io_q) {
            exit_reason = 2u;
            break;
        }
        var irq_cyc: u32 = 0u;
        let pending_irq = w_pit.pic_irr & (~pic_imr & 0xFFu);
        if (pending_irq != 0u && (flags & F_IF) != 0u) {
            let irq = countTrailingZeros(pending_irq);
            let isr = st.pic_isr;
            if (isr == 0u || countTrailingZeros(isr) > irq) {
                let sp = r[4]; let nsp = (sp - 6u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                if (sp < 6u || p + 6u > 0xA0000u || is_code_page2(p, p + 5u)) { exit_reason = 2u; break; }
                let bit = 1u << irq;
                w_pit.pic_irr = w_pit.pic_irr & ~bit;
                st.pic_isr = isr | bit;
                let vec = st.pic_vec_base + irq;
                m_w16(p + 4u, (flags & FLAGS_VALID_MASK) | FLAGS_FIXED_ON);
                m_w16(p + 2u, w_sregs[1]);
                m_w16(p, ip);
                r[4] = nsp; flags = flags & ~(F_IF | F_TF);
                ip = m_r16(vec * 4u); let ncs = m_r16(vec * 4u + 2u);
                w_sregs[1] = ncs; cs_base = ncs << 4u; w_sbase[1] = cs_base;
                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u;
                irq_cyc = 24u;
            }
        }

        var block: u32 = 1u;
        var tgt_cyc: u32 = 0u;
        var full_tgt: u32 = 0u;
        var blk_cyc: u32 = 0u;
        if (resuming_block) {
            block = st.fs_block_samples;
            blk_cyc = st.fs_block_cyc_done;
            let orig_rem = st.fs_block_rem_cyc;
            full_tgt = blk_cyc + orig_rem;
            let cap_rem = select(orig_rem, min(orig_rem, 8u * cps), w_pit.vga_mode <= 2u && w_sregs[1] != 0xF000u);
            tgt_cyc = blk_cyc + cap_rem;
            st.fs_block_rem_cyc = 0u;
            resuming_block = false;
        } else {
            let rem = num_samples - s;
            let spk_tone = (w_pit.port61 & 3u) == 3u;
            if (w_pit.c0 > 26u) {
                let safe_pit = (w_pit.c0 - 1u) / 25u;
                block = min(rem, max(1u, min(select(32u, 8u, spk_tone), safe_pit)));
            }
            tgt_cyc = block * cps;
            full_tgt = tgt_cyc;
        }

        var io_sync: u32 = 0u;
        var had_vga = false;
        let blk_cyc_start = blk_cyc;
        blk_cyc = blk_cyc + irq_cyc;
        w_pit.spin_ip = 0xFFFFFFFFu;

        let pc0 = (cs_base + ip) & 0xFFFFFu;
        cur_pg = pc0 >> 12u;
        if (ip >= 0xFFF8u || pc0 < 0x600u || (pc0 >= 0x9FFF8u && pc0 < 0xC0000u) || pc0 >= 0xFFFF8u) {
            exit_reason = 2u;
        } else if (((st.page_valid[cur_pg >> 5u] >> (cur_pg & 31u)) & 1u) == 0u) {
            exit_reason = 3u; need_comp_pg = cur_pg;
        }

        // ====================================================================
        // SWITCH-DISPATCHED ZERO-OVERHEAD INNER uOp LOOP
        // ====================================================================
        while (exit_reason == 0u && blk_cyc < tgt_cyc && ip < 0xFFF8u) {
            let pc_h = (cs_base + ip) & 0xFFFFFu;
            if (st.smc_addr - pc_h < 15u) { exit_reason = 2u; break; }
            if ((pc_h >> 12u) != cur_pg) {
                exit_reason = check_pg(pc_h, &cur_pg, &need_comp_pg);
                if (exit_reason != 0u) { break; }
            }
            let uv = uops[0x100000u + (pc_h >> 1u)];
            let u = select(uv.xy, uv.zw, (pc_h & 1u) != 0u);
            let cls = u.x & 7u;
            let ilen = (u.x >> 26u) & 15u;

            switch (cls) {
                case 0u: {
                    // === CLASS 0: PURE 16-BIT REG ALU / MOV / SHIFT / JMP / Jcc / FUSED-Jcc ===
                    let aop = (u.x >> 3u) & 15u;
                    if (aop <= 8u) {
                        let dst = (u.x >> 7u) & 15u;
                        let a = r[(u.x >> 11u) & 15u];
                        let b = select(r[(u.x >> 15u) & 15u], u.y & 0xFFFFu, (u.x & 0x80000u) != 0u);
                        let cf_in = flags & F_CF;
                        let res = alu_calc(aop, a, b, cf_in, 0xFFFFu);
                        r[dst] = res;
                        let fm = u.x >> 30u;
                        if (fm != 0u) { flags = alu_flags(aop, a, b, res, cf_in, 0xFFFFu, 0x8000u, fm, flags); }
                        if ((u.x & 0x200000u) != 0u) {
                            let cc = (u.x >> 22u) & 15u;
                            let taken = select(eval_cc(cc, flags), eval_fused_cc(aop, cc, a, b, res, 0xFFFFu, 0x8000u), fm == 0u);
                            let delta = u.y >> 16u;
                            ip = (ip + select(ilen, delta, taken)) & 0xFFFFu;
                            blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                            if (taken) {
                                exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                                if (delta >= 0x8000u && (flags & F_IF) != 0u && check_spin(ip, &r, flags)) {
                                    io_sync = 3u; tgt_cyc = 0u;
                                }
                            }
                        } else {
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                        }
                    } else if (aop >= 14u) {
                        let taken = (aop == 15u) || eval_cc((u.x >> 22u) & 15u, flags);
                        let delta = u.y >> 16u;
                        ip = (ip + select(ilen, delta, taken)) & 0xFFFFu;
                        blk_cyc = blk_cyc + select(3u, 5u, taken); tot_insts = tot_insts + 1u;
                        if (taken) {
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                            if (delta >= 0x8000u && (flags & F_IF) != 0u && check_spin(ip, &r, flags)) {
                                io_sync = 3u; tgt_cyc = 0u;
                            }
                        }
                    } else {
                        let dst = (u.x >> 7u) & 15u;
                        let use_imm = (u.x & 0x80000u) != 0u;
                        let cnt = select(r[1] & 0x1Fu, u.y & 0x1Fu, use_imm);
                        if (cnt >= 16u && aop >= 12u) { exit_reason = 2u; break; }
                        if (cnt != 0u) {
                            let v = r[dst];
                            let fm = u.x >> 30u;
                            var res: u32 = 0u; var cf: u32 = 0u; var of_v: bool = false;
                            if (aop <= 11u) {
                                if (cnt < 16u) {
                                    if (aop == 9u) {
                                        cf = (v >> (16u - cnt)) & 1u; res = (v << cnt) & 0xFFFFu;
                                        of_v = (((res >> 15u) ^ cf) & 1u) != 0u;
                                    } else {
                                        cf = (v >> (cnt - 1u)) & 1u;
                                        let sfill = select(0u, 0xFFFFu << (16u - cnt), aop == 11u && (v & 0x8000u) != 0u);
                                        res = ((v >> cnt) | sfill) & 0xFFFFu;
                                        of_v = (aop == 10u) && (cnt == 1u) && ((v & 0x8000u) != 0u);
                                    }
                                } else if (aop == 11u) {
                                    let neg = (v & 0x8000u) != 0u; res = select(0u, 0xFFFFu, neg); cf = select(0u, 1u, neg);
                                } else {
                                    cf = select(0u, select((v >> 15u) & 1u, v & 1u, aop == 9u), cnt == 16u);
                                    of_v = select((v & 0x8000u) != 0u, cf != 0u, aop == 9u);
                                }
                                if (fm != 0u) {
                                    flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF))
                                          | select(0u, F_SF, (res & 0x8000u) != 0u) | select(0u, F_ZF, res == 0u)
                                          | select(0u, F_PF, (countOneBits(res & 0xFFu) & 1u) == 0u)
                                          | cf | select(0u, F_OF, of_v);
                                }
                            } else {
                                if (aop == 12u) {
                                    res = ((v << cnt) | (v >> (16u - cnt))) & 0xFFFFu;
                                    cf = res & 1u; of_v = (((res >> 15u) ^ cf) & 1u) != 0u;
                                } else {
                                    res = ((v >> cnt) | (v << (16u - cnt))) & 0xFFFFu;
                                    cf = (res >> 15u) & 1u; of_v = (((res >> 15u) ^ (res >> 14u)) & 1u) != 0u;
                                }
                                if (fm != 0u) { flags = (flags & ~(F_CF|F_OF)) | cf | select(0u, F_OF, of_v); }
                            }
                            r[dst] = res;
                        }
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u + cnt;
                        tot_insts = tot_insts + max(1u, select(1u, cnt, use_imm && ilen >= 4u));
                    }
                }
                case 1u: {
                    // === CLASS 1: MEMORY LOAD / ALU-LOAD / LEA / LDS / LES ===
                    let aop = (u.x >> 3u) & 15u;
                    let reg = (u.x >> 7u) & 15u;
                    let off = (r[(u.x >> 11u) & 15u] + r[(u.x >> 15u) & 15u] + (u.y & 0xFFFFu)) & 0xFFFFu;
                    let is8 = (u.x & 0x200000u) != 0u;
                    let p = (w_sbase[(u.x >> 19u) & 3u] + off) & 0xFFFFFu;
                    if (aop == 8u && !is8 && off < 0xFFFFu && p < 0x9FFFFu) {
                        r[reg] = m_r16(p);
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                    } else if (aop == 9u) {
                        r[reg] = off; ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                    } else if (aop == 10u || aop == 11u) {
                        if (off >= 0xFFFDu || (p >= 0x9FFFDu && p < 0xC0000u) || p >= 0xFFFFDu) { exit_reason = 2u; break; }
                        r[reg] = m_r16(p);
                        let sv = m_r16((p + 2u) & 0xFFFFFu);
                        let sr = select(0u, 3u, aop == 11u);
                        w_sregs[sr] = sv; w_sbase[sr] = sv << 4u;
                        w_pit.spin_ip = 0xFFFFFFFFu;
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 5u; tot_insts = tot_insts + 1u;
                    } else if (aop == 12u) {
                        if (reg == 2u || off == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                        let sv = m_r16(p); w_sregs[reg] = sv; w_sbase[reg] = sv << 4u;
                        w_pit.spin_ip = 0xFFFFFFFFu;
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                        if (reg == 1u) { cs_base = sv << 4u; exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg); }
                    } else {
                        var mv: u32 = 0u;
                        if (is8) {
                            if (p >= 0xA0000u && p < 0xC0000u) {
                                if (w_pit.vga_mode >= 2u && p < 0xB0000u && (st.vga_gc[5] & 0x08u) == 0u) {
                                    let lat = vga_vram[p - 0xA0000u]; w_pit.vga_latch = lat;
                                    mv = (lat >> ((st.vga_gc[4] & 3u) * 8u)) & 0xFFu;
                                    had_vga = true;
                                } else { exit_reason = 2u; break; }
                            } else { mv = m_r8(p); }
                        } else {
                            if (off == 0xFFFFu || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                            if (p >= 0x9FFFFu && p < 0xC0000u) {
                                if (w_pit.vga_mode >= 2u && p >= 0xA0000u && p <= 0xAFFFEu && (st.vga_gc[5] & 0x08u) == 0u) {
                                    let vo = p - 0xA0000u; let sh = (st.vga_gc[4] & 3u) * 8u;
                                    let lo = (vga_vram[vo] >> sh) & 0xFFu;
                                    let lat1 = vga_vram[vo + 1u]; w_pit.vga_latch = lat1;
                                    mv = lo | (((lat1 >> sh) & 0xFFu) << 8u);
                                    had_vga = true;
                                } else { exit_reason = 2u; break; }
                            } else { mv = m_r16(p); }
                        }
                        if (aop == 8u) {
                            if (!is8) { r[reg] = mv; } else { w8(&r, reg, mv); }
                        } else {
                            let rv = select(r[reg], r8(&r, reg), is8);
                            let rev = (u.x & 0x400000u) != 0u;
                            let op_a = select(aop, 4u, aop == 13u);
                            let a = select(rv, mv, rev); let b = select(mv, rv, rev);
                            let mask = select(0xFFFFu, 0xFFu, is8); let sign = select(0x8000u, 0x80u, is8);
                            let cf_in = flags & F_CF;
                            let res = alu_calc(op_a, a, b, cf_in, mask);
                            if (aop < 7u) { if (!is8) { r[reg] = res; } else { w8(&r, reg, res); } }
                            flags = alu_flags(op_a, a, b, res, cf_in, mask, sign, 1u, flags);
                        }
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                    }
                }
                case 2u: {
                    // === CLASS 2: MEMORY STORE / MEM-RMW / VGA-EGA ===
                    let aop = (u.x >> 3u) & 15u;
                    let reg = (u.x >> 7u) & 15u;
                    let off = (r[(u.x >> 11u) & 15u] + r[(u.x >> 15u) & 15u] + (u.y & 0xFFFFu)) & 0xFFFFu;
                    let p = (w_sbase[(u.x >> 19u) & 3u] + off) & 0xFFFFFu;
                    let is8 = (u.x & 0x200000u) != 0u;
                    let use_imm = (u.x & 0x400000u) != 0u;
                    if (aop == 8u && !is8 && p < 0x9FFFFu && off < 0xFFFFu) {
                        let val = select(r[reg], u.y >> 16u, use_imm) & 0xFFFFu;
                        if (m_r16(p) != val) {
                            if (is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                            m_w16(p, val); w_pit.spin_ip = 0xFFFFFFFFu;
                        }
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                    } else if (aop == 8u || aop == 11u) {
                        let val = select(select(select(r[reg], r8(&r, reg), is8), u.y >> 16u, use_imm), w_sregs[reg & 3u], aop == 11u);
                        if (p >= 0xA0000u) {
                            let vm = w_pit.vga_mode;
                            if (vm == 1u && p < 0xB0000u && (is8 || (off != 0xFFFFu && p <= 0xAFFFEu))) {
                                if (is8) { vga13_w8(p - 0xA0000u, val); } else { vga13_w16(p - 0xA0000u, val); }
                                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                            } else if ((vm == 2u || vm == 3u) && p < 0xB0000u && (is8 || (off != 0xFFFFu && p <= 0xAFFFEu))) {
                                let voff = p - 0xA0000u; let mm = w_pit.vga_mm32;
                                let s0 = select((val & 0xFFu) * 0x01010101u, w_pit.vga_latch, vm == 3u);
                                vga_vram[voff] = (vga_vram[voff] & ~mm) | (s0 & mm);
                                if (!is8) {
                                    let s1 = select(((val >> 8u) & 0xFFu) * 0x01010101u, w_pit.vga_latch, vm == 3u);
                                    vga_vram[voff + 1u] = (vga_vram[voff + 1u] & ~mm) | (s1 & mm);
                                }
                                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                            } else { exit_reason = 2u; break; }
                            w_pit.spin_ip = 0xFFFFFFFFu;
                        } else {
                            if (!is8 && (off == 0xFFFFu || p >= 0x9FFFFu)) { exit_reason = 2u; break; }
                            if (is8) {
                                let v8 = val & 0xFFu;
                                let old_b = m_r8(p);
                                if (old_b != v8) {
                                    if (is_code_page1(p)) {
                                        if (!try_smc_patch8(p, old_b, v8)) {
                                            // If the page was first decoded with a temporary
                                            // return in place, rebuild it on restoration.
                                            if (old_b != 0xCBu || (p&4095u)<15u || st.smc_addr!=0xffffffffu) {
                                                exit_reason=2u;
                                                break;
                                            }
                                            clear_smc_slots();
                                            w_pit.spin_ip=0xffffffffu;
                                            m_w8(p,v8);
                                            need_comp_pg=p>>12u;
                                            st.page_valid[need_comp_pg>>5u]&=~(1u<<(need_comp_pg&31u));
                                            ip=(ip+ilen)&65535u;
                                            blk_cyc+=3u; tot_insts++;
                                            exit_reason=3u;
                                            break;
                                        }
                                        if (w_pit.vga_mode <= 2u) {
                                            w_pit.spin_ip = 0xFFFFFFFFu;
                                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                                            exit_reason = 1u; break;
                                        }
                                    } else {
                                        m_w8(p, v8);
                                    }
                                    w_pit.spin_ip = 0xFFFFFFFFu;
                                }
                            } else {
                                let v16 = val & 0xFFFFu;
                                if (m_r16(p) != v16) {
                                    if (is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                                    m_w16(p, v16); w_pit.spin_ip = 0xFFFFFFFFu;
                                }
                            }
                        }
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                    } else {
                        let is_ro = (aop == 7u || aop == 12u);
                        if (is8) {
                            if ((!is_ro && (p >= 0xA0000u || is_code_page1(p))) || (p >= 0xA0000u && p < 0xC0000u)) { exit_reason = 2u; break; }
                        } else {
                            if (off == 0xFFFFu || (!is_ro && (p >= 0x9FFFFu || is_code_page2(p, p + 1u))) || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                        }
                        let mv = select(m_r16(p), m_r8(p), is8);
                        let mask = select(0xFFFFu, 0xFFu, is8); let sign = select(0x8000u, 0x80u, is8);
                        var res: u32 = 0u;
                        if (aop == 13u) {
                            res = (~mv) & mask;
                        } else {
                            var op_a = aop; var a = mv; var b: u32 = 0u; var fm: u32 = 1u;
                            if (aop == 9u || aop == 10u) { op_a = select(0u, 5u, aop == 10u); b = 1u; fm = 2u; }
                            else if (aop == 12u) { op_a = 4u; b = (u.y >> 16u) & mask; }
                            else if (aop == 14u) { op_a = 5u; a = 0u; b = mv; }
                            else { b = select(select(r[reg], r8(&r, reg), is8), u.y >> 16u, use_imm) & mask; }
                            let cf_in = flags & F_CF;
                            res = alu_calc(op_a, a, b, cf_in, mask);
                            flags = alu_flags(op_a, a, b, res, cf_in, mask, sign, fm, flags);
                        }
                        if (!is_ro && res != mv) {
                            if (is8) { m_w8(p, res); } else { m_w16(p, res); }
                            w_pit.spin_ip = 0xFFFFFFFFu;
                        }
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                    }
                }
                case 3u: {
                    // === CLASS 3: SWITCH-DISPATCHED STACK / CALL / RET / SREG / RCL / MISC ===
                    let sub = (u.x >> 3u) & 31u;
                    let reg = (u.x >> 8u) & 7u;
                    let auxA = (u.x >> 11u) & 15u;
                    w_pit.spin_ip = 0xFFFFFFFFu;
                    switch (sub) {
                        case 0u: { // PUSH r16 (80286 pushes pre-decremented SP)
                            let nsp = (r[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (nsp == 0xFFFFu || p >= 0x9FFFFu || is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                            m_w16(p, r[reg]); r[4] = nsp;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 1u: { // POP r16
                            let sp = r[4]; let p = (ss_base + sp) & 0xFFFFFu;
                            if (sp == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                            r[4] = (sp + 2u) & 0xFFFFu; r[reg] = m_r16(p);
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 2u, 4u, 5u: { // PUSH sreg / PUSH imm / PUSHF
                            let nsp = (r[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (nsp == 0xFFFFu || p >= 0x9FFFFu || is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                            let v = select(select(u.y & 0xFFFFu, (flags & FLAGS_VALID_MASK) | FLAGS_FIXED_ON, sub == 5u), w_sregs[reg & 3u], sub == 2u);
                            m_w16(p, v); r[4] = nsp;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 3u: { // POP sreg
                            let sp = r[4]; let p = (ss_base + sp) & 0xFFFFFu; let sr = reg & 3u;
                            if (sr == 2u || sp == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                            let v = m_r16(p); r[4] = (sp + 2u) & 0xFFFFu;
                            w_sregs[sr] = v; w_sbase[sr] = v << 4u;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 6u: { // CALL rel16
                            let nsp = (r[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (nsp == 0xFFFFu || p >= 0x9FFFFu || is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                            let ret_ip = (ip + ilen) & 0xFFFFu;
                            m_w16(p, ret_ip); r[4] = nsp;
                            ip = (ret_ip + (u.y & 0xFFFFu)) & 0xFFFFu; blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 1u;
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                        }
                        case 7u, 8u: { // RET / RETF
                            let sp = r[4]; let p = (ss_base + sp) & 0xFFFFFu;
                            let need = select(2u, 4u, sub == 8u);
                            if (sp > (0x10000u - need) || (p > (0xA0000u - need) && p < 0xC0000u) || p > (0x100000u - need)) { exit_reason = 2u; break; }
                            ip = m_r16(p);
                            if (sub == 8u) { let ncs = m_r16((p + 2u) & 0xFFFFFu); w_sregs[1] = ncs; cs_base = ncs << 4u; w_sbase[1] = cs_base; }
                            r[4] = (sp + need + (u.y & 0xFFFFu)) & 0xFFFFu;
                            blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 1u;
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                        }
                        case 9u, 10u: { // CALL FAR / JMP FAR
                            if (sub == 9u) {
                                let nsp = (r[4] - 4u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                                if (r[4] < 4u || p + 4u > 0xA0000u || is_code_page2(p, p + 3u)) { exit_reason = 2u; break; }
                                m_w16(p + 2u, w_sregs[1]); m_w16(p, (ip + ilen) & 0xFFFFu); r[4] = nsp;
                            }
                            let ncs = u.y >> 16u;
                            ip = u.y & 0xFFFFu; w_sregs[1] = ncs; cs_base = ncs << 4u; w_sbase[1] = cs_base;
                            blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                        }
                        case 11u, 12u: { // CALL/JMP/PUSH/CALL-FAR rm16
                            var val = r[reg]; var kind = auxA; var far_cs: u32 = 0u;
                            if (sub == 12u) {
                                kind = reg;
                                let off = (r[auxA] + r[(u.x >> 15u) & 15u] + (u.y & 0xFFFFu)) & 0xFFFFu;
                                let p = (w_sbase[(u.x >> 19u) & 3u] + off) & 0xFFFFFu;
                                if (kind == 3u) {
                                    if (off > 0xFFFCu || (p > 0x9FFFCu && p < 0xC0000u) || p > 0xFFFFCu) { exit_reason = 2u; break; }
                                    val = m_r16(p); far_cs = m_r16(p + 2u);
                                } else {
                                    if (off == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                                    val = m_r16(p);
                                }
                            }
                            if (kind == 2u) {
                                let nsp = (r[4] - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if (nsp == 0xFFFFu || sp_p >= 0x9FFFFu || is_code_page2(sp_p, sp_p + 1u)) { exit_reason = 2u; break; }
                                m_w16(sp_p, val); r[4] = nsp;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                            } else if (kind == 3u) {
                                let nsp = (r[4] - 4u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                if (r[4] < 4u || sp_p + 4u > 0xA0000u || is_code_page2(sp_p, sp_p + 3u)) { exit_reason = 2u; break; }
                                m_w16(sp_p + 2u, w_sregs[1]); m_w16(sp_p, (ip + ilen) & 0xFFFFu); r[4] = nsp;
                                ip = val; w_sregs[1] = far_cs; cs_base = far_cs << 4u; w_sbase[1] = cs_base;
                                blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                                exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                            } else {
                                if (kind == 0u) {
                                    let nsp = (r[4] - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                                    if (nsp == 0xFFFFu || sp_p >= 0x9FFFFu || is_code_page2(sp_p, sp_p + 1u)) { exit_reason = 2u; break; }
                                    m_w16(sp_p, (ip + ilen) & 0xFFFFu); r[4] = nsp;
                                }
                                ip = val; blk_cyc = blk_cyc + 5u; tot_insts = tot_insts + 1u;
                                exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                            }
                        }
                        case 13u: { // MOV r16 <-> sreg
                            let sr = auxA & 3u;
                            if ((u.x & 0x400000u) == 0u) { r[reg] = w_sregs[sr]; }
                            else {
                                if (sr == 2u && blk_cyc + 3u >= tgt_cyc) { exit_reason = 2u; break; }
                                let sv = r[reg]; w_sregs[sr] = sv; w_sbase[sr] = sv << 4u;
                                if (sr == 2u) { ss_base = sv << 4u; }
                                else if (sr == 1u) { cs_base = sv << 4u; exit_reason = check_pg((cs_base + ((ip + ilen) & 0xFFFFu)) & 0xFFFFFu, &cur_pg, &need_comp_pg); }
                            }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                        }
                        case 14u: { // XCHG AX,r / CBW / CWD / Flag ops
                            switch (auxA) {
                                case 0u: { let t = r[0]; r[0] = r[reg]; r[reg] = t; }
                                case 1u: { let al = r[0] & 0xFFu; r[0] = select(al, al | 0xFF00u, (al & 0x80u) != 0u); }
                                case 2u: { r[2] = select(0u, 0xFFFFu, (r[0] & 0x8000u) != 0u); }
                                case 3u: { flags = flags & ~F_CF; }
                                case 4u: { flags = flags | F_CF; }
                                case 5u: { flags = flags & ~F_IF; }
                                case 6u: {
                                    if ((w_pit.pic_irr & (~pic_imr & 0xFFu)) != 0u) { exit_reason = 2u; break; }
                                    flags = flags | F_IF;
                                }
                                case 7u: { flags = flags & ~F_DF; }
                                case 8u: { flags = flags | F_DF; }
                                case 11u: { flags ^= F_CF; }
                                case 9u: { flags = (flags & 0xFF00u) | (((r[0] >> 8u) & 0xD5u) | 2u); }
                                default: { r[0] = (r[0] & 0xFFu) | (((flags & 0xD5u) | 2u) << 8u); }
                            }
                            if (exit_reason != 0u) { break; }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc += select(2u, 4u, auxA == 11u); tot_insts++;
                        }
                        case 15u, 16u: { // MUL / IMUL / DIV (reg or mem)
                            let is8 = (u.x & 0x200000u) != 0u;
                            var v: u32 = 0u;
                            var rf: u32 = auxA;
                            if (sub == 15u) {
                                v = select(r[reg], r8(&r, reg), is8);
                            } else {
                                rf = reg;
                                let off = (r[auxA] + r[(u.x >> 15u) & 15u] + (u.y & 0xFFFFu)) & 0xFFFFu;
                                let p = (w_sbase[(u.x >> 19u) & 3u] + off) & 0xFFFFFu;
                                if (is8) {
                                    if (p >= 0xA0000u && p < 0xC0000u) { exit_reason = 2u; break; }
                                    v = m_r8(p);
                                } else {
                                    if (off == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                                    v = m_r16(p);
                                }
                            }
                            if (rf == 4u) { // MUL
                                if (is8) {
                                    let prod = (r[0] & 0xFFu) * v;
                                    r[0] = prod & 0xFFFFu;
                                    flags = (flags & ~(F_CF | F_OF)) | select(0u, F_CF | F_OF, (prod & 0xFF00u) != 0u);
                                } else {
                                    let prod = r[0] * v;
                                    r[0] = prod & 0xFFFFu;
                                    let hi = (prod >> 16u) & 0xFFFFu;
                                    r[2] = hi;
                                    flags = (flags & ~(F_CF | F_OF)) | select(0u, F_CF | F_OF, hi != 0u);
                                }
                            } else if (rf == 5u) { // IMUL
                                if (is8) {
                                    let a = (i32(r[0] & 0xFFu) << 24u) >> 24u;
                                    let b = (i32(v) << 24u) >> 24u;
                                    let prod = a * b;
                                    r[0] = u32(prod) & 0xFFFFu;
                                    let s8 = (i32(u32(prod) & 0xFFu) << 24u) >> 24u;
                                    flags = (flags & ~(F_CF | F_OF)) | select(0u, F_CF | F_OF, prod != s8);
                                } else {
                                    let a = (i32(r[0]) << 16u) >> 16u;
                                    let b = (i32(v) << 16u) >> 16u;
                                    let prod = a * b;
                                    let uprod = u32(prod);
                                    r[0] = uprod & 0xFFFFu;
                                    r[2] = (uprod >> 16u) & 0xFFFFu;
                                    let s16 = (i32(uprod & 0xFFFFu) << 16u) >> 16u;
                                    flags = (flags & ~(F_CF | F_OF)) | select(0u, F_CF | F_OF, prod != s16);
                                }
                            } else if (rf == 6u) { // DIV
                                if (v == 0u) { exit_reason = 2u; break; }
                                if (is8) {
                                    let q = r[0] / v;
                                    if (q > 0xFFu) { exit_reason = 2u; break; }
                                    r[0] = ((r[0] % v) << 8u) | q;
                                } else {
                                    let num = (r[2] << 16u) | r[0];
                                    let q = num / v;
                                    if (q > 0xFFFFu) { exit_reason = 2u; break; }
                                    r[0] = q & 0xFFFFu;
                                    r[2] = (num % v) & 0xFFFFu;
                                }
                            } else { // IDIV (rf == 7u)
                                if (is8) {
                                    let d = (i32(v) << 24u) >> 24u;
                                    let num = (i32(r[0]) << 16u) >> 16u;
                                    if (d == 0) { exit_reason = 2u; break; }
                                    let q = num / d;
                                    if (q < -128 || q > 127) { exit_reason = 2u; break; }
                                    let rem = num - q * d;
                                    r[0] = ((u32(rem) & 0xFFu) << 8u) | (u32(q) & 0xFFu);
                                } else {
                                    let d = (i32(v) << 16u) >> 16u;
                                    let num = i32((r[2] << 16u) | r[0]);
                                    if (d == 0 || (num == -2147483648 && d == -1)) { exit_reason = 2u; break; }
                                    let q = num / d;
                                    if (q < -32768 || q > 32767) { exit_reason = 2u; break; }
                                    let rem = num - q * d;
                                    r[0] = u32(q) & 0xFFFFu;
                                    r[2] = u32(rem) & 0xFFFFu;
                                }
                            }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 12u; tot_insts = tot_insts + 1u;
                        }
                        case 17u: { // RCL / RCR reg
                            let is8 = (u.x & 0x200000u) != 0u;
                            let bits = select(16u, 8u, is8);
                            let cnt = select(r[1] & 0x1Fu, u.y & 0x1Fu, (u.x & 0x400000u) != 0u) % (bits + 1u);
                            if (cnt != 0u) {
                                var v = select(r[reg], r8(&r, reg), is8);
                                var cf = flags & F_CF;
                                let mask = select(0xFFFFu, 0xFFu, is8);
                                let top = bits - 1u;
                                var of_v = (((v >> top) ^ cf) & 1u) != 0u;
                                if (cnt == 1u) {
                                    if (auxA == 2u) { let ncf = (v >> top) & 1u; v = ((v << 1u) | cf) & mask; cf = ncf; of_v = (((v >> top) ^ cf) & 1u) != 0u; }
                                    else { let ncf = v & 1u; v = (v >> 1u) | (cf << top); cf = ncf; }
                                } else if (auxA == 2u) {
                                    for (var k: u32 = 0u; k < cnt; k = k + 1u) { let ncf = (v >> top) & 1u; v = ((v << 1u) | cf) & mask; cf = ncf; }
                                    of_v = (((v >> top) ^ cf) & 1u) != 0u;
                                } else {
                                    for (var k: u32 = 0u; k < cnt; k = k + 1u) { let ncf = v & 1u; v = (v >> 1u) | (cf << top); cf = ncf; }
                                }
                                flags = (flags & ~(F_CF | F_OF)) | cf | select(0u, F_OF, of_v);
                                if (!is8) { r[reg] = v; } else { w8(&r, reg, v); }
                            }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u + cnt; tot_insts = tot_insts + 1u;
                        }
                        case 18u: { // XCHG r, r
                            if ((u.x & 0x200000u) == 0u) { let t = r[reg]; r[reg] = r[auxA]; r[auxA] = t; }
                            else { let t = r8(&r, reg); w8(&r, reg, r8(&r, auxA)); w8(&r, auxA, t); }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                        }
                        default: { exit_reason = 2u; }
                    }
                }
                case 5u: {
                    // === CLASS 5: 8-BIT REG ALU / MOV / FUSED-JCC / SHIFTS ===
                    let aop = (u.x >> 3u) & 15u;
                    let dst = (u.x >> 7u) & 15u;
                    let use_imm = (u.x & 0x80000u) != 0u;
                    if (aop <= 8u) {
                        let a = r8(&r, (u.x >> 11u) & 15u);
                        let b = select(r8(&r, (u.x >> 15u) & 15u), u.y & 0xFFu, use_imm);
                        let cf_in = flags & F_CF;
                        let res = alu_calc(aop, a, b, cf_in, 0xFFu);
                        if (dst < 8u) { w8(&r, dst, res); }
                        let fm = u.x >> 30u;
                        if (fm != 0u) { flags = alu_flags(aop, a, b, res, cf_in, 0xFFu, 0x80u, fm, flags); }
                        if ((u.x & 0x200000u) != 0u) {
                            let cc = (u.x >> 22u) & 15u;
                            let taken = select(eval_cc(cc, flags), eval_fused_cc(aop, cc, a, b, res, 0xFFu, 0x80u), fm == 0u);
                            let delta = u.y >> 16u;
                            ip = (ip + select(ilen, delta, taken)) & 0xFFFFu;
                            blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                            if (taken) {
                                exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                                if (delta >= 0x8000u && (flags & F_IF) != 0u && check_spin(ip, &r, flags)) {
                                    io_sync = 3u; tgt_cyc = 0u;
                                }
                            }
                        } else {
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u; tot_insts = tot_insts + 1u;
                        }
                    } else {
                        let cnt = select(r[1] & 0x1Fu, u.y & 0x1Fu, use_imm);
                        if (cnt >= 8u) { exit_reason = 2u; break; }
                        if (cnt != 0u) {
                            let v = r8(&r, dst);
                            let fm = u.x >> 30u;
                            var res: u32 = 0u; var cf: u32 = 0u; var of_v: bool = false;
                            if (aop <= 11u) {
                                if (aop == 9u) {
                                    cf = (v >> (8u - cnt)) & 1u; res = (v << cnt) & 0xFFu;
                                    of_v = (((res >> 7u) ^ cf) & 1u) != 0u;
                                } else {
                                    cf = (v >> (cnt - 1u)) & 1u;
                                    let sfill = select(0u, 0xFFu << (8u - cnt), aop == 11u && (v & 0x80u) != 0u);
                                    res = ((v >> cnt) | sfill) & 0xFFu;
                                    of_v = (aop == 10u) && (cnt == 1u) && ((v & 0x80u) != 0u);
                                }
                                if (fm != 0u) {
                                    flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF))
                                          | select(0u, F_SF, (res & 0x80u) != 0u) | select(0u, F_ZF, res == 0u)
                                          | select(0u, F_PF, (countOneBits(res) & 1u) == 0u)
                                          | cf | select(0u, F_OF, of_v);
                                }
                            } else {
                                if (aop == 12u) {
                                    res = ((v << cnt) | (v >> (8u - cnt))) & 0xFFu;
                                    cf = res & 1u; of_v = (((res >> 7u) ^ cf) & 1u) != 0u;
                                } else {
                                    res = ((v >> cnt) | (v << (8u - cnt))) & 0xFFu;
                                    cf = (res >> 7u) & 1u; of_v = (((res >> 7u) ^ (res >> 6u)) & 1u) != 0u;
                                }
                                if (fm != 0u) { flags = (flags & ~(F_CF|F_OF)) | cf | select(0u, F_OF, of_v); }
                            }
                            w8(&r, dst, res);
                        }
                        ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 3u + cnt;
                        tot_insts = tot_insts + max(1u, select(1u, cnt, use_imm && ilen >= 4u));
                    }
                }
                case 6u: {
                    // === CLASS 6: TURBO C / STACK SUPERINSTRUCTIONS (2-3 x86 insts/uOp!) ===
                    let sub = (u.x >> 3u) & 15u;
                    let rA = (u.x >> 7u) & 15u;
                    let rB = (u.x >> 11u) & 15u;
                    let flg0 = (u.x & 0x8000u) != 0u;
                    let flg1 = (u.x & 0x10000u) != 0u;
                    w_pit.spin_ip = 0xFFFFFFFFu;
                    switch (sub) {
                        case 0u: { // PUSH rA + PUSH rB (32-bit aligned fast path!)
                            let sp = r[4]; let nsp = (sp - 4u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (sp < 4u || p + 4u > 0xA0000u || is_code_page2(p, p + 3u)) { exit_reason = 2u; break; }
                            let vA = select(r[rA & 7u], w_sregs[rA & 3u], rA >= 8u);
                            let vB = select(r[rB & 7u], w_sregs[rB & 3u], rB >= 8u);
                            if ((p & 3u) == 0u) { mem[p >> 2u] = (vB & 0xFFFFu) | ((vA & 0xFFFFu) << 16u); }
                            else { m_w16(p + 2u, vA); m_w16(p, vB); }
                            r[4] = nsp; ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 2u;
                        }
                        case 1u: { // POP rA + POP rB (32-bit aligned fast path!)
                            let sp = r[4]; let p = (ss_base + sp) & 0xFFFFFu;
                            if (sp > 0xFFFCu || (p > 0x9FFFCu && p < 0xC0000u) || p > 0xFFFFCu) { exit_reason = 2u; break; }
                            var vA: u32 = 0u; var vB: u32 = 0u;
                            if ((p & 3u) == 0u) { let w = mem[p >> 2u]; vA = w & 0xFFFFu; vB = w >> 16u; }
                            else { vA = m_r16(p); vB = m_r16(p + 2u); }
                            r[4] = (sp + 4u) & 0xFFFFu;
                            if (rA < 8u) { r[rA] = vA; } else { let sr = rA & 3u; w_sregs[sr] = vA; w_sbase[sr] = vA << 4u; }
                            if (rB < 8u) { r[rB] = vB; } else { let sr = rB & 3u; w_sregs[sr] = vB; w_sbase[sr] = vB << 4u; }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 2u;
                        }
                        case 2u: { // PUSH BP + MOV BP, SP [+ optional PUSH rA]
                            let sp = r[4]; let need = select(2u, 4u, flg0);
                            let nsp = (sp - need) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (sp < need || p + need > 0xA0000u || is_code_page2(p, p + need - 1u)) { exit_reason = 2u; break; }
                            let bp_new = (sp - 2u) & 0xFFFFu;
                            let old_bp = r[5];
                            if (flg0) {
                                let vA = select(r[rA], bp_new, rA == 5u);
                                if ((p & 3u) == 0u) { mem[p >> 2u] = (vA & 0xFFFFu) | ((old_bp & 0xFFFFu) << 16u); }
                                else { m_w16(p + 2u, old_bp); m_w16(p, vA); }
                                r[5] = bp_new; r[4] = nsp; blk_cyc = blk_cyc + 10u; tot_insts = tot_insts + 3u;
                            } else {
                                m_w16(p, old_bp); r[5] = bp_new; r[4] = nsp; blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                            }
                            ip = (ip + ilen) & 0xFFFFu;
                        }
                        case 3u: { // [MOV SP, BP +] POP BP + RET/RETF [imm16]
                            let sp = select(r[4], r[5], flg0); let need = select(4u, 6u, flg1);
                            let p = (ss_base + sp) & 0xFFFFFu;
                            if (sp > (0x10000u - need) || (p > (0xA0000u - need) && p < 0xC0000u) || p > (0x100000u - need)) { exit_reason = 2u; break; }
                            if ((p & 3u) == 0u) { let w = mem[p >> 2u]; r[5] = w & 0xFFFFu; ip = w >> 16u; }
                            else { r[5] = m_r16(p); ip = m_r16(p + 2u); }
                            if (flg1) { let ncs = m_r16(p + 4u); w_sregs[1] = ncs; cs_base = ncs << 4u; w_sbase[1] = cs_base; }
                            r[4] = (sp + need + (u.y & 0xFFFFu)) & 0xFFFFu;
                            blk_cyc = blk_cyc + select(10u, 12u, flg0); tot_insts = tot_insts + select(2u, 3u, flg0);
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                        }
                        case 4u: { // PUSH rA + POP rB OR (flg0) POP ES/DS + PUSH CS + PUSH ES/DS
                            let sp = r[4]; let nsp = (sp - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (flg0) {
                                if (sp < 2u || sp == 0xFFFFu || p + 4u > 0xA0000u || is_code_page2(p, p + 3u)) { exit_reason = 2u; break; }
                                let v = m_r16(p + 2u);
                                w_sregs[rA] = v; w_sbase[rA] = v << 4u;
                                if ((p & 3u) == 0u) { mem[p >> 2u] = (v & 0xFFFFu) | ((w_sregs[1] & 0xFFFFu) << 16u); }
                                else { m_w16(p + 2u, w_sregs[1]); m_w16(p, v); }
                                r[4] = nsp; blk_cyc = blk_cyc + 12u; tot_insts = tot_insts + 3u;
                            } else {
                                if (nsp == 0xFFFFu || p >= 0x9FFFFu || is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                                let vA = select(r[rA & 7u], w_sregs[rA & 3u], rA >= 8u);
                                m_w16(p, vA);
                                if (rB < 8u) { r[rB] = vA; } else { let sr = rB & 3u; w_sregs[sr] = vA; w_sbase[sr] = vA << 4u; }
                                blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 2u;
                            }
                            ip = (ip + ilen) & 0xFFFFu;
                        }
                        case 5u: { // MOV rA, rB + MOV ES/DS, rC
                            r[rA] = r[rB];
                            let sv = r[u.y & 7u];
                            let sr = select(0u, 3u, flg0);
                            w_sregs[sr] = sv; w_sbase[sr] = sv << 4u;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                        }
                        case 6u: { // SHL rA, 1 + RCL rB, 1 (32-bit shift left by 1)
                            let va = r[rA]; let cf1 = (va >> 15u) & 1u; let lo = (va << 1u) & 0xFFFFu;
                            let vb = r[rB]; let cf2 = (vb >> 15u) & 1u; let hi = ((vb << 1u) | cf1) & 0xFFFFu;
                            r[rA] = lo; r[rB] = hi;
                            let of_v = (((hi >> 15u) ^ cf2) & 1u) != 0u;
                            flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF)) | select(0u, F_SF, (lo & 0x8000u) != 0u)
                                  | select(0u, F_ZF, lo == 0u) | select(0u, F_PF, (countOneBits(lo & 0xFFu) & 1u) == 0u) | cf2 | select(0u, F_OF, of_v);
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 7u; tot_insts = tot_insts + 2u;
                        }
                        case 7u: { // MOV rA, rB + INC/DEC rB (dead flags)
                            let v = r[rB];
                            r[rA] = v;
                            r[rB] = (v + select(1u, 0xFFFFu, flg0)) & 0xFFFFu;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                        }
                        case 8u: { // 32-bit dual load: MOV rA, [moff] + MOV rB, [moff+2]
                            let p = (w_sbase[u.y >> 16u] + (u.y & 0xFFFFu)) & 0xFFFFFu;
                            if ((p > 0x9FFFCu && p < 0xC0000u) || p > 0xFFFFCu) { exit_reason = 2u; break; }
                            if ((p & 3u) == 0u) { let w = mem[p >> 2u]; r[rA] = w & 0xFFFFu; r[rB] = w >> 16u; }
                            else { r[rA] = m_r16(p); r[rB] = m_r16(p + 2u); }
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                        }
                        case 9u: { // MOV r8_A, r8_B + MOV r8_C, imm8
                            w8(&r, rA, r8(&r, rB));
                            w8(&r, (u.y >> 8u) & 7u, u.y & 0xFFu);
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 6u; tot_insts = tot_insts + 2u;
                        }
                        case 10u: { // LEAVE (SP = BP; BP = POP16)
                            let sp = r[5]; let p = (ss_base + sp) & 0xFFFFFu;
                            if (sp == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { exit_reason = 2u; break; }
                            r[5] = m_r16(p); r[4] = (sp + 2u) & 0xFFFFu;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 5u; tot_insts = tot_insts + 1u;
                        }
                        case 11u: { // ENTER imm16, 0 (PUSH BP; BP = SP; SP -= imm16)
                            let sp = r[4]; let nsp = (sp - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (nsp == 0xFFFFu || p >= 0x9FFFFu || is_code_page2(p, p + 1u)) { exit_reason = 2u; break; }
                            m_w16(p, r[5]); r[5] = nsp; r[4] = (nsp - (u.y & 0xFFFFu)) & 0xFFFFu;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 10u; tot_insts = tot_insts + 1u;
                        }
                        default: { exit_reason = 2u; }
                    }
                }
                case 4u: {
                    // === CLASS 4: STRINGS / REP / FAST VGA I/O / INT / IRET ===
                    let sub = (u.x >> 3u) & 15u;
                    let seg = (u.x >> 19u) & 3u;
                    let df = (flags & F_DF) != 0u;
                    let vm = w_pit.vga_mode;
                    w_pit.spin_ip = 0xFFFFFFFFu;
                    switch (sub) {
                        case 0u, 1u: { // MOVSB / MOVSW
                            let is16 = (sub == 1u); let stp = select(1u, 2u, is16);
                            let si = r[6]; let di = r[7];
                            let ps = (w_sbase[seg] + si) & 0xFFFFFu; let pd = (w_sbase[0] + di) & 0xFFFFFu;
                            if (!is16 && vm == 3u && ps >= 0xA0000u && ps < 0xB0000u && pd >= 0xA0000u && pd < 0xB0000u) {
                                let lat = vga_vram[ps - 0xA0000u]; w_pit.vga_latch = lat;
                                let doff = pd - 0xA0000u; let mm = w_pit.vga_mm32;
                                vga_vram[doff] = (vga_vram[doff] & ~mm) | (lat & mm);
                                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                            } else if (!is16 && vm == 2u && (ps < 0xA0000u || ps >= 0xC0000u) && pd >= 0xA0000u && pd < 0xB0000u) {
                                let v32 = m_r8(ps) * 0x01010101u; let doff = pd - 0xA0000u; let mm = w_pit.vga_mm32;
                                vga_vram[doff] = (vga_vram[doff] & ~mm) | (v32 & mm);
                                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                            } else if (is16) {
                                if (si == 0xFFFFu || di == 0xFFFFu || (ps >= 0x9FFFFu && ps < 0xC0000u) || ps >= 0xFFFFFu || pd >= 0x9FFFFu || is_code_page2(pd, pd + 1u)) { exit_reason = 2u; break; }
                                m_w16(pd, m_r16(ps));
                            } else {
                                if ((ps >= 0xA0000u && ps < 0xC0000u) || pd >= 0xA0000u || is_code_page1(pd)) { exit_reason = 2u; break; }
                                m_w8(pd, m_r8(ps));
                            }
                            r[6] = select(si + stp, si - stp, df) & 0xFFFFu;
                            r[7] = select(di + stp, di - stp, df) & 0xFFFFu;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 2u, 3u: { // STOSB / STOSW
                            let is16 = (sub == 3u); let stp = select(1u, 2u, is16);
                            let di = r[7]; let pd = (w_sbase[0] + di) & 0xFFFFFu;
                            if (vm == 1u && pd >= 0xA0000u && pd < 0xB0000u && (!is16 || (di != 0xFFFFu && pd <= 0xAFFFEu))) {
                                if (is16) { vga13_w16(pd - 0xA0000u, r[0]); } else { vga13_w8(pd - 0xA0000u, r[0] & 0xFFu); }
                                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                            } else if (vm >= 2u && pd >= 0xA0000u && pd < 0xB0000u && (!is16 || (di != 0xFFFFu && pd <= 0xAFFFEu))) {
                                let doff = pd - 0xA0000u; let mm = w_pit.vga_mm32;
                                let s0 = select((r[0] & 0xFFu) * 0x01010101u, w_pit.vga_latch, vm == 3u);
                                vga_vram[doff] = (vga_vram[doff] & ~mm) | (s0 & mm);
                                if (is16) {
                                    let s1 = select(((r[0] >> 8u) & 0xFFu) * 0x01010101u, w_pit.vga_latch, vm == 3u);
                                    vga_vram[doff + 1u] = (vga_vram[doff + 1u] & ~mm) | (s1 & mm);
                                }
                                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                            } else if (is16) {
                                if (di == 0xFFFFu || pd >= 0x9FFFFu || is_code_page2(pd, pd + 1u)) { exit_reason = 2u; break; }
                                m_w16(pd, r[0]);
                            } else {
                                if (pd >= 0xA0000u || is_code_page1(pd)) { exit_reason = 2u; break; }
                                m_w8(pd, r[0] & 0xFFu);
                            }
                            r[7] = select(di + stp, di - stp, df) & 0xFFFFu;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 4u, 5u: { // LODSB / LODSW
                            let is16 = (sub == 5u); let stp = select(1u, 2u, is16);
                            let si = r[6]; let ps = (w_sbase[seg] + si) & 0xFFFFFu;
                            if (!is16 && vm >= 2u && ps >= 0xA0000u && ps < 0xB0000u && (st.vga_gc[5] & 0x08u) == 0u) {
                                let lat = vga_vram[ps - 0xA0000u]; w_pit.vga_latch = lat;
                                r[0] = (r[0] & 0xFF00u) | ((lat >> ((st.vga_gc[4] & 3u) * 8u)) & 0xFFu);
                                had_vga = true;
                            } else if (is16) {
                                if (si == 0xFFFFu || (ps >= 0x9FFFFu && ps < 0xC0000u) || ps >= 0xFFFFFu) { exit_reason = 2u; break; }
                                r[0] = m_r16(ps);
                            } else {
                                if (ps >= 0xA0000u && ps < 0xC0000u) { exit_reason = 2u; break; }
                                r[0] = (r[0] & 0xFF00u) | m_r8(ps);
                            }
                            r[6] = select(si + stp, si - stp, df) & 0xFFFFu;
                            ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                        }
                        case 6u, 7u, 8u, 9u: { // REP MOVS / REP STOS
                            let is16 = (sub & 1u) != 0u; let stp = select(1u, 2u, is16);
                            let cx = r[1];
                            if (cx == 0u) { ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 2u; tot_insts = tot_insts + 1u; }
                            else {
                                let batch = min(cx, min(256u, max(1u, (tgt_cyc - blk_cyc) / 3u)));
                                let nb = batch * stp;
                                let di = r[7]; let pd0 = (w_sbase[0] + di) & 0xFFFFFu;
                                if (sub <= 7u) {
                                    let si = r[6]; let ps0 = (w_sbase[seg] + si) & 0xFFFFFu;
                                    if (!df && !is16 && vm == 3u && (si + nb <= 0x10000u) && (di + nb <= 0x10000u) && ps0 >= 0xA0000u && (ps0 + nb <= 0xB0000u) && pd0 >= 0xA0000u && (pd0 + nb <= 0xB0000u) && (pd0 >= ps0 + nb || ps0 >= pd0 + nb || pd0 <= ps0)) {
                                        let soff = ps0 - 0xA0000u; let doff = pd0 - 0xA0000u; let mm = w_pit.vga_mm32;
                                        for (var i: u32 = 0u; i < batch; i = i + 1u) { vga_vram[doff + i] = (vga_vram[doff + i] & ~mm) | (vga_vram[soff + i] & mm); }
                                        w_pit.vga_latch = vga_vram[soff + batch - 1u];
                                        w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                                    } else if (!df && (si + nb <= 0x10000u) && (di + nb <= 0x10000u) && ((ps0 + nb <= 0xA0000u) || (ps0 >= 0xC0000u && ps0 + nb <= 0x100000u)) && ((pd0 + nb <= 0xA0000u) || (pd0 >= 0xD0000u && pd0 + nb <= 0xE0000u)) && !is_code_page2(pd0, pd0 + nb - 1u)) {
                                        if (is16) { for (var i: u32 = 0u; i < batch; i = i + 1u) { m_w16(pd0 + i * 2u, m_r16(ps0 + i * 2u)); } }
                                        else { for (var i: u32 = 0u; i < batch; i = i + 1u) { m_w8(pd0 + i, m_r8(ps0 + i)); } }
                                    } else { exit_reason = 2u; break; }
                                    r[6] = (si + nb) & 0xFFFFu;
                                } else {
                                    let ax = r[0];
                                    if (!df && vm == 1u && (di + nb <= 0x10000u) && pd0 >= 0xA0000u && (pd0 + nb <= 0xB0000u)) {
                                        let doff = pd0 - 0xA0000u;
                                        if (is16) { for (var i: u32 = 0u; i < batch; i = i + 1u) { vga13_w16(doff + i * 2u, ax); } }
                                        else { for (var i: u32 = 0u; i < batch; i = i + 1u) { vga13_w8(doff + i, ax & 0xFFu); } }
                                        w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                                    } else if (!df && vm >= 2u && (di + nb <= 0x10000u) && pd0 >= 0xA0000u && (pd0 + nb <= 0xB0000u)) {
                                        let doff = pd0 - 0xA0000u; let mm = w_pit.vga_mm32; let nmm = ~mm;
                                        let m0 = select((ax & 0xFFu) * 0x01010101u, w_pit.vga_latch, vm == 3u) & mm;
                                        if (is16) {
                                            let m1 = select(((ax >> 8u) & 0xFFu) * 0x01010101u, w_pit.vga_latch, vm == 3u) & mm;
                                            for (var i: u32 = 0u; i < batch; i = i + 1u) {
                                                let j = doff + i * 2u;
                                                vga_vram[j] = (vga_vram[j] & nmm) | m0;
                                                vga_vram[j + 1u] = (vga_vram[j + 1u] & nmm) | m1;
                                            }
                                        } else {
                                            for (var i: u32 = 0u; i < batch; i = i + 1u) { vga_vram[doff + i] = (vga_vram[doff + i] & nmm) | m0; }
                                        }
                                        w_pit.polls_3da = 0u; w_pit.polls_idle = 0u; had_vga = true;
                                    } else if (!df && (di + nb <= 0x10000u) && ((pd0 + nb <= 0xA0000u) || (pd0 >= 0xD0000u && pd0 + nb <= 0xE0000u)) && !is_code_page2(pd0, pd0 + nb - 1u)) {
                                        if (is16) { for (var i: u32 = 0u; i < batch; i = i + 1u) { m_w16(pd0 + i * 2u, ax); } }
                                        else { for (var i: u32 = 0u; i < batch; i = i + 1u) { m_w8(pd0 + i, ax & 0xFFu); } }
                                    } else { exit_reason = 2u; break; }
                                }
                                r[7] = (di + nb) & 0xFFFFu; r[1] = (cx - batch) & 0xFFFFu;
                                if (cx == batch) { ip = (ip + ilen) & 0xFFFFu; }
                                blk_cyc = blk_cyc + batch * 3u; tot_insts = tot_insts + batch;
                            }
                        }
                        case 10u: { // IN AL, DX (0x3DA/0x3BA) & IN AX, DX (Mouse 0x510..0x518)
                            let port = r[2];
                            if (seg == 0u && (port == 0x3DAu || port == 0x3BAu)) {
                                st.vga_ac_ff = 0u;
                                w_pit.vga_hb = w_pit.vga_hb + 1u;
                                let in_vs = w_pit.vga_beam >= 750u;
                                let in_hb = select(0u, 1u, (w_pit.vga_hb & 15u) >= 8u || in_vs);
                                r[0] = (r[0] & 0xFF00u) | select(0u, 8u, in_vs) | in_hb;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                                w_pit.polls_3da = w_pit.polls_3da + 1u; had_vga = true;
                                if (w_pit.polls_3da >= 32u) { io_sync = 2u; tgt_cyc = 0u; }
                            } else if (seg == 0u && port == 0x3CFu) {
                                r[0] = (r[0] & 0xFF00u) | (st.vga_gc[st.vga_gc_idx & 15u] & 255u);
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc += 8u; tot_insts++;
                            } else if (seg == 0u && (port == 0x201u || port == 0x388u)) {
                                r[0] = (r[0] & 0xFF00u) | 0xFFu;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (seg == 1u && port >= 0x510u && port <= 0x518u && (port & 1u) == 0u) {
                                if (port == 0x510u) { r[0] = u32(st.mouse_x) & 0xFFFFu; }
                                else if (port == 0x512u) { r[0] = u32(st.mouse_y) & 0xFFFFu; }
                                else if (port == 0x514u) { r[0] = st.mouse_buttons & 0xFFFFu; }
                                else if (port == 0x516u) { r[0] = u32(st.mouse_mickey_x) & 0xFFFFu; st.mouse_mickey_x = 0; }
                                else { r[0] = u32(st.mouse_mickey_y) & 0xFFFFu; st.mouse_mickey_y = 0; }
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (seg == 1u && port >= 0x530u && port <= 0x536u && (port & 1u) == 0u) {
                                if (port == 0x530u) { r[0] = st.ems_res_ax & 0xFFFFu; }
                                else if (port == 0x532u) { r[0] = st.ems_res_bx & 0xFFFFu; }
                                else if (port == 0x534u) { r[0] = st.ems_res_cx & 0xFFFFu; }
                                else { r[0] = st.ems_res_dx & 0xFFFFu; }
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else { exit_reason = 2u; }
                        }
                        case 11u, 12u: { // OUT DX, AL / AX (VGA 3C4/3C5/3CE/3CF/3D4/3D5 + EMS 530..538)
                            let port = r[2]; let al = r[0] & 0xFFu; let ah = (r[0] >> 8u) & 0xFFu;
                            if (port == 0x3C4u || (port == 0x3C5u && sub == 11u)) {
                                if (port == 0x3C4u) { st.vga_seq_idx = al & 7u; if (sub == 12u) { st.vga_sr[al & 7u] = ah; } }
                                else { st.vga_sr[st.vga_seq_idx & 7u] = al; }
                                update_vga_fast_mode(); had_vga = true;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (port == 0x3CEu || (port == 0x3CFu && sub == 11u)) {
                                if (port == 0x3CEu) { st.vga_gc_idx = al & 15u; if (sub == 12u && (al & 15u) < 9u) { st.vga_gc[al & 15u] = ah; } }
                                else { let gi = st.vga_gc_idx & 15u; if (gi < 9u) { st.vga_gc[gi] = al; } }
                                update_vga_fast_mode(); had_vga = true;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (port == 0x3D4u || port == 0x3B4u || ((port == 0x3D5u || port == 0x3B5u) && sub == 11u)) {
                                if (port == 0x3D4u || port == 0x3B4u) { st.vga_crtc_idx = al & 0x1Fu; if (sub == 12u) { st.vga_cr[al & 0x1Fu] = ah; } }
                                else { st.vga_cr[st.vga_crtc_idx & 0x1Fu] = al; }
                                had_vga = true;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (port == 0x3C0u && sub == 11u) {
                                if (st.vga_ac_ff == 0u) { st.vga_ac_idx = al & 0x3Fu; st.vga_ac_ff = 1u; }
                                else { st.vga_ac[st.vga_ac_idx & 0x1Fu] = al; st.vga_ac_ff = 0u; }
                                had_vga = true;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (sub == 12u && port >= 0x530u && port <= 0x536u && (port & 1u) == 0u) {
                                let v16 = r[0] & 0xFFFFu;
                                if (port == 0x530u) { st.ems_arg_ax = v16; }
                                else if (port == 0x532u) { st.ems_arg_bx = v16; }
                                else if (port == 0x534u) { st.ems_arg_cx = v16; }
                                else { st.ems_arg_dx = v16; }
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (sub == 12u && port == 0x538u && ((st.ems_arg_ax >> 8u) & 0xFFu) == 0x44u) {
                                let e_al = st.ems_arg_ax & 0xFFu;
                                let e_bx = st.ems_arg_bx & 0xFFFFu;
                                let e_cx = st.ems_arg_cx & 0xFFFFu;
                                let e_dx = st.ems_arg_dx & 0xFFFFu;
                                st.ems_res_bx = e_bx; st.ems_res_cx = e_cx; st.ems_res_dx = e_dx;
                                if (e_al >= 4u) {
                                    st.ems_res_ax = 0x8B00u | e_al;
                                } else if (e_dx >= 16u || st.ems_handle_active[e_dx] == 0u) {
                                    st.ems_res_ax = 0x8300u | e_al;
                                } else {
                                    var np: u32 = 0xFFFFFFFFu;
                                    var found = (e_bx == 0xFFFFu);
                                    if (!found) {
                                        for (var ep: u32 = 0u; ep < 128u; ep = ep + 1u) {
                                            if (st.ems_page_owner[ep] == e_dx && st.ems_page_logical[ep] == e_bx) {
                                                np = ep; found = true; break;
                                            }
                                        }
                                    }
                                    if (!found) {
                                        st.ems_res_ax = 0x8A00u | e_al;
                                    } else {
                                        let op = st.ems_slot_page[e_al];
                                        if (op != np) {
                                            let fw = (0xD0000u + e_al * 0x4000u) >> 2u;
                                            remap = vec3u(fw, op, np);
                                            st.ems_slot_page[e_al] = np;
                                            st.page_valid[6] = st.page_valid[6] & 0x0000FFFFu;
                                        }
                                        st.ems_res_ax = e_al;
                                    }
                                }
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                                if (remap.x != 0u || w_pit.vga_mode <= 2u) { exit_reason = 1u; break; }
                            } else { exit_reason = 2u; }
                        }
                        case 13u: { // INT imm8
                            let sp = r[4]; let nsp = (sp - 6u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                            if (sp < 6u || p + 6u > 0xA0000u || is_code_page2(p, p + 5u)) { exit_reason = 2u; break; }
                            let vec = u.y & 0xFFu;
                            w_pit.polls_3da = 0u;
                            if (vec == 0x16u) {
                                let ah = (r[0] >> 8u) & 0xFFu;
                                if ((ah == 0x01u || ah == 0x11u) && (flags & F_IF) != 0u && m_r16(0x41Au) == m_r16(0x41Cu)) {
                                    w_pit.polls_idle = w_pit.polls_idle + 1u;
                                    if (w_pit.polls_idle >= 8u) { io_sync = 3u; tgt_cyc = 0u; break; }
                                } else { w_pit.polls_idle = 0u; }
                            } else if (vec != 0x1Au && vec != 0x28u) { w_pit.polls_idle = 0u; }
                            m_w16(p + 4u, (flags & FLAGS_VALID_MASK) | FLAGS_FIXED_ON);
                            m_w16(p + 2u, w_sregs[1]);
                            m_w16(p, (ip + ilen) & 0xFFFFu);
                            r[4] = nsp; flags = flags & ~(F_IF | F_TF);
                            ip = m_r16(vec * 4u); let ncs = m_r16(vec * 4u + 2u);
                            w_sregs[1] = ncs; cs_base = ncs << 4u; w_sbase[1] = cs_base;
                            blk_cyc = blk_cyc + 12u; tot_insts = tot_insts + 1u;
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                        }
                        case 14u: { // IRET
                            let sp = r[4]; let p = (ss_base + sp) & 0xFFFFFu;
                            if (sp > 0xFFF9u || p + 6u > 0xA0000u) { exit_reason = 2u; break; }
                            let nfl = (m_r16(p + 4u) & FLAGS_VALID_MASK) | FLAGS_FIXED_ON;
                            if ((nfl & F_TF) != 0u || ((nfl & F_IF) != 0u && (w_pit.pic_irr & (~pic_imr & 0xFFu)) != 0u)) { exit_reason = 2u; break; }
                            ip = m_r16(p); let ncs = m_r16(p + 2u);
                            r[4] = (sp + 6u) & 0xFFFFu;
                            w_sregs[1] = ncs; cs_base = ncs << 4u; w_sbase[1] = cs_base;
                            flags = nfl; blk_cyc = blk_cyc + 10u; tot_insts = tot_insts + 1u;
                            exit_reason = check_pg((cs_base + ip) & 0xFFFFFu, &cur_pg, &need_comp_pg);
                        }
                        case 15u: { // Fast IN AL, 0x61 / OUT 0x20, AL (EOI) / OUT 0x61, AL (no-change)
                            let port = u.y & 0xFFu;
                            let al = r[0] & 0xFFu;
                            if (seg == 0u && port == 0x61u) {
                                let refresh = ((st.cycles_lo + tot_cyc + blk_cyc) >> 7u) & 1u;
                                r[0] = (r[0] & 0xFF00u) | (w_pit.port61 & 0x0Fu) | (refresh << 4u) | ((w_pit.o2 & 1u) << 5u);
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (seg == 1u && port == 0x20u && al == 0x20u) {
                                let isr = st.pic_isr;
                                if (isr != 0u) { st.pic_isr = isr & (isr - 1u); }
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (seg == 1u && port == 0x61u && (al & 0x80u) == 0u && (al & 3u) == (w_pit.port61 & 3u)) {
                                w_pit.port61 = al;
                                ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 8u; tot_insts = tot_insts + 1u;
                            } else if (seg == 2u || seg == 3u) {
                                // Batched REPNE SCASB (seg==2) / REPE SCASB (seg==3)
                                if (r[1] == 0u) {
                                    ip = (ip + ilen) & 0xFFFFu; blk_cyc = blk_cyc + 4u; tot_insts = tot_insts + 1u;
                                } else {
                                    let es_base = w_sbase[0];
                                    let rem_c = max(1u, (tgt_cyc - blk_cyc) / 3u);
                                    let max_nw = select(0x10000u - r[7], r[7] + 1u, df);
                                    let n = min(r[1], min(min(rem_c, 256u), max_nw));
                                    let dp0 = (es_base + r[7]) & 0xFFFFFu;
                                    if (df && dp0 < (n - 1u)) { exit_reason = 2u; }
                                    else {
                                        let dp_lo = select(dp0, dp0 - (n - 1u), df);
                                        let dp_hi = select(dp0 + (n - 1u), dp0, df);
                                        if ((dp_lo < 0xA0000u && dp_hi >= 0xA0000u) || (dp_lo >= 0xA0000u && dp_lo < 0xC0000u) || dp_hi >= 0x100000u) {
                                            exit_reason = 2u;
                                        } else {
                                            let stop_eq = (seg == 2u);
                                            var done_n: u32 = 0u; var last_b: u32 = 0u; var stopped = false; var cur_p = dp0;
                                            for (var k: u32 = 0u; k < n; k = k + 1u) {
                                                let b = m_r8(cur_p);
                                                last_b = b; done_n = k + 1u;
                                                if ((al == b) == stop_eq) { stopped = true; break; }
                                                cur_p = select(cur_p + 1u, cur_p - 1u, df);
                                            }
                                            flags = alu_flags(5u, al, last_b, (al - last_b) & 0xFFu, 0u, 0xFFu, 0x80u, 1u, flags);
                                            r[1] = (r[1] - done_n) & 0xFFFFu;
                                            r[7] = select((r[7] + done_n) & 0xFFFFu, (r[7] - done_n) & 0xFFFFu, df);
                                            if (stopped || r[1] == 0u) { ip = (ip + ilen) & 0xFFFFu; }
                                            blk_cyc = blk_cyc + done_n * 3u; tot_insts = tot_insts + done_n;
                                        }
                                    }
                                }
                            } else { exit_reason = 2u; }
                        }
                        default: { exit_reason = 2u; }
                    }
                }
                default: { exit_reason = 2u; }
            }
        } // end inner uOp loop

        if (exit_reason == 0u && ip >= 0xFFF8u) { exit_reason = 2u; }
        tot_cyc = tot_cyc + (blk_cyc - blk_cyc_start);

        var pit_n: u32 = 0u;
        if (exit_reason != 0u) {
            if (blk_cyc < full_tgt) {
                st.fs_block_samples = block;
                st.fs_block_cyc_done = blk_cyc;
                st.fs_block_rem_cyc = full_tgt - blk_cyc;
                break;
            }
            pit_n = block;
        } else if (io_sync < 2u && blk_cyc < full_tgt) {
            st.fs_block_samples = block;
            st.fs_block_cyc_done = blk_cyc;
            st.fs_block_rem_cyc = full_tgt - blk_cyc;
            if (w_pit.vga_mode <= 2u && w_sregs[1] != 0xF000u && w_pit.polls_3da == 0u) {
                exit_reason = 1u;
                break;
            }
            resuming_block = true;
            continue;
        } else {
            pit_n = select(block, max(1u, min(block, (blk_cyc + cps - 1u) / cps)), io_sync >= 2u);
            if (io_sync >= 2u) {
                w_pit.polls_3da = 0u; w_pit.polls_idle = 0u;
                let s_after = s + pit_n;
                if (s_after < num_samples && (w_pit.pic_irr & (~pic_imr & 0xFFu)) == 0u && w_pit.c0 > (26u + pit_n * 25u)) {
                    let safe_pit = (w_pit.c0 - pit_n * 25u - 1u) / 25u;
                    var skip = min(num_samples - s_after, safe_pit);
                    if (io_sync == 2u) {
                        let bm0 = w_pit.vga_beam;
                        let bm = (bm0 + pit_n) % 800u;
                        let crossed = (pit_n >= 50u) || ((bm0 >= 750u) != (bm >= 750u));
                        let dist_edge = select(800u - bm, 750u - bm, bm < 750u);
                        skip = select(min(skip, dist_edge), 0u, crossed);
                    }
                    pit_n = pit_n + skip;
                }
            }
        }

        for (var k: u32 = 0u; k < pit_n; k = k + 1u) {
            let smp = pit_step_one();
            let out_idx = audio_base + s + k;
            if (out_idx < 4096u) { audio_out[out_idx] = smp; }
        }
        s = s + pit_n;
        w_pit.vga_beam = (w_pit.vga_beam + pit_n) % 800u;
        if (exit_reason != 0u) { break; }
        if (had_vga && w_pit.vga_mode > 2u) { non_vga_blks = 0u; } else { non_vga_blks = non_vga_blks + pit_n; }
        if (non_vga_blks >= 8u && w_sregs[1] != 0xF000u && w_pit.polls_3da == 0u && s < num_samples) { exit_reason = 1u; break; }
    }

    for (var i: u32 = 0u; i < 8u; i = i + 1u) { st.regs[i] = r[i]; }
    for (var i: u32 = 0u; i < 4u; i = i + 1u) { st.sregs[i] = w_sregs[i]; }
    st.ip = ip; st.flags = flags;
    if (tot_insts > 0u) {
        let oi = st.inst_count_lo; st.inst_count_lo = oi + tot_insts;
        if (st.inst_count_lo < oi) { st.inst_count_hi = st.inst_count_hi + 1u; }
    }
    if (tot_cyc > 0u) {
        let oc = st.cycles_lo; st.cycles_lo = oc + tot_cyc;
        if (st.cycles_lo < oc) { st.cycles_hi = st.cycles_hi + 1u; }
    }
    st.pit_acc = w_pit.acc;
    st.pit_count[0] = w_pit.c0; st.pit_count[1] = w_pit.c1; st.pit_count[2] = w_pit.c2;
    st.pit_out[2] = w_pit.o2; st.pit2_period = w_pit.period;
    st.pic_irr = w_pit.pic_irr;
    st.port61 = w_pit.port61;
    st.spk_lp = w_pit.spk_lp; st.spk_hp_x = w_pit.spk_hp_x; st.spk_hp_y = w_pit.spk_hp_y;
    st.vga_status1 = w_pit.vga_beam;
    st.vga_scanline_phase = w_pit.vga_hb;
    st.vga_latch = w_pit.vga_latch;
    st.fs_s = s;

    if (s >= num_samples) {
        st.fs_state = 0u; st.fs_block_rem_cyc = 0u;
        ind_cf.comp_x = 0u; ind_cold.x = 0u; ind_fast.x = 0u; ind_cf.fin_x = 0u;
    } else if (exit_reason == 1u) {
        st.fs_state = 1u;
        ind_cf.comp_x = 0u; ind_cold.x = 0u; ind_fast.x = 1u; ind_cf.fin_x = 1u;
    } else if (exit_reason == 3u) {
        st.comp_page = need_comp_pg; st.fs_state = 3u;
        ind_cf.comp_x = 64u; ind_cold.x = 0u; ind_fast.x = 0u; ind_cf.fin_x = 1u;
    } else {
        st.fs_state = 2u;
        ind_cf.comp_x = 0u; ind_cold.x = 1u; ind_fast.x = 0u; ind_cf.fin_x = 1u;
    }
}

@compute @workgroup_size(32)
fn hot_main(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { execute_hot(); }
    storageBarrier();
    workgroupBarrier();
    let frame = remap.x;
    if frame != 0u {
        for (var i = lane; i < 4096u; i += 32u) {
            if remap.y < 128u { mem[0x40000u + remap.y * 4096u + i] = mem[frame + i]; }
            if remap.z < 128u { mem[frame + i] = mem[0x40000u + remap.z * 4096u + i]; }
        }
    }
}
