// ============================================================================
// GPU-PC Stage 1: Parallel GPU x86-to-uOp JIT Compiler (WebGPU WGSL)
// ============================================================================
// Dispatched with 64 workgroups x 64 threads = 4,096 threads in parallel!
// Compiles an entire 4 KB physical page of 8086/186 machine code into compact
// 64-bit (vec2<u32>) pre-decoded RISC uOps with:
//   - Pre-resolved segment overrides & zero-switch EA (base_r, idx_r, disp16)
//   - Multi-shift superinstruction fusion (SHL/SHR/SAR r, 1 x N -> shift N)
//   - Branch superinstruction fusion (INC/DEC + JZ/JNZ, CMP + Jcc, LOOP, JCXZ)
//   - Exact page-end guard (last 8 bytes of each 4 KB page emit COLD)
// ============================================================================

struct PcStateHeader {
    // Only need offsets at the end of PcState — use full matching struct layout!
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
    // --- GPU JIT / Split-Pipeline Handoff State ---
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
}

struct DispatchArgs {
    x: u32, y: u32, z: u32, pad: u32,
}

@group(0) @binding(0) var<storage, read> mem: array<u32>;
@group(0) @binding(1) var<storage, read_write> uops: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> st: PcStateHeader;
@group(0) @binding(3) var<storage, read_write> ind_hot: DispatchArgs;
@group(0) @binding(4) var<storage, read_write> ind_cold: DispatchArgs;

fn rd8(p: u32) -> u32 {
    return (mem[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFu;
}

fn rd16(p: u32) -> u32 {
    let wi = p >> 2u;
    let bp = p & 3u;
    if (bp <= 2u) { return (mem[wi] >> (bp * 8u)) & 0xFFFFu; }
    return (mem[wi] >> 24u) | ((mem[(wi + 1u) & 0x3FFFFu] & 0xFFu) << 8u);
}

fn sxt8(b: u32) -> u32 {
    return select(b & 0xFFu, (b & 0xFFu) | 0xFF00u, (b & 0x80u) != 0u);
}

// Decode 8086 ModR/M memory operand (mf != 3) into:
//   x = base_r (0..7 or 8=zero), y = idx_r (0..7 or 8=zero),
//   z = seg (0..3 with seg_ovr applied), w = (ilen_modrm << 16) | disp16
fn dec_ea(p_op: u32, mf: u32, rmf: u32, seg_ovr: i32) -> vec4<u32> {
    var br: u32 = 8u;
    var ir: u32 = 8u;
    var seg: u32 = 3u; // DS
    var disp: u32 = 0u;
    var ilen: u32 = 2u;

    if (mf == 0u && rmf == 6u) {
        disp = rd16(p_op + 2u);
        ilen = 4u;
    } else {
        switch (rmf) {
            case 0u: { br = 3u; ir = 6u; }            // BX+SI
            case 1u: { br = 3u; ir = 7u; }            // BX+DI
            case 2u: { br = 5u; ir = 6u; seg = 2u; }  // BP+SI (SS)
            case 3u: { br = 5u; ir = 7u; seg = 2u; }  // BP+DI (SS)
            case 4u: { br = 6u; }                     // SI
            case 5u: { br = 7u; }                     // DI
            case 6u: { br = 5u; seg = 2u; }           // BP (SS)
            default: { br = 3u; }                     // BX
        }
        if (mf == 1u) {
            disp = sxt8(rd8(p_op + 2u));
            ilen = 3u;
        } else if (mf == 2u) {
            disp = rd16(p_op + 2u);
            ilen = 4u;
        }
    }
    if (seg_ovr >= 0) { seg = u32(seg_ovr); }
    return vec4<u32>(br, ir, seg, (ilen << 16u) | (disp & 0xFFFFu));
}

// Helper to pack Class 0 (Branchless ALU/MOV/SHIFT/FUSED-JCC/JCC/JMP/LOOP)
// ux: [2:0]=0, [6:3]=aop, [10:7]=dst, [14:11]=srcA, [18:15]=srcB,
//     [19]=use_imm, [20]=is8, [21]=fused_jcc, [25:22]=cc, [29:26]=ilen, [31:30]=fmode
fn pk_c0(aop: u32, dst: u32, srcA: u32, srcB: u32, use_imm: u32, is8: u32, fj: u32, cc: u32, ilen: u32, fmode: u32) -> u32 {
    let cls = select(0u, 5u, is8 != 0u);
    return cls | (aop << 3u) | (dst << 7u) | (srcA << 11u) | (srcB << 15u)
         | (use_imm << 19u) | (is8 << 20u) | (fj << 21u) | (cc << 22u)
         | (ilen << 26u) | (fmode << 30u);
}

// Helper to pack Class 1 (Mem Load / ALU-Load / LEA / LES / LDS / MOV seg,mem)
fn pk_c1(aop: u32, reg: u32, br: u32, ir: u32, seg: u32, is8: u32, rev: u32, ilen: u32) -> u32 {
    return 1u | (aop << 3u) | (reg << 7u) | (br << 11u) | (ir << 15u)
         | (seg << 19u) | (is8 << 21u) | (rev << 22u) | (ilen << 26u);
}

// Helper to pack Class 2 (Mem Store / Mem-RMW / VGA/EGA direct)
fn pk_c2(aop: u32, reg: u32, br: u32, ir: u32, seg: u32, is8: u32, use_imm: u32, ilen: u32) -> u32 {
    return 2u | (aop << 3u) | (reg << 7u) | (br << 11u) | (ir << 15u)
         | (seg << 19u) | (is8 << 21u) | (use_imm << 22u) | (ilen << 26u);
}

// Helper to pack Class 3 (Stack / Control / MUL-DIV / RCL-RCR / Misc)
// ux: [2:0]=3, [7:3]=sub(0..31), [10:8]=reg, [14:11]=auxA(base_r/rf), [18:15]=auxB(idx_r),
//     [20:19]=seg, [21]=is8, [22]=flag, [29:26]=ilen
fn pk_c3(sub: u32, reg: u32, auxA: u32, auxB: u32, seg: u32, is8: u32, flg: u32, ilen: u32) -> u32 {
    return 3u | (sub << 3u) | (reg << 8u) | (auxA << 11u) | (auxB << 15u)
         | (seg << 19u) | (is8 << 21u) | (flg << 22u) | (ilen << 26u);
}

// Helper to pack Class 4 (Strings / REP / Fast I/O / INT / IRET)
fn pk_c4(sub: u32, seg: u32, ilen: u32) -> u32 {
    return 4u | (sub << 3u) | (seg << 19u) | (ilen << 26u);
}

// Helper to pack Class 6 (Turbo C / Stack Superinstructions)
// ux: [2:0]=6, [6:3]=sub(0..7), [10:7]=rA(0..11), [14:11]=rB(0..11), [15]=flg0, [16]=flg1, [29:26]=ilen
fn pk_c6(sub: u32, rA: u32, rB: u32, flg0: u32, flg1: u32, ilen: u32) -> u32 {
    return 6u | (sub << 3u) | (rA << 7u) | (rB << 11u) | (flg0 << 15u) | (flg1 << 16u) | (ilen << 26u);
}

// Decode 1-byte PUSH r16 (excl SP) or PUSH sreg into 0..7 (GPR) or 8..11 (ES/CS/SS/DS), or 15=none
fn dec_push_op(b: u32) -> u32 {
    if (b >= 0x50u && b <= 0x57u && b != 0x54u) { return b & 7u; }
    if (b == 0x06u) { return 8u; }
    if (b == 0x0Eu) { return 9u; }
    if (b == 0x16u) { return 10u; }
    if (b == 0x1Eu) { return 11u; }
    return 15u;
}

// Decode 1-byte POP r16 (excl SP) or POP ES/DS into 0..7 (GPR) or 8/11 (ES/DS), or 15=none
fn dec_pop_op(b: u32) -> u32 {
    if (b >= 0x58u && b <= 0x5Fu && b != 0x5Cu) { return b & 7u; }
    if (b == 0x07u) { return 8u; }
    if (b == 0x1Fu) { return 11u; }
    return 15u;
}

// Returns true ONLY if straight-line execution from start_p unconditionally overwrites
// ALL 6 arithmetic flags (CF/PF/AF/ZF/SF/OF) before any flag read or control transfer.
fn clobbers_all_flags(start_p: u32, pg_base: u32) -> bool {
    var np = start_p;
    for (var step: u32 = 0u; step < 8u; step = step + 1u) {
        if (np < pg_base || np >= pg_base + 4088u) { return false; }
        var nop = rd8(np);
        var pfx_len: u32 = 0u;
        if (nop == 0x26u || nop == 0x2Eu || nop == 0x36u || nop == 0x3Eu) {
            pfx_len = 1u;
            if (np + 1u >= pg_base + 4088u) { return false; }
            nop = rd8(np + 1u);
        }
        // Unconditional 6-flag clobberers: ADD(0), OR(1), AND(4), SUB(5), XOR(6), CMP(7), TEST
        if ((nop & 0xC0u) == 0x00u && (nop & 7u) < 6u) {
            let o3 = (nop >> 3u) & 7u;
            return (o3 != 2u && o3 != 3u);
        }
        if (nop == 0x84u || nop == 0x85u || nop == 0xA8u || nop == 0xA9u) { return true; }
        if (nop >= 0x80u && nop <= 0x83u) {
            let o3 = (rd8(np + pfx_len + 1u) >> 3u) & 7u;
            return (o3 != 2u && o3 != 3u);
        }
        if ((nop == 0xF6u || nop == 0xF7u) && (((rd8(np + pfx_len + 1u) >> 3u) & 7u) <= 1u || ((rd8(np + pfx_len + 1u) >> 3u) & 7u) == 3u)) {
            return true;
        }
        // Skip ONLY instructions that never read flags or branch, with exact decoded length
        var skip_len: u32 = 0u;
        if (nop >= 0xB0u && nop <= 0xBFu) {
            skip_len = pfx_len + select(2u, 3u, nop >= 0xB8u);
        } else if (nop >= 0xA0u && nop <= 0xA3u) {
            skip_len = pfx_len + 3u;
        } else if ((nop >= 0x50u && nop <= 0x5Fu) || (nop >= 0x90u && nop <= 0x99u) || nop == 0x06u || nop == 0x07u || nop == 0x0Eu || nop == 0x16u || nop == 0x1Eu || nop == 0x1Fu) {
            skip_len = pfx_len + 1u;
        } else if ((nop >= 0x88u && nop <= 0x8Eu) || nop == 0xC4u || nop == 0xC5u
                || ((nop == 0xF6u || nop == 0xF7u) && ((rd8(np + pfx_len + 1u) >> 3u) & 7u) == 2u)
                || (nop >= 0xD0u && nop <= 0xD3u && (((rd8(np + pfx_len + 1u) >> 3u) & 7u) == 4u || ((rd8(np + pfx_len + 1u) >> 3u) & 7u) == 5u || ((rd8(np + pfx_len + 1u) >> 3u) & 7u) == 7u))) {
            let m = rd8(np + pfx_len + 1u);
            let mf = m >> 6u; let rmf = m & 7u;
            if (mf == 3u) { skip_len = pfx_len + 2u; }
            else if (mf == 0u && rmf == 6u) { skip_len = pfx_len + 4u; }
            else if (mf == 1u) { skip_len = pfx_len + 3u; }
            else if (mf == 2u) { skip_len = pfx_len + 4u; }
            else { skip_len = pfx_len + 2u; }
        } else if (nop == 0xC6u || nop == 0xC7u) {
            let m = rd8(np + pfx_len + 1u);
            if (((m >> 3u) & 7u) != 0u) { return false; }
            let mf = m >> 6u; let rmf = m & 7u;
            var ml: u32 = 2u;
            if (mf == 0u && rmf == 6u) { ml = 4u; }
            else if (mf == 1u) { ml = 3u; }
            else if (mf == 2u) { ml = 4u; }
            skip_len = pfx_len + ml + select(1u, 2u, nop == 0xC7u);
        } else {
            return false;
        }
        np = np + skip_len;
    }
    return false;
}

fn compile_one(phys: u32, off: u32, pg: u32) -> vec2<u32> {
    // Guard the VGA aperture and the 1 MB wrap boundary.
    if ((phys >= 0x9FFF8u && phys < 0xC0000u) || phys >= 0xFFFF8u) {
        return vec2<u32>(7u, 0u);
    }

    var p = phys;
    var pfx: u32 = 0u;
    var seg_ovr: i32 = -1;
    var op = rd8(p);

    // Optional single segment override prefix (ES/CS/SS/DS)
    if (op == 0x26u || op == 0x2Eu || op == 0x36u || op == 0x3Eu) {
        seg_ovr = i32((op >> 3u) & 3u);
        pfx = 1u;
        p = p + 1u;
        op = rd8(p);
        // Double prefix or LOCK/REPNE -> cold
        if (op == 0x26u || op == 0x2Eu || op == 0x36u || op == 0x3Eu || op == 0xF0u || op == 0xF2u) {
            return vec2<u32>(7u, 0u);
        }
    }

    var ux: u32 = 7u; // COLD default
    var uy: u32 = 0u;

    switch (op >> 4u) {
        case 0u, 1u, 2u, 3u: {
            let sub = op & 7u;
            let aop = (op >> 3u) & 7u;
            if (sub < 4u) {
                let is8 = select(1u, 0u, (sub & 1u) != 0u);
                let to_reg = (sub & 2u) != 0u;
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                if (mf == 3u) {
                    let dst = select(rmf, rf, to_reg);
                    let src = select(rf, rmf, to_reg);
                    let rdst = select(dst, 9u, aop == 7u);
                    let ilen = pfx + 2u;
                    // Fuse ANY reg-reg ALU (ADD/OR/ADC/SBB/AND/SUB/XOR/CMP) + Jcc (0x70..0x7F)!
                    let nxt = rd8(phys + ilen);
                    if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u && (ilen + 2u) <= 15u) {
                        let srel = sxt8(rd8(phys + ilen + 1u));
                        let tot = ilen + 2u;
                        let delta = (tot + srel) & 0xFFFFu;
                        ux = pk_c0(aop, rdst, dst, src, 0u, is8, 1u, nxt & 0xFu, tot, 1u);
                        uy = delta << 16u;
                    } else {
                        ux = pk_c0(aop, rdst, dst, src, 0u, is8, 0u, 0u, ilen, 1u);
                    }
                } else {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    let ilen = pfx + (ea.w >> 16u);
                    let disp = ea.w & 0xFFFFu;
                    if (to_reg) {
                        ux = pk_c1(aop, rf, ea.x, ea.y, ea.z, is8, 0u, ilen);
                        uy = disp;
                    } else if (aop == 7u) {
                        // CMP [ea], reg -> read-only Class 1 with rev=1!
                        ux = pk_c1(7u, rf, ea.x, ea.y, ea.z, is8, 1u, ilen);
                        uy = disp;
                    } else {
                        ux = pk_c2(aop, rf, ea.x, ea.y, ea.z, is8, 0u, ilen);
                        uy = disp;
                    }
                }
            } else if (sub < 6u) {
                let is8 = select(1u, 0u, sub == 5u);
                let imm = select(rd16(p + 1u), rd8(p + 1u), is8 == 1u);
                let ilen = pfx + select(3u, 2u, is8 == 1u);
                let rdst = select(0u, 9u, aop == 7u);
                let nxt = rd8(phys + ilen);
                if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u && (ilen + 2u) <= 15u) {
                    let srel = sxt8(rd8(phys + ilen + 1u));
                    let tot = ilen + 2u;
                    let delta = (tot + srel) & 0xFFFFu;
                    ux = pk_c0(aop, rdst, 0u, 8u, 1u, is8, 1u, nxt & 0xFu, tot, 1u);
                    uy = imm | (delta << 16u);
                } else {
                    ux = pk_c0(aop, rdst, 0u, 8u, 1u, is8, 0u, 0u, ilen, 1u);
                    uy = imm;
                }
            } else if (op == 0x06u || op == 0x0Eu || op == 0x16u || op == 0x1Eu) {
                let sr = (op >> 3u) & 3u;
                let nxt = rd8(phys + 1u);
                let p2 = dec_push_op(nxt);
                let q2 = dec_pop_op(nxt);
                if (pfx == 0u && (off + 2u) < 4088u && p2 < 12u) {
                    ux = pk_c6(0u, 8u + sr, p2, 0u, 0u, 2u); // PUSH sreg + PUSH r/sreg
                } else if (pfx == 0u && (off + 2u) < 4088u && q2 < 12u) {
                    ux = pk_c6(4u, 8u + sr, q2, 0u, 0u, 2u); // PUSH sreg + POP r/sreg (e.g. PUSH ES; POP DS)
                } else {
                    ux = pk_c3(2u, sr, 0u, 0u, 0u, 0u, 0u, pfx + 1u);
                }
            } else if (op == 0x07u || op == 0x1Fu) {
                let sr = (op >> 3u) & 3u;
                let b1 = rd8(phys + 1u);
                let q2 = dec_pop_op(b1);
                if (pfx == 0u && (off + 3u) < 4088u && b1 == 0x0Eu && rd8(phys + 2u) == (op - 1u)) {
                    ux = pk_c6(4u, sr, 0u, 1u, 0u, 3u); // 3-in-1: POP ES/DS + PUSH CS + PUSH ES/DS
                } else if (pfx == 0u && (off + 2u) < 4088u && q2 < 12u) {
                    ux = pk_c6(1u, 8u + sr, q2, 0u, 0u, 2u); // POP sreg + POP r/sreg
                } else {
                    ux = pk_c3(3u, sr, 0u, 0u, 0u, 0u, 0u, pfx + 1u);
                }
            }
        }
        case 4u: {
            // INC/DEC r16 — fuse with ANY Jcc (0x70..0x7F)!
            let r = op & 7u;
            let aop = select(0u, 5u, op >= 0x48u);
            let ilen = pfx + 1u;
            let nxt = rd8(phys + ilen);
            if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u) {
                let srel = sxt8(rd8(phys + ilen + 1u));
                let tot = ilen + 2u;
                let delta = (tot + srel) & 0xFFFFu;
                ux = pk_c0(aop, r, r, 8u, 1u, 0u, 1u, nxt & 0xFu, tot, 2u);
                uy = 1u | (delta << 16u);
            } else {
                ux = pk_c0(aop, r, r, 8u, 1u, 0u, 0u, 0u, ilen, 2u);
                uy = 1u;
            }
        }
        case 5u: {
            // PUSH/POP r16 with Class 6 superinstruction fusion!
            let r = op & 7u;
            if (op < 0x58u) {
                if (pfx == 0u && r != 4u) {
                    let b1 = rd8(phys + 1u);
                    let b2 = rd8(phys + 2u);
                    // Turbo C prologue: PUSH BP + MOV BP, SP (55 8B EC or 55 89 E5) [+ optional PUSH r16]
                    if (r == 5u && ((b1 == 0x8Bu && b2 == 0xECu) || (b1 == 0x89u && b2 == 0xE5u))) {
                        let b3 = rd8(phys + 3u);
                        if (b3 >= 0x50u && b3 <= 0x57u && b3 != 0x54u) {
                            ux = pk_c6(2u, b3 & 7u, 0u, 1u, 0u, 4u); // 3-in-1: PUSH BP; MOV BP, SP; PUSH r
                        } else {
                            ux = pk_c6(2u, 0u, 0u, 0u, 0u, 3u); // 2-in-1: PUSH BP; MOV BP, SP
                        }
                    } else {
                        let p2 = dec_push_op(b1);
                        let q2 = dec_pop_op(b1);
                        if (p2 < 12u) {
                            ux = pk_c6(0u, r, p2, 0u, 0u, 2u); // PUSH r + PUSH r/sreg
                        } else if (q2 < 12u) {
                            ux = pk_c6(4u, r, q2, 0u, 0u, 2u); // PUSH r + POP r/sreg
                        } else {
                            ux = pk_c3(0u, r, 0u, 0u, 0u, 0u, 0u, 1u);
                        }
                    }
                } else {
                    ux = pk_c3(0u, r, 0u, 0u, 0u, 0u, 0u, pfx + 1u);
                }
            } else {
                if (pfx == 0u && r != 4u && (off + 2u) < 4088u) {
                    let b1 = rd8(phys + 1u);
                    // Turbo C epilogue: POP BP + RET / RETF [imm16]
                    if (r == 5u && (b1 == 0xC3u || b1 == 0xCBu)) {
                        ux = pk_c6(3u, 0u, 0u, 0u, select(0u, 1u, b1 == 0xCBu), 2u);
                    } else if (r == 5u && (b1 == 0xC2u || b1 == 0xCAu) && (off + 4u) < 4088u) {
                        ux = pk_c6(3u, 0u, 0u, 0u, select(0u, 1u, b1 == 0xCAu), 4u);
                        uy = rd16(phys + 2u);
                    } else {
                        let q2 = dec_pop_op(b1);
                        if (q2 < 12u) {
                            ux = pk_c6(1u, r, q2, 0u, 0u, 2u); // POP r + POP r/sreg
                        } else {
                            ux = pk_c3(1u, r, 0u, 0u, 0u, 0u, 0u, 1u);
                        }
                    }
                } else {
                    ux = pk_c3(1u, r, 0u, 0u, 0u, 0u, 0u, pfx + 1u);
                }
            }
        }
        case 6u: {
            if (op == 0x68u || op == 0x6Au) {
                let imm = select(sxt8(rd8(p + 1u)), rd16(p + 1u), op == 0x68u);
                let ilen = pfx + select(2u, 3u, op == 0x68u);
                ux = pk_c3(4u, 0u, 0u, 0u, 0u, 0u, 0u, ilen);
                uy = imm;
            }
        }
        case 7u: {
            // Jcc rel8
            let ilen = pfx + 2u;
            let srel = sxt8(rd8(p + 1u));
            let delta = (ilen + srel) & 0xFFFFu;
            ux = pk_c0(14u, 9u, 8u, 8u, 0u, 0u, 0u, op & 0xFu, ilen, 0u);
            uy = delta << 16u;
        }
        case 8u: {
            let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
            if (op <= 0x83u) {
                let is8 = select(1u, 0u, (op & 1u) != 0u);
                let imml = select(1u, 2u, op == 0x81u);
                if (mf == 3u) {
                    var imm = select(rd8(p + 2u), rd16(p + 2u), imml == 2u);
                    if (op == 0x83u) { imm = sxt8(imm); }
                    let ilen = pfx + 2u + imml;
                    let rdst = select(rmf, 9u, rf == 7u);
                    let nxt = rd8(phys + ilen);
                    if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u && (ilen + 2u) <= 15u) {
                        let srel = sxt8(rd8(phys + ilen + 1u));
                        let tot = ilen + 2u;
                        let delta = (tot + srel) & 0xFFFFu;
                        ux = pk_c0(rf, rdst, rmf, 8u, 1u, is8, 1u, nxt & 0xFu, tot, 1u);
                        uy = imm | (delta << 16u);
                    } else {
                        ux = pk_c0(rf, rdst, rmf, 8u, 1u, is8, 0u, 0u, ilen, 1u);
                        uy = imm;
                    }
                } else {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    let mlen = ea.w >> 16u;
                    let disp = ea.w & 0xFFFFu;
                    var imm = select(rd8(p + mlen), rd16(p + mlen), imml == 2u);
                    if (op == 0x83u) { imm = sxt8(imm); }
                    let ilen = pfx + mlen + imml;
                    if (ilen <= 15u) {
                        ux = pk_c2(rf, 0u, ea.x, ea.y, ea.z, is8, 1u, ilen);
                        uy = disp | (imm << 16u);
                    }
                }
            } else if (op == 0x84u || op == 0x85u) {
                let is8 = select(1u, 0u, op == 0x85u);
                if (mf == 3u) {
                    let ilen = pfx + 2u;
                    let nxt = rd8(phys + ilen);
                    if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u) {
                        let srel = sxt8(rd8(phys + ilen + 1u));
                        let tot = ilen + 2u;
                        let delta = (tot + srel) & 0xFFFFu;
                        ux = pk_c0(4u, 9u, rmf, rf, 0u, is8, 1u, nxt & 0xFu, tot, 1u);
                        uy = delta << 16u;
                    } else {
                        ux = pk_c0(4u, 9u, rmf, rf, 0u, is8, 0u, 0u, ilen, 1u);
                    }
                } else {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    ux = pk_c1(13u, rf, ea.x, ea.y, ea.z, is8, 0u, pfx + (ea.w >> 16u));
                    uy = ea.w & 0xFFFFu;
                }
            } else if ((op == 0x86u || op == 0x87u) && mf == 3u) {
                let is8 = select(1u, 0u, op == 0x87u);
                ux = pk_c3(18u, rf, rmf, 0u, 0u, is8, 0u, pfx + 2u);
            } else if (op >= 0x88u && op <= 0x8Bu) {
                let is8 = select(1u, 0u, (op & 1u) != 0u);
                let to_reg = (op & 2u) != 0u;
                if (mf == 3u) {
                    let dst = select(rmf, rf, to_reg);
                    let src = select(rf, rmf, to_reg);
                    let pg_base = pg << 12u;
                    // Turbo C epilogue 3-in-1: MOV SP, BP + POP BP + RET/RETF [imm16]
                    if (pfx == 0u && ((op == 0x8Bu && m == 0xE5u) || (op == 0x89u && m == 0xECu)) && (off + 4u) < 4088u && rd8(phys + 2u) == 0x5Du) {
                        let b3 = rd8(phys + 3u);
                        if (b3 == 0xC3u || b3 == 0xCBu) {
                            ux = pk_c6(3u, 0u, 0u, 1u, select(0u, 1u, b3 == 0xCBu), 4u);
                        } else if ((b3 == 0xC2u || b3 == 0xCAu) && (off + 6u) < 4088u) {
                            ux = pk_c6(3u, 0u, 0u, 1u, select(0u, 1u, b3 == 0xCAu), 6u);
                            uy = rd16(phys + 4u);
                        } else {
                            ux = pk_c0(8u, 4u, 8u, 5u, 0u, 0u, 0u, 0u, 2u, 0u);
                        }
                    } else if (pfx == 0u && is8 == 0u && (off + 4u) < 4088u && rd8(phys + 2u) == 0x8Eu && (rd8(phys + 3u) >> 6u) == 3u && (((rd8(phys + 3u) >> 3u) & 3u) == 0u || ((rd8(phys + 3u) >> 3u) & 3u) == 3u)) {
                        // 2-in-1 far-pointer setup: MOV rA, rB + MOV ES/DS, rC
                        let m2 = rd8(phys + 3u);
                        let sr2 = (m2 >> 3u) & 3u;
                        let rC = m2 & 7u;
                        ux = pk_c6(5u, dst, src, select(0u, 1u, sr2 == 3u), 0u, 4u);
                        uy = rC;
                    } else if (pfx == 0u && is8 == 0u && dst != src && (off + 3u) < 4088u && ((rd8(phys + 2u) & 0xF0u) == 0x40u) && (rd8(phys + 2u) & 7u) == src && clobbers_all_flags(phys + 3u, pg_base)) {
                        // 2-in-1 C post-increment/decrement: MOV rA, rB + INC/DEC rB (when flags dead)
                        let is_dec = select(0u, 1u, rd8(phys + 2u) >= 0x48u);
                        ux = pk_c6(7u, dst, src, is_dec, 0u, 3u);
                    } else if (pfx == 0u && is8 == 1u && (off + 4u) < 4088u && rd8(phys + 2u) >= 0xB0u && rd8(phys + 2u) <= 0xB7u) {
                        // 2-in-1 byte setup: MOV r8_A, r8_B + MOV r8_C, imm8
                        let dst2 = rd8(phys + 2u) & 7u;
                        let imm2 = rd8(phys + 3u);
                        ux = pk_c6(9u, dst, src, 0u, 0u, 4u);
                        uy = (dst2 << 8u) | imm2;
                    } else {
                        ux = pk_c0(8u, dst, 8u, src, 0u, is8, 0u, 0u, pfx + 2u, 0u);
                    }
                } else {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    let ilen = pfx + (ea.w >> 16u);
                    let disp = ea.w & 0xFFFFu;
                    if (to_reg) {
                        // 2-in-1 32-bit far-pointer/long load: forward ([moff]+[moff+2]) OR reverse ([moff+2]+[moff])!
                        var fused32 = false;
                        if (is8 == 0u && mf == 0u && rmf == 6u && ea.z == 3u && (off + ilen + 3u) < 4088u) {
                            let b1 = rd8(phys + ilen);
                            if (b1 == 0xA1u && rf != 0u) {
                                let d2 = rd16(phys + ilen + 1u);
                                if (disp < 0xFFFCu && d2 == ((disp + 2u) & 0xFFFFu)) {
                                    ux = pk_c6(8u, rf, 0u, 0u, 0u, ilen + 3u);
                                    uy = (3u << 16u) | disp;
                                    fused32 = true;
                                } else if (disp >= 2u && disp <= 0xFFFDu && d2 == ((disp - 2u) & 0xFFFFu)) {
                                    ux = pk_c6(8u, 0u, rf, 0u, 0u, ilen + 3u);
                                    uy = (3u << 16u) | d2;
                                    fused32 = true;
                                }
                            } else if (b1 == 0x8Bu && (off + ilen + 4u) < 4088u) {
                                let m2 = rd8(phys + ilen + 1u);
                                let rf2 = (m2 >> 3u) & 7u;
                                if ((m2 & 0xC7u) == 0x06u && rf2 != rf) {
                                    let d2 = rd16(phys + ilen + 2u);
                                    if (disp < 0xFFFCu && d2 == ((disp + 2u) & 0xFFFFu)) {
                                        ux = pk_c6(8u, rf, rf2, 0u, 0u, ilen + 4u);
                                        uy = (3u << 16u) | disp;
                                        fused32 = true;
                                    } else if (disp >= 2u && disp <= 0xFFFDu && d2 == ((disp - 2u) & 0xFFFFu)) {
                                        ux = pk_c6(8u, rf2, rf, 0u, 0u, ilen + 4u);
                                        uy = (3u << 16u) | d2;
                                        fused32 = true;
                                    }
                                }
                            }
                        }
                        if (!fused32) {
                            ux = pk_c1(8u, rf, ea.x, ea.y, ea.z, is8, 0u, ilen);
                            uy = disp;
                        }
                    } else {
                        ux = pk_c2(8u, rf, ea.x, ea.y, ea.z, is8, 0u, ilen);
                        uy = disp;
                    }
                }
            } else if (op == 0x8Cu) {
                let sr = rf & 3u;
                if (mf == 3u) {
                    ux = pk_c3(13u, rmf, sr, 0u, 0u, 0u, 0u, pfx + 2u); // flg=0: MOV r16, sreg
                } else {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    ux = pk_c2(11u, sr, ea.x, ea.y, ea.z, 0u, 0u, pfx + (ea.w >> 16u));
                    uy = ea.w & 0xFFFFu;
                }
            } else if (op == 0x8Du && mf != 3u) {
                let ea = dec_ea(p, mf, rmf, seg_ovr);
                ux = pk_c1(9u, rf, ea.x, ea.y, ea.z, 0u, 0u, pfx + (ea.w >> 16u));
                uy = ea.w & 0xFFFFu;
            } else if (op == 0x8Eu && ((rf & 3u) != 2u || mf == 3u)) {
                let sr = rf & 3u;
                if (mf == 3u) {
                    ux = pk_c3(13u, rmf, sr, 0u, 0u, 0u, 1u, pfx + 2u); // flg=1: MOV sreg, r16
                } else {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    ux = pk_c1(12u, sr, ea.x, ea.y, ea.z, 0u, 0u, pfx + (ea.w >> 16u));
                    uy = ea.w & 0xFFFFu;
                }
            }
        }
        case 9u: {
            if (op == 0x90u) {
                ux = pk_c0(8u, 9u, 8u, 8u, 0u, 0u, 0u, 0u, pfx + 1u, 0u); // NOP
            } else if (op <= 0x97u) {
                ux = pk_c3(14u, op & 7u, 0u, 0u, 0u, 0u, 0u, pfx + 1u); // XCHG AX, r16
            } else if (op == 0x98u) {
                ux = pk_c3(14u, 0u, 1u, 0u, 0u, 0u, 0u, pfx + 1u); // CBW
            } else if (op == 0x99u) {
                ux = pk_c3(14u, 0u, 2u, 0u, 0u, 0u, 0u, pfx + 1u); // CWD
            } else if (op == 0x9Au) {
                let off16 = rd16(p + 1u); let seg16 = rd16(p + 3u);
                ux = pk_c3(9u, 0u, 0u, 0u, 0u, 0u, 0u, pfx + 5u);
                uy = off16 | (seg16 << 16u);
            } else if (op == 0x9Bu) {
                ux = pk_c0(8u, 9u, 8u, 8u, 0u, 0u, 0u, 0u, pfx + 1u, 0u); // FWAIT (NOP)
            } else if (op == 0x9Cu) {
                ux = pk_c3(5u, 0u, 0u, 0u, 0u, 0u, 0u, pfx + 1u); // PUSHF
            } else if (op == 0x9Eu) {
                ux = pk_c3(14u, 0u, 9u, 0u, 0u, 0u, 0u, pfx + 1u); // SAHF
            } else if (op == 0x9Fu) {
                ux = pk_c3(14u, 0u, 10u, 0u, 0u, 0u, 0u, pfx + 1u); // LAHF
            }
        }
        case 10u: {
            if (op <= 0xA3u) {
                let is8 = select(1u, 0u, (op & 1u) != 0u);
                let seg = select(3u, u32(seg_ovr), seg_ovr >= 0);
                let moff = rd16(p + 1u);
                if (op < 0xA2u) {
                    ux = pk_c1(8u, 0u, 8u, 8u, seg, is8, 0u, pfx + 3u);
                } else {
                    ux = pk_c2(8u, 0u, 8u, 8u, seg, is8, 0u, pfx + 3u);
                }
                uy = moff;
            } else if (op == 0xA4u || op == 0xA5u) {
                let seg = select(3u, u32(seg_ovr), seg_ovr >= 0);
                ux = pk_c4(select(0u, 1u, op == 0xA5u), seg, pfx + 1u);
            } else if (op == 0xA8u || op == 0xA9u) {
                let is8 = select(1u, 0u, op == 0xA9u);
                let imm = select(rd16(p + 1u), rd8(p + 1u), is8 == 1u);
                let ilen = pfx + select(3u, 2u, is8 == 1u);
                let nxt = rd8(phys + ilen);
                if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u) {
                    let srel = sxt8(rd8(phys + ilen + 1u));
                    let tot = ilen + 2u;
                    let delta = (tot + srel) & 0xFFFFu;
                    ux = pk_c0(4u, 9u, 0u, 8u, 1u, is8, 1u, nxt & 0xFu, tot, 1u);
                    uy = imm | (delta << 16u);
                } else {
                    ux = pk_c0(4u, 9u, 0u, 8u, 1u, is8, 0u, 0u, ilen, 1u);
                    uy = imm;
                }
            } else if (op == 0xAAu || op == 0xABu) {
                ux = pk_c4(select(2u, 3u, op == 0xABu), 0u, pfx + 1u);
            } else if (op == 0xACu || op == 0xADu) {
                let seg = select(3u, u32(seg_ovr), seg_ovr >= 0);
                ux = pk_c4(select(4u, 5u, op == 0xADu), seg, pfx + 1u);
            }
        }
        case 11u: {
            // MOV r8/r16, imm
            if (op < 0xB8u) {
                ux = pk_c0(8u, op & 7u, 8u, 8u, 1u, 1u, 0u, 0u, pfx + 2u, 0u);
                uy = rd8(p + 1u);
            } else {
                ux = pk_c0(8u, op & 7u, 8u, 8u, 1u, 0u, 0u, 0u, pfx + 3u, 0u);
                uy = rd16(p + 1u);
            }
        }
        case 12u: {
            if (op == 0xC0u || op == 0xC1u) {
                // 80186 shift/rot r/m, imm8
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                let is8 = select(1u, 0u, op == 0xC1u);
                if (mf == 3u) {
                    let cnt = rd8(p + 2u) & 0x1Fu;
                    if (rf == 2u || rf == 3u) {
                        ux = pk_c3(17u, rmf, rf, 0u, 0u, is8, 1u, pfx + 3u); // flg=1: imm cnt
                        uy = cnt;
                    } else if (cnt < select(16u, 8u, is8 == 1u)) {
                        var aop: u32 = 9u;
                        if (rf == 0u) { aop = 12u; } else if (rf == 1u) { aop = 13u; }
                        else if (rf == 5u) { aop = 10u; } else if (rf == 7u) { aop = 11u; }
                        ux = pk_c0(aop, rmf, rmf, 8u, 1u, is8, 0u, 0u, pfx + 3u, 3u);
                        uy = cnt;
                    }
                }
            } else if (op == 0xC2u || op == 0xC3u) {
                ux = pk_c3(7u, 0u, 0u, 0u, 0u, 0u, 0u, pfx + select(1u, 3u, op == 0xC2u));
                uy = select(0u, rd16(p + 1u), op == 0xC2u);
            } else if (op == 0xC4u || op == 0xC5u) {
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                if (mf != 3u) {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    ux = pk_c1(select(10u, 11u, op == 0xC5u), rf, ea.x, ea.y, ea.z, 0u, 0u, pfx + (ea.w >> 16u));
                    uy = ea.w & 0xFFFFu;
                }
            } else if (op == 0xC6u || op == 0xC7u) {
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                let is8 = select(1u, 0u, op == 0xC7u);
                if (rf == 0u) {
                    if (mf == 3u) {
                        let imm = select(rd16(p + 2u), rd8(p + 2u), is8 == 1u);
                        ux = pk_c0(8u, rmf, 8u, 8u, 1u, is8, 0u, 0u, pfx + select(4u, 3u, is8 == 1u), 0u);
                        uy = imm;
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        let mlen = ea.w >> 16u; let disp = ea.w & 0xFFFFu;
                        let imm = select(rd16(p + mlen), rd8(p + mlen), is8 == 1u);
                        let ilen = pfx + mlen + select(2u, 1u, is8 == 1u);
                        if (ilen <= 15u) {
                            ux = pk_c2(8u, 0u, ea.x, ea.y, ea.z, is8, 1u, ilen);
                            uy = disp | (imm << 16u);
                        }
                    }
                }
            } else if (op == 0xC8u) {
                // 80186/286 ENTER imm16, 0 (nesting level 0)
                let lvl = rd8(p + 3u) & 0x1Fu;
                if (lvl == 0u) {
                    ux = pk_c6(11u, 0u, 0u, 0u, 0u, pfx + 4u);
                    uy = rd16(p + 1u);
                }
            } else if (op == 0xC9u) {
                // 80186/286 LEAVE (+ optional fusion with RET/RETF!)
                let b1 = rd8(phys + pfx + 1u);
                if (pfx == 0u && (off + 2u) < 4088u && (b1 == 0xC3u || b1 == 0xCBu)) {
                    ux = pk_c6(3u, 0u, 0u, 1u, select(0u, 1u, b1 == 0xCBu), 2u);
                } else if (pfx == 0u && (off + 4u) < 4088u && (b1 == 0xC2u || b1 == 0xCAu)) {
                    ux = pk_c6(3u, 0u, 0u, 1u, select(0u, 1u, b1 == 0xCAu), 4u);
                    uy = rd16(phys + 2u);
                } else {
                    ux = pk_c6(10u, 0u, 0u, 0u, 0u, pfx + 1u);
                }
            } else if (op == 0xCAu || op == 0xCBu) {
                ux = pk_c3(8u, 0u, 0u, 0u, 0u, 0u, 0u, pfx + select(1u, 3u, op == 0xCAu));
                uy = select(0u, rd16(p + 1u), op == 0xCAu);
            } else if (op == 0xCDu) {
                ux = pk_c4(13u, 0u, pfx + 2u);
                uy = rd8(p + 1u);
            } else if (op == 0xCFu) {
                ux = pk_c4(14u, 0u, pfx + 1u);
            }
        }
        case 13u: {
            if (op >= 0xD0u && op <= 0xD3u) {
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                let is8 = select(1u, 0u, (op & 1u) != 0u);
                let by_cl = op >= 0xD2u;
                if (mf == 3u) {
                    if (rf == 2u || rf == 3u) {
                        // RCL / RCR reg
                        ux = pk_c3(17u, rmf, rf, 0u, 0u, is8, select(1u, 0u, by_cl), pfx + 2u);
                        uy = 1u;
                    } else {
                        var aop: u32 = 9u;
                        if (rf == 0u) { aop = 12u; } else if (rf == 1u) { aop = 13u; }
                        else if (rf == 5u) { aop = 10u; } else if (rf == 7u) { aop = 11u; }
                        if (!by_cl) {
                            // Fuse 32-bit long<<1: SHL rA, 1 (D1 E0..E7) + RCL rB, 1 (D1 D0..D7)
                            if (pfx == 0u && op == 0xD1u && rf == 4u && (off + 4u) < 4088u && rd8(p + 2u) == 0xD1u && (rd8(p + 3u) & 0xF8u) == 0xD0u && (rd8(p + 3u) & 7u) != rmf) {
                                ux = pk_c6(6u, rmf, rd8(p + 3u) & 7u, 0u, 0u, 4u);
                            } else {
                                // Fuse consecutive identical 0xD0/0xD1 SHL/SHR/SAR/ROL/ROR by 1 (up to 7x!)
                                var cnt: u32 = 1u;
                                if (pfx == 0u) {
                                    for (var k: u32 = 1u; k < 7u; k = k + 1u) {
                                        if ((off + (k + 1u) * 2u) < 4088u && rd8(p + k * 2u) == op && rd8(p + k * 2u + 1u) == m) {
                                            cnt = cnt + 1u;
                                        } else { break; }
                                    }
                                }
                                let tot = pfx + cnt * 2u;
                                ux = pk_c0(aop, rmf, rmf, 8u, 1u, is8, 0u, 0u, tot, 3u);
                                uy = cnt;
                            }
                        } else {
                            // By CL (srcB = 1 = CX/CL)
                            ux = pk_c0(aop, rmf, rmf, 1u, 0u, is8, 0u, 0u, pfx + 2u, 3u);
                        }
                    }
                } else if (rf != 2u && rf != 3u) {
                    let ea = dec_ea(p, mf, rmf, seg_ovr);
                    let ilen = pfx + (ea.w >> 16u);
                    if (ilen <= 15u) {
                        ux = pk_c3(19u, rf, ea.x, ea.y, ea.z, is8, select(1u, 0u, by_cl), ilen);
                        uy = (ea.w & 0xFFFFu) | (1u << 16u);
                    }
                }
            }
        }
        case 14u: {
            if (op == 0xE2u) {
                // LOOP rel8 -> Fused branchless DEC CX + JNZ (NO flags modified!)
                let ilen = pfx + 2u;
                let delta = (ilen + sxt8(rd8(p + 1u))) & 0xFFFFu;
                ux = pk_c0(5u, 1u, 1u, 8u, 1u, 0u, 1u, 5u, ilen, 0u);
                uy = 1u | (delta << 16u);
            } else if (op == 0xE3u) {
                // JCXZ rel8 -> Fused branchless MOV sink, CX + JZ (NO flags modified!)
                let ilen = pfx + 2u;
                let delta = (ilen + sxt8(rd8(p + 1u))) & 0xFFFFu;
                ux = pk_c0(8u, 9u, 8u, 1u, 0u, 0u, 1u, 4u, ilen, 0u);
                uy = delta << 16u;
            } else if (op == 0xE4u) {
                let port = rd8(p + 1u);
                if (port == 0x61u) { ux = pk_c4(15u, 0u, pfx + 2u); uy = port; }
            } else if (op == 0xE6u) {
                let port = rd8(p + 1u);
                if (port == 0x20u || port == 0x61u) { ux = pk_c4(15u, 1u, pfx + 2u); uy = port; }
            } else if (op == 0xE8u) {
                ux = pk_c3(6u, 0u, 0u, 0u, 0u, 0u, 0u, pfx + 3u);
                uy = rd16(p + 1u);
            } else if (op == 0xE9u) {
                let ilen = pfx + 3u;
                let delta = (ilen + rd16(p + 1u)) & 0xFFFFu;
                ux = pk_c0(15u, 9u, 8u, 8u, 0u, 0u, 0u, 0u, ilen, 0u);
                uy = delta << 16u;
            } else if (op == 0xEAu) {
                let off16 = rd16(p + 1u); let seg16 = rd16(p + 3u);
                ux = pk_c3(10u, 0u, 0u, 0u, 0u, 0u, 0u, pfx + 5u);
                uy = off16 | (seg16 << 16u);
            } else if (op == 0xEBu) {
                let ilen = pfx + 2u;
                let delta = (ilen + sxt8(rd8(p + 1u))) & 0xFFFFu;
                ux = pk_c0(15u, 9u, 8u, 8u, 0u, 0u, 0u, 0u, ilen, 0u);
                uy = delta << 16u;
            } else if (op == 0xECu) {
                ux = pk_c4(10u, 0u, pfx + 1u); // IN AL, DX (inline 0x3DA!)
            } else if (op == 0xEDu) {
                ux = pk_c4(10u, 1u, pfx + 1u); // IN AX, DX (inline mouse ports 0x510..0x518!)
            } else if (op == 0xEEu) {
                ux = pk_c4(11u, 0u, pfx + 1u); // OUT DX, AL (inline VGA!)
            } else if (op == 0xEFu) {
                ux = pk_c4(12u, 0u, pfx + 1u); // OUT DX, AX (inline VGA 16-bit!)
            }
        }
        case 15u: {
            if (op == 0xF2u) {
                if (rd8(p + 1u) == 0xAEu) { ux = pk_c4(15u, 2u, pfx + 2u); }
            } else if (op == 0xF3u) {
                let sub = rd8(p + 1u);
                let seg = select(3u, u32(seg_ovr), seg_ovr >= 0);
                if (sub == 0xA4u) { ux = pk_c4(6u, seg, pfx + 2u); }
                else if (sub == 0xA5u) { ux = pk_c4(7u, seg, pfx + 2u); }
                else if (sub == 0xAAu) { ux = pk_c4(8u, 0u, pfx + 2u); }
                else if (sub == 0xABu) { ux = pk_c4(9u, 0u, pfx + 2u); }
                else if (sub == 0xAEu) { ux = pk_c4(15u, 3u, pfx + 2u); }
            } else if (op == 0xF6u || op == 0xF7u) {
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                let is8 = select(1u, 0u, op == 0xF7u);
                if (rf <= 1u) {
                    if (mf == 3u) {
                        let imm = select(rd16(p + 2u), rd8(p + 2u), is8 == 1u);
                        let ilen = pfx + select(4u, 3u, is8 == 1u);
                        let nxt = rd8(phys + ilen);
                        if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u && (ilen + 2u) <= 15u) {
                            let srel = sxt8(rd8(phys + ilen + 1u));
                            let tot = ilen + 2u;
                            let delta = (tot + srel) & 0xFFFFu;
                            ux = pk_c0(4u, 9u, rmf, 8u, 1u, is8, 1u, nxt & 0xFu, tot, 1u);
                            uy = imm | (delta << 16u);
                        } else {
                            ux = pk_c0(4u, 9u, rmf, 8u, 1u, is8, 0u, 0u, ilen, 1u);
                            uy = imm;
                        }
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        let mlen = ea.w >> 16u; let disp = ea.w & 0xFFFFu;
                        let imm = select(rd16(p + mlen), rd8(p + mlen), is8 == 1u);
                        let ilen = pfx + mlen + select(2u, 1u, is8 == 1u);
                        if (ilen <= 15u) {
                            ux = pk_c2(12u, 0u, ea.x, ea.y, ea.z, is8, 1u, ilen);
                            uy = disp | (imm << 16u);
                        }
                    }
                } else if (rf == 2u) {
                    // NOT
                    if (mf == 3u) {
                        ux = pk_c0(6u, rmf, rmf, 8u, 1u, is8, 0u, 0u, pfx + 2u, 0u); // XOR r, 0xFFFF (no flags!)
                        uy = 0xFFFFu;
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        ux = pk_c2(13u, 0u, ea.x, ea.y, ea.z, is8, 0u, pfx + (ea.w >> 16u));
                        uy = ea.w & 0xFFFFu;
                    }
                } else if (rf == 3u) {
                    // NEG (0 - v, sets flags!)
                    if (mf == 3u) {
                        ux = pk_c0(5u, rmf, 8u, rmf, 0u, is8, 0u, 0u, pfx + 2u, 1u);
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        ux = pk_c2(14u, 0u, ea.x, ea.y, ea.z, is8, 0u, pfx + (ea.w >> 16u));
                        uy = ea.w & 0xFFFFu;
                    }
                } else if (rf >= 4u) {
                    // MUL / IMUL / DIV / IDIV
                    if (mf == 3u) {
                        ux = pk_c3(15u, rmf, rf, 0u, 0u, is8, 0u, pfx + 2u);
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        ux = pk_c3(16u, rf, ea.x, ea.y, ea.z, is8, 0u, pfx + (ea.w >> 16u));
                        uy = ea.w & 0xFFFFu;
                    }
                }
            } else if (op == 0xF5u) {
                ux = pk_c3(14u, 0u, 11u, 0u, 0u, 0u, 0u, pfx + 1u); // CMC
            } else if (op >= 0xF8u && op <= 0xFDu) {
                // CLC=3, STC=4, CLI=5, STI=6, CLD=7, STD=8
                ux = pk_c3(14u, 0u, 3u + (op - 0xF8u), 0u, 0u, 0u, 0u, pfx + 1u);
            } else if (op == 0xFEu || op == 0xFFu) {
                let m = rd8(p + 1u); let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                let is8 = select(1u, 0u, op == 0xFFu);
                if (rf <= 1u) {
                    if (mf == 3u) {
                        let ilen = pfx + 2u;
                        let nxt = rd8(phys + ilen);
                        if ((nxt & 0xF0u) == 0x70u && (off + ilen + 2u) < 4088u && (ilen + 2u) <= 15u) {
                            let srel = sxt8(rd8(phys + ilen + 1u));
                            let tot = ilen + 2u;
                            let delta = (tot + srel) & 0xFFFFu;
                            ux = pk_c0(select(0u, 5u, rf == 1u), rmf, rmf, 8u, 1u, is8, 1u, nxt & 0xFu, tot, 2u);
                            uy = 1u | (delta << 16u);
                        } else {
                            ux = pk_c0(select(0u, 5u, rf == 1u), rmf, rmf, 8u, 1u, is8, 0u, 0u, ilen, 2u);
                            uy = 1u;
                        }
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        ux = pk_c2(select(9u, 10u, rf == 1u), 0u, ea.x, ea.y, ea.z, is8, 0u, pfx + (ea.w >> 16u));
                        uy = ea.w & 0xFFFFu;
                    }
                } else if (is8 == 0u && (rf == 2u || rf == 4u || rf == 6u || (rf == 3u && mf != 3u))) {
                    let kind = select(select(select(0u, 1u, rf == 4u), 2u, rf == 6u), 3u, rf == 3u); // 0=CALL, 1=JMP, 2=PUSH, 3=CALL FAR [mem]
                    if (mf == 3u) {
                        ux = pk_c3(11u, rmf, kind, 0u, 0u, 0u, 0u, pfx + 2u);
                    } else {
                        let ea = dec_ea(p, mf, rmf, seg_ovr);
                        ux = pk_c3(12u, kind, ea.x, ea.y, ea.z, 0u, 0u, pfx + (ea.w >> 16u));
                        uy = ea.w & 0xFFFFu;
                    }
                }
            }
        }
        default: {}
    }

    // Dead-Flag Elimination (DFE): clear fmode (Class 0/5) or set bit 30 (Class 1/2)
    // when execution unconditionally clobbers all 6 arithmetic flags before any read/branch.
    let f_cls = ux & 7u;
    let fm_orig = ux >> 30u;
    let pg_base = pg << 12u;
    if ((f_cls == 0u || f_cls == 5u) && fm_orig != 0u) {
        let aop_f = (ux >> 3u) & 15u;
        let ilen_f = (ux >> 26u) & 15u;
        if ((ux & 0x200000u) == 0u) {
            if (aop_f <= 13u && clobbers_all_flags(phys + ilen_f, pg_base)) {
                ux = ux & 0x3FFFFFFFu;
            }
        } else {
            // 2-path DFE on fused ALU+Jcc: clear fmode when BOTH fallthrough and target clobber all 6 flags!
            let cc_f = (ux >> 22u) & 15u;
            let no_cf_cc = (cc_f != 2u && cc_f != 3u && cc_f != 6u && cc_f != 7u);
            if (aop_f <= 7u && aop_f != 2u && aop_f != 3u && cc_f != 10u && cc_f != 11u && (fm_orig == 1u || no_cf_cc)) {
                let sdelta = i32((uy >> 16u) << 16u) >> 16u;
                let tgt_off = i32(off) + sdelta;
                if (tgt_off >= 0 && tgt_off < 4088 && clobbers_all_flags(phys + ilen_f, pg_base) && clobbers_all_flags(pg_base + u32(tgt_off), pg_base)) {
                    ux = ux & 0x3FFFFFFFu;
                }
            }
        }
    } else if (f_cls == 1u) {
        let aop_f = (ux >> 3u) & 15u;
        let ilen_f = (ux >> 26u) & 15u;
        if (aop_f <= 6u && clobbers_all_flags(phys + ilen_f, pg_base)) {
            ux = ux | 0x40000000u;
        }
    } else if (f_cls == 2u) {
        let aop_f = (ux >> 3u) & 15u;
        let ilen_f = (ux >> 26u) & 15u;
        if ((aop_f <= 6u || aop_f == 9u || aop_f == 10u) && clobbers_all_flags(phys + ilen_f, pg_base)) {
            ux = ux | 0x40000000u;
        }
    }

    return vec2<u32>(ux, uy);
}

// ============================================================================
// v8 128-bit Horizontal VLIW Super-Instruction Compiler (Pass 2 for fast_exec)
// ============================================================================
// Packs 1..5 consecutive x86 instructions into ONE 128-bit VLIW word vec4<u32>:
//   Stage 1 (LD) -> Stage 2A (ALU1 + Flags / LEA) -> Stage 2B (16-bit ALU2)
//   -> Stage 3 (ST) -> Stage 4 (JMP / Jcc)
// Rare ops (bit 31 of ux == 1): SHL/SHR/SAR, PUSH(1x/2x/prolog), POP(1x/2x),
//   CALL, RET/RETF/epilog, CBW/CWD/XCHG/SREG, LOOP/JCXZ, LES/LDS, SHL+RCL,
//   32-bit far-ptr load, CALL/JMP/PUSH rm16, or COLD (rop=0 -> hot_exec).
// ============================================================================
var<workgroup> w_u1: array<vec2<u32>, 64>;

const A2_NOP: u32 = (8u << 3u) | (8u << 7u) | (8u << 11u);

fn ea_to_br_ir(br: u32, ir: u32) -> vec2<u32> {
    // Returns vec2(br2, ir2): br2: 0=none, 1=BX(3), 2=BP(5); ir2: 0=none, 1=SI(6), 2=DI(7)
    var b2: u32 = 0u;
    var i2: u32 = 0u;
    if (br == 3u) { b2 = 1u; }
    else if (br == 5u) { b2 = 2u; }
    else if (br == 6u) { i2 = 1u; }
    else if (br == 7u) { i2 = 2u; }
    else if (br != 8u) { return vec2<u32>(3u, 3u); }
    if (ir == 6u) { i2 = 1u; }
    else if (ir == 7u) { i2 = 2u; }
    else if (ir != 8u) { return vec2<u32>(3u, 3u); }
    return vec2<u32>(b2, i2);
}

fn reg_bit(r: u32, is8: bool) -> u32 {
    if (r >= 8u) { return select(0u, 1u << 9u, r == 9u); }
    let idx = select(r, r & 3u, is8);
    return 1u << idx;
}

fn ea_reg_mask(br2: u32, ir2: u32) -> u32 {
    var m: u32 = 0u;
    if (br2 == 1u) { m = m | (1u << 3u); } // BX
    else if (br2 == 2u) { m = m | (1u << 5u); } // BP
    if (ir2 == 1u) { m = m | (1u << 6u); } // SI
    else if (ir2 == 2u) { m = m | (1u << 7u); } // DI
    return m;
}

fn pk_rare_ux(rop: u32, f4: u32, f8: u32, f12: u32, b16: u32, fm: u32, seg: u32, br2: u32, is8: u32) -> u32 {
    return 0x80000000u | (rop & 15u) | ((f4 & 15u) << 4u) | ((f8 & 15u) << 8u) | ((f12 & 15u) << 12u)
         | ((b16 & 1u) << 16u) | ((fm & 3u) << 24u) | ((seg & 3u) << 26u) | ((br2 & 3u) << 28u) | ((is8 & 1u) << 30u);
}

fn pk_rare_uz(ir2: u32, ilen: u32, icnt: u32, cyc: u32) -> u32 {
    return (ir2 & 3u) | ((ilen & 15u) << 12u) | ((icnt & 15u) << 16u) | ((min(cyc, 63u) & 63u) << 20u);
}

fn map_sreg_idx(ridx: u32) -> u32 {
    return select(10u + (ridx & 3u), ridx, ridx < 8u);
}

// Try to encode a single Pass-1 uOp as a Rare VLIW word (ux[31] == 1).
// Returns COLD (0x80000000, 0, 0, 0) if unsupported (falls back to hot_exec).
fn encode_rare(cu: vec2<u32>, clen: u32, phys: u32, off: u32) -> vec4<u32> {
    let ux = cu.x;
    let uy = cu.y;
    let cls = ux & 7u;
    let cold = vec4<u32>(0x80000000u, 0u, 0u, 0u);
    if (clen == 0u || clen > 15u) { return cold; }

    switch (cls) {
        case 0u, 5u: {
            let is8 = select(0u, 1u, cls == 5u);
            let aop = (ux >> 3u) & 15u;
            let dst = (ux >> 7u) & 15u;
            let sa = (ux >> 11u) & 15u;
            let sb = (ux >> 15u) & 15u;
            let use_imm = (ux >> 19u) & 1u;
            let fj = (ux & 0x200000u) != 0u;
            let cc = (ux >> 22u) & 15u;
            let fm = ux >> 30u;
            // LOOP / JCXZ
            if (cls == 0u && fj && fm == 0u) {
                if (aop == 5u && dst == 1u && sa == 1u && use_imm == 1u && cc == 5u && (uy & 0xFFFFu) == 1u) {
                    return vec4<u32>(pk_rare_ux(9u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy, pk_rare_uz(0u, clen, 1u, 6u), 0u);
                }
                if (aop == 8u && dst == 9u && sb == 1u && use_imm == 0u && cc == 4u) {
                    return vec4<u32>(pk_rare_ux(9u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy, pk_rare_uz(0u, clen, 1u, 6u), 0u);
                }
            }
            // SHL (9->1), SHR (10->2), SAR (11->3)
            if (aop >= 9u && aop <= 11u && dst < 8u) {
                let cnt = uy & 0x1Fu;
                let ic = select(1u, max(1u, cnt), use_imm == 1u && clen >= 4u);
                let cyc = 3u + select(2u, cnt, use_imm == 1u);
                return vec4<u32>(pk_rare_ux(aop - 8u, dst, 0u, 0u, use_imm, fm, 0u, 0u, is8), uy & 0x1Fu, pk_rare_uz(0u, clen, min(ic, 15u), cyc), 0u);
            }
            return cold;
        }
        case 1u: {
            let aop = (ux >> 3u) & 15u;
            let reg = (ux >> 7u) & 15u;
            let ei = ea_to_br_ir((ux >> 11u) & 15u, (ux >> 15u) & 15u);
            let seg = (ux >> 19u) & 3u;
            if (ei.x > 2u) { return cold; }
            if ((aop == 10u || aop == 11u) && reg < 8u) {
                // LES (10) / LDS (11)
                return vec4<u32>(pk_rare_ux(10u, select(0u, 1u, aop == 11u), reg, 0u, 0u, 0u, seg, ei.x, 0u), uy & 0xFFFFu, pk_rare_uz(ei.y, clen, 1u, 6u), 0u);
            }
            if (aop == 12u && (reg == 0u || reg == 3u)) {
                // MOV ES/DS, [ea]
                return vec4<u32>(pk_rare_ux(10u, 3u, reg, 0u, 0u, 0u, seg, ei.x, 0u), uy & 0xFFFFu, pk_rare_uz(ei.y, clen, 1u, 5u), 0u);
            }
            return cold;
        }
        case 2u: {
            let aop = (ux >> 3u) & 15u;
            let reg = (ux >> 7u) & 15u;
            let ei = ea_to_br_ir((ux >> 11u) & 15u, (ux >> 15u) & 15u);
            let seg = (ux >> 19u) & 3u;
            if (aop == 11u && ei.x <= 2u) {
                // MOV [ea], sreg (0x8C)
                return vec4<u32>(pk_rare_ux(8u, 8u, reg & 3u, 0u, 0u, 0u, seg, ei.x, 0u), uy & 0xFFFFu, pk_rare_uz(ei.y, clen, 1u, 4u), 0u);
            }
            return cold;
        }
        case 3u: {
            let sub = (ux >> 3u) & 31u;
            let reg = (ux >> 8u) & 7u;
            let auxA = (ux >> 11u) & 15u;
            switch (sub) {
                case 0u: { // PUSH r16 [+ CALL rel16]
                    if (reg != 4u && (clen + 3u) <= 15u && (off + clen + 3u) <= 4080u && rd8(phys + clen) == 0xE8u) {
                        return vec4<u32>(pk_rare_ux(4u, 3u, reg, 0u, 0u, 0u, 0u, 0u, 0u), rd16(phys + clen + 1u), pk_rare_uz(0u, clen + 3u, 2u, 10u), 0u);
                    }
                    return vec4<u32>(pk_rare_ux(4u, 0u, reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
                }
                case 2u: { // PUSH sreg [+ CALL rel16]
                    if ((clen + 3u) <= 15u && (off + clen + 3u) <= 4080u && rd8(phys + clen) == 0xE8u) {
                        return vec4<u32>(pk_rare_ux(4u, 3u, 10u + (reg & 3u), 0u, 0u, 0u, 0u, 0u, 0u), rd16(phys + clen + 1u), pk_rare_uz(0u, clen + 3u, 2u, 10u), 0u);
                    }
                    return vec4<u32>(pk_rare_ux(4u, 0u, 10u + (reg & 3u), 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
                }
                case 4u: { // PUSH imm16
                    return vec4<u32>(pk_rare_ux(4u, 0u, 14u, 0u, 0u, 0u, 0u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, 1u, 4u), 0u);
                }
                case 5u: { // PUSHF
                    return vec4<u32>(pk_rare_ux(4u, 0u, 15u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
                }
                case 1u: { // POP r16 (except SP) [+ Turbo C epilogue / near-to-far thunk]
                    if (reg == 4u) { return cold; }
                    if (clen == 1u && (off + 3u) <= 4080u && rd8(phys + 1u) == 0x0Eu && rd8(phys + 2u) == (0x50u + reg)) {
                        return vec4<u32>(pk_rare_ux(14u, 5u, reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, 3u, 3u, 12u), 0u);
                    }
                    if (reg == 3u && clen == 1u && (off + 9u) <= 4080u
                     && rd8(phys + 1u) == 0x26u && rd8(phys + 2u) == 0x89u
                     && rd8(phys + 4u) == 0x26u && rd8(phys + 5u) == 0x89u
                     && rd8(phys + 7u) == 0x02u && rd8(phys + 8u) == 0xCBu) {
                        let m1 = rd8(phys + 3u); let m2 = rd8(phys + 6u);
                        let rLo = (m1 >> 3u) & 7u; let rHi = (m2 >> 3u) & 7u;
                        if ((m1 & 0xC7u) == 0x07u && (m2 & 0xC7u) == 0x47u && rLo != 3u && rLo != 4u && rHi != 3u && rHi != 4u) {
                            return vec4<u32>(pk_rare_ux(14u, 4u, rLo, rHi, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, 9u, 4u, 18u), 0u);
                        }
                    }
                    return vec4<u32>(pk_rare_ux(5u, 0u, reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
                }
                case 3u: { // POP ES/DS
                    let sr = reg & 3u;
                    if (sr != 0u && sr != 3u) { return cold; }
                    return vec4<u32>(pk_rare_ux(5u, 0u, 10u + sr, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
                }
                case 6u: { // CALL rel16
                    return vec4<u32>(pk_rare_ux(6u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, 1u, 6u), 0u);
                }
                case 7u, 8u: { // RET / RETF
                    let is_far = select(0u, 1u, sub == 8u);
                    return vec4<u32>(pk_rare_ux(7u, is_far, 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, 1u, 6u), 0u);
                }
                case 9u, 10u: { // CALL FAR (f4=1) / JMP FAR (f4=2)
                    return vec4<u32>(pk_rare_ux(6u, select(2u, 1u, sub == 9u), 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy, pk_rare_uz(0u, clen, 1u, 8u), 0u);
                }
                case 11u: { // CALL/JMP/PUSH r16
                    if (auxA >= 3u) { return cold; }
                    return vec4<u32>(pk_rare_ux(13u, auxA, reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 5u), 0u);
                }
                case 12u: { // CALL/JMP/PUSH/CALL FAR [ea]
                    if (reg > 3u) { return cold; }
                    let ei = ea_to_br_ir(auxA, (ux >> 15u) & 15u);
                    if (ei.x > 2u) { return cold; }
                    return vec4<u32>(pk_rare_ux(13u, reg | 4u, 0u, 0u, 0u, 0u, (ux >> 19u) & 3u, ei.x, 0u), uy & 0xFFFFu, pk_rare_uz(ei.y, clen, 1u, select(6u, 10u, reg == 3u)), 0u);
                }
                case 13u: { // MOV r16, sreg / MOV ES-DS, r16
                    let sr = auxA & 3u;
                    let wr = (ux & 0x400000u) != 0u;
                    if (!wr) {
                        return vec4<u32>(pk_rare_ux(8u, 3u, reg, sr, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 3u), 0u);
                    }
                    if (sr != 0u && sr != 3u) { return cold; }
                    return vec4<u32>(pk_rare_ux(8u, 4u, reg, select(0u, 1u, sr == 3u), 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 3u), 0u);
                }
                case 14u: {
                    if (auxA == 0u) { // XCHG AX, r16
                        return vec4<u32>(pk_rare_ux(8u, 0u, reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 3u), 0u);
                    } else if (auxA == 1u) { // CBW
                        return vec4<u32>(pk_rare_ux(8u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 2u), 0u);
                    } else if (auxA == 2u) { // CWD
                        return vec4<u32>(pk_rare_ux(8u, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 2u), 0u);
                    } else if ((auxA >= 3u && auxA <= 8u) || auxA == 11u) { // CLC/STC/CLI/STI/CLD/STD/CMC
                        var fk: u32 = 0u;
                        if (auxA == 4u) { fk = 1u; }
                        else if (auxA == 7u) { fk = 2u; }
                        else if (auxA == 8u) { fk = 3u; }
                        else if (auxA == 5u) { fk = 4u; }
                        else if (auxA == 6u) { fk = 5u; }
                        else if (auxA == 11u) { fk = 6u; }
                        return vec4<u32>(pk_rare_ux(8u, 5u, fk, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, select(2u, 4u, fk == 6u)), 0u);
                    }
                    return cold;
                }
                case 15u: { // 16-bit MUL/IMUL/DIV/IDIV r16
                    let is8 = (ux >> 21u) & 1u;
                    if (is8 == 0u && auxA >= 4u && auxA <= 7u) {
                        return vec4<u32>(pk_rare_ux(15u, auxA - 4u, reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 14u), 0u);
                    }
                    return cold;
                }
                case 16u: { // 16-bit MUL/IMUL/DIV/IDIV [ea]
                    let is8 = (ux >> 21u) & 1u;
                    let ei = ea_to_br_ir(auxA, (ux >> 15u) & 15u);
                    if (is8 == 0u && reg >= 4u && reg <= 7u && ei.x <= 2u) {
                        return vec4<u32>(pk_rare_ux(15u, (reg - 4u) | 4u, 0u, 0u, 0u, 0u, (ux >> 19u) & 3u, ei.x, 0u), uy & 0xFFFFu, pk_rare_uz(ei.y, clen, 1u, 16u), 0u);
                    }
                    return cold;
                }
                case 17u: { // 16-bit RCL/RCR r16, 1 (and fused RCL rA,1 + RCL rB,1)
                    let is8 = (ux >> 21u) & 1u;
                    let is_imm = (ux & 0x400000u) != 0u;
                    if (is8 == 0u && is_imm && (uy & 0x1Fu) == 1u && (auxA == 2u || auxA == 3u)) {
                        if (auxA == 2u && clen == 2u && (off + 4u) <= 4080u && rd8(phys + 2u) == 0xD1u && (rd8(phys + 3u) & 0xF8u) == 0xD0u) {
                            let rB = rd8(phys + 3u) & 7u;
                            return vec4<u32>(pk_rare_ux(11u, 3u, reg, rB, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, 4u, 2u, 6u), 0u);
                        }
                        return vec4<u32>(pk_rare_ux(11u, select(2u, 1u, auxA == 2u), reg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 3u), 0u);
                    }
                    return cold;
                }
                case 19u: { // SHL(4/6) / SHR(5) / SAR(7) [ea], imm/CL
                    let is8 = (ux >> 21u) & 1u;
                    let is_imm = (ux >> 22u) & 1u;
                    let ei = ea_to_br_ir(auxA, (ux >> 15u) & 15u);
                    if (ei.x <= 2u && (reg == 4u || reg == 5u || reg == 6u || reg == 7u)) {
                        let sk = select(select(4u, 5u, reg == 5u), 6u, reg == 7u);
                        return vec4<u32>(pk_rare_ux(11u, sk, 0u, 0u, is_imm, 1u, (ux >> 19u) & 3u, ei.x, is8), uy, pk_rare_uz(ei.y, clen, 1u, 6u), 0u);
                    }
                    return cold;
                }
                default: { return cold; }
            }
        }
        case 4u: {
            let sub = (ux >> 3u) & 15u;
            let seg = (ux >> 19u) & 3u;
            if (sub <= 5u) {
                // Single-step MOVSB(0), MOVSW(1), STOSB(2), STOSW(3), LODSB(4), LODSW(5)
                return vec4<u32>(pk_rare_ux(0u, 7u, sub, 0u, 0u, 0u, seg, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
            }
            if (sub >= 6u && sub <= 9u) {
                // REP MOVSB (0), MOVSW (1), STOSB (2), STOSW (3)
                return vec4<u32>(pk_rare_ux(0u, 3u, sub - 6u, 0u, 0u, 0u, seg, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
            }
            if (sub == 10u) {
                // IN AL, DX (seg=0) / IN AX, DX (seg=1) — inline 0x201/0x388/mouse/EMS
                return vec4<u32>(pk_rare_ux(0u, 9u, seg, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 8u), 0u);
            }
            if (sub == 11u || sub == 12u) {
                // OUT DX, AL (0) / OUT DX, AX (1) (inline VGA!)
                return vec4<u32>(pk_rare_ux(0u, 4u, sub - 11u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 8u), 0u);
            }
            if (sub == 13u) {
                // INT imm8 (inline all non-idle vectors: INT 33h, INT 1Ch, INT 34h..3Dh, INT 21h, INT 10h, etc.)
                let vec = uy & 0xFFu;
                if (vec != 0x16u && vec != 0x1Au && vec != 0x28u) {
                    return vec4<u32>(pk_rare_ux(0u, 8u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), vec, pk_rare_uz(0u, clen, 1u, 20u), 0u);
                }
                return cold;
            }
            if (sub == 14u) {
                // IRET
                return vec4<u32>(pk_rare_ux(0u, 5u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 10u), 0u);
            }
            if (sub == 15u && seg == 1u && (uy & 0xFFu) == 0x20u) {
                // OUT 0x20, AL (PIC EOI)
                return vec4<u32>(pk_rare_ux(0u, 6u, 1u, 0u, 0u, 0u, 0u, 0u, 0u), 0x20u, pk_rare_uz(0u, clen, 1u, 8u), 0u);
            }
            if (sub == 15u && (seg == 2u || seg == 3u)) {
                // REPNE SCASB (f8=0) / REPE SCASB (f8=1)
                return vec4<u32>(pk_rare_ux(0u, 10u, seg - 2u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 4u), 0u);
            }
            return cold;
        }
        case 6u: {
            let sub = (ux >> 3u) & 15u;
            let rA = (ux >> 7u) & 15u;
            let rB = (ux >> 11u) & 15u;
            let flg0 = (ux & 0x8000u) != 0u;
            let flg1 = (ux & 0x10000u) != 0u;
            switch (sub) {
                case 0u: { // 2x PUSH
                    return vec4<u32>(pk_rare_ux(4u, 1u, map_sreg_idx(rA), map_sreg_idx(rB), 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 2u, 8u), 0u);
                }
                case 1u: { // 2x POP [+ CALL rel16]
                    let mA = map_sreg_idx(rA); let mB = map_sreg_idx(rB);
                    if (mA == 4u || mB == 4u || mA == 11u || mA == 12u || mB == 11u || mB == 12u) { return cold; }
                    if ((clen + 3u) <= 15u && (off + clen + 3u) <= 4080u && rd8(phys + clen) == 0xE8u) {
                        return vec4<u32>(pk_rare_ux(5u, 2u, mA, mB, 0u, 0u, 0u, 0u, 0u), rd16(phys + clen + 1u), pk_rare_uz(0u, clen + 3u, 3u, 14u), 0u);
                    }
                    return vec4<u32>(pk_rare_ux(5u, 1u, mA, mB, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 2u, 8u), 0u);
                }
                case 2u: { // Turbo C prologue: PUSH BP + MOV BP, SP [+ PUSH rA]
                    return vec4<u32>(pk_rare_ux(4u, 2u, rA & 7u, 0u, select(0u, 1u, flg0), 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, select(2u, 3u, flg0), select(6u, 10u, flg0)), 0u);
                }
                case 3u: { // Turbo C epilogue: [MOV SP, BP +] POP BP + RET/RETF [imm16]
                    let f4 = select(0u, 1u, flg1) | 2u | select(0u, 4u, flg0);
                    return vec4<u32>(pk_rare_ux(7u, f4, 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, select(2u, 3u, flg0), select(10u, 12u, flg0)), 0u);
                }
                case 4u: { // PUSH rA + POP rB (flg0=0) OR POP ES/DS + PUSH CS + PUSH ES/DS [+ MOV ES,rB [+ XCHG AX,rC]]
                    if (flg0) {
                        if (rA != 0u && rA != 3u) { return cold; }
                        if (rA == 0u && clen == 3u && (off + 5u) <= 4080u && rd8(phys + 3u) == 0x8Eu && (rd8(phys + 4u) & 0xF8u) == 0xC0u) {
                            let rB2 = rd8(phys + 4u) & 7u;
                            if ((off + 6u) <= 4080u) {
                                let b5 = rd8(phys + 5u);
                                if (b5 >= 0x91u && b5 <= 0x97u) {
                                    return vec4<u32>(pk_rare_ux(14u, 3u, rB2, b5 & 7u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, 6u, 5u, 18u), 0u);
                                }
                            }
                            return vec4<u32>(pk_rare_ux(14u, 2u, rB2, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, 5u, 4u, 15u), 0u);
                        }
                        return vec4<u32>(pk_rare_ux(14u, 1u, rA, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 3u, 12u), 0u);
                    }
                    let mA = map_sreg_idx(rA); let mB = map_sreg_idx(rB);
                    if (mB == 4u || mB == 11u || mB == 12u) { return cold; }
                    return vec4<u32>(pk_rare_ux(14u, 0u, mA, mB, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 2u, 8u), 0u);
                }
                case 5u: { // MOV rA, rB + MOV ES/DS, rC [+ MOV rD, ES:[BX] when rA==BX & ES]
                    if (!flg0 && (rA & 7u) == 3u && clen == 4u && (off + 7u) <= 4080u && rd8(phys + 4u) == 0x26u) {
                        let op5 = rd8(phys + 5u);
                        let m6 = rd8(phys + 6u);
                        if ((op5 == 0x8Au || op5 == 0x8Bu) && (m6 & 0xC7u) == 0x07u) {
                            let rD = (m6 >> 3u) & 7u;
                            let is8_d = select(0u, 1u, op5 == 0x8Au);
                            return vec4<u32>(pk_rare_ux(10u, 2u, rB & 7u, uy & 7u, 0u, 0u, 0u, 0u, is8_d), rD, pk_rare_uz(0u, 7u, 3u, 9u), 0u);
                        }
                    }
                    return vec4<u32>(pk_rare_ux(8u, 6u, rA & 7u, rB & 7u, select(0u, 1u, flg0), 0u, 0u, 0u, 0u), uy & 7u, pk_rare_uz(0u, clen, 2u, 5u), 0u);
                }
                case 6u: { // SHL rA, 1 + RCL rB, 1
                    return vec4<u32>(pk_rare_ux(11u, 0u, rA & 7u, rB & 7u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 2u, 6u), 0u);
                }
                case 8u: { // 32-bit far-ptr load: MOV rA, [moff] + MOV rB, [moff+2] [+ CALL rel16]
                    if ((rA & 7u) != 4u && (rB & 7u) != 4u && (clen + 3u) <= 15u && (off + clen + 3u) <= 4080u && rd8(phys + clen) == 0xE8u) {
                        let rel = rd16(phys + clen + 1u);
                        return vec4<u32>(pk_rare_ux(12u, 3u, rA & 7u, rB & 7u, 0u, 0u, (uy >> 16u) & 3u, 0u, 0u), (uy & 0xFFFFu) | (rel << 16u), pk_rare_uz(0u, clen + 3u, 3u, 12u), 0u);
                    }
                    return vec4<u32>(pk_rare_ux(12u, 0u, rA & 7u, rB & 7u, 0u, 0u, (uy >> 16u) & 3u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, 2u, 6u), 0u);
                }
                case 9u: { // MOV r8_A, r8_B + MOV r8_C, imm8
                    return vec4<u32>(pk_rare_ux(8u, 7u, rA & 7u, rB & 7u, 0u, 0u, 0u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, 2u, 5u), 0u);
                }
                case 10u: { // 80186/286 LEAVE
                    return vec4<u32>(pk_rare_ux(5u, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), 0u, pk_rare_uz(0u, clen, 1u, 5u), 0u);
                }
                case 11u: { // 80186/286 ENTER imm16, 0
                    return vec4<u32>(pk_rare_ux(4u, 4u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), uy & 0xFFFFu, pk_rare_uz(0u, clen, 1u, 6u), 0u);
                }
                default: { return cold; }
            }
        }
        default: { return cold; }
    }
}

// Check if a Pass-1 uOp can be lowered into the HOT VLIW pipeline (ux[31] == 0).
fn is_hot_eligible(cu: vec2<u32>, clen: u32) -> bool {
    if (clen == 0u || clen > 15u) { return false; }
    let ux = cu.x; let uy = cu.y; let cls = ux & 7u;
    if (cls == 0u || cls == 5u) {
        let aop = (ux >> 3u) & 15u;
        let fm = ux >> 30u;
        let fj = (ux & 0x200000u) != 0u;
        // LOOP/JCXZ -> rare
        if (cls == 0u && fj && fm == 0u) {
            let dst = (ux >> 7u) & 15u; let sa = (ux >> 11u) & 15u; let sb = (ux >> 15u) & 15u;
            let ui = (ux & 0x80000u) != 0u; let cc = (ux >> 22u) & 15u;
            if ((aop == 5u && dst == 1u && sa == 1u && ui && cc == 5u && (uy & 0xFFFFu) == 1u)
             || (aop == 8u && dst == 9u && sb == 1u && !ui && cc == 4u)) { return false; }
        }
        // SHL (9) and SHR (10) -> HOT ALU1 (both const 1..wid-1 AND variable CL!)
        if (aop == 9u || aop == 10u) {
            let dst = (ux >> 7u) & 15u;
            let ui = (ux & 0x80000u) != 0u;
            let wid = select(16u, 8u, cls == 5u);
            return dst < 8u && (!ui || ((uy & 0x1Fu) >= 1u && (uy & 0x1Fu) < wid));
        }
        return (aop <= 8u) || (aop >= 14u);
    }
    if (cls == 1u) {
        let aop = (ux >> 3u) & 15u;
        let reg = (ux >> 7u) & 15u;
        let ei = ea_to_br_ir((ux >> 11u) & 15u, (ux >> 15u) & 15u);
        return (ei.x <= 2u) && (reg < 8u) && (aop <= 9u || aop == 13u);
    }
    if (cls == 2u) {
        let aop = (ux >> 3u) & 15u;
        let reg = (ux >> 7u) & 15u;
        let ui = (ux & 0x400000u) != 0u;
        let ei = ea_to_br_ir((ux >> 11u) & 15u, (ux >> 15u) & 15u);
        if (ei.x > 2u) { return false; }
        if (aop <= 10u) { return ui || reg < 8u || aop >= 9u; }
        return aop == 12u || aop == 13u || aop == 14u;
    }
    if (cls == 6u && ((ux >> 3u) & 15u) == 7u) {
        // Class 6 sub 7: MOV rA, rB + INC/DEC rB (dead flags!) -> packs directly into ALU1 + ALU2!
        return true;
    }
    return false;
}

// Reuse the first pass across instruction boundaries inside a workgroup.
fn decoded(p: u32, off: u32, pg: u32, lane: u32) -> vec2<u32> {
    if (lane < 64u) { return w_u1[lane]; }
    return compile_one(p, off, pg);
}

@compute @workgroup_size(64, 1, 1)
fn compile_page(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>) {
    let pg = st.comp_page;
    let valid_pg = pg < 256u;
    let off = gid.x;
    let lid = lid_v.x;
    let phys = (pg << 12u) | (off & 0xFFFu);

    // A downward-growing stack can share a page with code. Leave its
    // tail undecoded so a PUSH does not flush the entire page.
    let base = pg << 12u;
    let pc = ((st.sregs[1] << 4u) + st.ip) & 0xfffffu;
    let sp = ((st.sregs[2] << 4u) + st.regs[4]) & 0xfffffu;
    let stack_page = (pc >> 12u) == pg && (sp >> 12u) == pg && pc + 320u < sp;
    let decode_end = select(base + 4096u, sp - 64u, stack_page);
    if (valid_pg && off == 0u) {
        st.code_end[pg] = decode_end - base;
        if (st.smc_addr >> 12u == pg) { st.smc_addr = 0xFFFFFFFFu; }
        st.page_valid[pg >> 5u] = st.page_valid[pg >> 5u] | (1u << (pg & 31u));
        st.fs_state = 1u;
        ind_hot.x = 1u;
        ind_cold.x = 0u;
    }

    // Pass 1: Compile 64-bit uOp and pack pairs race-free into upper 8 MB for hot_exec
    var u1 = vec2<u32>(0u);
    // Leave space for a 15-byte bundle, a forward short branch (+127),
    // eight instructions of flag lookahead and 112-byte strided copies.
    let uncached = stack_page && phys + 256u > decode_end;
    if (valid_pg) {
        u1 = compile_one(phys, off & 0xFFFu, pg);
    }
    if uncached { u1 = vec2u(7u, 0u); }
    w_u1[lid] = u1;
    workgroupBarrier();
    if (!valid_pg) { return; }
    if (off < 4096u && (lid & 1u) == 0u) {
        let lo = w_u1[lid];
        let hi = w_u1[lid + 1u];
        uops[0x100000u + (phys >> 1u)] = vec4<u32>(lo.x, lo.y, hi.x, hi.y);
    }
    if (off >= 4096u) { return; }

    uops[0x180000u+phys]=vec4u();
    // Pass 2: Compile 128-bit Horizontal VLIW Super-Instruction into uops[phys] for Tier-1 fast_exec!
    let cold_word = vec4<u32>(0x80000000u, 0u, 0u, 0u);
    let len0 = (u1.x >> 26u) & 15u;
    if uncached { uops[phys] = cold_word; return; }
    if len0 == 0u && (rd8(phys) & 0xFEu) == 0x60u {
        // 80186 PUSHA and POPA.
        uops[phys] = vec4u(pk_rare_ux(0u, 11u, rd8(phys) & 1u, 0u, 0u, 0u, 0u, 0u, 0u),
                          0u, pk_rare_uz(0u, 1u, 1u, 12u), 0u);
        return;
    }
    if (len0 == 0u || (phys + len0) > 0x100000u || (phys < 0xA0000u && (phys + len0) > 0xA0000u)) { uops[phys] = cold_word; return; }

    if (!is_hot_eligible(u1, len0)) {
        uops[phys] = encode_rare(u1, len0, phys, off);
        return;
    }

    // Batch register-mediated byte copies. The load and ES store must
    // fit one 8-byte fetch and keep both base registers unchanged.
    if ((u1.x & 0x78007Fu) == 0x380041u && len0 <= 3u && off + len0 < 4096u && rd8(phys) == 0x8Au) {
        let next = decoded(phys + len0, off + len0, pg, lid + len0);
        let src = (u1.x >> 11u) & 15u;
        let dst = (next.x >> 11u) & 15u;
        let reg = (u1.x >> 7u) & 7u;
        let bx_ok = (reg & 3u) != 3u;
        if ((next.x & 0x78007Fu) == 0x200042u && ((next.x >> 7u) & 7u) == reg &&
            off + len0 + ((next.x >> 26u) & 15u) <= 4096u && rd16(phys + len0) == 0x8826u &&
            ((u1.x >> 15u) & 15u) == 8u && ((next.x >> 15u) & 15u) == 8u &&
            (src == 6u || src == 7u || (bx_ok && src == 3u)) &&
            (dst == 6u || dst == 7u || (bx_ok && dst == 3u))) {
            let store = 0x8826u | (rd8(phys + len0 + 2u) << 16u);
            uops[0x180000u+phys]=strided(phys,rd16(phys),store);
            uops[phys] = vec4<u32>(0x80000010u, rd16(phys), src | (dst << 4u), store);
            return;
        }
    }

    // Fast-path Turbo C huge-ptr load+save: MOV rHi, ES:[BX+2] + PUSH BX + MOV BX, ES:[BX]
    if ((u1.x & 7u) == 1u && ((u1.x >> 3u) & 15u) == 8u && (u1.x & 0x200000u) == 0u
     && ((u1.x >> 11u) & 15u) == 3u && ((u1.x >> 15u) & 15u) == 8u && ((u1.x >> 19u) & 3u) == 0u
     && (u1.y & 0xFFFFu) == 2u && len0 == 4u && (off + 8u) <= 4096u) {
        let rHi = (u1.x >> 7u) & 7u;
        if (rHi != 3u && rHi != 4u && rd8(phys + 4u) == 0x53u && rd8(phys + 5u) == 0x26u && rd8(phys + 6u) == 0x8Bu && rd8(phys + 7u) == 0x1Fu) {
            uops[phys] = vec4<u32>(pk_rare_ux(12u, 2u, 0u, rHi, 0u, 0u, 0u, 1u, 0u), 0u, pk_rare_uz(0u, 8u, 3u, 10u), 0u);
            return;
        }
    }

    // Pair adjacent word transfers with the same address expression. A load
    // must preserve the second address, and both destinations must survive.
    let transfer = u1.x & 0x60007Fu;
    let load = transfer == 0x41u;
    if ((load || transfer == 0x42u) && off + len0 < 4096u) {
        let u2 = decoded(phys + len0, off + len0, pg, lid + len0);
        let len = len0 + ((u2.x >> 26u) & 15u);
        if ((u2.x & 0x60007Fu) == transfer && ((u1.x ^ u2.x) & 0x1FF800u) == 0u &&
            len > len0 && len <= 15u && off + len <= 4096u) {
            let ea = ea_to_br_ir((u1.x >> 11u) & 15u, (u1.x >> 15u) & 15u);
            let seg = (u1.x >> 19u) & 3u;
            let a = (u1.x >> 7u) & 7u; let b = (u2.x >> 7u) & 7u;
            let d1 = u1.y & 0xFFFFu; let d2 = u2.y & 0xFFFFu;
            if (ea.x <= 2u && max(d1, d2) - min(d1, d2) == 2u &&
                (!load || (a != b && (ea_reg_mask(ea.x, ea.y) & (1u << a)) == 0u))) {
                let lo = select(a, b, d1 > d2);
                let hi = select(b, a, d1 > d2);
                let op = pk_rare_ux(12u, select(1u, 0u, load), lo, hi, 0u, 0u, seg, ea.x, 0u);
                uops[phys] = vec4<u32>(op, min(d1, d2), pk_rare_uz(ea.y, len, 2u, select(6u, 8u, load)), 0u);
                return;
            }
        }
    }

    // ---- GREEDY HORIZONTAL VLIW PACKER (up to 4 Pass-1 uOps -> 1..5 x86 insts!) ----
    var v_aop1: u32 = 8u;   // NOP = MOV sink(8), 0
    var v_dst1: u32 = 8u;
    var v_sa1: u32 = 8u;
    var v_sb1: u32 = 8u;
    var v_uimm1: u32 = 0u;
    var v_ld: u32 = 0u;
    var v_st: u32 = 0u;
    var v_br: u32 = 0u;
    var v_jmp: u32 = 0u;
    var v_cc: u32 = 0u;
    var v_fm1: u32 = 0u;
    var v_seg: u32 = 3u;
    var v_br2: u32 = 0u;
    var v_ir2: u32 = 0u;
    var v_is8: bool = false;
    var v_disp: u32 = 0u;
    var v_imm1: u32 = 0u;
    var v_uw_imm1: bool = false;
    var v_delta: u32 = 0u;
    var v_li: u32 = 8u;
    var v_si: u32 = 8u;
    var v_uw: u32 = A2_NOP;
    var v_ilen: u32 = 0u;
    var v_icnt: u32 = 0u;
    var v_cyc: u32 = 0u;

    var has_ea: bool = false;
    var has_alu1: bool = false;
    var has_alu2: bool = false;
    var a2_has_imm: bool = false;
    var w_locked: bool = false;
    var wr_mask: u32 = 0u;     // GPRs modified by packed ops so far
    var a1_r_mask: u32 = 0u;   // GPRs read by ALU1
    var a1_w_mask: u32 = 0u;   // GPRs written by ALU1
    var a2_r_mask: u32 = 0u;   // GPRs read by ALU2
    var a2_w_mask: u32 = 0u;   // GPRs written by ALU2
    var st_r_mask: u32 = 0u;   // GPR read by ST

    var coff: u32 = off;
    var cphys: u32 = phys;

    for (var step: u32 = 0u; step < 4u; step = step + 1u) {
        if (v_br != 0u || v_jmp != 0u || coff >= 4096u) { break; }
        let cu = decoded(cphys, coff, pg, lid + coff - off);
        let clen = (cu.x >> 26u) & 15u;
        if (clen == 0u || (step > 0u && (coff + clen) > 4096u) || (v_ilen + clen) > 15u) { break; }
        if (step > 0u && !is_hot_eligible(cu, clen)) { break; }

        let ux = cu.x; let uy = cu.y; let cls = ux & 7u;
        var packed = false;

        if (cls == 0u || cls == 5u) {
            let op_is8 = (cls == 5u);
            var aop = (ux >> 3u) & 15u;
            var dst = (ux >> 7u) & 15u;
            var sa = (ux >> 11u) & 15u;
            var sb = (ux >> 15u) & 15u;
            var ui = (ux & 0x80000u) != 0u;
            let fj = (ux & 0x200000u) != 0u;
            let cc = (ux >> 22u) & 15u;
            var fm = ux >> 30u;
            var imm = uy & 0xFFFFu;
            let u_delta = uy >> 16u;
            var ic = select(1u, 2u, fj);
            var cy = select(3u, 6u, fj);

            // Lower SHL (9) and SHR (10)
            let is_sh_op = (aop == 9u || aop == 10u);
            if (is_sh_op) {
                let cnt = imm & 0x1Fu;
                if (aop == 9u && ui && cnt == 1u && fm == 0u) {
                    // Dead-flags SHL r, 1 -> ADD r, r (works in ALU1 OR ALU2!)
                    aop = 0u; sa = dst; sb = dst; ui = false; fm = 0u;
                } else {
                    aop = select(11u, 10u, aop == 9u); // 10=SHL, 11=SHR in HOT ALU1!
                    sa = dst;
                    sb = select(1u, 8u, ui); // CL (r1) when !ui
                    imm = cnt;
                    ic = select(1u, max(1u, cnt), ui && clen >= 4u);
                    cy = 3u + select(2u, cnt, ui);
                }
            }

            if (aop >= 14u) {
                // Standalone Jcc (14) or JMP (15) -> Stage 4!
                if (v_icnt + 1u <= 15u && v_cyc + 5u <= 63u) {
                    if (aop == 15u) { v_jmp = 1u; } else { v_br = 1u; v_cc = cc; }
                    v_delta = ((coff - off) + u_delta) & 0xFFFFu;
                    v_ilen = v_ilen + clen; v_icnt = v_icnt + 1u; v_cyc = v_cyc + 5u;
                    packed = true;
                }
            } else {
                // Reg/Imm ALU (aop 0..8) or SHL/SHR (aop 10..11) with optional fused Jcc (fj)
                if (dst == 9u) { dst = 8u; } // sink (CMP/TEST/NOP) -> 8!
                let dst_b = select(0u, reg_bit(dst, op_is8), dst < 8u);
                let sa_b = select(0u, reg_bit(sa, op_is8), aop != 8u && sa < 8u);
                let sb_b = select(0u, reg_bit(sb, op_is8), !ui && sb < 8u);
                let cl_ok = (aop < 10u) || ui || ((wr_mask & 2u) == 0u);

                // Can this go into 16-bit Stage 2B (ALU2)?
                // Reg-reg ALU2 (!ui) works EVEN when v_uw_imm1 == true (doesn't touch uw[31:16])!
                let can_a2 = !op_is8 && (fm == 0u) && !fj && !has_alu2 && (!v_uw_imm1 || !ui)
                          && ((dst_b & st_r_mask) == 0u)
                          && (aop <= 6u || aop == 8u)
                          && (has_alu1 || (step > 0u && aop != 2u && aop != 3u));
                if (can_a2 && v_icnt + ic <= 15u && v_cyc + cy <= 63u) {
                    let a2_op = select(aop, 0u, aop == 8u); // MOV -> ADD 0, sb/imm
                    let a2_sa = select(sa, 8u, aop == 8u);
                    let a2_sb = select(sb, 8u, ui);
                    v_uw = (a2_op & 7u) | ((dst & 15u) << 3u) | ((a2_sa & 15u) << 7u) | ((a2_sb & 15u) << 11u)
                         | select(0u, 0x8000u, ui) | ((imm & 0xFFFFu) << 16u);
                    has_alu2 = true;
                    a2_has_imm = ui;
                    wr_mask = wr_mask | dst_b;
                    a2_w_mask = a2_w_mask | dst_b;
                    a2_r_mask = a2_r_mask | sa_b | sb_b;
                    v_ilen = v_ilen + clen; v_icnt = v_icnt + ic; v_cyc = v_cyc + cy;
                    packed = true;
                } else if (!has_alu1 && cl_ok && (!w_locked || v_is8 == op_is8) && v_icnt + ic <= 15u && v_cyc + cy <= 63u) {
                    // Check ST-WAR and ALU2-disjointness
                    let a2_ok = !has_alu2 || (((sa_b | sb_b) & a2_w_mask) == 0u && (dst_b & (a2_r_mask | a2_w_mask)) == 0u);
                    let st_ok = (dst_b & st_r_mask) == 0u;
                    let imm_ok = !ui || !has_ea || !a2_has_imm;
                    if (a2_ok && st_ok && imm_ok) {
                        if (fj && fm == 0u) {
                            let is_id = (aop == 0u || aop == 5u) && ui && imm == 1u;
                            fm = select(1u, 2u, is_id);
                        }
                        v_aop1 = aop; v_dst1 = dst; v_sa1 = sa; v_sb1 = sb;
                        v_uimm1 = select(0u, 1u, ui); v_fm1 = fm;
                        if (ui) {
                            v_imm1 = imm;
                            if (has_ea) { v_uw_imm1 = true; }
                        }
                        if (fj) {
                            v_br = 1u; v_cc = cc;
                            v_delta = ((coff - off) + u_delta) & 0xFFFFu;
                        }
                        has_alu1 = true; w_locked = true; v_is8 = op_is8;
                        a1_r_mask = sa_b | sb_b; a1_w_mask = dst_b;
                        wr_mask = wr_mask | dst_b;
                        v_ilen = v_ilen + clen; v_icnt = v_icnt + ic; v_cyc = v_cyc + cy;
                        packed = true;
                    }
                } else if (has_alu1 && !has_alu2 && cl_ok && v_aop1 == 8u && v_uimm1 == 0u && v_fm1 == 0u
                        && v_dst1 < 8u && v_sb1 < 8u && v_br == 0u && v_jmp == 0u
                        && v_is8 == op_is8 && dst == v_dst1 && ((a1_w_mask & st_r_mask) == 0u)
                        && (!ui || !has_ea || !a2_has_imm)
                        && v_icnt + ic <= 15u && v_cyc + cy <= 63u) {
                    // ABSORB dead MOV rA, rB directly into ALU1: op rA, ... (forwards rA -> rB, keeps ALU2 free!)
                    let eff_sa = select(sa, v_sb1, aop != 8u && sa == v_dst1);
                    let eff_sb = select(sb, v_sb1, !ui && sb == v_dst1);
                    if (fj && fm == 0u) {
                        let is_id = (aop == 0u || aop == 5u) && ui && imm == 1u;
                        fm = select(1u, 2u, is_id);
                    }
                    v_aop1 = aop; v_dst1 = dst; v_sa1 = eff_sa; v_sb1 = eff_sb;
                    v_uimm1 = select(0u, 1u, ui); v_fm1 = fm;
                    if (ui) {
                        v_imm1 = imm;
                        if (has_ea) { v_uw_imm1 = true; }
                    }
                    if (fj) {
                        v_br = 1u; v_cc = cc;
                        v_delta = ((coff - off) + u_delta) & 0xFFFFu;
                    }
                    a1_r_mask = select(0u, reg_bit(eff_sa, op_is8), aop != 8u && eff_sa < 8u)
                              | select(0u, reg_bit(eff_sb, op_is8), !ui && eff_sb < 8u);
                    a1_w_mask = dst_b;
                    wr_mask = wr_mask | dst_b;
                    v_ilen = v_ilen + clen; v_icnt = v_icnt + ic; v_cyc = v_cyc + cy;
                    packed = true;
                } else if (has_alu1 && !has_alu2 && cl_ok && !v_is8 && v_fm1 == 0u
                        && (v_aop1 <= 6u || v_aop1 == 8u) && v_dst1 < 8u && v_sa1 != 9u && v_sb1 != 9u && v_br == 0u && v_jmp == 0u
                        && ((v_ld == 0u && v_st == 0u) || v_is8 == op_is8)
                        && v_icnt + ic <= 15u && v_cyc + cy <= 63u) {
                    // DEMOTE dead-flags 16-bit ALU1 -> ALU2 (with MOV operand forwarding!) so new op can take ALU1!
                    var eff_sa = sa; var eff_sb = sb;
                    if (!op_is8 && v_aop1 == 8u && v_uimm1 == 0u && v_sb1 < 8u) {
                        if (aop != 8u && eff_sa == v_dst1) { eff_sa = v_sb1; }
                        if (!ui && eff_sb == v_dst1) { eff_sb = v_sb1; }
                    }
                    let esa_b = select(0u, reg_bit(eff_sa, op_is8), aop != 8u && eff_sa < 8u);
                    let esb_b = select(0u, reg_bit(eff_sb, op_is8), !ui && eff_sb < 8u);
                    let dep_ok = (((esa_b | esb_b) & a1_w_mask) == 0u) && ((dst_b & (a1_r_mask | a1_w_mask | st_r_mask)) == 0u);
                    let cf_ok = (v_aop1 != 2u && v_aop1 != 3u) || (fm == 0u && !fj);
                    let imm_ok = !(ui && has_ea && v_uimm1 != 0u);
                    if (dep_ok && cf_ok && imm_ok) {
                        // Move old ALU1 -> ALU2
                        let d_op = select(v_aop1, 0u, v_aop1 == 8u);
                        let d_sa = select(v_sa1, 8u, v_aop1 == 8u);
                        let d_sb = select(v_sb1, 8u, v_uimm1 != 0u);
                        v_uw = (d_op & 7u) | ((v_dst1 & 15u) << 3u) | ((d_sa & 15u) << 7u) | ((d_sb & 15u) << 11u)
                             | select(0u, 0x8000u, v_uimm1 != 0u) | ((v_imm1 & 0xFFFFu) << 16u);
                        has_alu2 = true;
                        a2_has_imm = (v_uimm1 != 0u);
                        a2_r_mask = a1_r_mask; a2_w_mask = a1_w_mask;
                        v_uw_imm1 = false;
                        // Place new op in ALU1
                        if (fj && fm == 0u) {
                            let is_id = (aop == 0u || aop == 5u) && ui && imm == 1u;
                            fm = select(1u, 2u, is_id);
                        }
                        v_aop1 = aop; v_dst1 = dst; v_sa1 = eff_sa; v_sb1 = eff_sb;
                        v_uimm1 = select(0u, 1u, ui); v_fm1 = fm;
                        if (ui) {
                            v_imm1 = imm;
                            if (has_ea) { v_uw_imm1 = true; }
                        }
                        if (fj) {
                            v_br = 1u; v_cc = cc;
                            v_delta = ((coff - off) + u_delta) & 0xFFFFu;
                        }
                        w_locked = true; v_is8 = op_is8;
                        a1_r_mask = esa_b | esb_b; a1_w_mask = dst_b;
                        wr_mask = wr_mask | dst_b;
                        v_ilen = v_ilen + clen; v_icnt = v_icnt + ic; v_cyc = v_cyc + cy;
                        packed = true;
                    }
                }
            }
        } else if (cls == 1u) {
            let aop = (ux >> 3u) & 15u;
            let reg = (ux >> 7u) & 15u;
            let ei = ea_to_br_ir((ux >> 11u) & 15u, (ux >> 15u) & 15u);
            let seg = (ux >> 19u) & 3u;
            let op_is8 = (ux & 0x200000u) != 0u;
            let rev = (ux & 0x400000u) != 0u;
            let dfe = (ux & 0x40000000u) != 0u;
            let disp = uy & 0xFFFFu;
            let emask = ea_reg_mask(ei.x, ei.y);

            if (aop == 9u) {
                // LEA reg, [ea] -> Stage 2A (aop1 = 9) + EA!
                let dst_b = reg_bit(reg, false);
                let a2_ok = !has_alu2 || (dst_b & (a2_r_mask | a2_w_mask)) == 0u;
                if (!has_alu1 && !has_ea && (!w_locked || !v_is8) && (emask & wr_mask) == 0u
                 && (dst_b & st_r_mask) == 0u && a2_ok && v_icnt + 1u <= 15u && v_cyc + 3u <= 63u) {
                    v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                    v_aop1 = 9u; v_dst1 = reg; v_fm1 = 0u;
                    has_alu1 = true; w_locked = true; v_is8 = false;
                    a1_r_mask = emask; a1_w_mask = dst_b;
                    wr_mask = wr_mask | dst_b;
                    v_ilen = v_ilen + clen; v_icnt = v_icnt + 1u; v_cyc = v_cyc + 3u;
                    packed = true;
                }
            } else if (aop == 8u) {
                // MOV reg, [ea] -> Stage 1 (LD), only at step == 0!
                if (step == 0u) {
                    v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                    v_ld = 1u; v_li = reg;
                    w_locked = true; v_is8 = op_is8;
                    wr_mask = wr_mask | reg_bit(reg, op_is8);
                    v_ilen = clen; v_icnt = 1u; v_cyc = 4u;
                    packed = true;
                }
            } else {
                // ALU reg, [ea] or CMP [ea], reg or TEST reg, [ea] -> Stage 1 (LD r9) + Stage 2A (ALU1), only at step == 0!
                if (step == 0u) {
                    let is_cmp_test = (aop == 7u || aop == 13u);
                    let eff_aop = select(aop, 4u, aop == 13u);
                    v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                    v_ld = 1u; v_li = 9u;
                    v_aop1 = eff_aop;
                    v_dst1 = select(reg, 8u, is_cmp_test);
                    v_sa1 = select(reg, 9u, rev);
                    v_sb1 = select(9u, reg, rev);
                    v_uimm1 = 0u;
                    v_fm1 = select(1u, 0u, dfe);
                    has_alu1 = true; w_locked = true; v_is8 = op_is8;
                    a1_r_mask = reg_bit(reg, op_is8);
                    if (!is_cmp_test) { a1_w_mask = reg_bit(reg, op_is8); wr_mask = wr_mask | a1_w_mask; }
                    v_ilen = clen; v_icnt = 1u; v_cyc = 4u;
                    packed = true;
                }
            }
        } else if (cls == 2u) {
            let aop = (ux >> 3u) & 15u;
            let reg = (ux >> 7u) & 15u;
            let ei = ea_to_br_ir((ux >> 11u) & 15u, (ux >> 15u) & 15u);
            let seg = (ux >> 19u) & 3u;
            let op_is8 = (ux & 0x200000u) != 0u;
            let ui = (ux & 0x400000u) != 0u;
            let dfe = (ux & 0x40000000u) != 0u;
            let disp = uy & 0xFFFFu;
            let imm = uy >> 16u;
            let emask = ea_reg_mask(ei.x, ei.y);

            if (aop == 8u) {
                // MOV [ea], reg/imm -> Stage 3 (ST)!
                let same_ea = has_ea && (v_br2 == ei.x) && (v_ir2 == ei.y) && (v_seg == seg) && (v_disp == disp);
                let ea_ok = (!has_ea || same_ea) && ((emask & wr_mask) == 0u);
                let imm_mv_ok = (v_uimm1 == 0u) || has_ea || !a2_has_imm;
                if (v_st == 0u && ea_ok && imm_mv_ok && (!w_locked || v_is8 == op_is8) && v_icnt + 1u <= 15u && v_cyc + 4u <= 63u) {
                    if (!ui) {
                        if (v_uimm1 != 0u && !has_ea) { v_uw_imm1 = true; }
                        v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                        v_st = 1u; v_si = reg;
                        st_r_mask = reg_bit(reg, op_is8);
                        w_locked = true; v_is8 = op_is8;
                        v_ilen = v_ilen + clen; v_icnt = v_icnt + 1u; v_cyc = v_cyc + 4u;
                        packed = true;
                    } else if (imm == 0u) {
                        // MOV [ea], 0 -> uses zero reg (8), ZERO ALU1 needed!
                        if (v_uimm1 != 0u && !has_ea) { v_uw_imm1 = true; }
                        v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                        v_st = 1u; v_si = 8u;
                        w_locked = true; v_is8 = op_is8;
                        v_ilen = v_ilen + clen; v_icnt = v_icnt + 1u; v_cyc = v_cyc + 4u;
                        packed = true;
                    } else if (!has_alu1 && !a2_has_imm) {
                        // MOV [ea], imm -> ALU1: MOV r9, imm + ST [ea], r9!
                        v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                        v_aop1 = 8u; v_dst1 = 9u; v_sa1 = 8u; v_uimm1 = 1u; v_imm1 = imm; v_uw_imm1 = true; v_fm1 = 0u;
                        v_st = 1u; v_si = 9u;
                        has_alu1 = true; w_locked = true; v_is8 = op_is8;
                        v_ilen = v_ilen + clen; v_icnt = v_icnt + 1u; v_cyc = v_cyc + 4u;
                        packed = true;
                    }
                }
            } else if (step == 0u) {
                // RMW or CMP/TEST [ea], reg/imm -> Stage 1 (LD r9) + Stage 2A (ALU1) [+ Stage 3 (ST r9)]!
                let is_ro = (aop == 7u || aop == 12u);
                var eff_aop = aop; var sa = 9u; var sb = reg; var use_i = ui; var iv = imm; var fm = select(1u, 0u, dfe);
                if (aop == 9u || aop == 10u) { eff_aop = select(0u, 5u, aop == 10u); use_i = true; iv = 1u; fm = select(2u, 0u, dfe); }
                else if (aop == 12u) { eff_aop = 4u; use_i = true; iv = imm; fm = 1u; }
                else if (aop == 13u) { eff_aop = 6u; use_i = true; iv = 0xFFFFu; fm = 0u; } // NOT (no flags!)
                else if (aop == 14u) { eff_aop = 5u; sa = 8u; sb = 9u; use_i = false; fm = 1u; } // NEG (0 - r9)

                v_br2 = ei.x; v_ir2 = ei.y; v_seg = seg; v_disp = disp; has_ea = true;
                v_ld = 1u; v_li = 9u;
                v_aop1 = eff_aop; v_dst1 = select(9u, 8u, is_ro);
                v_sa1 = sa; v_sb1 = select(sb, 8u, use_i);
                v_uimm1 = select(0u, 1u, use_i); v_fm1 = fm;
                if (use_i) { v_imm1 = iv; v_uw_imm1 = true; }
                if (!is_ro) { v_st = 1u; v_si = 9u; }
                has_alu1 = true; w_locked = true; v_is8 = op_is8;
                v_ilen = clen; v_icnt = 1u; v_cyc = select(5u, 4u, is_ro);
                packed = true;
            }
        } else if (cls == 6u && ((ux >> 3u) & 15u) == 7u) {
            // Class 6 sub 7: MOV rA, rB + INC/DEC rB (dead flags!) -> ALU1 + ALU2!
            let rA = (ux >> 7u) & 7u;
            let rB = (ux >> 11u) & 7u;
            let is_dec = (ux & 0x8000u) != 0u;
            let w_bits = (1u << rA) | (1u << rB);
            if (!has_alu1 && !has_alu2 && !v_uw_imm1 && (!w_locked || !v_is8) && ((w_bits & st_r_mask) == 0u)
             && v_icnt + 2u <= 15u && v_cyc + 5u <= 63u) {
                v_aop1 = 8u; v_dst1 = rA; v_sa1 = 8u; v_sb1 = rB; v_uimm1 = 0u; v_fm1 = 0u;
                v_uw = select(0u, 5u, is_dec) | (rB << 3u) | (rB << 7u) | (8u << 11u) | 0x8000u | (1u << 16u);
                has_alu1 = true; has_alu2 = true; a2_has_imm = true; w_locked = true; v_is8 = false;
                wr_mask = wr_mask | w_bits;
                v_ilen = v_ilen + clen; v_icnt = v_icnt + 2u; v_cyc = v_cyc + 5u;
                packed = true;
            }
        }

        if (!packed) { break; }
        coff = coff + clen;
        cphys = cphys + clen;
    }

    // Finalize 128-bit Hot VLIW word!
    let out_ux = (v_aop1 & 15u) | ((v_dst1 & 15u) << 4u) | ((v_sa1 & 15u) << 8u) | ((v_sb1 & 15u) << 12u)
               | ((v_uimm1 & 1u) << 16u) | ((v_ld & 1u) << 17u) | ((v_st & 1u) << 18u) | ((v_br & 1u) << 19u)
               | ((v_cc & 15u) << 20u) | ((v_fm1 & 3u) << 24u) | ((v_seg & 3u) << 26u) | ((v_br2 & 3u) << 28u)
               | select(0u, 0x40000000u, v_is8);
    let lo_uy = select(select(v_disp, v_imm1, !has_ea && v_uimm1 != 0u), v_disp, v_uw_imm1);
    let out_uy = (lo_uy & 0xFFFFu) | ((v_delta & 0xFFFFu) << 16u);
    let out_uz = (v_ir2 & 3u) | ((v_li & 15u) << 4u) | ((v_si & 15u) << 8u) | ((v_ilen & 15u) << 12u)
               | ((v_icnt & 15u) << 16u) | ((min(v_cyc, 63u) & 63u) << 20u)
               | select(0u, 0x40000000u, v_uw_imm1) | select(0u, 0x80000000u, v_jmp != 0u);
    let out_uw = select(v_uw, (v_uw & 0xFFFFu) | ((v_imm1 & 0xFFFFu) << 16u), v_uw_imm1);

    uops[phys] = vec4<u32>(out_ux, out_uy, out_uz, out_uw);
}


// Encode up to fourteen strided byte stores. A store can reuse the preceding
// load. Keep the length within the current translated page.
fn strided(p:u32, load:u32, store:u32) -> vec4u {
    let l=2u+(load>>14u);
    let s=3u+(store>>22u);
    let end=(p&~4095u)+4096u;
    var cur=p;
    var first=0u;
    var delta=0u;
    var offsets=vec2u();
    var src=0u;
    var loads=0u;
    var k=0u;
    for(;k<14u;k++){
        if cur+s>end {break;}
        let pair=rd16(cur)==load;
        let pos=cur+select(0u,l,pair);
        if pos+s>end || rd16(pos)!=0x8826u || rd8(pos+2u)!=(store>>16u) {break;}
        var d=0u;
        if s==4u {d=sxt8(rd8(pos+3u));}
        if s==5u {d=rd16(pos+3u);}
        if k==0u { first=d; }
        if k==1u { delta=(d-first)&65535u; }
        if ((first+k*delta)&65535u)!=d {break;}
        if pair {src=select(0u,rd8(cur+2u),l==3u);}
        // One signed byte and six forward deltas per word.
        let word=k/7u;
        let i=k%7u;
        let diff=(src-(offsets[word]&255u))&255u;
        if i==0u {offsets[word]=src;}
        else if diff<16u {offsets[word]|=diff<<(4u+i*4u);}
        else {break;}
        loads+=u32(pair);
        cur=pos+s;
    }
    return vec4u((cur-p)|(loads<<8u)|(k<<12u)|(load<<16u),first|(delta<<16u),offsets);
}
