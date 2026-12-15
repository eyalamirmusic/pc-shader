// ============================================================================
// IBM PC / XT / VGA Emulator — 100% GPU Compute Shader (WebGPU WGSL)
// ============================================================================
// Implements:
//  - Intel 8086 / 80186 CPU (all opcodes, prefixes, flags, exceptions, IRQs)
//  - 1 MB Address Space (640 KB RAM + VGA window + 64 KB BIOS ROM)
//  - Full IBM VGA Controller (256 KB 4-plane VRAM, Write Modes 0-3, Read Modes
//    0-1, latches, rotator/ALU, DAC, CRTC, Sequencer, GC, AC, CGA compat)
//  - 8259A PIC (Master + Slave), 8253/8254 PIT (3 channels)
//  - 8255 PPI / 8042 Keyboard Controller (64-byte hardware scancode FIFO)
//  - 8250 COM1 UART with Microsoft Serial Mouse protocol (for Windows & DOS)
//  - Hardware Mouse registers for BIOS INT 33h driver
//  - GPU DMA Disk Controller (Floppy A: + Hard Disk C: directly in GPU buffers)
//  - CMOS / Real-Time Clock
//  - Cycle-accurate 48 kHz PC Speaker PCM synthesizer (PIT Ch2 + bit-bang PWM)
// ============================================================================

struct PcState {
    // --- 8086/80186 CPU ---
    regs: array<u32, 8>,      // 0:AX, 1:CX, 2:DX, 3:BX, 4:SP, 5:BP, 6:SI, 7:DI
    sregs: array<u32, 4>,     // 0:ES, 1:CS, 2:SS, 3:DS
    ip: u32,
    flags: u32,
    halted: u32,
    inhibit_irq: u32,
    cycles_lo: u32,
    cycles_hi: u32,
    inst_count_lo: u32,
    inst_count_hi: u32,

    // --- 8259A PIC ---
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

    // --- 8253/8254 PIT ---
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

    // --- 8255 PPI / 8042 Keyboard ---
    port60: u32,
    port61: u32,
    port64_status: u32,
    kbd_cmd: u32,
    kbd_fifo: array<u32, 64>,
    kbd_head: u32,
    kbd_tail: u32,
    kbd_irq_pending: u32,
    kbd_delay: u32,

    // --- PC Speaker Audio Filter ---
    spk_lp: f32,
    spk_hp_x: f32,
    spk_hp_y: f32,
    spk_last_level: f32,

    // --- 8250 COM1 UART + Microsoft Serial Mouse ---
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

    // --- Mouse Hardware State (INT 33h + COM1) ---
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

    // --- GPU DMA Disk Controller ---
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

    // --- CMOS / RTC ---
    cmos_idx: u32,
    rtc_ymd: u32,
    rtc_hms: u32,
    rtc_dow: u32,

    // --- VGA Controller ---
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

    // --- Debug Console Ring (Port 0xE9) ---
    dbg_head: u32,
    dbg_buf: array<u32, 256>,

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

    // --- 100% GPU LIM EMS 3.2/4.0 Expanded Memory Controller (2 MB = 128 x 16 KB pages) ---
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
    pace: Pacing,
}

struct CompFinArgs {
    comp_x: u32, comp_y: u32, comp_z: u32,
    fin_x: u32,  fin_y: u32,  fin_z: u32,
    request: u32, confirmed: u32, slots: u32, clock: u32, samples: u32,
}

struct DispatchArgs {
    x: u32, y: u32, z: u32, pad: u32,
}

struct InputFrame {
    kbd_count: u32,
    keys: array<u32, 32>,
    mouse_dx: i32,
    mouse_dy: i32,
    mouse_buttons: u32,
    mouse_abs_x: u32,
    mouse_abs_y: u32,
    mouse_mode: u32,        // 0 = absolute (unlocked), 1 = relative (pointer lock)
    mouse_has_move: u32,
    year: u32, month: u32, day: u32,
    cycles_per_sample: u32,
    dispatch_samples: u32,
    audio_offset: u32,
    weekday: u32,
    is_first_dispatch: u32,
    reset_request: u32,
    boot_drive: u32,
    floppy_bytes: u32, hdd_bytes: u32,
    hour: u32, minute: u32, second: u32,
    phase: u32, audio: u32, low_audio: u32, audio_drop: u32,
    backlog_ms: f32, service_ms: f32, completions: u32, queued_ms: f32,
    reset_speed: u32,
}

@group(0) @binding(0) var<storage, read_write> st: PcState;
@group(0) @binding(1) var<storage, read_write> mem: array<u32>;
@group(0) @binding(2) var<storage, read_write> vga_vram: array<u32>;
@group(0) @binding(3) var<storage, read_write> disk: array<u32>; // [0..3MB)=Floppy A:, [3MB..19MB)=HDD C:
@group(0) @binding(5) var<storage, read_write> audio_out: array<f32>;
@group(0) @binding(6) var<storage, read> inp: InputFrame;
@group(0) @binding(7) var<storage, read_write> ind_cf: CompFinArgs;
@group(0) @binding(8) var<storage, read_write> ind_fast: DispatchArgs;
const HDD_WORD_OFF: u32 = 786432u; // 3 MB / 4 bytes
@group(0) @binding(9) var<storage, read_write> ind_cold: DispatchArgs;

// CPU Flag bit constants
const F_CF: u32 = 0x0001u;
const F_PF: u32 = 0x0004u;
const F_AF: u32 = 0x0010u;
const F_ZF: u32 = 0x0040u;
const F_SF: u32 = 0x0080u;
const F_TF: u32 = 0x0100u;
const F_IF: u32 = 0x0200u;
const F_DF: u32 = 0x0400u;
const F_OF: u32 = 0x0800u;
// 8086/80186 fixed flag bits: bits 15..12 = 1, bit 1 = 1
const FLAGS_FIXED_ON: u32 = 0x0002u;
const FLAGS_VALID_MASK: u32 = 0x0FD5u;

struct HotState {
    p_regs: array<u32, 8>,
    p_sregs: array<u32, 4>,
    p_sbase: array<u32, 4>,
    p_ip: u32,
    p_flags: u32,
    p_halted: u32,
    p_inhibit_irq: u32,
    p_cycles_lo: u32,
    p_cycles_hi: u32,
    p_inst_lo: u32,
    p_inst_hi: u32,
    p_pic_irr: u32,
    p_pic_isr: u32,
    p_pic_imr: u32,
    p_pic_vec_base: u32,
    p_pit_acc: u32,
    p_pit_c0: u32,
    p_pit_r0: u32,
    p_pit_c1: u32,
    p_pit_r1: u32,
    p_pit_c2: u32,
    p_pit_r2: u32,
    p_pit_m2: u32,
    p_pit_o2: u32,
    p_pit2_period: u32,
    p_port61: u32,
    p_port64_status: u32,
    p_kbd_head: u32,
    p_kbd_tail: u32,
    p_kbd_delay: u32,
    p_uart_lsr: u32,
    p_uart_rx_head: u32,
    p_uart_rx_tail: u32,
    p_spk_lp: f32,
    p_spk_hp_x: f32,
    p_spk_hp_y: f32,
    p_spk_last_level: f32,
    g_sample_cyc: u32,
    g_cyc_per_sample: u32,
    g_spk_accum: f32,
    g_spk_last_cyc: u32,
    p_io_sync: u32,
    p_reset_req: u32,
    p_disk_cmd_req: u32,
    g_modrm: u32,
    g_mod: u32,
    g_reg: u32,
    g_rm: u32,
    g_ea_base: u32,
    g_ea_off: u32,
    g_seg_ovr: i32,
    p_vga_beam: u32,
    p_3da_polls: u32,
    p_idle_polls: u32,
}
var<workgroup> h: HotState;

// ============================================================================
// Fast On-Chip Cached State (loaded ONCE per dispatch, flushed ONCE at end!)
// ============================================================================
// Keep register files in workgroup SRAM (on-chip Apple Silicon tile memory)
// so dynamic indexing never spills to device DRAM!

// Hot scalar CPU / PIC / PIT / PPI / Speaker state in GPU registers (private)





// Per-sample speaker integration state

// Deferred cold-event flags (executed in main() OUTSIDE cpu_step!)

// ModR/M decoded state

fn load_hot_state() {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) { h.p_regs[i] = st.regs[i]; }
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let sv = st.sregs[i] & 0xFFFFu;
        h.p_sregs[i] = sv;
        h.p_sbase[i] = sv << 4u;
    }
    h.p_ip = st.ip;
    h.p_flags = st.flags;
    h.p_halted = st.halted;
    h.p_inhibit_irq = st.inhibit_irq;
    h.p_cycles_lo = st.cycles_lo;
    h.p_cycles_hi = st.cycles_hi;
    h.p_inst_lo = st.inst_count_lo;
    h.p_inst_hi = st.inst_count_hi;

    h.p_pic_irr = st.pic_irr;
    h.p_pic_isr = st.pic_isr;
    h.p_pic_imr = st.pic_imr;
    h.p_pic_vec_base = st.pic_vec_base;

    h.p_pit_acc = st.pit_acc;
    h.p_pit_c0 = st.pit_count[0]; h.p_pit_r0 = st.pit_reload[0];
    h.p_pit_c1 = st.pit_count[1]; h.p_pit_r1 = st.pit_reload[1];
    h.p_pit_c2 = st.pit_count[2]; h.p_pit_r2 = st.pit_reload[2];
    h.p_pit_m2 = st.pit_mode[2];  h.p_pit_o2 = st.pit_out[2];
    h.p_pit2_period = st.pit2_period;

    h.p_port61 = st.port61;
    h.p_port64_status = st.port64_status;
    h.p_kbd_head = st.kbd_head;
    h.p_kbd_tail = st.kbd_tail;
    h.p_kbd_delay = st.kbd_delay;
    h.p_uart_lsr = st.uart_lsr;
    h.p_uart_rx_head = st.uart_rx_head;
    h.p_uart_rx_tail = st.uart_rx_tail;

    h.p_spk_lp = st.spk_lp;
    h.p_spk_hp_x = st.spk_hp_x;
    h.p_spk_hp_y = st.spk_hp_y;
    h.p_spk_last_level = st.spk_last_level;

    h.p_vga_beam = st.vga_status1 % 800u;
    h.p_3da_polls = 0u;
    h.p_idle_polls = 0u;
}

fn save_hot_state() {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) { st.regs[i] = h.p_regs[i]; }
    for (var i: u32 = 0u; i < 4u; i = i + 1u) { st.sregs[i] = h.p_sregs[i]; }
    st.ip = h.p_ip;
    st.flags = h.p_flags;
    st.halted = h.p_halted;
    st.inhibit_irq = h.p_inhibit_irq;
    st.cycles_lo = h.p_cycles_lo;
    st.cycles_hi = h.p_cycles_hi;
    st.inst_count_lo = h.p_inst_lo;
    st.inst_count_hi = h.p_inst_hi;

    st.pic_irr = h.p_pic_irr;
    st.pic_isr = h.p_pic_isr;
    st.pic_imr = h.p_pic_imr;
    st.pic_vec_base = h.p_pic_vec_base;

    st.pit_acc = h.p_pit_acc;
    st.pit_count[0] = h.p_pit_c0; st.pit_reload[0] = h.p_pit_r0;
    st.pit_count[1] = h.p_pit_c1; st.pit_reload[1] = h.p_pit_r1;
    st.pit_count[2] = h.p_pit_c2; st.pit_reload[2] = h.p_pit_r2;
    st.pit_mode[2] = h.p_pit_m2;  st.pit_out[2] = h.p_pit_o2;
    st.pit2_period = h.p_pit2_period;

    st.port61 = h.p_port61;
    st.port64_status = h.p_port64_status;
    st.kbd_head = h.p_kbd_head;
    st.kbd_tail = h.p_kbd_tail;
    st.kbd_delay = h.p_kbd_delay;
    st.uart_lsr = h.p_uart_lsr;
    st.uart_rx_head = h.p_uart_rx_head;
    st.uart_rx_tail = h.p_uart_rx_tail;

    st.spk_lp = h.p_spk_lp;
    st.spk_hp_x = h.p_spk_hp_x;
    st.spk_hp_y = h.p_spk_hp_y;
    st.spk_last_level = h.p_spk_last_level;

    st.vga_status1 = h.p_vga_beam;
}

// ============================================================================
// Hardware Reset (runs on GPU, called ONLY from main()!)
// ============================================================================
fn pc_reset() {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) { st.regs[i] = 0u; }
    st.sregs[0] = 0u;
    st.sregs[1] = 0xF000u; // CS = F000
    st.sregs[2] = 0u;
    st.sregs[3] = 0u;
    st.ip = 0xFFF0u;       // Reset vector F000:FFF0
    st.flags = FLAGS_FIXED_ON;
    st.halted = 0u;
    st.inhibit_irq = 0u;
    st.cycles_lo = 0u;
    st.cycles_hi = 0u;
    st.inst_count_lo = 0u;
    st.inst_count_hi = 0u;

    // Clear low conventional RAM (640 KB) + EBDA/upper RAM (leave F0000..FFFFF BIOS ROM intact!)
    for (var i: u32 = 0u; i < 0x3C000u; i = i + 1u) {
        mem[i] = 0u;
    }
    // Clear VGA VRAM
    for (var i: u32 = 0u; i < 65536u; i = i + 1u) {
        vga_vram[i] = 0u;
    }
    // Invalidate all compiled GPU uOp code pages & SMC undo slots
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        st.page_valid[i] = 0u;
    }
    st.dbg_buf[240] = 0xFFFFFFFFu;
    st.dbg_buf[244] = 0xFFFFFFFFu;
    st.smc_addr = 0xFFFFFFFFu;
    st.display_start = 0u;
    st.display_changes = 0u;
    // Reset 2 MB LIM EMS 4.0 expanded memory controller
    for (var i: u32 = 0u; i < 4u; i = i + 1u) { st.ems_slot_page[i] = 0xFFFFFFFFu; }
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        st.ems_handle_active[i] = select(0u, 1u, i == 0u); // Handle 0 reserved for OS
        st.ems_saved_valid[i] = 0u;
    }
    for (var i: u32 = 0u; i < 128u; i = i + 1u) {
        st.ems_page_owner[i] = 0xFFu;
        st.ems_page_logical[i] = 0u;
    }
    for (var i: u32 = 0u; i < 64u; i = i + 1u) { st.ems_saved_map[i] = 0xFFFFFFFFu; }

    // PIC
    st.pic_irr = 0u;
    st.pic_isr = 0u;
    st.pic_imr = 0x00u;
    st.pic_icw_step = 0u;
    st.pic_icw4_needed = 0u;
    st.pic_vec_base = 0x08u;
    st.pic_read_isr = 0u;
    st.pic2_imr = 0xFFu;
    st.pic2_vec_base = 0x70u;
    st.pic2_icw_step = 0u;

    // PIT
    for (var c: u32 = 0u; c < 3u; c = c + 1u) {
        st.pit_reload[c] = 65536u;
        st.pit_count[c] = 65536u;
        st.pit_latch[c] = 0u;
        st.pit_latched[c] = 0u;
        st.pit_mode[c] = 3u;
        st.pit_access[c] = 3u;
        st.pit_r_hi[c] = 0u;
        st.pit_w_hi[c] = 0u;
        st.pit_out[c] = 1u;
    }
    st.pit_acc = 0u;
    st.pit2_period = 65536u;

    // PPI / 8042
    st.port60 = 0u;
    st.port61 = 0u;
    st.port64_status = 0x14u;
    st.kbd_cmd = 0u;
    st.kbd_head = 0u;
    st.kbd_tail = 0u;
    st.kbd_irq_pending = 0u;
    st.kbd_delay = 0u;

    // Speaker
    st.spk_lp = 0.0;
    st.spk_hp_x = 0.0;
    st.spk_hp_y = 0.0;
    st.spk_last_level = 0.0;

    // COM1 UART
    st.uart_rbr = 0u;
    st.uart_ier = 0u;
    st.uart_iir = 1u;
    st.uart_lcr = 0u;
    st.uart_mcr = 0u;
    st.uart_lsr = 0x60u; // THRE | TEMT
    st.uart_msr = 0x30u; // CTS | DSR
    st.uart_scr = 0u;
    st.uart_dll = 0x60u; // 1200 baud
    st.uart_dlm = 0u;
    st.uart_rx_head = 0u;
    st.uart_rx_tail = 0u;
    st.uart_prev_rts = 0u;

    // Mouse
    st.mouse_x = 320;
    st.mouse_y = 100;
    st.mouse_min_x = 0;
    st.mouse_max_x = 639;
    st.mouse_min_y = 0;
    st.mouse_max_y = 199;
    st.mouse_buttons = 0u;
    st.mouse_prev_buttons = 0u;
    st.mouse_mickey_x = 0;
    st.mouse_mickey_y = 0;
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        st.mouse_press_cnt[b] = 0u;
        st.mouse_rel_cnt[b] = 0u;
    }
    st.mouse_shown = -1;
    st.mouse_event_mask = 0u;

    // Disk controller status reset (disk geometry & boot_drive already synced into st)
    st.disk_drive = 0u;
    st.disk_status = 0u;

    // VGA defaults (Mode 03h 80x25 text ready; BIOS will also program full regs)
    st.vga_misc_out = 0x67u;
    st.vga_seq_idx = 0u;
    st.vga_sr[0] = 0x03u; st.vga_sr[1] = 0x00u; st.vga_sr[2] = 0x03u;
    st.vga_sr[3] = 0x00u; st.vga_sr[4] = 0x02u;
    st.vga_gc_idx = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) { st.vga_gc[i] = 0u; }
    st.vga_gc[5] = 0x10u;
    st.vga_gc[6] = 0x0Eu;
    st.vga_gc[8] = 0xFFu;
    st.vga_crtc_idx = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) { st.vga_cr[i] = 0u; }
    st.vga_cr[0x01] = 79u;
    st.vga_cr[0x07] = 0x1Fu;
    st.vga_cr[0x09] = 0x4Fu; // 16 scanlines/char
    st.vga_cr[0x0A] = 0x0Du;
    st.vga_cr[0x0B] = 0x0Eu;
    st.vga_cr[0x12] = 0x8Fu; // 400 lines - 1 = 0x18F
    st.vga_cr[0x13] = 40u;   // 80 chars stride
    st.vga_cr[0x17] = 0xA3u;
    st.vga_cr[0x18] = 0xFFu;
    st.vga_ac_idx = 0u;
    st.vga_ac_ff = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) { st.vga_ac[i] = i; }
    st.vga_ac[0x10] = 0x0Cu;
    st.vga_ac[0x12] = 0x0Fu;
    st.vga_ac[0x13] = 0x00u;
    st.vga_ac[0x14] = 0x00u;
    st.vga_dac_mask = 0xFFu;
    st.vga_dac_r_idx = 0u; st.vga_dac_r_sub = 0u;
    st.vga_dac_w_idx = 0u; st.vga_dac_w_sub = 0u;
    st.vga_latch = 0u;
    st.vga_cga_mode = 0x29u;
    st.vga_cga_color = 0x30u;
    // Present each 800-sample frame at retrace entry, before guest VRAM updates.
    st.vga_status1 = 750u;
    st.vga_scanline_phase = 0u;
    st.dbg_head = 0u;
}

// ============================================================================
// PIC Helpers (operate on cached p_pic_* registers)
// ============================================================================
fn pic_raise_irq(irq: u32) {
    if (irq < 8u) {
        h.p_pic_irr = h.p_pic_irr | (1u << irq);
    }
}

fn pic_lower_irq(irq: u32) {
    if (irq < 8u) {
        h.p_pic_irr = h.p_pic_irr & ~(1u << irq);
    }
}

fn pic_pending_irq() -> i32 {
    let pending = h.p_pic_irr & (~h.p_pic_imr & 0xFFu);
    if (pending == 0u) { return -1; }
    let first_pend = countTrailingZeros(pending);
    if (h.p_pic_isr != 0u && countTrailingZeros(h.p_pic_isr) <= first_pend) {
        return -1; // Higher or equal priority IRQ currently in service
    }
    return i32(first_pend);
}

// ============================================================================
// Keyboard & COM1 UART FIFO Helpers
// ============================================================================
fn kbd_push(scancode: u32) {
    let next = (h.p_kbd_head + 1u) & 63u;
    if (next != h.p_kbd_tail) {
        st.kbd_fifo[h.p_kbd_head] = scancode & 0xFFu;
        h.p_kbd_head = next;
    }
}

fn kbd_pump() {
    if (h.p_kbd_delay > 0u) {
        h.p_kbd_delay = h.p_kbd_delay - 1u;
        return;
    }
    if ((h.p_port64_status & 1u) == 0u && h.p_kbd_tail != h.p_kbd_head) {
        st.port60 = st.kbd_fifo[h.p_kbd_tail];
        h.p_kbd_tail = (h.p_kbd_tail + 1u) & 63u;
        h.p_port64_status = h.p_port64_status | 1u;
        st.kbd_irq_pending = 1u;
        pic_raise_irq(1u);
    }
}

fn uart_update_irq() {
    let rx_ready = (h.p_uart_lsr & 1u) != 0u;
    let tx_empty = (h.p_uart_lsr & 0x20u) != 0u;
    let ier = st.uart_ier;
    if (rx_ready && (ier & 1u) != 0u) {
        st.uart_iir = 0x04u;
        pic_raise_irq(4u);
    } else if (tx_empty && (ier & 2u) != 0u) {
        st.uart_iir = 0x02u;
        pic_raise_irq(4u);
    } else {
        st.uart_iir = 0x01u;
        pic_lower_irq(4u);
    }
}

fn uart_rx_push(b: u32) {
    let next = (h.p_uart_rx_head + 1u) & 63u;
    if (next != h.p_uart_rx_tail) {
        st.uart_rx_fifo[h.p_uart_rx_head] = b & 0xFFu;
        h.p_uart_rx_head = next;
    }
    if ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head) {
        st.uart_rbr = st.uart_rx_fifo[h.p_uart_rx_tail];
        h.p_uart_rx_tail = (h.p_uart_rx_tail + 1u) & 63u;
        h.p_uart_lsr = h.p_uart_lsr | 1u;
        uart_update_irq();
    }
}

fn uart_pump() {
    if ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head) {
        st.uart_rbr = st.uart_rx_fifo[h.p_uart_rx_tail];
        h.p_uart_rx_tail = (h.p_uart_rx_tail + 1u) & 63u;
        h.p_uart_lsr = h.p_uart_lsr | 1u;
        uart_update_irq();
    }
}

fn send_ms_serial_mouse_packet(dx_in: i32, dy_in: i32, buttons: u32) {
    if ((st.uart_mcr & 3u) != 3u) { return; }
    let dx = clamp(dx_in, -127, 127);
    let dy = clamp(dy_in, -127, 127);
    let udx = u32(dx) & 0xFFu;
    let udy = u32(dy) & 0xFFu;
    var b0: u32 = 0x40u;
    if ((buttons & 1u) != 0u) { b0 = b0 | 0x20u; }
    if ((buttons & 2u) != 0u) { b0 = b0 | 0x10u; }
    b0 = b0 | ((udy >> 4u) & 0x0Cu) | ((udx >> 6u) & 0x03u);
    uart_rx_push(b0);
    uart_rx_push(udx & 0x3Fu);
    uart_rx_push(udy & 0x3Fu);
}

// ============================================================================
// VGA Memory Read / Write (4-Plane Packed u32 VRAM)
// ============================================================================
fn vga_map_offset(phys: u32) -> i32 {
    let map_sel = (st.vga_gc[6] >> 2u) & 3u;
    if (map_sel == 0u) {
        return i32((phys - 0xA0000u) & 0xFFFFu);
    } else if (map_sel == 1u) {
        if (phys >= 0xB0000u) { return -1; }
        return i32(phys - 0xA0000u);
    } else if (map_sel == 2u) {
        if (phys < 0xB0000u || phys >= 0xB8000u) { return -1; }
        return i32(phys - 0xB0000u);
    } else {
        if (phys < 0xB8000u) { return -1; }
        return i32(phys - 0xB8000u);
    }
}

fn vga_mem_r8(phys: u32) -> u32 {
    let off_i = vga_map_offset(phys);
    if (off_i < 0) { return 0xFFu; }
    let off = u32(off_i);

    // Chain-4 (Mode 13h)
    let sr4 = st.vga_sr[4];
    if ((sr4 & 0x08u) != 0u) {
        let voff = off & 0xFFFCu;
        let plane = off & 3u;
        return (vga_vram[voff] >> (plane * 8u)) & 0xFFu;
    }

    // Odd/Even host addressing (Text mode & CGA graphics)
    let gc5 = st.vga_gc[5];
    if ((gc5 & 0x10u) != 0u || (sr4 & 0x04u) == 0u) {
        let voff = (off >> 1u) & 0xFFFFu;
        let plane = off & 1u;
        return (vga_vram[voff] >> (plane * 8u)) & 0xFFu;
    }

    // Planar mode (EGA/VGA 16-color, Mode X, Plane 2 font access)
    let latched = vga_vram[off & 0xFFFFu];
    st.vga_latch = latched;

    if ((gc5 & 0x08u) == 0u) {
        let rmap = st.vga_gc[4] & 3u;
        return (latched >> (rmap * 8u)) & 0xFFu;
    } else {
        let cc = st.vga_gc[2] & 0x0Fu;
        let cdc = st.vga_gc[7] & 0x0Fu;
        var res: u32 = 0xFFu;
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            if (((cdc >> p) & 1u) != 0u) {
                let pbyte = (latched >> (p * 8u)) & 0xFFu;
                let expect = select(0x00u, 0xFFu, ((cc >> p) & 1u) != 0u);
                res = res & (~(pbyte ^ expect) & 0xFFu);
            }
        }
        return res;
    }
}

fn vga_alu(d: u32, latch_b: u32, op: u32) -> u32 {
    if (op == 1u) { return d & latch_b; }
    if (op == 2u) { return d | latch_b; }
    if (op == 3u) { return d ^ latch_b; }
    return d;
}

fn vga_mem_w8(phys: u32, val_in: u32) {
    h.p_3da_polls = 0u;
    h.p_idle_polls = 0u;
    let off_i = vga_map_offset(phys);
    if (off_i < 0) { return; }
    let off = u32(off_i);
    let val = val_in & 0xFFu;
    let map_mask = st.vga_sr[2] & 0x0Fu;
    let sr4 = st.vga_sr[4];

    // Chain-4 (Mode 13h)
    if ((sr4 & 0x08u) != 0u) {
        let voff = off & 0xFFFCu;
        let plane = off & 3u;
        if (((map_mask >> plane) & 1u) != 0u) {
            let sh = plane * 8u;
            vga_vram[voff] = (vga_vram[voff] & ~(0xFFu << sh)) | (val << sh);
        }
        return;
    }

    // Odd/Even host addressing (Text mode & CGA)
    let gc5 = st.vga_gc[5];
    if ((gc5 & 0x10u) != 0u || (sr4 & 0x04u) == 0u) {
        let voff = (off >> 1u) & 0xFFFFu;
        let plane = off & 1u;
        if (((map_mask >> plane) & 1u) != 0u) {
            let sh = plane * 8u;
            vga_vram[voff] = (vga_vram[voff] & ~(0xFFu << sh)) | (val << sh);
        }
        return;
    }

    // Planar Write Modes 0, 1, 2, 3
    let voff = off & 0xFFFFu;
    let wmode = gc5 & 3u;
    let bit_mask = st.vga_gc[8] & 0xFFu;
    let gc3 = st.vga_gc[3];
    let rot = gc3 & 7u;
    let alu_op_v = (gc3 >> 3u) & 3u;
    let sr_val = st.vga_gc[0] & 0x0Fu;
    let sr_en = st.vga_gc[1] & 0x0Fu;
    let old_word = vga_vram[voff];
    let latch = st.vga_latch;
    let rval = select(((val >> rot) | (val << (8u - rot))) & 0xFFu, val, rot == 0u);

    var new_word: u32 = old_word;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
        if (((map_mask >> p) & 1u) == 0u) { continue; }
        let sh = p * 8u;
        let lbyte = (latch >> sh) & 0xFFu;
        let sr_byte = select(0x00u, 0xFFu, ((sr_val >> p) & 1u) != 0u);
        var out_b: u32 = 0u;
        if (wmode == 0u) {
            let d = select(rval, sr_byte, ((sr_en >> p) & 1u) != 0u);
            let a = vga_alu(d, lbyte, alu_op_v);
            out_b = (a & bit_mask) | (lbyte & (~bit_mask & 0xFFu));
        } else if (wmode == 1u) {
            out_b = lbyte;
        } else if (wmode == 2u) {
            let d = select(0x00u, 0xFFu, ((val >> p) & 1u) != 0u);
            let a = vga_alu(d, lbyte, alu_op_v);
            out_b = (a & bit_mask) | (lbyte & (~bit_mask & 0xFFu));
        } else {
            let eff_mask = rval & bit_mask;
            let a = vga_alu(sr_byte, lbyte, alu_op_v);
            out_b = (a & eff_mask) | (lbyte & (~eff_mask & 0xFFu));
        }
        new_word = (new_word & ~(0xFFu << sh)) | (out_b << sh);
    }
    vga_vram[voff] = new_word;
}

// ============================================================================
// System Memory Bus (20-bit 8086 physical address, fast conventional RAM path)
// ============================================================================
fn phys_r8(addr_in: u32) -> u32 {
    let addr = addr_in & 0xFFFFFu;
    if (addr < 0xA0000u || addr >= 0xC0000u) {
        return (mem[addr >> 2u] >> ((addr & 3u) * 8u)) & 0xFFu;
    }
    return vga_mem_r8(addr);
}

fn inval_code_page(addr: u32) {
    let a = addr & 0xFFFFFu;
    if (a < 0x600u) { return; }
    let pg = a >> 12u;
    let wi = pg >> 5u;
    let bi = 1u << (pg & 31u);
    if ((st.page_valid[wi] & bi) != 0u) {
        st.page_valid[wi] = st.page_valid[wi] & ~bi;
        st.dbg_buf[240] = 0xFFFFFFFFu;
        st.dbg_buf[244] = 0xFFFFFFFFu;
    }
    if ((a & 0xFFFu) < 15u && pg > 0u) {
        let p0 = pg - 1u;
        let w0 = p0 >> 5u;
        let b0 = 1u << (p0 & 31u);
        if ((st.page_valid[w0] & b0) != 0u) {
            st.page_valid[w0] = st.page_valid[w0] & ~b0;
            st.dbg_buf[240] = 0xFFFFFFFFu;
            st.dbg_buf[244] = 0xFFFFFFFFu;
        }
    }
}

fn inval_code_range(start_addr: u32, byte_len: u32) {
    if (byte_len == 0u) { return; }
    let s0 = start_addr & 0xFFFFFu;
    var pg0 = s0 >> 12u;
    if ((s0 & 0xFFFu) < 15u && pg0 > 0u) { pg0 = pg0 - 1u; }
    let pg1 = ((s0 + byte_len - 1u) & 0xFFFFFu) >> 12u;
    for (var pg = pg0; pg <= pg1; pg = pg + 1u) {
        let wi = pg >> 5u;
        let bi = 1u << (pg & 31u);
        if ((st.page_valid[wi] & bi) != 0u) {
            st.page_valid[wi] = st.page_valid[wi] & ~bi;
            st.dbg_buf[240] = 0xFFFFFFFFu;
            st.dbg_buf[244] = 0xFFFFFFFFu;
        }
    }
}

fn phys_w8(addr_in: u32, val: u32) {
    let addr = addr_in & 0xFFFFFu;
    if (addr < 0xA0000u) {
        let idx = addr >> 2u;
        let sh = (addr & 3u) * 8u;
        let oldw = mem[idx];
        let neww = (oldw & ~(0xFFu << sh)) | ((val & 0xFFu) << sh);
        if (neww != oldw) {
            mem[idx] = neww;
            inval_code_page(addr);
        }
        return;
    }
    if (addr < 0xC0000u) {
        vga_mem_w8(addr, val);
        return;
    }
    if (addr < 0xF0000u) {
        let idx = addr >> 2u;
        let sh = (addr & 3u) * 8u;
        let oldw = mem[idx];
        let neww = (oldw & ~(0xFFu << sh)) | ((val & 0xFFu) << sh);
        if (neww != oldw) {
            mem[idx] = neww;
            inval_code_page(addr);
        }
    }
}

fn mem_r8(seg_base: u32, off: u32) -> u32 {
    return phys_r8(seg_base + (off & 0xFFFFu));
}

fn mem_w8(seg_base: u32, off: u32, val: u32) {
    phys_w8(seg_base + (off & 0xFFFFu), val);
}

fn mem_r16(seg_base: u32, off: u32) -> u32 {
    let o = off & 0xFFFFu;
    let addr = (seg_base + o) & 0xFFFFFu;
    if (o < 0xFFFFu && (addr & 3u) <= 2u && (addr < 0xA0000u || addr >= 0xC0000u)) {
        return (mem[addr >> 2u] >> ((addr & 3u) * 8u)) & 0xFFFFu;
    }
    let lo = phys_r8(addr);
    let hi = phys_r8(seg_base + ((o + 1u) & 0xFFFFu));
    return lo | (hi << 8u);
}

fn mem_w16(seg_base: u32, off: u32, val: u32) {
    let o = off & 0xFFFFu;
    let addr = (seg_base + o) & 0xFFFFFu;
    if (o < 0xFFFFu && (addr & 3u) <= 2u && addr < 0xA0000u) {
        let idx = addr >> 2u;
        let sh = (addr & 3u) * 8u;
        let oldw = mem[idx];
        let neww = (oldw & ~(0xFFFFu << sh)) | ((val & 0xFFFFu) << sh);
        if (neww != oldw) {
            mem[idx] = neww;
            inval_code_page(addr);
        }
        return;
    }
    phys_w8(addr, val & 0xFFu);
    phys_w8(seg_base + ((o + 1u) & 0xFFFFu), (val >> 8u) & 0xFFu);
}

// ============================================================================
// GPU DMA Disk Controller (called ONLY from main() outside cpu_step!)
// ============================================================================
fn disk_read_byte(is_hdd: bool, byte_off: u32) -> u32 {
    let idx = (byte_off >> 2u) + select(0u, HDD_WORD_OFF, is_hdd);
    let sh = (byte_off & 3u) * 8u;
    return (disk[idx] >> sh) & 0xFFu;
}

fn disk_write_byte(is_hdd: bool, byte_off: u32, val: u32) {
    let idx = (byte_off >> 2u) + select(0u, HDD_WORD_OFF, is_hdd);
    let sh = (byte_off & 3u) * 8u;
    disk[idx] = (disk[idx] & ~(0xFFu << sh)) | ((val & 0xFFu) << sh);
}

fn disk_exec_cmd(cmd: u32) {
    let drv = st.disk_drive & 0xFFu;
    let is_hdd = (drv == 0x80u);
    let is_floppy = (drv == 0x00u);
    if (!is_hdd && !is_floppy) {
        st.disk_status = 0x01u;
        st.disk_res_a = 0u; st.disk_res_b = 0u; st.disk_res_c = 0u; st.disk_res_d = 0u;
        return;
    }

    let total_secs = select(st.floppy_sectors, st.hdd_sectors, is_hdd);

    if (cmd == 3u) {
        if (total_secs == 0u) {
            st.disk_status = 0x01u;
            st.disk_res_a = 0u; st.disk_res_b = 0u; st.disk_res_c = 0u; st.disk_res_d = 0u;
        } else {
            st.disk_status = 0u;
            st.disk_res_a = total_secs & 0xFFFFu;
            st.disk_res_b = select(st.floppy_spt, st.hdd_spt, is_hdd);
            st.disk_res_c = select(st.floppy_heads, st.hdd_heads, is_hdd);
            st.disk_res_d = select(st.floppy_cyls, st.hdd_cyls, is_hdd);
        }
        return;
    }

    if (cmd == 4u) {
        st.disk_status = 0u;
        st.disk_res_a = st.boot_drive;
        st.disk_res_b = select(0u, 1u, st.floppy_sectors > 0u);
        st.disk_res_c = select(0u, 1u, st.hdd_sectors > 0u);
        st.disk_res_d = (total_secs >> 16u) & 0xFFFFu;
        return;
    }

    let lba = st.disk_lba_lo | (st.disk_lba_hi << 16u);
    let cnt = st.disk_count & 0xFFu;
    if (total_secs == 0u || lba + cnt > total_secs) {
        st.disk_status = 0x04u;
        return;
    }

    let seg_base = (st.disk_dma_seg & 0xFFFFu) << 4u;
    let off = st.disk_dma_off & 0xFFFFu;
    let total_bytes = cnt * 512u;
    let disk_off = lba * 512u;
    let base_w = select(0u, HDD_WORD_OFF, is_hdd);

    // Fast 32-bit aligned word DMA path when destination is in conventional RAM!
    let start_phys = (seg_base + off) & 0xFFFFFu;
    let aligned_fast = (off + total_bytes <= 0x10000u) && ((start_phys & 3u) == 0u) && (start_phys + total_bytes <= 0xA0000u);

    if (cmd == 1u) {
        if (aligned_fast) {
            let wcnt = total_bytes >> 2u;
            let dst_w = start_phys >> 2u;
            let src_w = base_w + (disk_off >> 2u);
            for (var i: u32 = 0u; i < wcnt; i = i + 1u) { mem[dst_w + i] = disk[src_w + i]; }
            inval_code_range(start_phys, total_bytes);
        } else {
            for (var i: u32 = 0u; i < total_bytes; i = i + 1u) {
                let b = disk_read_byte(is_hdd, disk_off + i);
                mem_w8(seg_base, (off + i) & 0xFFFFu, b);
            }
        }
        st.disk_status = 0u;
    } else if (cmd == 2u) {
        if (aligned_fast) {
            let wcnt = total_bytes >> 2u;
            let src_w = start_phys >> 2u;
            let dst_w = base_w + (disk_off >> 2u);
            for (var i: u32 = 0u; i < wcnt; i = i + 1u) { disk[dst_w + i] = mem[src_w + i]; }
        } else {
            for (var i: u32 = 0u; i < total_bytes; i = i + 1u) {
                let b = mem_r8(seg_base, (off + i) & 0xFFFFu);
                disk_write_byte(is_hdd, disk_off + i, b);
            }
        }
        st.disk_status = 0u;
    } else {
        st.disk_status = 0x01u;
    }
}

// ============================================================================
// PC Speaker Sub-Sample Accumulator
// ============================================================================
fn spk_instant_level() -> f32 {
    if ((h.p_port61 & 2u) == 0u) { return 0.0; }
    if ((h.p_port61 & 1u) == 0u) { return 1.0; }
    return select(0.0, 1.0, h.p_pit_o2 != 0u);
}

fn spk_flush_partial() {
    if (h.g_sample_cyc > h.g_spk_last_cyc) {
        let dt = f32(min(h.g_sample_cyc, h.g_cyc_per_sample) - min(h.g_spk_last_cyc, h.g_cyc_per_sample)) / f32(max(h.g_cyc_per_sample, 1u));
        h.g_spk_accum = h.g_spk_accum + h.p_spk_last_level * dt;
        h.g_spk_last_cyc = h.g_sample_cyc;
    }
}

// Cached PIT channel getters/setters
fn pit_get_count(ch: u32) -> u32 {
    if (ch == 0u) { return h.p_pit_c0; }
    if (ch == 1u) { return h.p_pit_c1; }
    return h.p_pit_c2;
}
fn pit_set_count(ch: u32, v: u32) {
    if (ch == 0u) { h.p_pit_c0 = v; }
    else if (ch == 1u) { h.p_pit_c1 = v; }
    else { h.p_pit_c2 = v; }
}
fn pit_set_reload(ch: u32, v: u32) {
    if (ch == 0u) { h.p_pit_r0 = v; }
    else if (ch == 1u) { h.p_pit_r1 = v; }
    else { h.p_pit_r2 = v; }
}

// ============================================================================
// I/O Port Bus (8-bit and 16-bit)
// ============================================================================
fn io_in8(port: u32) -> u32 {
    // 8259A Master PIC
    if (port == 0x20u) {
        return select(h.p_pic_irr, h.p_pic_isr, st.pic_read_isr != 0u) & 0xFFu;
    }
    if (port == 0x21u) { return h.p_pic_imr & 0xFFu; }
    if (port == 0xA0u) { return 0u; }
    if (port == 0xA1u) { return st.pic2_imr & 0xFFu; }

    // 8253/8254 PIT
    if (port >= 0x40u && port <= 0x42u) {
        let ch = port - 0x40u;
        var val: u32 = pit_get_count(ch) & 0xFFFFu;
        if (st.pit_latched[ch] != 0u) {
            val = st.pit_latch[ch] & 0xFFFFu;
        }
        let acc = st.pit_access[ch];
        if (acc == 1u) {
            st.pit_latched[ch] = 0u;
            return val & 0xFFu;
        } else if (acc == 2u) {
            st.pit_latched[ch] = 0u;
            return (val >> 8u) & 0xFFu;
        } else {
            if (st.pit_r_hi[ch] == 0u) {
                st.pit_r_hi[ch] = 1u;
                return val & 0xFFu;
            } else {
                st.pit_r_hi[ch] = 0u;
                st.pit_latched[ch] = 0u;
                return (val >> 8u) & 0xFFu;
            }
        }
    }

    // 8255 PPI / 8042 Keyboard
    if (port == 0x60u) {
        let v = st.port60 & 0xFFu;
        h.p_port64_status = h.p_port64_status & ~1u;
        st.kbd_irq_pending = 0u;
        pic_lower_irq(1u);
        h.p_kbd_delay = 2u;
        h.p_io_sync = 1u;
        return v;
    }
    if (port == 0x61u) {
        let refresh = (h.p_cycles_lo >> 7u) & 1u;
        let t2out = h.p_pit_o2 & 1u;
        return (h.p_port61 & 0x0Fu) | (refresh << 4u) | (t2out << 5u);
    }
    if (port == 0x62u) {
        let t2out = h.p_pit_o2 & 1u;
        return (t2out << 5u) | 0x0Cu;
    }
    if (port == 0x64u) {
        return h.p_port64_status & 0xFFu;
    }

    // CMOS / RTC
    if (port == 0x71u) {
        let idx = st.cmos_idx & 0x7Fu;
        if (idx == 0x00u) { return st.rtc_hms & 0xFFu; }
        if (idx == 0x02u) { return (st.rtc_hms >> 8u) & 0xFFu; }
        if (idx == 0x04u) { return (st.rtc_hms >> 16u) & 0xFFu; }
        if (idx == 0x06u) { return st.rtc_dow & 0xFFu; }
        if (idx == 0x07u) { return st.rtc_ymd & 0xFFu; }
        if (idx == 0x08u) { return (st.rtc_ymd >> 8u) & 0xFFu; }
        if (idx == 0x09u) { return (st.rtc_ymd >> 16u) & 0xFFu; }
        if (idx == 0x32u) { return (st.rtc_ymd >> 24u) & 0xFFu; }
        if (idx == 0x0Au) { return 0x26u; }
        if (idx == 0x0Bu) { return 0x02u; }
        if (idx == 0x0Du) { return 0x80u; }
        if (idx == 0x10u) { return 0x40u; }
        if (idx == 0x14u) { return 0x01u; }
        if (idx == 0x15u) { return 0x80u; }
        if (idx == 0x16u) { return 0x02u; }
        return 0u;
    }

    // Joystick gameport (0xFF = no joystick connected)
    if (port == 0x201u) { return 0xFFu; }

    // VGA Registers
    if (port >= 0x3B4u && port <= 0x3DAu) {
        if (port == 0x3DAu || port == 0x3BAu) {
            st.vga_ac_ff = 0u;
            let in_vblank = select(0u, 8u, h.p_vga_beam >= 750u);
            let hphase = (st.vga_scanline_phase + 1u) & 0x3FFu;
            st.vga_scanline_phase = hphase;
            let in_hblank = select(0u, 1u, (hphase & 15u) >= 8u || in_vblank != 0u);
            h.p_3da_polls = h.p_3da_polls + 1u;
            if (h.p_3da_polls >= 32u) {
                h.p_io_sync = 2u;
            }
            return in_vblank | in_hblank;
        }
        if (port == 0x3C0u) { return st.vga_ac_idx & 0x3Fu; }
        if (port == 0x3C1u) { return st.vga_ac[st.vga_ac_idx & 0x1Fu] & 0xFFu; }
        if (port == 0x3C2u) { return 0x10u; }
        if (port == 0x3C4u) { return st.vga_seq_idx & 7u; }
        if (port == 0x3C5u) { return st.vga_sr[st.vga_seq_idx & 7u] & 0xFFu; }
        if (port == 0x3C6u) { return st.vga_dac_mask & 0xFFu; }
        if (port == 0x3C7u) { return st.vga_dac_state & 3u; }
        if (port == 0x3C8u) { return st.vga_dac_w_idx & 0xFFu; }
        if (port == 0x3C9u) {
            let c = st.vga_dac[st.vga_dac_r_idx & 0xFFu];
            var v: u32 = 0u;
            if (st.vga_dac_r_sub == 0u) { v = (c >> 16u) & 0x3Fu; st.vga_dac_r_sub = 1u; }
            else if (st.vga_dac_r_sub == 1u) { v = (c >> 8u) & 0x3Fu; st.vga_dac_r_sub = 2u; }
            else { v = c & 0x3Fu; st.vga_dac_r_sub = 0u; st.vga_dac_r_idx = (st.vga_dac_r_idx + 1u) & 0xFFu; }
            return v;
        }
        if (port == 0x3CCu) { return st.vga_misc_out & 0xFFu; }
        if (port == 0x3CEu) { return st.vga_gc_idx & 0x0Fu; }
        if (port == 0x3CFu) { return st.vga_gc[st.vga_gc_idx & 0x0Fu] & 0xFFu; }
        if (port == 0x3D4u || port == 0x3B4u) { return st.vga_crtc_idx & 0x1Fu; }
        if (port == 0x3D5u || port == 0x3B5u) { return st.vga_cr[st.vga_crtc_idx & 0x1Fu] & 0xFFu; }
        if (port == 0x3D8u) { return st.vga_cga_mode & 0xFFu; }
        if (port == 0x3D9u) { return st.vga_cga_color & 0xFFu; }
    }

    // COM1 8250 UART (0x3F8..0x3FF)
    if (port >= 0x3F8u && port <= 0x3FFu) {
        let reg = port - 0x3F8u;
        if (reg == 0u) {
            if ((st.uart_lcr & 0x80u) != 0u) { return st.uart_dll & 0xFFu; }
            let b = st.uart_rbr & 0xFFu;
            h.p_uart_lsr = h.p_uart_lsr & ~1u;
            uart_pump();
            uart_update_irq();
            return b;
        }
        if (reg == 1u) {
            if ((st.uart_lcr & 0x80u) != 0u) { return st.uart_dlm & 0xFFu; }
            return st.uart_ier & 0x0Fu;
        }
        if (reg == 2u) {
            let v = st.uart_iir & 0x0Fu;
            if (v == 0x02u) { st.uart_iir = 1u; pic_lower_irq(4u); }
            return v;
        }
        if (reg == 3u) { return st.uart_lcr & 0xFFu; }
        if (reg == 4u) { return st.uart_mcr & 0xFFu; }
        if (reg == 5u) { return h.p_uart_lsr & 0xFFu; }
        if (reg == 6u) { return st.uart_msr & 0xFFu; }
        if (reg == 7u) { return st.uart_scr & 0xFFu; }
    }

    if (port == 0x507u) { return st.disk_status & 0xFFu; }
    return 0xFFu;
}

fn io_in16(port: u32) -> u32 {
    if (port >= 0x500u && port <= 0x538u) {
        if (port == 0x501u) { return st.disk_res_a & 0xFFFFu; }
        if (port == 0x502u) { return st.disk_res_b & 0xFFFFu; }
        if (port == 0x503u) { return st.disk_res_c & 0xFFFFu; }
        if (port == 0x504u) { return st.disk_res_d & 0xFFFFu; }
        if (port == 0x506u) { return st.disk_status & 0xFFFFu; }
        if (port == 0x510u) { return u32(st.mouse_x) & 0xFFFFu; }
        if (port == 0x512u) { return u32(st.mouse_y) & 0xFFFFu; }
        if (port == 0x514u) { return st.mouse_buttons & 0xFFFFu; }
        if (port == 0x516u) { let mx = u32(st.mouse_mickey_x) & 0xFFFFu; st.mouse_mickey_x = 0; return mx; }
        if (port == 0x518u) { let my = u32(st.mouse_mickey_y) & 0xFFFFu; st.mouse_mickey_y = 0; return my; }
        let b = min(st.mouse_event_mask, 2u);
        if (port == 0x51Au) { let c = st.mouse_press_cnt[b]; st.mouse_press_cnt[b] = 0u; return c & 0xFFFFu; }
        if (port == 0x51Cu) { return u32(st.mouse_press_x[b]) & 0xFFFFu; }
        if (port == 0x51Eu) { return u32(st.mouse_press_y[b]) & 0xFFFFu; }
        if (port == 0x520u) { let c = st.mouse_rel_cnt[b]; st.mouse_rel_cnt[b] = 0u; return c & 0xFFFFu; }
        if (port == 0x522u) { return u32(st.mouse_rel_x[b]) & 0xFFFFu; }
        if (port == 0x524u) { return u32(st.mouse_rel_y[b]) & 0xFFFFu; }
        if (port == 0x530u) { return st.ems_res_ax & 0xFFFFu; }
        if (port == 0x532u) { return st.ems_res_bx & 0xFFFFu; }
        if (port == 0x534u) { return st.ems_res_cx & 0xFFFFu; }
        if (port == 0x536u) { return st.ems_res_dx & 0xFFFFu; }
    }
    let lo = io_in8(port);
    let hi = io_in8((port + 1u) & 0xFFFFu);
    return lo | (hi << 8u);
}

fn io_out8(port: u32, val_in: u32) {
    h.p_3da_polls = 0u;
    h.p_idle_polls = 0u;
    let val = val_in & 0xFFu;

    // 8259A Master PIC
    if (port == 0x20u) {
        if ((val & 0x10u) != 0u) {
            st.pic_icw_step = 1u;
            st.pic_icw4_needed = val & 1u;
            h.p_pic_isr = 0u;
            h.p_pic_imr = 0u;
        } else if ((val & 0x08u) != 0u) {
            if ((val & 0x02u) != 0u) { st.pic_read_isr = val & 1u; }
        } else {
            let cmd = (val >> 5u) & 7u;
            if (cmd == 1u) {
                if (h.p_pic_isr != 0u) {
                    h.p_pic_isr = h.p_pic_isr & ~(1u << countTrailingZeros(h.p_pic_isr));
                }
            } else if (cmd == 3u) {
                h.p_pic_isr = h.p_pic_isr & ~(1u << (val & 7u));
            }
        }
        return;
    }
    if (port == 0x21u) {
        if (st.pic_icw_step == 1u) {
            h.p_pic_vec_base = val & 0xF8u;
            st.pic_icw_step = 2u;
        } else if (st.pic_icw_step == 2u) {
            st.pic_icw_step = select(0u, 3u, st.pic_icw4_needed != 0u);
        } else if (st.pic_icw_step == 3u) {
            st.pic_icw_step = 0u;
        } else {
            h.p_pic_imr = val;
        }
        return;
    }
    if (port == 0xA0u) {
        if ((val & 0x10u) != 0u) { st.pic2_icw_step = 1u; }
        return;
    }
    if (port == 0xA1u) {
        if (st.pic2_icw_step == 1u) { st.pic2_vec_base = val & 0xF8u; st.pic2_icw_step = 2u; }
        else if (st.pic2_icw_step == 2u) { st.pic2_icw_step = 3u; }
        else if (st.pic2_icw_step == 3u) { st.pic2_icw_step = 0u; }
        else { st.pic2_imr = val; }
        return;
    }

    // 8253/8254 PIT
    if (port == 0x43u) {
        let ch = (val >> 6u) & 3u;
        if (ch < 3u) {
            let acc = (val >> 4u) & 3u;
            if (acc == 0u) {
                if (st.pit_latched[ch] == 0u) {
                    st.pit_latch[ch] = pit_get_count(ch) & 0xFFFFu;
                    st.pit_latched[ch] = 1u;
                }
            } else {
                st.pit_access[ch] = acc;
                let bits = (val >> 1u) & 7u;
                let mode = select(bits, bits - 4u, bits >= 6u);
                st.pit_mode[ch] = mode;
                st.pit_r_hi[ch] = 0u;
                st.pit_w_hi[ch] = 0u;
                if (ch == 2u) {
                    spk_flush_partial();
                    h.p_pit_m2 = mode;
                    h.p_pit2_period = 0u;
                    h.p_pit_o2 = select(1u, 0u, mode == 0u);
                    h.p_spk_last_level = spk_instant_level();
                    h.p_io_sync = 1u;
                }
            }
        }
        return;
    }
    if (port >= 0x40u && port <= 0x42u) {
        let ch = port - 0x40u;
        let acc = st.pit_access[ch];
        var cur_r = 0u;
        var done: bool = false;
        if (acc == 1u) {
            cur_r = val;
            done = true;
        } else if (acc == 2u) {
            cur_r = val << 8u;
            done = true;
        } else {
            let wh = st.pit_w_hi[ch];
            if ((wh & 1u) == 0u) {
                st.pit_w_hi[ch] = 1u | (val << 8u);
            } else {
                let lo = (wh >> 8u) & 0xFFu;
                cur_r = lo | (val << 8u);
                st.pit_w_hi[ch] = 0u;
                done = true;
            }
        }
        if (done) {
            var r = cur_r & 0xFFFFu;
            if (r == 0u) { r = 65536u; }
            pit_set_reload(ch, r);
            // In periodic modes a divisor-only write takes effect on reload.
            if (ch != 2u || h.p_pit2_period == 0u || h.p_pit_m2 == 0u || (h.p_port61 & 1u) == 0u) {
                pit_set_count(ch, r);
                if (ch == 2u) { h.p_pit2_period = r; }
            }
            if (ch == 0u || ch == 2u) { h.p_io_sync = 1u; }
            if (ch == 2u) {
                spk_flush_partial();
                if (h.p_pit_m2 == 0u) { h.p_pit_o2 = 0u; }
                h.p_spk_last_level = spk_instant_level();
            }
        }
        return;
    }

    // 8255 PPI / PC Speaker / Keyboard Ack
    if (port == 0x61u) {
        spk_flush_partial();
        let old_gate = h.p_port61 & 1u;
        let new_gate = val & 1u;
        if (h.p_pit_m2 != 0u && new_gate == 0u) { h.p_pit_o2 = 1u; }
        if (old_gate == 0u && new_gate != 0u && h.p_pit_m2 != 0u && h.p_pit2_period != 0u) {
            h.p_pit_c2 = h.p_pit_r2;
            h.p_pit2_period = h.p_pit_r2;
        }
        h.p_port61 = val;
        if ((val & 0x80u) != 0u) {
            h.p_port64_status = h.p_port64_status & ~1u;
            st.kbd_irq_pending = 0u;
            pic_lower_irq(1u);
        }
        h.p_spk_last_level = spk_instant_level();
        h.p_io_sync = 1u;
        return;
    }
    if (port == 0x64u) {
        st.kbd_cmd = val;
        if (val == 0xAAu) {
            kbd_push(0x55u);
            h.p_io_sync = 1u;
        } else if (val == 0xFEu) {
            // Defer reset to main() so pc_reset() is NEVER inlined into cpu_step()!
            h.p_reset_req = 1u;
            h.p_io_sync = 1u;
        }
        return;
    }

    if (port == 0x70u) { st.cmos_idx = val & 0x7Fu; return; }

    if (port == 0xE9u) {
        let idx = st.dbg_head & 255u;
        st.dbg_buf[idx] = val;
        st.dbg_head = st.dbg_head + 1u;
        st.vga_port_debug = val;
        return;
    }

    // VGA Registers
    if (port >= 0x3B4u && port <= 0x3D9u) {
        if (port == 0x3C0u) {
            if (st.vga_ac_ff == 0u) {
                st.vga_ac_idx = val & 0x3Fu;
                st.vga_ac_ff = 1u;
            } else {
                st.vga_ac[st.vga_ac_idx & 0x1Fu] = val;
                st.vga_ac_ff = 0u;
            }
            return;
        }
        if (port == 0x3C2u) { st.vga_misc_out = val; return; }
        if (port == 0x3C4u) { st.vga_seq_idx = val & 7u; return; }
        if (port == 0x3C5u) { st.vga_sr[st.vga_seq_idx & 7u] = val; return; }
        if (port == 0x3C6u) { st.vga_dac_mask = val; return; }
        if (port == 0x3C7u) { st.vga_dac_r_idx = val; st.vga_dac_r_sub = 0u; st.vga_dac_state = 3u; return; }
        if (port == 0x3C8u) { st.vga_dac_w_idx = val; st.vga_dac_w_sub = 0u; st.vga_dac_state = 0u; return; }
        if (port == 0x3C9u) {
            let idx = st.vga_dac_w_idx & 0xFFu;
            var c = st.vga_dac[idx];
            let v6 = val & 0x3Fu;
            if (st.vga_dac_w_sub == 0u) {
                c = (c & 0x00FFFFu) | (v6 << 16u);
                st.vga_dac_w_sub = 1u;
            } else if (st.vga_dac_w_sub == 1u) {
                c = (c & 0xFF00FFu) | (v6 << 8u);
                st.vga_dac_w_sub = 2u;
            } else {
                c = (c & 0xFFFF00u) | v6;
                st.vga_dac_w_sub = 0u;
                st.vga_dac_w_idx = (idx + 1u) & 0xFFu;
            }
            st.vga_dac[idx] = c;
            return;
        }
        if (port == 0x3CEu) { st.vga_gc_idx = val & 0x0Fu; return; }
        if (port == 0x3CFu) { st.vga_gc[st.vga_gc_idx & 0x0Fu] = val; return; }
        if (port == 0x3D4u || port == 0x3B4u) { st.vga_crtc_idx = val & 0x1Fu; return; }
        if (port == 0x3D5u || port == 0x3B5u) { st.vga_cr[st.vga_crtc_idx & 0x1Fu] = val; return; }
        if (port == 0x3D8u) {
            st.vga_cga_mode = val;
            if ((val & 0x20u) != 0u) { st.vga_ac[0x10] = st.vga_ac[0x10] | 0x08u; }
            else { st.vga_ac[0x10] = st.vga_ac[0x10] & ~0x08u; }
            return;
        }
        if (port == 0x3D9u) { st.vga_cga_color = val; return; }
    }

    // COM1 8250 UART (0x3F8..0x3FF)
    if (port >= 0x3F8u && port <= 0x3FFu) {
        let reg = port - 0x3F8u;
        if (reg == 0u) {
            if ((st.uart_lcr & 0x80u) != 0u) { st.uart_dll = val; }
            else {
                h.p_uart_lsr = h.p_uart_lsr | 0x60u;
                uart_update_irq();
            }
        } else if (reg == 1u) {
            if ((st.uart_lcr & 0x80u) != 0u) { st.uart_dlm = val; }
            else {
                st.uart_ier = val & 0x0Fu;
                uart_update_irq();
            }
        } else if (reg == 3u) {
            st.uart_lcr = val;
        } else if (reg == 4u) {
            let old_rts = st.uart_prev_rts;
            let new_rts = (val >> 1u) & 1u;
            let dtr = val & 1u;
            st.uart_mcr = val;
            st.uart_prev_rts = new_rts;
            if (old_rts == 0u && new_rts == 1u && dtr == 1u) {
                h.p_uart_rx_head = 0u;
                h.p_uart_rx_tail = 0u;
                h.p_uart_lsr = h.p_uart_lsr & ~1u;
                uart_rx_push(0x4Du);
                h.p_io_sync = 1u;
            }
        } else if (reg == 7u) {
            st.uart_scr = val;
        }
        return;
    }

    // GPU DMA Disk Controller trigger — deferred to main() outside cpu_step()!
    if (port == 0x507u) {
        h.p_disk_cmd_req = val | 0x100u;
        h.p_io_sync = 1u;
        return;
    }
}

// Single-slot maps can pause cold_step at the OUT instruction. Other
// callers need the frame immediately, including ordered multi-slot maps.
var<private> defer_ems: bool;
var<workgroup> remap: vec3u;

fn copy_ems_frame(bank: vec3u, lane: u32, stride: u32) {
    for (var i = lane; i < 4096u; i += stride) {
        if bank.y < 128u { mem[0x40000u + bank.y * 4096u + i] = mem[bank.x + i]; }
        if bank.z < 128u { mem[bank.x + i] = mem[0x40000u + bank.z * 4096u + i]; }
    }
}

fn ems_map_slot(slot: u32, new_page: u32) {
    let old_page = st.ems_slot_page[slot];
    if (old_page == new_page) { return; }
    let bank = vec3u(0x34000u + slot * 4096u, old_page, new_page);
    if defer_ems && (st.ems_arg_ax & 0xff00u) == 0x4400u {
        remap = bank;
    } else {
        copy_ems_frame(bank, 0u, 1u);
    }
    st.ems_slot_page[slot] = new_page;
    st.page_valid[6] = st.page_valid[6] & 0x0000FFFFu;
}

fn ems_find_page(handle: u32, logical: u32) -> u32 {
    for (var p: u32 = 0u; p < 128u; p = p + 1u) {
        if (st.ems_page_owner[p] == handle && st.ems_page_logical[p] == logical) {
            return p;
        }
    }
    return 0xFFFFFFFFu;
}

fn ems_exec_cmd() {
    let ax = st.ems_arg_ax & 0xFFFFu;
    let bx = st.ems_arg_bx & 0xFFFFu;
    let cx = st.ems_arg_cx & 0xFFFFu;
    let dx = st.ems_arg_dx & 0xFFFFu;
    let fn_code = (ax >> 8u) & 0xFFu;
    let al = ax & 0xFFu;

    st.ems_res_ax = al;
    st.ems_res_bx = bx;
    st.ems_res_cx = cx;
    st.ems_res_dx = dx;

    switch (fn_code) {
        case 0x40u: { // Get Manager Status
            st.ems_res_ax = al; // AH = 0x00 (OK)
        }
        case 0x41u: { // Get Page Frame Segment
            st.ems_res_ax = al;
            st.ems_res_bx = 0xD000u;
        }
        case 0x42u: { // Get Unallocated Page Count
            var free_cnt: u32 = 0u;
            for (var p: u32 = 0u; p < 128u; p = p + 1u) {
                if (st.ems_page_owner[p] == 0xFFu) { free_cnt = free_cnt + 1u; }
            }
            st.ems_res_ax = al;
            st.ems_res_bx = free_cnt;
            st.ems_res_dx = 128u;
        }
        case 0x43u: { // Allocate Pages (BX = count -> DX = handle)
            if (bx == 0u) { st.ems_res_ax = 0x8900u | al; return; }
            var free_cnt: u32 = 0u;
            for (var p: u32 = 0u; p < 128u; p = p + 1u) {
                if (st.ems_page_owner[p] == 0xFFu) { free_cnt = free_cnt + 1u; }
            }
            if (bx > 128u) { st.ems_res_ax = 0x8700u | al; return; }
            if (bx > free_cnt) { st.ems_res_ax = 0x8800u | al; return; }
            var hnd: u32 = 0xFFu;
            for (var hi: u32 = 1u; hi < 16u; hi = hi + 1u) {
                if (st.ems_handle_active[hi] == 0u) { hnd = hi; break; }
            }
            if (hnd == 0xFFu) { st.ems_res_ax = 0x8500u | al; return; }
            st.ems_handle_active[hnd] = 1u;
            st.ems_saved_valid[hnd] = 0u;
            var assigned: u32 = 0u;
            for (var p: u32 = 0u; p < 128u && assigned < bx; p = p + 1u) {
                if (st.ems_page_owner[p] == 0xFFu) {
                    st.ems_page_owner[p] = hnd;
                    st.ems_page_logical[p] = assigned;
                    let base_w = 0x40000u + p * 4096u;
                    for (var i: u32 = 0u; i < 4096u; i = i + 1u) { mem[base_w + i] = 0u; }
                    assigned = assigned + 1u;
                }
            }
            st.ems_res_ax = al;
            st.ems_res_dx = hnd;
        }
        case 0x44u: { // Map/Unmap Handle Page (AL=phys 0..3, BX=logical/FFFF, DX=handle)
            if (al >= 4u) { st.ems_res_ax = 0x8B00u | al; return; }
            if (dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            if (bx == 0xFFFFu) {
                ems_map_slot(al, 0xFFFFFFFFu);
                st.ems_res_ax = al;
                return;
            }
            let p = ems_find_page(dx, bx);
            if (p == 0xFFFFFFFFu) { st.ems_res_ax = 0x8A00u | al; return; }
            ems_map_slot(al, p);
            st.ems_res_ax = al;
        }
        case 0x45u: { // Deallocate Pages (DX = handle)
            if (dx == 0u || dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            for (var sl: u32 = 0u; sl < 4u; sl = sl + 1u) {
                let sp = st.ems_slot_page[sl];
                if (sp < 128u && st.ems_page_owner[sp] == dx) {
                    st.ems_slot_page[sl] = 0xFFFFFFFFu;
                }
            }
            for (var p: u32 = 0u; p < 128u; p = p + 1u) {
                if (st.ems_page_owner[p] == dx) {
                    st.ems_page_owner[p] = 0xFFu;
                    st.ems_page_logical[p] = 0u;
                }
            }
            st.ems_handle_active[dx] = 0u;
            st.ems_saved_valid[dx] = 0u;
            st.ems_res_ax = al;
        }
        case 0x46u: { // Get EMM Version (4.0)
            st.ems_res_ax = 0x0040u;
        }
        case 0x47u: { // Save Page Map (DX = handle)
            if (dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            for (var sl: u32 = 0u; sl < 4u; sl = sl + 1u) {
                st.ems_saved_map[dx * 4u + sl] = st.ems_slot_page[sl];
            }
            st.ems_saved_valid[dx] = 1u;
            st.ems_res_ax = al;
        }
        case 0x48u: { // Restore Page Map (DX = handle)
            if (dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            if (st.ems_saved_valid[dx] == 0u) { st.ems_res_ax = 0x8E00u | al; return; }
            for (var sl: u32 = 0u; sl < 4u; sl = sl + 1u) {
                ems_map_slot(sl, st.ems_saved_map[dx * 4u + sl]);
            }
            st.ems_saved_valid[dx] = 0u;
            st.ems_res_ax = al;
        }
        case 0x4Bu: { // Get Handle Count
            var cnt: u32 = 0u;
            for (var hi: u32 = 0u; hi < 16u; hi = hi + 1u) {
                if (st.ems_handle_active[hi] != 0u) { cnt = cnt + 1u; }
            }
            st.ems_res_ax = al;
            st.ems_res_bx = cnt;
        }
        case 0x4Cu: { // Get Handle Pages (DX = handle)
            if (dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            var cnt: u32 = 0u;
            for (var p: u32 = 0u; p < 128u; p = p + 1u) {
                if (st.ems_page_owner[p] == dx) { cnt = cnt + 1u; }
            }
            st.ems_res_ax = al;
            st.ems_res_bx = cnt;
        }
        case 0x4Du: { // Get All Handle Pages (ES:DI = buffer -> BX = handle count)
            let es_base = h.p_sbase[0];
            var di = h.p_regs[7];
            var hcnt: u32 = 0u;
            for (var hi: u32 = 0u; hi < 16u; hi = hi + 1u) {
                if (st.ems_handle_active[hi] != 0u) {
                    var pcnt: u32 = 0u;
                    for (var p: u32 = 0u; p < 128u; p = p + 1u) {
                        if (st.ems_page_owner[p] == hi) { pcnt = pcnt + 1u; }
                    }
                    mem_w16(es_base, di, hi);
                    mem_w16(es_base, (di + 2u) & 0xFFFFu, pcnt);
                    di = (di + 4u) & 0xFFFFu;
                    hcnt = hcnt + 1u;
                }
            }
            st.ems_res_ax = al;
            st.ems_res_bx = hcnt;
        }
        case 0x50u: { // Map/Unmap Multiple Handle Pages (AL=0: logical/phys pairs at DS:SI)
            if (dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            if (al > 1u) { st.ems_res_ax = 0x8F00u | al; return; }
            let ds_base = h.p_sbase[3];
            var si = h.p_regs[6];
            for (var k: u32 = 0u; k < cx; k = k + 1u) {
                let log_p = mem_r16(ds_base, si);
                let phys_v = mem_r16(ds_base, (si + 2u) & 0xFFFFu);
                si = (si + 4u) & 0xFFFFu;
                var slot = phys_v;
                if (al == 1u) {
                    if (phys_v < 0xD000u || phys_v >= 0xE000u || ((phys_v - 0xD000u) & 0x3FFu) != 0u) {
                        st.ems_res_ax = 0x8B00u | al; return;
                    }
                    slot = (phys_v - 0xD000u) >> 10u;
                }
                if (slot >= 4u) { st.ems_res_ax = 0x8B00u | al; return; }
                if (log_p == 0xFFFFu) {
                    ems_map_slot(slot, 0xFFFFFFFFu);
                } else {
                    let p = ems_find_page(dx, log_p);
                    if (p == 0xFFFFFFFFu) { st.ems_res_ax = 0x8A00u | al; return; }
                    ems_map_slot(slot, p);
                }
            }
            st.ems_res_ax = al;
        }
        case 0x53u: { // Get/Set Handle Name
            if (dx >= 16u || st.ems_handle_active[dx] == 0u) { st.ems_res_ax = 0x8300u | al; return; }
            if (al == 0u) {
                let es_base = h.p_sbase[0];
                let di = h.p_regs[7];
                for (var k: u32 = 0u; k < 8u; k = k + 1u) { mem_w8(es_base, (di + k) & 0xFFFFu, 0u); }
                st.ems_res_ax = al;
            } else if (al == 1u) {
                st.ems_res_ax = al;
            } else {
                st.ems_res_ax = 0x8F00u | al;
            }
        }
        case 0x54u: { // Get Handle Directory / Total Handles
            if (al == 2u) {
                st.ems_res_ax = al;
                st.ems_res_bx = 16u;
            } else if (al == 0u) {
                let es_base = h.p_sbase[0];
                var di = h.p_regs[7];
                var hcnt: u32 = 0u;
                for (var hi: u32 = 0u; hi < 16u; hi = hi + 1u) {
                    if (st.ems_handle_active[hi] != 0u) {
                        mem_w16(es_base, di, hi);
                        for (var k: u32 = 2u; k < 10u; k = k + 1u) { mem_w8(es_base, (di + k) & 0xFFFFu, 0u); }
                        di = (di + 10u) & 0xFFFFu;
                        hcnt = hcnt + 1u;
                    }
                }
                st.ems_res_ax = hcnt & 0xFFu;
            } else {
                st.ems_res_ax = 0x8F00u | al;
            }
        }
        case 0x58u: { // Get Mappable Physical Address Array
            if (al == 0u) {
                let es_base = h.p_sbase[0];
                let di = h.p_regs[7];
                for (var sl: u32 = 0u; sl < 4u; sl = sl + 1u) {
                    mem_w16(es_base, (di + sl * 4u) & 0xFFFFu, 0xD000u + sl * 0x0400u);
                    mem_w16(es_base, (di + sl * 4u + 2u) & 0xFFFFu, sl);
                }
                st.ems_res_ax = al;
                st.ems_res_cx = 4u;
            } else if (al == 1u) {
                st.ems_res_ax = al;
                st.ems_res_cx = 4u;
            } else {
                st.ems_res_ax = 0x8F00u | al;
            }
        }
        default: {
            st.ems_res_ax = 0x8400u | al;
        }
    }
}

fn io_out16(port: u32, val_in: u32) {
    let val = val_in & 0xFFFFu;
    if (port >= 0x500u && port <= 0x538u) {
        if (port == 0x500u) { st.disk_drive = val; return; }
        if (port == 0x501u) { st.disk_lba_lo = val; return; }
        if (port == 0x502u) { st.disk_lba_hi = val; return; }
        if (port == 0x503u) { st.disk_count = val; return; }
        if (port == 0x504u) { st.disk_dma_seg = val; return; }
        if (port == 0x505u) { st.disk_dma_off = val; return; }
        if (port == 0x510u) { st.mouse_x = i32(val); return; }
        if (port == 0x512u) { st.mouse_y = i32(val); return; }
        if (port == 0x514u) { st.mouse_min_x = i32(val); st.mouse_x = clamp(st.mouse_x, st.mouse_min_x, max(st.mouse_min_x, st.mouse_max_x)); return; }
        if (port == 0x516u) { st.mouse_max_x = i32(val); st.mouse_x = clamp(st.mouse_x, st.mouse_min_x, max(st.mouse_min_x, st.mouse_max_x)); return; }
        if (port == 0x518u) { st.mouse_min_y = i32(val); st.mouse_y = clamp(st.mouse_y, st.mouse_min_y, max(st.mouse_min_y, st.mouse_max_y)); return; }
        if (port == 0x51Au) { st.mouse_max_y = i32(val); st.mouse_y = clamp(st.mouse_y, st.mouse_min_y, max(st.mouse_min_y, st.mouse_max_y)); return; }
        if (port == 0x51Cu) { st.mouse_event_mask = val; return; }
        if (port == 0x520u) { st.mouse_shown = sext16_i32(val); return; }
        if (port == 0x51Eu) {
            st.mouse_x = 320; st.mouse_y = 100;
            st.mouse_min_x = 0; st.mouse_max_x = 639;
            st.mouse_min_y = 0; st.mouse_max_y = 199;
            st.mouse_mickey_x = 0; st.mouse_mickey_y = 0;
            st.mouse_shown = -1;
            for (var b: u32 = 0u; b < 3u; b = b + 1u) {
                st.mouse_press_cnt[b] = 0u;
                st.mouse_rel_cnt[b] = 0u;
            }
            return;
        }
        if (port == 0x530u) { st.ems_arg_ax = val; return; }
        if (port == 0x532u) { st.ems_arg_bx = val; return; }
        if (port == 0x534u) { st.ems_arg_cx = val; return; }
        if (port == 0x536u) { st.ems_arg_dx = val; return; }
        if (port == 0x538u) { ems_exec_cmd(); return; }
    }
    io_out8(port, val & 0xFFu);
    io_out8((port + 1u) & 0xFFFFu, (val >> 8u) & 0xFFu);
}

// ============================================================================
// CPU Register, Stack, Fetch, Flags, and ModR/M Helpers
// ============================================================================
fn set_sreg(idx: u32, val: u32) {
    let v = val & 0xFFFFu;
    h.p_sregs[idx] = v;
    h.p_sbase[idx] = v << 4u;
}

fn get_r8(idx: u32) -> u32 {
    let r = h.p_regs[idx & 3u];
    return select(r & 0xFFu, (r >> 8u) & 0xFFu, idx >= 4u);
}

fn set_r8(idx: u32, val: u32) {
    let v = val & 0xFFu;
    let ridx = idx & 3u;
    let cur = h.p_regs[ridx];
    h.p_regs[ridx] = select((cur & 0xFF00u) | v, (cur & 0x00FFu) | (v << 8u), idx >= 4u);
}

fn get_r16(idx: u32) -> u32 {
    return h.p_regs[idx & 7u];
}

fn set_r16(idx: u32, val: u32) {
    h.p_regs[idx & 7u] = val & 0xFFFFu;
}

// Ultra-fast direct instruction fetch (code never executes from VGA VRAM!)
fn fetch8() -> u32 {
    let addr = (h.p_sbase[1] + h.p_ip) & 0xFFFFFu;
    h.p_ip = (h.p_ip + 1u) & 0xFFFFu;
    return (mem[addr >> 2u] >> ((addr & 3u) * 8u)) & 0xFFu;
}

fn fetch16() -> u32 {
    let addr = (h.p_sbase[1] + h.p_ip) & 0xFFFFFu;
    if (h.p_ip < 0xFFFFu && (addr & 3u) <= 2u) {
        h.p_ip = h.p_ip + 2u;
        return (mem[addr >> 2u] >> ((addr & 3u) * 8u)) & 0xFFFFu;
    }
    let lo = fetch8();
    let hi = fetch8();
    return lo | (hi << 8u);
}

fn sext8(b: u32) -> u32 {
    let v = b & 0xFFu;
    return select(v, v | 0xFF00u, (v & 0x80u) != 0u);
}

fn sext8_i32(b: u32) -> i32 {
    let v = i32(b & 0xFFu);
    return select(v, v - 256, v >= 128);
}

fn sext16_i32(w: u32) -> i32 {
    let v = i32(w & 0xFFFFu);
    return select(v, v - 65536, v >= 32768);
}

fn push16(val: u32) {
    let sp = (h.p_regs[4] - 2u) & 0xFFFFu;
    h.p_regs[4] = sp;
    mem_w16(h.p_sbase[2], sp, val & 0xFFFFu);
}

fn pop16() -> u32 {
    let sp = h.p_regs[4];
    h.p_regs[4] = (sp + 2u) & 0xFFFFu;
    return mem_r16(h.p_sbase[2], sp);
}

fn set_flags(val: u32) {
    h.p_flags = (val & FLAGS_VALID_MASK) | FLAGS_FIXED_ON;
}

fn set_szp(val: u32, is16: bool) {
    let mask = select(0xFFu, 0xFFFFu, is16);
    let sign = select(0x80u, 0x8000u, is16);
    let r = val & mask;
    var f = h.p_flags & ~(F_SF | F_ZF | F_PF);
    f = f | select(0u, F_SF, (r & sign) != 0u)
          | select(0u, F_ZF, r == 0u)
          | select(0u, F_PF, (countOneBits(r & 0xFFu) & 1u) == 0u);
    h.p_flags = f;
}

fn set_flag_bit(mask: u32, cond: bool) {
    h.p_flags = select(h.p_flags & ~mask, h.p_flags | mask, cond);
}

fn do_int(vec: u32) {
    h.p_3da_polls = 0u;
    if (vec != 0x16u && vec != 0x1Au && vec != 0x28u) {
        h.p_idle_polls = 0u;
    }
    push16(h.p_flags);
    push16(h.p_sregs[1]);
    push16(h.p_ip);
    h.p_flags = h.p_flags & ~(F_IF | F_TF);
    h.p_halted = 0u;
    let w = mem[vec & 0xFFu];
    h.p_ip = w & 0xFFFFu;
    set_sreg(1u, (w >> 16u) & 0xFFFFu);
}

fn decode_modrm() {
    let m = fetch8();
    h.g_modrm = m;
    h.g_mod = (m >> 6u) & 3u;
    h.g_reg = (m >> 3u) & 7u;
    h.g_rm = m & 7u;
    if (h.g_mod == 3u) { return; }

    var off: u32 = 0u;
    var def_seg: u32 = 3u; // DS
    switch (h.g_rm) {
        case 0u: { off = h.p_regs[3] + h.p_regs[6]; }
        case 1u: { off = h.p_regs[3] + h.p_regs[7]; }
        case 2u: { off = h.p_regs[5] + h.p_regs[6]; def_seg = 2u; }
        case 3u: { off = h.p_regs[5] + h.p_regs[7]; def_seg = 2u; }
        case 4u: { off = h.p_regs[6]; }
        case 5u: { off = h.p_regs[7]; }
        case 6u: {
            if (h.g_mod == 0u) {
                off = fetch16();
            } else {
                off = h.p_regs[5];
                def_seg = 2u;
            }
        }
        default: { off = h.p_regs[3]; }
    }
    if (h.g_mod == 1u) {
        off = off + sext8(fetch8());
    } else if (h.g_mod == 2u) {
        off = off + fetch16();
    }
    h.g_ea_off = off & 0xFFFFu;
    let seg_idx = select(def_seg, u32(h.g_seg_ovr), h.g_seg_ovr >= 0);
    h.g_ea_base = h.p_sbase[seg_idx];
}

fn read_rm8() -> u32 {
    if (h.g_mod == 3u) { return get_r8(h.g_rm); }
    return mem_r8(h.g_ea_base, h.g_ea_off);
}

fn write_rm8(val: u32) {
    if (h.g_mod == 3u) { set_r8(h.g_rm, val); }
    else { mem_w8(h.g_ea_base, h.g_ea_off, val); }
}

fn read_rm16() -> u32 {
    if (h.g_mod == 3u) { return h.p_regs[h.g_rm]; }
    return mem_r16(h.g_ea_base, h.g_ea_off);
}

fn write_rm16(val: u32) {
    if (h.g_mod == 3u) { h.p_regs[h.g_rm] = val & 0xFFFFu; }
    else { mem_w16(h.g_ea_base, h.g_ea_off, val); }
}

// ============================================================================
// Coalesced Branchless ALU & O(1) Shift Operations
// ============================================================================
fn alu_op(op: u32, a_in: u32, b_in: u32, is16: bool) -> u32 {
    let mask = select(0xFFu, 0xFFFFu, is16);
    let sign = select(0x80u, 0x8000u, is16);
    let a = a_in & mask;
    let b = b_in & mask;
    let cf_in = h.p_flags & F_CF;
    var res: u32 = 0u;
    var cf: bool = false;
    var of_f: bool = false;
    var af: bool = false;

    switch (op) {
        case 0u: { // ADD
            let full = a + b;
            res = full & mask;
            cf = full > mask;
            of_f = (((a ^ res) & (b ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        case 1u: { res = a | b; } // OR
        case 2u: { // ADC
            let full = a + b + cf_in;
            res = full & mask;
            cf = full > mask;
            of_f = (((a ^ res) & (b ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        case 3u: { // SBB
            let full = i32(a) - i32(b) - i32(cf_in);
            res = u32(full) & mask;
            cf = full < 0;
            of_f = (((a ^ b) & (a ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        case 4u: { res = a & b; } // AND
        case 5u, 7u: { // SUB, CMP
            res = (a - b) & mask;
            cf = a < b;
            of_f = (((a ^ b) & (a ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        default: { res = a ^ b; } // 6: XOR
    }

    var f = h.p_flags & ~(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF);
    f = f | select(0u, F_SF, (res & sign) != 0u)
          | select(0u, F_ZF, res == 0u)
          | select(0u, F_PF, (countOneBits(res & 0xFFu) & 1u) == 0u)
          | select(0u, F_CF, cf)
          | select(0u, F_OF, of_f)
          | select(0u, F_AF, af);
    h.p_flags = f;
    return res;
}

fn shift_op(op: u32, val_in: u32, cnt_in: u32, is16: bool) -> u32 {
    let cnt = cnt_in & 0x1Fu;
    let mask = select(0xFFu, 0xFFFFu, is16);
    let bits = select(8u, 16u, is16);
    let sign = select(0x80u, 0x8000u, is16);
    var v = val_in & mask;
    if (cnt == 0u) { return v; }

    var cf: u32 = h.p_flags & F_CF;

    switch (op) {
        case 0u: { // ROL (O(1))
            let r = cnt & (bits - 1u);
            if (r != 0u) {
                v = ((v << r) | (v >> (bits - r))) & mask;
            }
            cf = v & 1u;
            h.p_flags = (h.p_flags & ~(F_CF | F_OF))
                | select(0u, F_CF, cf != 0u)
                | select(0u, F_OF, (((v >> (bits - 1u)) ^ cf) & 1u) != 0u);
        }
        case 1u: { // ROR (O(1))
            let r = cnt & (bits - 1u);
            if (r != 0u) {
                v = ((v >> r) | (v << (bits - r))) & mask;
            }
            cf = (v >> (bits - 1u)) & 1u;
            h.p_flags = (h.p_flags & ~(F_CF | F_OF))
                | select(0u, F_CF, cf != 0u)
                | select(0u, F_OF, (((v >> (bits - 1u)) ^ (v >> (bits - 2u))) & 1u) != 0u);
        }
        case 2u: { // RCL
            let rcnt = cnt % (bits + 1u);
            for (var i: u32 = 0u; i < rcnt; i = i + 1u) {
                let new_cf = (v >> (bits - 1u)) & 1u;
                v = ((v << 1u) | cf) & mask;
                cf = new_cf;
            }
            h.p_flags = (h.p_flags & ~(F_CF | F_OF))
                | select(0u, F_CF, cf != 0u)
                | select(0u, F_OF, (((v >> (bits - 1u)) ^ cf) & 1u) != 0u);
        }
        case 3u: { // RCR
            let rcnt = cnt % (bits + 1u);
            let orig_msb = (v >> (bits - 1u)) & 1u;
            let orig_cf = cf;
            for (var i: u32 = 0u; i < rcnt; i = i + 1u) {
                let new_cf = v & 1u;
                v = (v >> 1u) | (cf << (bits - 1u));
                cf = new_cf;
            }
            h.p_flags = (h.p_flags & ~(F_CF | F_OF))
                | select(0u, F_CF, cf != 0u)
                | select(0u, F_OF, (orig_msb ^ orig_cf) != 0u);
        }
        case 4u, 6u: { // SHL / SAL (O(1))
            if (cnt > bits) {
                cf = 0u;
                v = 0u;
            } else {
                cf = (v >> (bits - cnt)) & 1u;
                v = select((v << cnt) & mask, 0u, cnt == bits);
            }
            var f = h.p_flags & ~(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF);
            f = f | select(0u, F_SF, (v & sign) != 0u)
                  | select(0u, F_ZF, v == 0u)
                  | select(0u, F_PF, (countOneBits(v & 0xFFu) & 1u) == 0u)
                  | select(0u, F_CF, cf != 0u)
                  | select(0u, F_OF, (((v >> (bits - 1u)) ^ cf) & 1u) != 0u);
            h.p_flags = f;
        }
        case 5u: { // SHR (O(1))
            let orig_msb = (v & sign) != 0u;
            if (cnt > bits) {
                cf = 0u;
                v = 0u;
            } else {
                cf = (v >> (cnt - 1u)) & 1u;
                v = select(v >> cnt, 0u, cnt == bits);
            }
            var f = h.p_flags & ~(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF);
            f = f | select(0u, F_SF, (v & sign) != 0u)
                  | select(0u, F_ZF, v == 0u)
                  | select(0u, F_PF, (countOneBits(v & 0xFFu) & 1u) == 0u)
                  | select(0u, F_CF, cf != 0u)
                  | select(0u, F_OF, orig_msb);
            h.p_flags = f;
        }
        default: { // 7: SAR (O(1))
            let sv = select(sext8_i32(v), sext16_i32(v), is16);
            if (cnt >= bits) {
                cf = select(0u, 1u, sv < 0);
                v = select(0u, mask, sv < 0);
            } else {
                cf = (v >> (cnt - 1u)) & 1u;
                v = u32(sv >> cnt) & mask;
            }
            var f = h.p_flags & ~(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF);
            f = f | select(0u, F_SF, (v & sign) != 0u)
                  | select(0u, F_ZF, v == 0u)
                  | select(0u, F_PF, (countOneBits(v & 0xFFu) & 1u) == 0u)
                  | select(0u, F_CF, cf != 0u);
            h.p_flags = f;
        }
    }
    return v;
}

fn eval_cc(cc: u32) -> bool {
    let f = h.p_flags;
    let cf = (f & F_CF) != 0u;
    let zf = (f & F_ZF) != 0u;
    let sf = (f & F_SF) != 0u;
    let of_f = (f & F_OF) != 0u;
    let pf = (f & F_PF) != 0u;
    var res: bool = false;
    switch ((cc >> 1u) & 7u) {
        case 0u: { res = of_f; }
        case 1u: { res = cf; }
        case 2u: { res = zf; }
        case 3u: { res = cf || zf; }
        case 4u: { res = sf; }
        case 5u: { res = pf; }
        case 6u: { res = sf != of_f; }
        default: { res = zf || (sf != of_f); }
    }
    return select(res, !res, (cc & 1u) != 0u);
}

// ============================================================================
// Execute One 8086 / 80186 Instruction (returns emulated cycle cost)
// ============================================================================
fn cpu_step() -> u32 {
    // Ultra-fast IRQ check: single bitwise AND when no IRQ is pending (99.9% of steps)
    let pending_irqs = h.p_pic_irr & (~h.p_pic_imr & 0xFFu);
    if (pending_irqs != 0u && h.p_inhibit_irq == 0u && (h.p_flags & F_IF) != 0u) {
        let irq = pic_pending_irq();
        if (irq >= 0) {
            let bit = 1u << u32(irq);
            h.p_pic_irr = h.p_pic_irr & ~bit;
            h.p_pic_isr = h.p_pic_isr | bit;
            do_int(h.p_pic_vec_base + u32(irq));
            return 24u;
        }
    }

    if (h.p_halted != 0u) {
        return 16u;
    }

    let was_inhibit = h.p_inhibit_irq;
    h.p_inhibit_irq = 0u;
    let trap_pending = ((h.p_flags & F_TF) != 0u) && (was_inhibit == 0u);

    let op_ip = h.p_ip;
    h.g_seg_ovr = -1;
    var rep_mode: u32 = 0u;
    var op: u32 = fetch8();

    // Fast prefix check: only loop if first byte could be a prefix!
    if (op == 0x26u || op == 0x2Eu || op == 0x36u || op == 0x3Eu || op == 0xF0u || op == 0xF2u || op == 0xF3u) {
        for (var pfx: u32 = 0u; pfx < 15u; pfx = pfx + 1u) {
            if (op == 0x26u) { h.g_seg_ovr = 0; }
            else if (op == 0x2Eu) { h.g_seg_ovr = 1; }
            else if (op == 0x36u) { h.g_seg_ovr = 2; }
            else if (op == 0x3Eu) { h.g_seg_ovr = 3; }
            else if (op == 0xF0u) { }
            else if (op == 0xF2u) { rep_mode = 1u; }
            else if (op == 0xF3u) { rep_mode = 2u; }
            else { break; }
            op = fetch8();
        }
    }

    var cyc: u32 = 4u;

    // --- Group 1: ALU r/m, r / r, r/m / AL/AX, imm (0x00..0x3F, low 3 bits 0..5) ---
    if (op < 0x40u && (op & 7u) < 6u) {
        let alu = (op >> 3u) & 7u;
        let sub = op & 7u;
        if (sub == 0u) {
            decode_modrm();
            let r = alu_op(alu, read_rm8(), get_r8(h.g_reg), false);
            if (alu != 7u) { write_rm8(r); }
        } else if (sub == 1u) {
            decode_modrm();
            let r = alu_op(alu, read_rm16(), h.p_regs[h.g_reg], true);
            if (alu != 7u) { write_rm16(r); }
        } else if (sub == 2u) {
            decode_modrm();
            let r = alu_op(alu, get_r8(h.g_reg), read_rm8(), false);
            if (alu != 7u) { set_r8(h.g_reg, r); }
        } else if (sub == 3u) {
            decode_modrm();
            let r = alu_op(alu, h.p_regs[h.g_reg], read_rm16(), true);
            if (alu != 7u) { h.p_regs[h.g_reg] = r; }
        } else if (sub == 4u) {
            let imm = fetch8();
            let r = alu_op(alu, get_r8(0u), imm, false);
            if (alu != 7u) { set_r8(0u, r); }
        } else {
            let imm = fetch16();
            let r = alu_op(alu, h.p_regs[0], imm, true);
            if (alu != 7u) { h.p_regs[0] = r; }
        }
        cyc = 3u;
    } else if (op >= 0x40u && op <= 0x4Fu) {
        let idx = op & 7u;
        let saved_cf = h.p_flags & F_CF;
        let res = alu_op(select(0u, 5u, op >= 0x48u), h.p_regs[idx], 1u, true);
        h.p_regs[idx] = res;
        h.p_flags = (h.p_flags & ~F_CF) | saved_cf;
        cyc = 2u;
    } else if (op >= 0x50u && op <= 0x57u) {
        push16(h.p_regs[op & 7u]);
        cyc = 4u;
    } else if (op >= 0x58u && op <= 0x5Fu) {
        h.p_regs[op & 7u] = pop16();
        cyc = 4u;
    } else if (op >= 0x70u && op <= 0x7Fu) {
        let rel = sext8(fetch8());
        if (eval_cc(op & 0xFu)) {
            h.p_ip = (h.p_ip + rel) & 0xFFFFu;
            cyc = 6u;
        } else {
            cyc = 3u;
        }
    } else if (op >= 0x90u && op <= 0x97u) {
        let idx = op & 7u;
        if (idx != 0u) {
            let t = h.p_regs[0];
            h.p_regs[0] = h.p_regs[idx];
            h.p_regs[idx] = t;
        }
        cyc = 2u;
    } else if (op >= 0xB0u && op <= 0xB7u) {
        set_r8(op & 7u, fetch8());
        cyc = 2u;
    } else if (op >= 0xB8u && op <= 0xBFu) {
        h.p_regs[op & 7u] = fetch16();
        cyc = 2u;
    } else {
        switch (op) {
            // Segment PUSH / POP
            case 0x06u: { push16(h.p_sregs[0]); }
            case 0x07u: { set_sreg(0u, pop16()); }
            case 0x0Eu: { push16(h.p_sregs[1]); }
            case 0x16u: { push16(h.p_sregs[2]); }
            case 0x17u: { set_sreg(2u, pop16()); h.p_inhibit_irq = 1u; }
            case 0x1Eu: { push16(h.p_sregs[3]); }
            case 0x1Fu: { set_sreg(3u, pop16()); }

            // BCD adjust
            case 0x27u: { // DAA
                let old_al = get_r8(0u);
                let old_cf = (h.p_flags & F_CF) != 0u;
                var al = old_al;
                var cf = false;
                if (((al & 0x0Fu) > 9u) || ((h.p_flags & F_AF) != 0u)) {
                    let tmp = al + 6u;
                    al = tmp & 0xFFu;
                    cf = old_cf || (tmp > 0xFFu);
                    set_flag_bit(F_AF, true);
                } else {
                    set_flag_bit(F_AF, false);
                }
                if (old_al > 0x99u || old_cf) {
                    al = (al + 0x60u) & 0xFFu;
                    cf = true;
                }
                set_r8(0u, al);
                set_szp(al, false);
                set_flag_bit(F_CF, cf);
            }
            case 0x2Fu: { // DAS
                let old_al = get_r8(0u);
                let old_cf = (h.p_flags & F_CF) != 0u;
                var al = old_al;
                var cf = false;
                if (((al & 0x0Fu) > 9u) || ((h.p_flags & F_AF) != 0u)) {
                    let borrow = al < 6u;
                    al = (al - 6u) & 0xFFu;
                    cf = old_cf || borrow;
                    set_flag_bit(F_AF, true);
                } else {
                    set_flag_bit(F_AF, false);
                }
                if (old_al > 0x99u || old_cf) {
                    al = (al - 0x60u) & 0xFFu;
                    cf = true;
                }
                set_r8(0u, al);
                set_szp(al, false);
                set_flag_bit(F_CF, cf);
            }
            case 0x37u: { // AAA
                var al = get_r8(0u);
                var ah = get_r8(4u);
                if (((al & 0x0Fu) > 9u) || ((h.p_flags & F_AF) != 0u)) {
                    al = (al + 6u) & 0xFFu;
                    ah = (ah + 1u) & 0xFFu;
                    set_flag_bit(F_AF | F_CF, true);
                } else {
                    set_flag_bit(F_AF | F_CF, false);
                }
                set_r8(0u, al & 0x0Fu);
                set_r8(4u, ah);
            }
            case 0x3Fu: { // AAS
                var al = get_r8(0u);
                var ah = get_r8(4u);
                if (((al & 0x0Fu) > 9u) || ((h.p_flags & F_AF) != 0u)) {
                    al = (al - 6u) & 0xFFu;
                    ah = (ah - 1u) & 0xFFu;
                    set_flag_bit(F_AF | F_CF, true);
                } else {
                    set_flag_bit(F_AF | F_CF, false);
                }
                set_r8(0u, al & 0x0Fu);
                set_r8(4u, ah);
            }

            // 80186 Instructions (0x60..0x6F)
            case 0x60u: { // PUSHA
                let sp = h.p_regs[4];
                push16(h.p_regs[0]); push16(h.p_regs[1]); push16(h.p_regs[2]); push16(h.p_regs[3]);
                push16(sp); push16(h.p_regs[5]); push16(h.p_regs[6]); push16(h.p_regs[7]);
                cyc = 12u;
            }
            case 0x61u: { // POPA
                h.p_regs[7] = pop16(); h.p_regs[6] = pop16(); h.p_regs[5] = pop16();
                let _skip = pop16();
                h.p_regs[3] = pop16(); h.p_regs[2] = pop16(); h.p_regs[1] = pop16(); h.p_regs[0] = pop16();
                cyc = 12u;
            }
            case 0x62u: { // BOUND
                decode_modrm();
                let idx = sext16_i32(h.p_regs[h.g_reg]);
                let lo = sext16_i32(mem_r16(h.g_ea_base, h.g_ea_off));
                let hi = sext16_i32(mem_r16(h.g_ea_base, (h.g_ea_off + 2u) & 0xFFFFu));
                if (idx < lo || idx > hi) {
                    h.p_ip = op_ip;
                    do_int(5u);
                }
            }
            case 0x68u: { push16(fetch16()); }
            case 0x6Au: { push16(sext8(fetch8())); }
            case 0x69u, 0x6Bu: {
                decode_modrm();
                let src = sext16_i32(read_rm16());
                var imm: i32 = 0;
                if (op == 0x69u) { imm = sext16_i32(fetch16()); }
                else { imm = sext8_i32(fetch8()); }
                let prod = src * imm;
                let res16 = u32(prod) & 0xFFFFu;
                h.p_regs[h.g_reg] = res16;
                set_flag_bit(F_CF | F_OF, prod != sext16_i32(res16));
                cyc = 10u;
            }
            case 0x6Cu, 0x6Du, 0x6Eu, 0x6Fu: { // INSB, INSW, OUTSB, OUTSW
                let is16 = (op & 1u) != 0u;
                let is_out = (op >= 0x6Eu);
                let step = select(1u, 2u, is16);
                let df = (h.p_flags & F_DF) != 0u;
                let src_base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                if (rep_mode == 0u || h.p_regs[1] != 0u) {
                    let port = h.p_regs[2];
                    if (!is_out) {
                        if (is16) { mem_w16(h.p_sbase[0], h.p_regs[7], io_in16(port)); }
                        else { mem_w8(h.p_sbase[0], h.p_regs[7], io_in8(port)); }
                        h.p_regs[7] = select(h.p_regs[7] + step, h.p_regs[7] - step, df) & 0xFFFFu;
                    } else {
                        if (is16) { io_out16(port, mem_r16(src_base, h.p_regs[6])); }
                        else { io_out8(port, mem_r8(src_base, h.p_regs[6])); }
                        h.p_regs[6] = select(h.p_regs[6] + step, h.p_regs[6] - step, df) & 0xFFFFu;
                    }
                    if (rep_mode != 0u) {
                        h.p_regs[1] = (h.p_regs[1] - 1u) & 0xFFFFu;
                        if (h.p_regs[1] != 0u) { h.p_ip = op_ip; }
                    }
                }
                cyc = 6u;
            }

            // ALU r/m, imm (0x80..0x83)
            case 0x80u, 0x82u: {
                decode_modrm();
                let imm = fetch8();
                let r = alu_op(h.g_reg, read_rm8(), imm, false);
                if (h.g_reg != 7u) { write_rm8(r); }
            }
            case 0x81u: {
                decode_modrm();
                let imm = fetch16();
                let r = alu_op(h.g_reg, read_rm16(), imm, true);
                if (h.g_reg != 7u) { write_rm16(r); }
            }
            case 0x83u: {
                decode_modrm();
                let imm = sext8(fetch8());
                let r = alu_op(h.g_reg, read_rm16(), imm, true);
                if (h.g_reg != 7u) { write_rm16(r); }
            }

            // TEST & XCHG
            case 0x84u: { decode_modrm(); let _r = alu_op(4u, read_rm8(), get_r8(h.g_reg), false); }
            case 0x85u: { decode_modrm(); let _r = alu_op(4u, read_rm16(), h.p_regs[h.g_reg], true); }
            case 0x86u: {
                decode_modrm();
                let a = read_rm8(); let b = get_r8(h.g_reg);
                write_rm8(b); set_r8(h.g_reg, a);
            }
            case 0x87u: {
                decode_modrm();
                let a = read_rm16(); let b = h.p_regs[h.g_reg];
                write_rm16(b); h.p_regs[h.g_reg] = a;
            }

            // MOV variants
            case 0x88u: { decode_modrm(); write_rm8(get_r8(h.g_reg)); }
            case 0x89u: { decode_modrm(); write_rm16(h.p_regs[h.g_reg]); }
            case 0x8Au: { decode_modrm(); set_r8(h.g_reg, read_rm8()); }
            case 0x8Bu: { decode_modrm(); h.p_regs[h.g_reg] = read_rm16(); }
            case 0x8Cu: { decode_modrm(); write_rm16(h.p_sregs[h.g_reg & 3u]); }
            case 0x8Du: { decode_modrm(); h.p_regs[h.g_reg] = h.g_ea_off; }
            case 0x8Eu: {
                decode_modrm();
                let sr = h.g_reg & 3u;
                set_sreg(sr, read_rm16());
                if (sr == 2u) { h.p_inhibit_irq = 1u; }
            }
            case 0x8Fu: { decode_modrm(); write_rm16(pop16()); }

            // CBW, CWD, CALL far, WAIT, PUSHF, POPF, SAHF, LAHF
            case 0x98u: { h.p_regs[0] = sext8(h.p_regs[0] & 0xFFu); }
            case 0x99u: { h.p_regs[2] = select(0x0000u, 0xFFFFu, (h.p_regs[0] & 0x8000u) != 0u); }
            case 0x9Au: {
                let new_ip = fetch16();
                let new_cs = fetch16();
                push16(h.p_sregs[1]);
                push16(h.p_ip);
                set_sreg(1u, new_cs);
                h.p_ip = new_ip;
                cyc = 10u;
            }
            case 0x9Bu: { }
            case 0x9Cu: { push16(h.p_flags | FLAGS_FIXED_ON); }
            case 0x9Du: { set_flags(pop16()); }
            case 0x9Eu: {
                let ah = (h.p_regs[0] >> 8u) & 0xFFu;
                h.p_flags = (h.p_flags & 0xFF00u) | (ah & 0xD5u) | 0x02u;
            }
            case 0x9Fu: { set_r8(4u, (h.p_flags & 0xD5u) | 0x02u); }

            // MOV AL/AX, moffs
            case 0xA0u: {
                let off = fetch16();
                let base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                set_r8(0u, mem_r8(base, off));
            }
            case 0xA1u: {
                let off = fetch16();
                let base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                h.p_regs[0] = mem_r16(base, off);
            }
            case 0xA2u: {
                let off = fetch16();
                let base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                mem_w8(base, off, h.p_regs[0] & 0xFFu);
            }
            case 0xA3u: {
                let off = fetch16();
                let base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                mem_w16(base, off, h.p_regs[0]);
            }

            // String operations (fast batched up to 256 iterations with local si/di!)
            case 0xA4u, 0xA5u: { // MOVSB / MOVSW
                let is16 = (op == 0xA5u);
                let step = select(1u, 2u, is16);
                let df = (h.p_flags & F_DF) != 0u;
                let src_base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                let dst_base = h.p_sbase[0];
                var si = h.p_regs[6];
                var di = h.p_regs[7];
                if (rep_mode == 0u) {
                    if (is16) { mem_w16(dst_base, di, mem_r16(src_base, si)); }
                    else { mem_w8(dst_base, di, mem_r8(src_base, si)); }
                    h.p_regs[6] = select(si + step, si - step, df) & 0xFFFFu;
                    h.p_regs[7] = select(di + step, di - step, df) & 0xFFFFu;
                } else if (h.p_regs[1] != 0u) {
                    let batch = min(h.p_regs[1], 256u);
                    for (var i: u32 = 0u; i < batch; i = i + 1u) {
                        if (is16) { mem_w16(dst_base, di, mem_r16(src_base, si)); }
                        else { mem_w8(dst_base, di, mem_r8(src_base, si)); }
                        si = select(si + step, si - step, df) & 0xFFFFu;
                        di = select(di + step, di - step, df) & 0xFFFFu;
                    }
                    h.p_regs[6] = si;
                    h.p_regs[7] = di;
                    h.p_regs[1] = (h.p_regs[1] - batch) & 0xFFFFu;
                    if (h.p_regs[1] != 0u) { h.p_ip = op_ip; }
                    cyc = batch * 3u;
                }
            }
            case 0xA6u, 0xA7u: { // CMPSB / CMPSW
                let is16 = (op == 0xA7u);
                let step = select(1u, 2u, is16);
                let df = (h.p_flags & F_DF) != 0u;
                let src_base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                let dst_base = h.p_sbase[0];
                if (rep_mode == 0u || h.p_regs[1] != 0u) {
                    let batch = select(1u, min(h.p_regs[1], 256u), rep_mode != 0u);
                    var si = h.p_regs[6];
                    var di = h.p_regs[7];
                    var cx = h.p_regs[1];
                    var ran: u32 = 0u;
                    for (var i: u32 = 0u; i < batch; i = i + 1u) {
                        if (is16) { let _r = alu_op(7u, mem_r16(src_base, si), mem_r16(dst_base, di), true); }
                        else { let _r = alu_op(7u, mem_r8(src_base, si), mem_r8(dst_base, di), false); }
                        si = select(si + step, si - step, df) & 0xFFFFu;
                        di = select(di + step, di - step, df) & 0xFFFFu;
                        ran = ran + 1u;
                        if (rep_mode != 0u) {
                            cx = (cx - 1u) & 0xFFFFu;
                            let zf = (h.p_flags & F_ZF) != 0u;
                            if ((rep_mode == 2u && !zf) || (rep_mode == 1u && zf)) { break; }
                        }
                    }
                    h.p_regs[6] = si;
                    h.p_regs[7] = di;
                    if (rep_mode != 0u) {
                        h.p_regs[1] = cx;
                        if (cx != 0u) {
                            let zf = (h.p_flags & F_ZF) != 0u;
                            if ((rep_mode == 2u && zf) || (rep_mode == 1u && !zf)) { h.p_ip = op_ip; }
                        }
                    }
                    cyc = ran * 4u;
                }
            }
            case 0xA8u: { let _r = alu_op(4u, h.p_regs[0] & 0xFFu, fetch8(), false); }
            case 0xA9u: { let _r = alu_op(4u, h.p_regs[0], fetch16(), true); }
            case 0xAAu, 0xABu: { // STOSB / STOSW
                let is16 = (op == 0xABu);
                let step = select(1u, 2u, is16);
                let df = (h.p_flags & F_DF) != 0u;
                let dst_base = h.p_sbase[0];
                let ax = h.p_regs[0];
                var di = h.p_regs[7];
                if (rep_mode == 0u) {
                    if (is16) { mem_w16(dst_base, di, ax); }
                    else { mem_w8(dst_base, di, ax & 0xFFu); }
                    h.p_regs[7] = select(di + step, di - step, df) & 0xFFFFu;
                } else if (h.p_regs[1] != 0u) {
                    let batch = min(h.p_regs[1], 256u);
                    for (var i: u32 = 0u; i < batch; i = i + 1u) {
                        if (is16) { mem_w16(dst_base, di, ax); }
                        else { mem_w8(dst_base, di, ax & 0xFFu); }
                        di = select(di + step, di - step, df) & 0xFFFFu;
                    }
                    h.p_regs[7] = di;
                    h.p_regs[1] = (h.p_regs[1] - batch) & 0xFFFFu;
                    if (h.p_regs[1] != 0u) { h.p_ip = op_ip; }
                    cyc = batch * 3u;
                }
            }
            case 0xACu, 0xADu: { // LODSB / LODSW
                let is16 = (op == 0xADu);
                let step = select(1u, 2u, is16);
                let df = (h.p_flags & F_DF) != 0u;
                let src_base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                if (rep_mode == 0u || h.p_regs[1] != 0u) {
                    if (is16) { h.p_regs[0] = mem_r16(src_base, h.p_regs[6]); }
                    else { set_r8(0u, mem_r8(src_base, h.p_regs[6])); }
                    h.p_regs[6] = select(h.p_regs[6] + step, h.p_regs[6] - step, df) & 0xFFFFu;
                    if (rep_mode != 0u) {
                        h.p_regs[1] = (h.p_regs[1] - 1u) & 0xFFFFu;
                        if (h.p_regs[1] != 0u) { h.p_ip = op_ip; }
                    }
                }
            }
            case 0xAEu, 0xAFu: { // SCASB / SCASW
                let is16 = (op == 0xAFu);
                let step = select(1u, 2u, is16);
                let df = (h.p_flags & F_DF) != 0u;
                let dst_base = h.p_sbase[0];
                if (rep_mode == 0u || h.p_regs[1] != 0u) {
                    let batch = select(1u, min(h.p_regs[1], 256u), rep_mode != 0u);
                    let ax = h.p_regs[0];
                    var di = h.p_regs[7];
                    var cx = h.p_regs[1];
                    var ran: u32 = 0u;
                    for (var i: u32 = 0u; i < batch; i = i + 1u) {
                        if (is16) { let _r = alu_op(7u, ax, mem_r16(dst_base, di), true); }
                        else { let _r = alu_op(7u, ax & 0xFFu, mem_r8(dst_base, di), false); }
                        di = select(di + step, di - step, df) & 0xFFFFu;
                        ran = ran + 1u;
                        if (rep_mode != 0u) {
                            cx = (cx - 1u) & 0xFFFFu;
                            let zf = (h.p_flags & F_ZF) != 0u;
                            if ((rep_mode == 2u && !zf) || (rep_mode == 1u && zf)) { break; }
                        }
                    }
                    h.p_regs[7] = di;
                    if (rep_mode != 0u) {
                        h.p_regs[1] = cx;
                        if (cx != 0u) {
                            let zf = (h.p_flags & F_ZF) != 0u;
                            if ((rep_mode == 2u && zf) || (rep_mode == 1u && !zf)) { h.p_ip = op_ip; }
                        }
                    }
                    cyc = ran * 4u;
                }
            }

            // Shifts/Rotates (80186 C0/C1 + 8086 D0..D3)
            case 0xC0u: { decode_modrm(); let c = fetch8(); write_rm8(shift_op(h.g_reg, read_rm8(), c, false)); }
            case 0xC1u: { decode_modrm(); let c = fetch8(); write_rm16(shift_op(h.g_reg, read_rm16(), c, true)); }
            case 0xD0u: { decode_modrm(); write_rm8(shift_op(h.g_reg, read_rm8(), 1u, false)); }
            case 0xD1u: { decode_modrm(); write_rm16(shift_op(h.g_reg, read_rm16(), 1u, true)); }
            case 0xD2u: { decode_modrm(); write_rm8(shift_op(h.g_reg, read_rm8(), h.p_regs[1] & 0xFFu, false)); }
            case 0xD3u: { decode_modrm(); write_rm16(shift_op(h.g_reg, read_rm16(), h.p_regs[1] & 0xFFu, true)); }

            // RET / LES / LDS / MOV r/m, imm / ENTER / LEAVE / RETF / INT / IRET
            case 0xC2u: { let n = fetch16(); h.p_ip = pop16(); h.p_regs[4] = (h.p_regs[4] + n) & 0xFFFFu; }
            case 0xC3u: { h.p_ip = pop16(); }
            case 0xC4u: {
                decode_modrm();
                h.p_regs[h.g_reg] = mem_r16(h.g_ea_base, h.g_ea_off);
                set_sreg(0u, mem_r16(h.g_ea_base, (h.g_ea_off + 2u) & 0xFFFFu));
            }
            case 0xC5u: {
                decode_modrm();
                h.p_regs[h.g_reg] = mem_r16(h.g_ea_base, h.g_ea_off);
                set_sreg(3u, mem_r16(h.g_ea_base, (h.g_ea_off + 2u) & 0xFFFFu));
            }
            case 0xC6u: { decode_modrm(); write_rm8(fetch8()); }
            case 0xC7u: { decode_modrm(); write_rm16(fetch16()); }
            case 0xC8u: { // ENTER
                let alloc = fetch16();
                let level = fetch8() & 0x1Fu;
                push16(h.p_regs[5]);
                let frame_ptr = h.p_regs[4];
                if (level > 0u) {
                    for (var i: u32 = 1u; i < level; i = i + 1u) {
                        h.p_regs[5] = (h.p_regs[5] - 2u) & 0xFFFFu;
                        push16(mem_r16(h.p_sbase[2], h.p_regs[5]));
                    }
                    push16(frame_ptr);
                }
                h.p_regs[5] = frame_ptr;
                h.p_regs[4] = (h.p_regs[4] - alloc) & 0xFFFFu;
            }
            case 0xC9u: { h.p_regs[4] = h.p_regs[5]; h.p_regs[5] = pop16(); }
            case 0xCAu: {
                let n = fetch16();
                h.p_ip = pop16();
                set_sreg(1u, pop16());
                h.p_regs[4] = (h.p_regs[4] + n) & 0xFFFFu;
            }
            case 0xCBu: { h.p_ip = pop16(); set_sreg(1u, pop16()); }
            case 0xCCu: { do_int(3u); }
            case 0xCDu: { do_int(fetch8()); cyc = 16u; }
            case 0xCEu: { if ((h.p_flags & F_OF) != 0u) { do_int(4u); } }
            case 0xCFu: {
                h.p_ip = pop16();
                set_sreg(1u, pop16());
                set_flags(pop16());
                cyc = 10u;
            }

            // AAM, AAD, SALC, XLAT
            case 0xD4u: {
                let base = fetch8();
                if (base == 0u) {
                    h.p_ip = op_ip; do_int(0u);
                } else {
                    let al = h.p_regs[0] & 0xFFu;
                    let q = al / base;
                    let rem = al % base;
                    h.p_regs[0] = (q << 8u) | rem;
                    set_szp(rem, false);
                }
            }
            case 0xD5u: {
                let base = fetch8();
                let res = (((h.p_regs[0] >> 8u) & 0xFFu) * base + (h.p_regs[0] & 0xFFu)) & 0xFFu;
                h.p_regs[0] = res;
                set_szp(res, false);
            }
            case 0xD6u: { set_r8(0u, select(0x00u, 0xFFu, (h.p_flags & F_CF) != 0u)); }
            case 0xD7u: {
                let base = select(h.p_sbase[3], h.p_sbase[u32(h.g_seg_ovr)], h.g_seg_ovr >= 0);
                set_r8(0u, mem_r8(base, (h.p_regs[3] + (h.p_regs[0] & 0xFFu)) & 0xFFFFu));
            }
            case 0xD8u, 0xD9u, 0xDAu, 0xDBu, 0xDCu, 0xDDu, 0xDEu, 0xDFu: { decode_modrm(); }

            // LOOPcc / JCXZ
            case 0xE0u: {
                let rel = sext8(fetch8());
                let cx = (h.p_regs[1] - 1u) & 0xFFFFu;
                h.p_regs[1] = cx;
                if (cx != 0u && (h.p_flags & F_ZF) == 0u) { h.p_ip = (h.p_ip + rel) & 0xFFFFu; }
            }
            case 0xE1u: {
                let rel = sext8(fetch8());
                let cx = (h.p_regs[1] - 1u) & 0xFFFFu;
                h.p_regs[1] = cx;
                if (cx != 0u && (h.p_flags & F_ZF) != 0u) { h.p_ip = (h.p_ip + rel) & 0xFFFFu; }
            }
            case 0xE2u: {
                let rel = sext8(fetch8());
                let cx = (h.p_regs[1] - 1u) & 0xFFFFu;
                h.p_regs[1] = cx;
                if (cx != 0u) { h.p_ip = (h.p_ip + rel) & 0xFFFFu; }
            }
            case 0xE3u: {
                let rel = sext8(fetch8());
                if (h.p_regs[1] == 0u) { h.p_ip = (h.p_ip + rel) & 0xFFFFu; }
            }

            // IN / OUT
            case 0xE4u: { set_r8(0u, io_in8(fetch8())); }
            case 0xE5u: { h.p_regs[0] = io_in16(fetch8()); }
            case 0xE6u: { io_out8(fetch8(), h.p_regs[0] & 0xFFu); }
            case 0xE7u: { io_out16(fetch8(), h.p_regs[0]); }
            case 0xECu: { set_r8(0u, io_in8(h.p_regs[2])); }
            case 0xEDu: { h.p_regs[0] = io_in16(h.p_regs[2]); }
            case 0xEEu: { io_out8(h.p_regs[2], h.p_regs[0] & 0xFFu); }
            case 0xEFu: { io_out16(h.p_regs[2], h.p_regs[0]); }

            // CALL / JMP
            case 0xE8u: {
                let rel = fetch16();
                push16(h.p_ip);
                h.p_ip = (h.p_ip + rel) & 0xFFFFu;
            }
            case 0xE9u: { let rel = fetch16(); h.p_ip = (h.p_ip + rel) & 0xFFFFu; }
            case 0xEAu: { let nip = fetch16(); let ncs = fetch16(); h.p_ip = nip; set_sreg(1u, ncs); }
            case 0xEBu: { let rel = sext8(fetch8()); h.p_ip = (h.p_ip + rel) & 0xFFFFu; }

            // HLT, CMC, Flag ops
            case 0xF4u: { h.p_halted = 1u; cyc = 16u; }
            case 0xF5u: { h.p_flags = h.p_flags ^ F_CF; }
            case 0xF8u: { h.p_flags = h.p_flags & ~F_CF; }
            case 0xF9u: { h.p_flags = h.p_flags | F_CF; }
            case 0xFAu: { h.p_flags = h.p_flags & ~F_IF; }
            case 0xFBu: { h.p_flags = h.p_flags | F_IF; h.p_inhibit_irq = 1u; }
            case 0xFCu: { h.p_flags = h.p_flags & ~F_DF; }
            case 0xFDu: { h.p_flags = h.p_flags | F_DF; }

            // Group 3: 0xF6 (8-bit TEST/NOT/NEG/MUL/IMUL/DIV/IDIV)
            case 0xF6u: {
                decode_modrm();
                let v = read_rm8();
                switch (h.g_reg) {
                    case 0u, 1u: { let _r = alu_op(4u, v, fetch8(), false); }
                    case 2u: { write_rm8(~v & 0xFFu); }
                    case 3u: {
                        let r = alu_op(5u, 0u, v, false);
                        write_rm8(r);
                        set_flag_bit(F_CF, v != 0u);
                    }
                    case 4u: {
                        let prod = (h.p_regs[0] & 0xFFu) * v;
                        h.p_regs[0] = prod & 0xFFFFu;
                        set_flag_bit(F_CF | F_OF, (prod & 0xFF00u) != 0u);
                        cyc = 12u;
                    }
                    case 5u: {
                        let prod = sext8_i32(h.p_regs[0] & 0xFFu) * sext8_i32(v);
                        h.p_regs[0] = u32(prod) & 0xFFFFu;
                        set_flag_bit(F_CF | F_OF, prod != sext8_i32(u32(prod)));
                        cyc = 12u;
                    }
                    case 6u: {
                        if (v == 0u) {
                            h.p_ip = op_ip; do_int(0u);
                        } else {
                            let ax = h.p_regs[0];
                            let q = ax / v;
                            if (q > 0xFFu) {
                                h.p_ip = op_ip; do_int(0u);
                            } else {
                                h.p_regs[0] = ((ax % v) << 8u) | q;
                            }
                        }
                        cyc = 16u;
                    }
                    default: {
                        let d = sext8_i32(v);
                        if (d == 0) {
                            h.p_ip = op_ip; do_int(0u);
                        } else {
                            let num = sext16_i32(h.p_regs[0]);
                            let q = num / d;
                            if (q < -128 || q > 127) {
                                h.p_ip = op_ip; do_int(0u);
                            } else {
                                let rem = num - q * d;
                                h.p_regs[0] = ((u32(rem) & 0xFFu) << 8u) | (u32(q) & 0xFFu);
                            }
                        }
                        cyc = 16u;
                    }
                }
            }

            // Group 3: 0xF7 (16-bit TEST/NOT/NEG/MUL/IMUL/DIV/IDIV)
            case 0xF7u: {
                decode_modrm();
                let v = read_rm16();
                switch (h.g_reg) {
                    case 0u, 1u: { let _r = alu_op(4u, v, fetch16(), true); }
                    case 2u: { write_rm16(~v & 0xFFFFu); }
                    case 3u: {
                        let r = alu_op(5u, 0u, v, true);
                        write_rm16(r);
                        set_flag_bit(F_CF, v != 0u);
                    }
                    case 4u: {
                        let prod = h.p_regs[0] * v;
                        h.p_regs[0] = prod & 0xFFFFu;
                        let hi = (prod >> 16u) & 0xFFFFu;
                        h.p_regs[2] = hi;
                        set_flag_bit(F_CF | F_OF, hi != 0u);
                        cyc = 16u;
                    }
                    case 5u: {
                        let prod = sext16_i32(h.p_regs[0]) * sext16_i32(v);
                        let uprod = u32(prod);
                        h.p_regs[0] = uprod & 0xFFFFu;
                        h.p_regs[2] = (uprod >> 16u) & 0xFFFFu;
                        set_flag_bit(F_CF | F_OF, prod != sext16_i32(uprod));
                        cyc = 16u;
                    }
                    case 6u: {
                        if (v == 0u) {
                            h.p_ip = op_ip; do_int(0u);
                        } else {
                            let num = (h.p_regs[2] << 16u) | h.p_regs[0];
                            let q = num / v;
                            if (q > 0xFFFFu) {
                                h.p_ip = op_ip; do_int(0u);
                            } else {
                                h.p_regs[0] = q & 0xFFFFu;
                                h.p_regs[2] = (num % v) & 0xFFFFu;
                            }
                        }
                        cyc = 20u;
                    }
                    default: {
                        let d = sext16_i32(v);
                        let num = i32((h.p_regs[2] << 16u) | h.p_regs[0]);
                        if (d == 0 || (num == -2147483648 && d == -1)) {
                            h.p_ip = op_ip; do_int(0u);
                        } else {
                            let q = num / d;
                            if (q < -32768 || q > 32767) {
                                h.p_ip = op_ip; do_int(0u);
                            } else {
                                let rem = num - q * d;
                                h.p_regs[0] = u32(q) & 0xFFFFu;
                                h.p_regs[2] = u32(rem) & 0xFFFFu;
                            }
                        }
                        cyc = 20u;
                    }
                }
            }

            // Group 4: 0xFE (INC/DEC r/m8)
            case 0xFEu: {
                decode_modrm();
                let saved_cf = h.p_flags & F_CF;
                if (h.g_reg == 0u) {
                    write_rm8(alu_op(0u, read_rm8(), 1u, false));
                    h.p_flags = (h.p_flags & ~F_CF) | saved_cf;
                } else if (h.g_reg == 1u) {
                    write_rm8(alu_op(5u, read_rm8(), 1u, false));
                    h.p_flags = (h.p_flags & ~F_CF) | saved_cf;
                }
            }

            // Group 5: 0xFF (INC/DEC/CALL/CALLF/JMP/JMPF/PUSH)
            case 0xFFu: {
                decode_modrm();
                switch (h.g_reg) {
                    case 0u: {
                        let saved_cf = h.p_flags & F_CF;
                        write_rm16(alu_op(0u, read_rm16(), 1u, true));
                        h.p_flags = (h.p_flags & ~F_CF) | saved_cf;
                    }
                    case 1u: {
                        let saved_cf = h.p_flags & F_CF;
                        write_rm16(alu_op(5u, read_rm16(), 1u, true));
                        h.p_flags = (h.p_flags & ~F_CF) | saved_cf;
                    }
                    case 2u: {
                        let call_dst = read_rm16();
                        push16(h.p_ip);
                        h.p_ip = call_dst;
                    }
                    case 3u: {
                        let nip = mem_r16(h.g_ea_base, h.g_ea_off);
                        let ncs = mem_r16(h.g_ea_base, (h.g_ea_off + 2u) & 0xFFFFu);
                        push16(h.p_sregs[1]);
                        push16(h.p_ip);
                        h.p_ip = nip;
                        set_sreg(1u, ncs);
                    }
                    case 4u: { h.p_ip = read_rm16(); }
                    case 5u: {
                        let nip = mem_r16(h.g_ea_base, h.g_ea_off);
                        let ncs = mem_r16(h.g_ea_base, (h.g_ea_off + 2u) & 0xFFFFu);
                        h.p_ip = nip;
                        set_sreg(1u, ncs);
                    }
                    case 6u, 7u: {
                        push16(read_rm16());
                    }
                    default: {}
                }
            }

            // 80286 Real-Mode 0x0F extended opcodes (SMSW)
            case 0x0Fu: {
                let op2 = fetch8();
                if (op2 == 0x01u) {
                    decode_modrm();
                    if (h.g_reg == 4u) {
                        // SMSW r/m16: 80286 Real Mode MSW (PE=0, reserved bits 15..4 = 1)
                        write_rm16(0xFFF0u);
                    } else {
                        h.p_ip = op_ip;
                        do_int(6u);
                    }
                } else {
                    h.p_ip = op_ip;
                    do_int(6u);
                }
            }

            default: {
                h.p_ip = op_ip;
                do_int(6u);
            }
        }
    }

    // Increment cached 64-bit instruction & cycle counters (zero global writes!)
    let old_inst = h.p_inst_lo;
    h.p_inst_lo = old_inst + 1u;
    if (h.p_inst_lo < old_inst) { h.p_inst_hi = h.p_inst_hi + 1u; }
    let old_cyc = h.p_cycles_lo;
    h.p_cycles_lo = old_cyc + cyc;
    if (h.p_cycles_lo < old_cyc) { h.p_cycles_hi = h.p_cycles_hi + 1u; }

    if (trap_pending) {
        do_int(1u);
    }

    return cyc;
}

// ============================================================================
// PIT & PC Speaker Per-Sample Update (48,000 Hz, operates on cached registers)
// ============================================================================
fn pit_step_sample(use_bitbang_accum: bool) -> f32 {
    // Advance PIT ticks for 1 audio sample: 1,193,182 / 48,000 = 24.857958333...
    let acc = h.p_pit_acc + 1193182u;
    let pit_ticks = acc / 48000u;
    h.p_pit_acc = acc - pit_ticks * 48000u;

    // Channel 0 (System Timer -> IRQ0)
    if (h.p_pit_c0 <= pit_ticks) {
        let r0 = max(h.p_pit_r0, 1u);
        h.p_pit_c0 = r0 - ((pit_ticks - h.p_pit_c0) % r0);
        pic_raise_irq(0u);
    } else {
        h.p_pit_c0 = h.p_pit_c0 - pit_ticks;
    }

    // Channel 1 (DRAM refresh counter)
    if (h.p_pit_c1 <= pit_ticks) {
        let r1 = max(h.p_pit_r1, 1u);
        h.p_pit_c1 = r1 - ((pit_ticks - h.p_pit_c1) % r1);
    } else {
        h.p_pit_c1 = h.p_pit_c1 - pit_ticks;
    }

    // Channel 2 (PC Speaker)
    let pulse = speaker_step(pit_ticks, h.p_port61, h.p_pit_m2, h.p_pit_r2,
                             h.p_pit_c2, h.p_pit2_period, h.p_pit_o2);
    h.p_pit_c2 = pulse.count;
    h.p_pit2_period = pulse.period;
    h.p_pit_o2 = pulse.level;
    var raw_sample = pulse.sample;
    if (use_bitbang_accum && (h.p_port61 & 1u) == 0u) {
        h.g_sample_cyc = h.g_cyc_per_sample;
        spk_flush_partial();
        raw_sample = clamp(h.g_spk_accum, 0.0, 1.0);
    }
    let centered = (raw_sample - 0.5) * 0.65;
    let hp = centered - h.p_spk_hp_x + 0.996 * h.p_spk_hp_y;
    h.p_spk_hp_x = centered;
    h.p_spk_hp_y = hp;
    let lp = h.p_spk_lp + 0.35 * (hp - h.p_spk_lp);
    h.p_spk_lp = lp;
    return clamp(lp, -0.95, 0.95);
}

// XT Set 1 make codes indexed by the browser's physical key IDs.
const XT_KEYS = array<u32, 99>(
    0x38u, 0xe038u, 0xe050u, 0xe04Bu, 0xe04Du, 0xe048u, 0x29u, 0x2Bu, // AltLeft
    0x0Eu, 0x1Au, 0x1Bu, 0x3Au, 0x33u, 0x1Du, 0xe01Du, 0xe053u, // Backspace
    0x0Bu, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u, 0x08u, // Digit0
    0x09u, 0x0Au, 0xe04Fu, 0x1Cu, 0x0Du, 0x01u, 0x3Bu, 0x44u, // Digit8
    0x57u, 0x58u, 0x3Cu, 0x3Du, 0x3Eu, 0x3Fu, 0x40u, 0x41u, // F11
    0x42u, 0x43u, 0xe047u, 0xe052u, 0x1Eu, 0x30u, 0x2Eu, 0x20u, // F8
    0x12u, 0x21u, 0x22u, 0x23u, 0x17u, 0x24u, 0x25u, 0x26u, // KeyE
    0x32u, 0x31u, 0x18u, 0x19u, 0x10u, 0x13u, 0x1Fu, 0x14u, // KeyM
    0x16u, 0x2Fu, 0x11u, 0x2Du, 0x15u, 0x2Cu, 0x0Cu, 0x45u, // KeyU
    0x52u, 0x4Fu, 0x50u, 0x51u, 0x4Bu, 0x4Cu, 0x4Du, 0x47u, // Numpad0
    0x48u, 0x49u, 0x4Eu, 0x53u, 0xe035u, 0xe01Cu, 0x37u, 0x4Au, // Numpad8
    0xe051u, 0xe049u, 0x34u, 0x28u, 0x46u, 0x27u, 0x2Au, 0x36u, // PageDown
    0x35u, 0x39u, 0x0Fu, // Slash
);

fn ingest_key(event: u32) {
    if event < 256u { kbd_push(event); return; }
    if event == 1024u {
        kbd_push(0x1du); kbd_push(0x38u); kbd_push(0x53u);
        kbd_push(0xd3u); kbd_push(0xb8u); kbd_push(0x9du);
        return;
    }
    let code = XT_KEYS[event & 255u];
    if code > 255u { kbd_push(0xe0u); }
    kbd_push(code | ((event & 512u) >> 2u));
}

fn bcd(value: u32) -> u32 {
    return (value / 10u) * 16u + value % 10u;
}

fn ingest_host_input() {
    st.rtc_ymd = (bcd(inp.year / 100u) << 24u) | (bcd(inp.year % 100u) << 16u)
               | (bcd(inp.month) << 8u) | bcd(inp.day);
    st.rtc_hms = (bcd(inp.hour) << 16u) | (bcd(inp.minute) << 8u) | bcd(inp.second);
    st.rtc_dow = inp.weekday + 1u;
    st.vga_frame_counter = st.pace.frame;
    st.pace.frame++;
    // Sample the previous presentation once, after both CRTC bytes settle.
    let start = (st.vga_cr[12] << 8u) | st.vga_cr[13];
    if (start != st.display_start) {
        st.display_start = start;
        st.display_changes++;
    }

    st.floppy_sectors = inp.floppy_bytes / 512u;
    st.floppy_heads = 2u;
    st.floppy_cyls = select(80u, 40u, st.floppy_sectors == 720u);
    switch st.floppy_sectors {
        case 720u, 1440u: { st.floppy_spt = 9u; }
        case 2400u: { st.floppy_spt = 15u; }
        case 5760u: { st.floppy_spt = 36u; }
        default: { st.floppy_spt = 18u; }
    }
    st.hdd_sectors = inp.hdd_bytes / 512u;
    st.hdd_spt = 63u;
    st.hdd_heads = 16u;
    st.hdd_cyls = select(0u, max(1u, st.hdd_sectors / (63u * 16u)), st.hdd_sectors > 0u);
    st.boot_drive = inp.boot_drive;

    let kc = min(inp.kbd_count, 32u);
    for (var i: u32 = 0u; i < kc; i = i + 1u) {
        ingest_key(inp.keys[i]);
    }

    var dx: i32 = 0;
    var dy: i32 = 0;
    if (inp.mouse_mode == 1u) {
        dx = inp.mouse_dx;
        dy = inp.mouse_dy;
        st.mouse_x = clamp(st.mouse_x + dx, st.mouse_min_x, st.mouse_max_x);
        st.mouse_y = clamp(st.mouse_y + dy, st.mouse_min_y, st.mouse_max_y);
    } else if (inp.mouse_has_move != 0u) {
        let span_x = max(st.mouse_max_x - st.mouse_min_x, 1);
        let span_y = max(st.mouse_max_y - st.mouse_min_y, 1);
        let nx = st.mouse_min_x + i32((inp.mouse_abs_x * u32(span_x)) / 65535u);
        let ny = st.mouse_min_y + i32((inp.mouse_abs_y * u32(span_y)) / 65535u);
        dx = nx - st.mouse_x;
        dy = ny - st.mouse_y;
        st.mouse_x = clamp(nx, st.mouse_min_x, st.mouse_max_x);
        st.mouse_y = clamp(ny, st.mouse_min_y, st.mouse_max_y);
    }

    st.mouse_mickey_x = st.mouse_mickey_x + dx;
    st.mouse_mickey_y = st.mouse_mickey_y + dy;

    let new_btn = inp.mouse_buttons & 7u;
    let old_btn = st.mouse_prev_buttons & 7u;
    st.mouse_buttons = new_btn;
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        let mask = 1u << b;
        if ((old_btn & mask) == 0u && (new_btn & mask) != 0u) {
            st.mouse_press_cnt[b] = st.mouse_press_cnt[b] + 1u;
            st.mouse_press_x[b] = st.mouse_x;
            st.mouse_press_y[b] = st.mouse_y;
        }
        if ((old_btn & mask) != 0u && (new_btn & mask) == 0u) {
            st.mouse_rel_cnt[b] = st.mouse_rel_cnt[b] + 1u;
            st.mouse_rel_x[b] = st.mouse_x;
            st.mouse_rel_y[b] = st.mouse_y;
        }
    }

    if (dx != 0 || dy != 0 || new_btn != old_btn) {
        send_ms_serial_mouse_packet(dx, dy, new_btn);
    }
    st.mouse_prev_buttons = new_btn;
}

// ============================================================================
// Pure Inlined Fast-Path Helpers (value-only params, zero global/workgroup I/O)
// ============================================================================
fn fast_alu_flags(alu: u32, a_in: u32, b_in: u32, is16: bool, flags_in: u32) -> vec2<u32> {
    let mask = select(0xFFu, 0xFFFFu, is16);
    let sign = select(0x80u, 0x8000u, is16);
    let a = a_in & mask;
    let b = b_in & mask;
    let cf_in = flags_in & F_CF;
    var res: u32 = 0u;
    var cf: bool = false;
    var of_f: bool = false;
    var af: bool = false;

    switch (alu) {
        case 0u: {
            let full = a + b;
            res = full & mask;
            cf = full > mask;
            of_f = (((a ^ res) & (b ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        case 1u: { res = a | b; }
        case 2u: {
            let full = a + b + cf_in;
            res = full & mask;
            cf = full > mask;
            of_f = (((a ^ res) & (b ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        case 3u: {
            let full = i32(a) - i32(b) - i32(cf_in);
            res = u32(full) & mask;
            cf = full < 0;
            of_f = (((a ^ b) & (a ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        case 4u: { res = a & b; }
        case 5u, 7u: {
            res = (a - b) & mask;
            cf = a < b;
            of_f = (((a ^ b) & (a ^ res)) & sign) != 0u;
            af = ((a ^ b ^ res) & 0x10u) != 0u;
        }
        default: { res = a ^ b; }
    }

    let f = (flags_in & ~(F_SF | F_ZF | F_PF | F_CF | F_OF | F_AF))
          | select(0u, F_SF, (res & sign) != 0u)
          | select(0u, F_ZF, res == 0u)
          | select(0u, F_PF, (countOneBits(res & 0xFFu) & 1u) == 0u)
          | select(0u, F_CF, cf)
          | select(0u, F_OF, of_f)
          | select(0u, F_AF, af);
    return vec2<u32>(res, f);
}

fn fast_eval_cc(cc: u32, f: u32) -> bool {
    let cf = (f & F_CF) != 0u;
    let zf = (f & F_ZF) != 0u;
    let sf = (f & F_SF) != 0u;
    let of_f = (f & F_OF) != 0u;
    let pf = (f & F_PF) != 0u;
    var res: bool = false;
    switch ((cc >> 1u) & 7u) {
        case 0u: { res = of_f; }
        case 1u: { res = cf; }
        case 2u: { res = zf; }
        case 3u: { res = cf || zf; }
        case 4u: { res = sf; }
        case 5u: { res = pf; }
        case 6u: { res = sf != of_f; }
        default: { res = zf || (sf != of_f); }
    }
    return select(res, !res, (cc & 1u) != 0u);
}

// ============================================================================
// Compact Fast-Path Memory / Register / Lazy-Flag Helpers
// ============================================================================
fn fm_r8(p: u32) -> u32 {
    return (mem[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFu;
}
fn fm_w8(p: u32, v: u32) {
    let wi = p >> 2u;
    let sh = (p & 3u) * 8u;
    mem[wi] = (mem[wi] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
    inval_code_page(p);
}
fn fm_r16(p: u32) -> u32 {
    let wi = p >> 2u;
    let bp = p & 3u;
    if (bp <= 2u) { return (mem[wi] >> (bp * 8u)) & 0xFFFFu; }
    return (mem[wi] >> 24u) | ((mem[wi + 1u] & 0xFFu) << 8u);
}
fn fm_w16(p: u32, v: u32) {
    let wi = p >> 2u;
    let bp = p & 3u;
    if (bp <= 2u) {
        let sh = bp * 8u;
        mem[wi] = (mem[wi] & ~(0xFFFFu << sh)) | ((v & 0xFFFFu) << sh);
        inval_code_page(p);
    } else {
        mem[wi] = (mem[wi] & 0x00FFFFFFu) | ((v & 0xFFu) << 24u);
        mem[wi + 1u] = (mem[wi + 1u] & 0xFFFFFF00u) | ((v >> 8u) & 0xFFu);
        inval_code_page(p);
        inval_code_page(p + 1u);
    }
}
fn fvga13_w8(off: u32, v: u32) {
    let voff = off & 0xFFFCu;
    let sh = (off & 3u) * 8u;
    vga_vram[voff] = (vga_vram[voff] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
}
fn fvga13_w16(off: u32, v: u32) {
    let voff = off & 0xFFFCu;
    let bp = off & 3u;
    if (bp <= 2u) {
        let sh = bp * 8u;
        vga_vram[voff] = (vga_vram[voff] & ~(0xFFFFu << sh)) | ((v & 0xFFFFu) << sh);
    } else {
        vga_vram[voff] = (vga_vram[voff] & 0x00FFFFFFu) | ((v & 0xFFu) << 24u);
        let nvo = (voff + 4u) & 0xFFFCu;
        vga_vram[nvo] = (vga_vram[nvo] & 0xFFFFFF00u) | ((v >> 8u) & 0xFFu);
    }
}
fn fr8(idx: u32) -> u32 {
    let r = h.p_regs[idx & 3u];
    return select(r & 0xFFu, (r >> 8u) & 0xFFu, idx >= 4u);
}
fn fw8(idx: u32, v: u32) {
    let ri = idx & 3u;
    let r = h.p_regs[ri];
    h.p_regs[ri] = select((r & 0xFF00u) | (v & 0xFFu), (r & 0x00FFu) | ((v & 0xFFu) << 8u), idx >= 4u);
}
fn f_ea(mod_f: u32, rm_f: u32, ib: u32, seg_ovr: i32, ds_b: u32, ss_b: u32) -> vec3<u32> {
    if (mod_f == 0u && rm_f == 6u) {
        var base = ds_b;
        if (seg_ovr >= 0) { base = h.p_sbase[u32(seg_ovr)]; }
        return vec3<u32>(base, (ib >> 16u) & 0xFFFFu, 4u);
    }
    var off: u32 = 0u;
    var base: u32 = ds_b;
    switch (rm_f) {
        case 0u: { off = h.p_regs[3] + h.p_regs[6]; }
        case 1u: { off = h.p_regs[3] + h.p_regs[7]; }
        case 2u: { off = h.p_regs[5] + h.p_regs[6]; base = ss_b; }
        case 3u: { off = h.p_regs[5] + h.p_regs[7]; base = ss_b; }
        case 4u: { off = h.p_regs[6]; }
        case 5u: { off = h.p_regs[7]; }
        case 6u: { off = h.p_regs[5]; base = ss_b; }
        default: { off = h.p_regs[3]; }
    }
    if (seg_ovr >= 0) { base = h.p_sbase[u32(seg_ovr)]; }
    var ilen: u32 = 2u;
    if (mod_f == 1u) {
        let d8 = (ib >> 16u) & 0xFFu;
        off = off + select(d8, d8 | 0xFF00u, (d8 & 0x80u) != 0u);
        ilen = 3u;
    } else if (mod_f == 2u) {
        off = off + ((ib >> 16u) & 0xFFFFu);
        ilen = 4u;
    }
    return vec3<u32>(base, off & 0xFFFFu, ilen);
}
fn mat_lf(lf_kind: u32, lf_op: u32, lf_a: u32, lf_b: u32, lf_cf_in: u32, flags: u32) -> u32 {
    let is16 = (lf_kind == 2u) || (lf_kind == 4u);
    let fl_in = (flags & ~F_CF) | lf_cf_in;
    let af = fast_alu_flags(lf_op, lf_a, lf_b, is16, fl_in);
    return select(af.y, (af.y & ~F_CF) | lf_cf_in, lf_kind >= 3u);
}

// ============================================================================
// High-Speed Contiguous 16-Case switch(op >> 4u) Fast Burst + Lazy Flags
// Covers ~99% of real DOS/game instructions without calling cpu_step()
// ============================================================================
fn run_fast_burst(frem: u32, max_insts: u32) -> vec2<u32> {
    var ip = h.p_ip;
    var flags = h.p_flags;
    var cs_base = h.p_sbase[1];
    let ss_base = h.p_sbase[2];
    var ds_base = h.p_sbase[3];
    let is_m13 = ((st.vga_sr[4] & 0x08u) != 0u) && ((st.vga_sr[2] & 0x0Fu) == 0x0Fu) && (((st.vga_gc[6] >> 2u) & 3u) <= 1u);
    var fcyc: u32 = 0u;
    var finsts: u32 = 0u;
    // Lazy flags: 0=none, 1=alu8, 2=alu16, 3=incdec8, 4=incdec16
    var lf_kind: u32 = 0u;
    var lf_op: u32 = 0u;
    var lf_a: u32 = 0u;
    var lf_b: u32 = 0u;
    var lf_res: u32 = 0u;
    var lf_cf_in: u32 = 0u;

    while (fcyc < frem && finsts < max_insts) {
        if (ip >= 0xFFF8u) { break; }
        let iaddr0 = (cs_base + ip) & 0xFFFFFu;
        if ((iaddr0 >= 0x9FFF8u && iaddr0 < 0xC0000u) || iaddr0 >= 0xFFFF8u) { break; }
        let wi0 = iaddr0 >> 2u;
        let sh0 = (iaddr0 & 3u) * 8u;
        var ib = mem[wi0];
        if (sh0 != 0u) { ib = (ib >> sh0) | (mem[(wi0 + 1u) & 0x3FFFFu] << (32u - sh0)); }
        var op = ib & 0xFFu;
        var seg_ovr: i32 = -1;
        var pfx_len: u32 = 0u;
        if (op == 0x26u || op == 0x2Eu || op == 0x36u || op == 0x3Eu) {
            seg_ovr = i32((op >> 3u) & 3u);
            pfx_len = 1u;
            let i1 = (cs_base + ip + 1u) & 0xFFFFFu;
            let wi1 = i1 >> 2u;
            let sh1 = (i1 & 3u) * 8u;
            ib = mem[wi1];
            if (sh1 != 0u) { ib = (ib >> sh1) | (mem[(wi1 + 1u) & 0x3FFFFu] << (32u - sh1)); }
            op = ib & 0xFFu;
            if (op == 0x26u || op == 0x2Eu || op == 0x36u || op == 0x3Eu || op == 0xF0u || op == 0xF2u) { break; }
        }

        var cold: bool = false;
        var do_alu: u32 = 0u;
        var alu_op_c: u32 = 0u;
        var alu_a: u32 = 0u;
        var alu_b: u32 = 0u;
        var wb_kind: u32 = 0u;
        var wb_dst: u32 = 0u;

        switch (op >> 4u) {
            case 0u, 1u, 2u, 3u: {
                let sub = op & 7u;
                if (sub < 4u) {
                    let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                    let is16 = (sub & 1u) != 0u; let to_reg = (sub & 2u) != 0u;
                    alu_op_c = (op >> 3u) & 7u; do_alu = select(1u, 2u, is16);
                    var rmv: u32 = 0u; var ilen: u32 = 2u; var eap: u32 = 0u;
                    if (mf == 3u) {
                        if (is16) { rmv = h.p_regs[rmf]; } else { rmv = fr8(rmf); }
                    } else {
                        let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base);
                        eap = (ea.x + ea.y) & 0xFFFFFu; ilen = ea.z;
                        if (is16) {
                            if (ea.y == 0xFFFFu || ((!to_reg && alu_op_c != 7u && eap >= 0x9FFFFu) || (eap >= 0x9FFFFu && eap < 0xC0000u) || eap >= 0xFFFFFu)) { cold = true; break; }
                            rmv = fm_r16(eap);
                        } else {
                            if ((!to_reg && alu_op_c != 7u && eap >= 0xA0000u) || (eap >= 0xA0000u && eap < 0xC0000u)) { cold = true; break; }
                            rmv = fm_r8(eap);
                        }
                    }
                    let rv = select(fr8(rf), h.p_regs[rf], is16);
                    if (to_reg) {
                        alu_a = rv; alu_b = rmv;
                        if (alu_op_c != 7u) { wb_kind = select(1u, 2u, is16); wb_dst = rf; }
                    } else {
                        alu_a = rmv; alu_b = rv;
                        if (alu_op_c != 7u) {
                            if (mf == 3u) { wb_kind = select(1u, 2u, is16); wb_dst = rmf; }
                            else { wb_kind = select(3u, 4u, is16); wb_dst = eap; }
                        }
                    }
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                } else if (sub < 6u) {
                    let is16 = (sub == 5u); alu_op_c = (op >> 3u) & 7u; do_alu = select(1u, 2u, is16);
                    if (is16) { alu_a = h.p_regs[0]; alu_b = (ib >> 8u) & 0xFFFFu; ip = (ip + pfx_len + 3u) & 0xFFFFu; }
                    else { alu_a = h.p_regs[0] & 0xFFu; alu_b = (ib >> 8u) & 0xFFu; ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                    if (alu_op_c != 7u) { wb_kind = select(1u, 2u, is16); wb_dst = 0u; }
                    fcyc += 3u;
                } else if (op == 0x06u || op == 0x0Eu || op == 0x16u || op == 0x1Eu) {
                    let nsp = (h.p_regs[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                    if (nsp == 0xFFFFu || p >= 0x9FFFFu) { cold = true; break; }
                    fm_w16(p, h.p_sregs[(op >> 3u) & 3u]); h.p_regs[4] = nsp;
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
                } else if (op == 0x07u || op == 0x1Fu) {
                    let sp = h.p_regs[4]; let p = (ss_base + sp) & 0xFFFFFu;
                    if (sp == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { cold = true; break; }
                    let v = fm_r16(p); h.p_regs[4] = (sp + 2u) & 0xFFFFu;
                    let sr = (op >> 3u) & 3u; h.p_sregs[sr] = v; let b = v << 4u; h.p_sbase[sr] = b;
                    if (sr == 3u) { ds_base = b; }
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
                } else { cold = true; }
            }
            case 4u: {
                let idx = op & 7u; alu_op_c = select(0u, 5u, op >= 0x48u); alu_a = h.p_regs[idx]; alu_b = 1u;
                do_alu = 4u; wb_kind = 2u; wb_dst = idx; ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
            }
            case 5u: {
                let idx = op & 7u;
                if (op < 0x58u) {
                    let nsp = (h.p_regs[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                    if (nsp == 0xFFFFu || p >= 0x9FFFFu) { cold = true; break; }
                    fm_w16(p, h.p_regs[idx]); h.p_regs[4] = nsp;
                } else {
                    let sp = h.p_regs[4]; let p = (ss_base + sp) & 0xFFFFFu;
                    if (sp == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { cold = true; break; }
                    h.p_regs[4] = (sp + 2u) & 0xFFFFu; h.p_regs[idx] = fm_r16(p);
                }
                ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
            }
            case 7u: {
                let b = (ib >> 8u) & 0xFFu; ip = (ip + pfx_len + 2u) & 0xFFFFu;
                var taken = false;
                if (op == 0x74u || op == 0x75u) {
                    let zf = select((flags & F_ZF) != 0u, lf_res == 0u, lf_kind != 0u);
                    taken = select(zf, !zf, op == 0x75u);
                } else {
                    if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); lf_kind = 0u; }
                    taken = fast_eval_cc(op & 0xFu, flags);
                }
                if (taken) { ip = (ip + select(b, b | 0xFF00u, (b & 0x80u) != 0u)) & 0xFFFFu; fcyc += 6u; } else { fcyc += 3u; }
            }
            case 8u: {
                let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                var ilen: u32 = 2u; var eap: u32 = 0u; var eao: u32 = 0u;
                if (mf != 3u) {
                    let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base);
                    eap = (ea.x + ea.y) & 0xFFFFFu; eao = ea.y; ilen = ea.z;
                    let m13_ok = is_m13 && ((op == 0x88u && eap >= 0xA0000u && eap < 0xB0000u) || (op == 0x89u && eao != 0xFFFFu && eap >= 0xA0000u && eap <= 0xAFFFEu));
                    if (op != 0x8Du && !m13_ok && (eao == 0xFFFFu || (eap >= 0x9FFFFu && eap < 0xC0000u) || eap >= 0xFFFFFu)) { cold = true; break; }
                }
                if (op >= 0x88u && op <= 0x8Bu) {
                    let is16 = (op & 1u) != 0u; let to_reg = (op & 2u) != 0u;
                    if (to_reg) {
                        var v: u32 = 0u;
                        if (mf == 3u) { if (is16) { v = h.p_regs[rmf]; } else { v = fr8(rmf); } }
                        else { if (is16) { v = fm_r16(eap); } else { v = fm_r8(eap); } }
                        if (is16) { h.p_regs[rf] = v; } else { fw8(rf, v); }
                    } else {
                        let v = select(fr8(rf), h.p_regs[rf], is16);
                        if (mf == 3u) { if (is16) { h.p_regs[rmf] = v; } else { fw8(rmf, v); } }
                        else if (is_m13 && eap >= 0xA0000u && eap < 0xB0000u && (!is16 || eap <= 0xAFFFEu)) {
                            if (is16) { fvga13_w16(eap - 0xA0000u, v); } else { fvga13_w8(eap - 0xA0000u, v); }
                            h.p_3da_polls = 0u; h.p_idle_polls = 0u;
                        } else {
                            if ((is16 && eap >= 0x9FFFFu) || (!is16 && eap >= 0xA0000u)) { cold = true; break; }
                            if (is16) { fm_w16(eap, v); } else { fm_w8(eap, v); }
                        }
                    }
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                } else if (op <= 0x83u) {
                    let is16 = (op & 1u) != 0u; let imml = select(1u, 2u, op == 0x81u);
                    alu_op_c = rf; do_alu = select(1u, 2u, is16);
                    if (mf != 3u && alu_op_c != 7u && ((is16 && eap >= 0x9FFFFu) || (!is16 && eap >= 0xA0000u))) { cold = true; break; }
                    var imm: u32 = 0u;
                    if (ilen + imml <= 4u) { imm = (ib >> (ilen * 8u)) & select(0xFFu, 0xFFFFu, imml == 2u); }
                    else { let ima = (cs_base + ip + pfx_len + ilen) & 0xFFFFFu; if (imml == 2u) { imm = fm_r16(ima); } else { imm = fm_r8(ima); } }
                    if (op == 0x83u) { imm = select(imm, imm | 0xFF00u, (imm & 0x80u) != 0u); }
                    alu_b = imm;
                    if (mf == 3u) {
                        if (is16) { alu_a = h.p_regs[rmf]; } else { alu_a = fr8(rmf); }
                        if (alu_op_c != 7u) { wb_kind = select(1u, 2u, is16); wb_dst = rmf; }
                    } else {
                        if (is16) { alu_a = fm_r16(eap); } else { alu_a = fm_r8(eap); }
                        if (alu_op_c != 7u) { wb_kind = select(3u, 4u, is16); wb_dst = eap; }
                    }
                    ip = (ip + pfx_len + ilen + imml) & 0xFFFFu; fcyc += 3u;
                } else if (op == 0x84u || op == 0x85u) {
                    let is16 = (op == 0x85u); alu_op_c = 4u; do_alu = select(1u, 2u, is16);
                    if (mf == 3u) { if (is16) { alu_a = h.p_regs[rmf]; } else { alu_a = fr8(rmf); } }
                    else { if (is16) { alu_a = fm_r16(eap); } else { alu_a = fm_r8(eap); } }
                    alu_b = select(fr8(rf), h.p_regs[rf], is16);
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                } else if (op == 0x8Du && mf != 3u) {
                    h.p_regs[rf] = eao; ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                } else if (op == 0x8Cu) {
                    let sv = h.p_sregs[rf & 3u];
                    if (mf == 3u) { h.p_regs[rmf] = sv; } else { if (eap >= 0x9FFFFu) { cold = true; break; } fm_w16(eap, sv); }
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                } else if (op == 0x8Eu && (rf & 3u) != 2u) {
                    let sr = rf & 3u; var v: u32 = 0u;
                    if (mf == 3u) { v = h.p_regs[rmf]; } else { v = fm_r16(eap); }
                    h.p_sregs[sr] = v; let b = v << 4u; h.p_sbase[sr] = b;
                    if (sr == 3u) { ds_base = b; } else if (sr == 1u) { cs_base = b; }
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                } else if (op == 0x8Fu) {
                    let sp = h.p_regs[4]; let sp_p = (ss_base + sp) & 0xFFFFFu;
                    if (sp == 0xFFFFu || (sp_p >= 0x9FFFFu && sp_p < 0xC0000u) || sp_p >= 0xFFFFFu) { cold = true; break; }
                    if (mf != 3u && eap >= 0x9FFFFu) { cold = true; break; }
                    let v = fm_r16(sp_p); h.p_regs[4] = (sp + 2u) & 0xFFFFu;
                    if (mf == 3u) { h.p_regs[rmf] = v; } else { fm_w16(eap, v); }
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 4u;
                } else { cold = true; }
            }
            case 9u: {
                if (op <= 0x97u) {
                    if (op != 0x90u) { let idx = op & 7u; let t = h.p_regs[0]; h.p_regs[0] = h.p_regs[idx]; h.p_regs[idx] = t; }
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0x98u) {
                    let al = h.p_regs[0] & 0xFFu;
                    h.p_regs[0] = select(al, al | 0xFF00u, (al & 0x80u) != 0u);
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0x99u) {
                    h.p_regs[2] = select(0u, 0xFFFFu, (h.p_regs[0] & 0x8000u) != 0u);
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0x9Cu) {
                    let nsp = (h.p_regs[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                    if (nsp == 0xFFFFu || p >= 0x9FFFFu) { cold = true; break; }
                    if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); lf_kind = 0u; }
                    fm_w16(p, (flags & FLAGS_VALID_MASK) | FLAGS_FIXED_ON); h.p_regs[4] = nsp;
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
                } else { cold = true; }
            }
            case 10u: {
                if (op <= 0xA3u) {
                    let off = (ib >> 8u) & 0xFFFFu; var base = ds_base; if (seg_ovr >= 0) { base = h.p_sbase[u32(seg_ovr)]; }
                    let p = (base + off) & 0xFFFFFu; let is16 = (op & 1u) != 0u; let is_w = op >= 0xA2u;
                    if (is16) {
                        if (off == 0xFFFFu || (is_w && p >= 0x9FFFFu) || (!is_w && ((p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu))) { cold = true; break; }
                        if (is_w) { fm_w16(p, h.p_regs[0]); } else { h.p_regs[0] = fm_r16(p); }
                    } else {
                        if ((is_w && p >= 0xA0000u) || (!is_w && p >= 0xA0000u && p < 0xC0000u)) { cold = true; break; }
                        if (is_w) { fm_w8(p, h.p_regs[0] & 0xFFu); } else { h.p_regs[0] = (h.p_regs[0] & 0xFF00u) | fm_r8(p); }
                    }
                    ip = (ip + pfx_len + 3u) & 0xFFFFu; fcyc += 4u;
                } else if (op == 0xA4u || op == 0xA5u) {
                    let si = h.p_regs[6]; let di = h.p_regs[7]; let is16 = (op == 0xA5u);
                    var sb = ds_base; if (seg_ovr >= 0) { sb = h.p_sbase[u32(seg_ovr)]; }
                    let ps = (sb + si) & 0xFFFFFu; let pd = (h.p_sbase[0] + di) & 0xFFFFFu;
                    if (is16) { if (si == 0xFFFFu || di == 0xFFFFu || (ps >= 0x9FFFFu && ps < 0xC0000u) || ps >= 0xFFFFFu || pd >= 0x9FFFFu) { cold = true; break; } fm_w16(pd, fm_r16(ps)); }
                    else { if ((ps >= 0xA0000u && ps < 0xC0000u) || pd >= 0xA0000u) { cold = true; break; } fm_w8(pd, fm_r8(ps)); }
                    let df = (flags & F_DF) != 0u; let stp = select(1u, 2u, is16);
                    h.p_regs[6] = select(si + stp, si - stp, df) & 0xFFFFu; h.p_regs[7] = select(di + stp, di - stp, df) & 0xFFFFu;
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
                } else if (op == 0xA8u || op == 0xA9u) {
                    let is16 = (op == 0xA9u); alu_op_c = 4u; do_alu = select(1u, 2u, is16);
                    if (is16) { alu_a = h.p_regs[0]; alu_b = (ib >> 8u) & 0xFFFFu; ip = (ip + pfx_len + 3u) & 0xFFFFu; }
                    else { alu_a = h.p_regs[0] & 0xFFu; alu_b = (ib >> 8u) & 0xFFu; ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                    fcyc += 3u;
                } else if (op == 0xAAu || op == 0xABu) {
                    let di = h.p_regs[7]; let is16 = (op == 0xABu); let pd = (h.p_sbase[0] + di) & 0xFFFFFu;
                    if (is_m13 && pd >= 0xA0000u && pd < 0xB0000u && (!is16 || (di != 0xFFFFu && pd <= 0xAFFFEu))) {
                        if (is16) { fvga13_w16(pd - 0xA0000u, h.p_regs[0]); } else { fvga13_w8(pd - 0xA0000u, h.p_regs[0] & 0xFFu); }
                        h.p_3da_polls = 0u; h.p_idle_polls = 0u;
                    } else if (is16) {
                        if (di == 0xFFFFu || pd >= 0x9FFFFu) { cold = true; break; }
                        fm_w16(pd, h.p_regs[0]);
                    } else {
                        if (pd >= 0xA0000u) { cold = true; break; }
                        fm_w8(pd, h.p_regs[0] & 0xFFu);
                    }
                    let stp = select(1u, 2u, is16);
                    h.p_regs[7] = select(di + stp, di - stp, (flags & F_DF) != 0u) & 0xFFFFu;
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
                } else if (op == 0xACu || op == 0xADu) {
                    let si = h.p_regs[6]; let is16 = (op == 0xADu); var sb = ds_base; if (seg_ovr >= 0) { sb = h.p_sbase[u32(seg_ovr)]; }
                    let ps = (sb + si) & 0xFFFFFu;
                    if (is16) { if (si == 0xFFFFu || (ps >= 0x9FFFFu && ps < 0xC0000u) || ps >= 0xFFFFFu) { cold = true; break; } h.p_regs[0] = fm_r16(ps); }
                    else { if (ps >= 0xA0000u && ps < 0xC0000u) { cold = true; break; } h.p_regs[0] = (h.p_regs[0] & 0xFF00u) | fm_r8(ps); }
                    let stp = select(1u, 2u, is16);
                    h.p_regs[6] = select(si + stp, si - stp, (flags & F_DF) != 0u) & 0xFFFFu;
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 4u;
                } else { cold = true; }
            }
            case 11u: {
                if (op < 0xB8u) { fw8(op & 7u, (ib >> 8u) & 0xFFu); ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                else { h.p_regs[op & 7u] = (ib >> 8u) & 0xFFFFu; ip = (ip + pfx_len + 3u) & 0xFFFFu; }
                fcyc += 2u;
            }
            case 12u: {
                if (op == 0xC2u || op == 0xC3u) {
                    let sp = h.p_regs[4]; let p = (ss_base + sp) & 0xFFFFFu;
                    if (sp == 0xFFFFu || (p >= 0x9FFFFu && p < 0xC0000u) || p >= 0xFFFFFu) { cold = true; break; }
                    let ret_ip = fm_r16(p);
                    h.p_regs[4] = (sp + 2u + select(0u, (ib >> 8u) & 0xFFFFu, op == 0xC2u)) & 0xFFFFu;
                    ip = ret_ip; fcyc += 6u;
                } else if (op == 0xC4u || op == 0xC5u) {
                    let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                    if (mf == 3u) { cold = true; break; }
                    let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base); let eap = (ea.x + ea.y) & 0xFFFFFu;
                    if (ea.y >= 0xFFFDu || (eap >= 0x9FFFDu && eap < 0xC0000u) || eap >= 0xFFFFDu) { cold = true; break; }
                    let off_v = fm_r16(eap); let seg_v = fm_r16((eap + 2u) & 0xFFFFFu);
                    h.p_regs[rf] = off_v; let sr = select(0u, 3u, op == 0xC5u);
                    h.p_sregs[sr] = seg_v; let b = seg_v << 4u; h.p_sbase[sr] = b;
                    if (sr == 3u) { ds_base = b; }
                    ip = (ip + pfx_len + ea.z) & 0xFFFFu; fcyc += 5u;
                } else if (op == 0xC6u || op == 0xC7u) {
                    let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                    if (rf != 0u) { cold = true; break; }
                    let is16 = (op == 0xC7u); let imml = select(1u, 2u, is16);
                    var ilen: u32 = 2u; var eap: u32 = 0u; var m13_dst: bool = false;
                    if (mf != 3u) {
                        let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base);
                        eap = (ea.x + ea.y) & 0xFFFFFu; ilen = ea.z;
                        m13_dst = is_m13 && eap >= 0xA0000u && eap < 0xB0000u && (!is16 || (ea.y != 0xFFFFu && eap <= 0xAFFFEu));
                        if (!m13_dst && (ea.y == 0xFFFFu || (is16 && eap >= 0x9FFFFu) || (!is16 && eap >= 0xA0000u))) { cold = true; break; }
                    }
                    var imm: u32 = 0u;
                    if (ilen + imml <= 4u) { imm = (ib >> (ilen * 8u)) & select(0xFFu, 0xFFFFu, is16); }
                    else { let ima = (cs_base + ip + pfx_len + ilen) & 0xFFFFFu; if (is16) { imm = fm_r16(ima); } else { imm = fm_r8(ima); } }
                    if (mf == 3u) { if (is16) { h.p_regs[rmf] = imm; } else { fw8(rmf, imm); } }
                    else if (m13_dst) {
                        if (is16) { fvga13_w16(eap - 0xA0000u, imm); } else { fvga13_w8(eap - 0xA0000u, imm); }
                        h.p_3da_polls = 0u; h.p_idle_polls = 0u;
                    } else { if (is16) { fm_w16(eap, imm); } else { fm_w8(eap, imm); } }
                    ip = (ip + pfx_len + ilen + imml) & 0xFFFFu; fcyc += 3u;
                } else if (op == 0xCDu) {
                    let sp = h.p_regs[4]; let nsp = (sp - 6u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                    if (sp < 6u || p + 6u > 0xA0000u) { cold = true; break; }
                    let vec = (ib >> 8u) & 0xFFu;
                    h.p_3da_polls = 0u;
                    if (vec == 0x16u) {
                        let ah = (h.p_regs[0] >> 8u) & 0xFFu;
                        if ((ah == 0x01u || ah == 0x11u) && (flags & F_IF) != 0u) {
                            if (fm_r16(0x41Au) == fm_r16(0x41Cu)) {
                                h.p_idle_polls = h.p_idle_polls + 1u;
                                if (h.p_idle_polls >= 8u) {
                                    h.p_io_sync = 3u;
                                    cold = true;
                                    break;
                                }
                            } else {
                                h.p_idle_polls = 0u;
                            }
                        }
                    } else if (vec != 0x1Au && vec != 0x28u) {
                        h.p_idle_polls = 0u;
                    }
                    if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); lf_kind = 0u; }
                    let ret_ip = (ip + pfx_len + 2u) & 0xFFFFu;
                    fm_w16(p + 4u, (flags & FLAGS_VALID_MASK) | FLAGS_FIXED_ON);
                    fm_w16(p + 2u, h.p_sregs[1]);
                    fm_w16(p, ret_ip);
                    h.p_regs[4] = nsp; flags = flags & ~(F_IF | F_TF);
                    ip = fm_r16(vec * 4u); let ncs = fm_r16(vec * 4u + 2u);
                    h.p_sregs[1] = ncs; cs_base = ncs << 4u; h.p_sbase[1] = cs_base;
                    fcyc += 12u;
                } else if (op == 0xCFu) {
                    let sp = h.p_regs[4]; let p = (ss_base + sp) & 0xFFFFFu;
                    if (sp > 0xFFF9u || p + 6u > 0xA0000u) { cold = true; break; }
                    let nip = fm_r16(p); let ncs = fm_r16(p + 2u); let nfl = (fm_r16(p + 4u) & FLAGS_VALID_MASK) | FLAGS_FIXED_ON;
                    if ((nfl & F_TF) != 0u || ((nfl & F_IF) != 0u && (h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) != 0u)) { cold = true; break; }
                    h.p_regs[4] = (sp + 6u) & 0xFFFFu;
                    ip = nip; h.p_sregs[1] = ncs; cs_base = ncs << 4u; h.p_sbase[1] = cs_base; flags = nfl; lf_kind = 0u;
                    fcyc += 10u;
                } else { cold = true; }
            }
            case 13u: {
                if (op >= 0xD0u && op <= 0xD3u) {
                    let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                    let is16 = (op & 1u) != 0u;
                    let bits = select(8u, 16u, is16);
                    let cnt = select(1u, h.p_regs[1] & 0x1Fu, op >= 0xD2u);
                    if (rf == 2u || rf == 3u || cnt >= bits) { cold = true; break; }
                    var v: u32 = 0u; var ilen: u32 = 2u; var eap: u32 = 0u;
                    if (mf == 3u) {
                        if (is16) { v = h.p_regs[rmf]; } else { v = fr8(rmf); }
                    } else {
                        let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base); eap = (ea.x + ea.y) & 0xFFFFFu; ilen = ea.z;
                        if (ea.y == 0xFFFFu || (is16 && eap >= 0x9FFFFu) || (!is16 && eap >= 0xA0000u)) { cold = true; break; }
                        if (is16) { v = fm_r16(eap); } else { v = fm_r8(eap); }
                    }
                    if (cnt != 0u) {
                        if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); lf_kind = 0u; }
                        let mask = select(0xFFu, 0xFFFFu, is16);
                        let sign = select(0x80u, 0x8000u, is16);
                        let top = bits - 1u;
                        var res: u32 = 0u;
                        if (rf == 4u || rf == 6u) {
                            let cf = (v >> (bits - cnt)) & 1u;
                            res = (v << cnt) & mask;
                            flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF)) | select(0u,F_SF,(res&sign)!=0u) | select(0u,F_ZF,res==0u) | select(0u,F_PF,(countOneBits(res&0xFFu)&1u)==0u) | select(0u,F_CF,cf!=0u) | select(0u,F_OF,(((res>>top)^cf)&1u)!=0u);
                        } else if (rf == 5u) {
                            let cf = (v >> (cnt - 1u)) & 1u;
                            res = v >> cnt;
                            flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF)) | select(0u,F_SF,(res&sign)!=0u) | select(0u,F_ZF,res==0u) | select(0u,F_PF,(countOneBits(res&0xFFu)&1u)==0u) | select(0u,F_CF,cf!=0u) | select(0u,F_OF,(v&sign)!=0u);
                        } else if (rf == 7u) {
                            let cf = (v >> (cnt - 1u)) & 1u;
                            let sfill = select(0u, mask << (bits - cnt), (v & sign) != 0u);
                            res = ((v >> cnt) | sfill) & mask;
                            flags = (flags & ~(F_SF|F_ZF|F_PF|F_CF|F_OF|F_AF)) | select(0u,F_SF,(res&sign)!=0u) | select(0u,F_ZF,res==0u) | select(0u,F_PF,(countOneBits(res&0xFFu)&1u)==0u) | select(0u,F_CF,cf!=0u);
                        } else if (rf == 0u) {
                            res = ((v << cnt) | (v >> (bits - cnt))) & mask;
                            let cf = res & 1u;
                            flags = (flags & ~(F_CF|F_OF)) | select(0u,F_CF,cf!=0u) | select(0u,F_OF,(((res>>top)^cf)&1u)!=0u);
                        } else {
                            res = ((v >> cnt) | (v << (bits - cnt))) & mask;
                            let cf = (res >> top) & 1u;
                            flags = (flags & ~(F_CF|F_OF)) | select(0u,F_CF,cf!=0u) | select(0u,F_OF,(((res>>top)^(res>>(top-1u)))&1u)!=0u);
                        }
                        if (mf == 3u) {
                            if (is16) { h.p_regs[rmf] = res; } else { fw8(rmf, res); }
                        } else {
                            if (is16) { fm_w16(eap, res); } else { fm_w8(eap, res); }
                        }
                    }
                    ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u + cnt;
                } else { cold = true; }
            }
            case 14u: {
                if (op <= 0xE3u) {
                    let b = (ib >> 8u) & 0xFFu; let rel = select(b, b | 0xFF00u, (b & 0x80u) != 0u);
                    ip = (ip + pfx_len + 2u) & 0xFFFFu;
                    if (op == 0xE3u) { if (h.p_regs[1] == 0u) { ip = (ip + rel) & 0xFFFFu; } }
                    else {
                        let cx = (h.p_regs[1] - 1u) & 0xFFFFu; h.p_regs[1] = cx;
                        let zf = select((flags & F_ZF) != 0u, lf_res == 0u, lf_kind != 0u);
                        if (cx != 0u && (op == 0xE2u || select(!zf, zf, op == 0xE1u))) { ip = (ip + rel) & 0xFFFFu; }
                    }
                    fcyc += 4u;
                } else if (op == 0xE8u) {
                    let nsp = (h.p_regs[4] - 2u) & 0xFFFFu; let p = (ss_base + nsp) & 0xFFFFFu;
                    if (nsp == 0xFFFFu || p >= 0x9FFFFu) { cold = true; break; }
                    let ret_ip = (ip + pfx_len + 3u) & 0xFFFFu; fm_w16(p, ret_ip);
                    h.p_regs[4] = nsp; ip = (ret_ip + ((ib >> 8u) & 0xFFFFu)) & 0xFFFFu; fcyc += 6u;
                } else if (op == 0xE9u) {
                    ip = (ip + pfx_len + 3u + ((ib >> 8u) & 0xFFFFu)) & 0xFFFFu; fcyc += 5u;
                } else if (op == 0xEBu) {
                    let b = (ib >> 8u) & 0xFFu;
                    ip = (ip + pfx_len + 2u + select(b, b | 0xFF00u, (b & 0x80u) != 0u)) & 0xFFFFu; fcyc += 4u;
                } else { cold = true; }
            }
            case 15u: {
                if (op == 0xF8u || op == 0xF9u) {
                    if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); lf_kind = 0u; }
                    if (op == 0xF8u) { flags = flags & ~F_CF; } else { flags = flags | F_CF; }
                    ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0xFAu) {
                    flags = flags & ~F_IF; ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0xFBu) {
                    if ((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) != 0u) { cold = true; break; }
                    flags = flags | F_IF; ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0xFCu) {
                    flags = flags & ~F_DF; ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0xFDu) {
                    flags = flags | F_DF; ip = (ip + pfx_len + 1u) & 0xFFFFu; fcyc += 2u;
                } else if (op == 0xF3u) {
                    let sub = (ib >> 8u) & 0xFFu; let cx = h.p_regs[1];
                    if (sub == 0xA4u || sub == 0xA5u) {
                        let is16 = (sub == 0xA5u); let stp = select(1u, 2u, is16);
                        if (cx == 0u) { ip = (ip + pfx_len + 2u) & 0xFFFFu; fcyc += 2u; }
                        else {
                            let df = (flags & F_DF) != 0u; let si = h.p_regs[6]; let di = h.p_regs[7];
                            var sb = ds_base; if (seg_ovr >= 0) { sb = h.p_sbase[u32(seg_ovr)]; }
                            let db = h.p_sbase[0];
                            let batch = min(cx, min(256u, max(1u, (frem - fcyc) / 3u)));
                            let nb = batch * stp; let ps0 = (sb + si) & 0xFFFFFu; let pd0 = (db + di) & 0xFFFFFu;
                            if (!df && (si + nb <= 0x10000u) && (di + nb <= 0x10000u) && (ps0 + nb <= 0xA0000u) && (pd0 + nb <= 0xA0000u) && (pd0 >= ps0 + nb || ps0 >= pd0 + nb || pd0 <= ps0)) {
                                if (((ps0 | pd0 | nb) & 3u) == 0u) {
                                    let wc = nb >> 2u; let sw = ps0 >> 2u; let dw = pd0 >> 2u;
                                    for (var i: u32 = 0u; i < wc; i = i + 1u) { mem[dw + i] = mem[sw + i]; }
                                    inval_code_range(pd0, nb);
                                } else if (is16) {
                                    for (var i: u32 = 0u; i < batch; i = i + 1u) { fm_w16(pd0 + i * 2u, fm_r16(ps0 + i * 2u)); }
                                } else {
                                    for (var i: u32 = 0u; i < batch; i = i + 1u) { fm_w8(pd0 + i, fm_r8(ps0 + i)); }
                                }
                                h.p_regs[6] = (si + nb) & 0xFFFFu; h.p_regs[7] = (di + nb) & 0xFFFFu;
                                h.p_regs[1] = (cx - batch) & 0xFFFFu;
                                if (cx == batch) { ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                                fcyc += batch * 3u;
                            } else if (!df && is_m13 && (si + nb <= 0x10000u) && (di + nb <= 0x10000u) && (ps0 + nb <= 0xA0000u) && pd0 >= 0xA0000u && (pd0 + nb <= 0xB0000u)) {
                                let doff = pd0 - 0xA0000u;
                                if (((ps0 | doff | nb) & 3u) == 0u) {
                                    let wc = nb >> 2u; let sw = ps0 >> 2u;
                                    for (var i: u32 = 0u; i < wc; i = i + 1u) { vga_vram[doff + i * 4u] = mem[sw + i]; }
                                } else if (is16) {
                                    for (var i: u32 = 0u; i < batch; i = i + 1u) { fvga13_w16(doff + i * 2u, fm_r16(ps0 + i * 2u)); }
                                } else {
                                    for (var i: u32 = 0u; i < batch; i = i + 1u) { fvga13_w8(doff + i, fm_r8(ps0 + i)); }
                                }
                                h.p_3da_polls = 0u; h.p_idle_polls = 0u;
                                h.p_regs[6] = (si + nb) & 0xFFFFu; h.p_regs[7] = (di + nb) & 0xFFFFu;
                                h.p_regs[1] = (cx - batch) & 0xFFFFu;
                                if (cx == batch) { ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                                fcyc += batch * 3u;
                            } else { cold = true; }
                        }
                    } else if (sub == 0xAAu || sub == 0xABu) {
                        let is16 = (sub == 0xABu); let stp = select(1u, 2u, is16);
                        if (cx == 0u) { ip = (ip + pfx_len + 2u) & 0xFFFFu; fcyc += 2u; }
                        else {
                            let df = (flags & F_DF) != 0u; let di = h.p_regs[7]; let db = h.p_sbase[0];
                            let batch = min(cx, min(256u, max(1u, (frem - fcyc) / 3u)));
                            let nb = batch * stp; let pd0 = (db + di) & 0xFFFFFu;
                            if (!df && (di + nb <= 0x10000u) && (pd0 + nb <= 0xA0000u)) {
                                let ax = h.p_regs[0];
                                if (((pd0 | nb) & 3u) == 0u) {
                                    let b0 = ax & 0xFFu; let wv = select(b0 | (b0 << 8u) | (b0 << 16u) | (b0 << 24u), ax | (ax << 16u), is16);
                                    let wc = nb >> 2u; let dw = pd0 >> 2u;
                                    for (var i: u32 = 0u; i < wc; i = i + 1u) { mem[dw + i] = wv; }
                                    inval_code_range(pd0, nb);
                                } else if (is16) {
                                    for (var i: u32 = 0u; i < batch; i = i + 1u) { fm_w16(pd0 + i * 2u, ax); }
                                } else {
                                    for (var i: u32 = 0u; i < batch; i = i + 1u) { fm_w8(pd0 + i, ax & 0xFFu); }
                                }
                                h.p_regs[7] = (di + nb) & 0xFFFFu; h.p_regs[1] = (cx - batch) & 0xFFFFu;
                                if (cx == batch) { ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                                fcyc += batch * 3u;
                            } else if (!df && is_m13 && (di + nb <= 0x10000u) && pd0 >= 0xA0000u && (pd0 + nb <= 0xB0000u)) {
                                let ax = h.p_regs[0];
                                var off = pd0 - 0xA0000u;
                                var rem_b = nb;
                                if (is16) {
                                    let wv = ax | (ax << 16u);
                                    if (((off | rem_b) & 3u) == 0u) {
                                        for (var i: u32 = 0u; i < rem_b; i = i + 4u) { vga_vram[off + i] = wv; }
                                    } else {
                                        for (var i: u32 = 0u; i < batch; i = i + 1u) { fvga13_w16(off + i * 2u, ax); }
                                    }
                                } else {
                                    let b0 = ax & 0xFFu;
                                    let wv = b0 | (b0 << 8u) | (b0 << 16u) | (b0 << 24u);
                                    while (rem_b > 0u && (off & 3u) != 0u) { fvga13_w8(off, b0); off = off + 1u; rem_b = rem_b - 1u; }
                                    while (rem_b >= 4u) { vga_vram[off] = wv; off = off + 4u; rem_b = rem_b - 4u; }
                                    while (rem_b > 0u) { fvga13_w8(off, b0); off = off + 1u; rem_b = rem_b - 1u; }
                                }
                                h.p_3da_polls = 0u; h.p_idle_polls = 0u;
                                h.p_regs[7] = (di + nb) & 0xFFFFu; h.p_regs[1] = (cx - batch) & 0xFFFFu;
                                if (cx == batch) { ip = (ip + pfx_len + 2u) & 0xFFFFu; }
                                fcyc += batch * 3u;
                            } else { cold = true; }
                        }
                    } else { cold = true; }
                } else if (op == 0xF6u || op == 0xF7u) {
                    let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                    let is16 = (op == 0xF7u);
                    if (rf <= 3u) {
                        var v: u32 = 0u; var ilen: u32 = 2u; var eap: u32 = 0u;
                        if (mf == 3u) { if (is16) { v = h.p_regs[rmf]; } else { v = fr8(rmf); } }
                        else {
                            let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base); eap = (ea.x + ea.y) & 0xFFFFFu; ilen = ea.z;
                            if (ea.y == 0xFFFFu || (rf >= 2u && ((is16 && eap >= 0x9FFFFu) || (!is16 && eap >= 0xA0000u))) || (eap >= 0x9FFFFu && eap < 0xC0000u) || eap >= 0xFFFFFu) { cold = true; break; }
                            if (is16) { v = fm_r16(eap); } else { v = fm_r8(eap); }
                        }
                        if (rf <= 1u) {
                            let imml = select(1u, 2u, is16); var imm: u32 = 0u;
                            if (ilen + imml <= 4u) { imm = (ib >> (ilen * 8u)) & select(0xFFu, 0xFFFFu, is16); }
                            else { let ima = (cs_base + ip + pfx_len + ilen) & 0xFFFFFu; if (is16) { imm = fm_r16(ima); } else { imm = fm_r8(ima); } }
                            alu_op_c = 4u; alu_a = v; alu_b = imm; do_alu = select(1u, 2u, is16);
                            ip = (ip + pfx_len + ilen + imml) & 0xFFFFu;
                        } else if (rf == 2u) {
                            let nv = (~v) & select(0xFFu, 0xFFFFu, is16);
                            if (mf == 3u) { if (is16) { h.p_regs[rmf] = nv; } else { fw8(rmf, nv); } }
                            else { if (is16) { fm_w16(eap, nv); } else { fm_w8(eap, nv); } }
                            ip = (ip + pfx_len + ilen) & 0xFFFFu;
                        } else {
                            alu_op_c = 5u; alu_a = 0u; alu_b = v; do_alu = select(1u, 2u, is16);
                            if (mf == 3u) { wb_kind = select(1u, 2u, is16); wb_dst = rmf; } else { wb_kind = select(3u, 4u, is16); wb_dst = eap; }
                            ip = (ip + pfx_len + ilen) & 0xFFFFu;
                        }
                        fcyc += 3u;
                    } else { cold = true; }
                } else if (op == 0xFEu || op == 0xFFu) {
                    let m = (ib >> 8u) & 0xFFu; let mf = m >> 6u; let rf = (m >> 3u) & 7u; let rmf = m & 7u;
                    let is16 = (op == 0xFFu);
                    var ilen: u32 = 2u; var eap: u32 = 0u;
                    if (mf != 3u) {
                        let ea = f_ea(mf, rmf, ib, seg_ovr, ds_base, ss_base); eap = (ea.x + ea.y) & 0xFFFFFu; ilen = ea.z;
                        if (ea.y == 0xFFFFu || (eap >= 0x9FFFFu && eap < 0xC0000u) || eap >= 0xFFFFFu) { cold = true; break; }
                    }
                    if (rf <= 1u) {
                        alu_op_c = select(0u, 5u, rf == 1u); alu_b = 1u; do_alu = select(3u, 4u, is16);
                        if (mf == 3u) {
                            if (is16) { alu_a = h.p_regs[rmf]; wb_kind = 2u; } else { alu_a = fr8(rmf); wb_kind = 1u; }
                            wb_dst = rmf;
                        } else {
                            if ((is16 && eap >= 0x9FFFFu) || (!is16 && eap >= 0xA0000u)) { cold = true; break; }
                            if (is16) { alu_a = fm_r16(eap); wb_kind = 4u; } else { alu_a = fm_r8(eap); wb_kind = 3u; }
                            wb_dst = eap;
                        }
                        ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 3u;
                    } else if (is16 && rf == 6u) {
                        let nsp = (h.p_regs[4] - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                        if (nsp == 0xFFFFu || sp_p >= 0x9FFFFu) { cold = true; break; }
                        var v: u32 = 0u; if (mf == 3u) { v = h.p_regs[rmf]; } else { v = fm_r16(eap); }
                        fm_w16(sp_p, v); h.p_regs[4] = nsp; ip = (ip + pfx_len + ilen) & 0xFFFFu; fcyc += 4u;
                    } else if (is16 && (rf == 2u || rf == 4u)) {
                        var dst_ip: u32 = 0u; if (mf == 3u) { dst_ip = h.p_regs[rmf]; } else { dst_ip = fm_r16(eap); }
                        if (rf == 2u) {
                            let nsp = (h.p_regs[4] - 2u) & 0xFFFFu; let sp_p = (ss_base + nsp) & 0xFFFFFu;
                            if (nsp == 0xFFFFu || sp_p >= 0x9FFFFu) { cold = true; break; }
                            fm_w16(sp_p, (ip + pfx_len + ilen) & 0xFFFFu); h.p_regs[4] = nsp;
                        }
                        ip = dst_ip; fcyc += 5u;
                    } else { cold = true; }
                } else { cold = true; }
            }
            default: { cold = true; }
        }
        if (cold) { break; }

        if (do_alu != 0u) {
            let is16 = (do_alu == 2u) || (do_alu == 4u);
            let mask = select(0xFFu, 0xFFFFu, is16);
            var cf_in: u32 = 0u;
            if (alu_op_c == 2u || alu_op_c == 3u || do_alu >= 3u) {
                if (lf_kind >= 3u) {
                    cf_in = lf_cf_in;
                } else {
                    if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); lf_kind = 0u; }
                    cf_in = flags & F_CF;
                }
            }
            var res: u32 = 0u;
            switch (alu_op_c) {
                case 0u: { res = (alu_a + alu_b) & mask; }
                case 1u: { res = (alu_a | alu_b) & mask; }
                case 2u: { res = (alu_a + alu_b + cf_in) & mask; }
                case 3u: { res = (alu_a - alu_b - cf_in) & mask; }
                case 4u: { res = (alu_a & alu_b) & mask; }
                case 5u, 7u: { res = (alu_a - alu_b) & mask; }
                default: { res = (alu_a ^ alu_b) & mask; }
            }
            lf_kind = do_alu; lf_op = alu_op_c; lf_a = alu_a; lf_b = alu_b; lf_res = res; lf_cf_in = cf_in;
            if (wb_kind == 2u) { h.p_regs[wb_dst] = res; }
            else if (wb_kind == 1u) { fw8(wb_dst, res); }
            else if (wb_kind == 4u) { fm_w16(wb_dst, res); }
            else if (wb_kind == 3u) { fm_w8(wb_dst, res); }
        }
        finsts = finsts + 1u;
    }

    if (lf_kind != 0u) { flags = mat_lf(lf_kind, lf_op, lf_a, lf_b, lf_cf_in, flags); }
    h.p_ip = ip;
    h.p_flags = flags;
    if (finsts >= 16u) {
        h.p_3da_polls = 0u;
    }
    if (finsts > 0u) {
        let oi = h.p_inst_lo;
        h.p_inst_lo = oi + finsts;
        if (h.p_inst_lo < oi) { h.p_inst_hi = h.p_inst_hi + 1u; }
        let oc = h.p_cycles_lo;
        h.p_cycles_lo = oc + fcyc;
        if (h.p_cycles_lo < oc) { h.p_cycles_hi = h.p_cycles_hi + 1u; }
    }
    return vec2<u32>(fcyc, finsts);
}

// ============================================================================
// Main GPU Compute Entrypoint — 1 Thread Emulates Entire IBM PC Hardware
// ============================================================================
@compute @workgroup_size(1, 1, 1)
fn main() {
    if (inp.reset_request != 0u) {
        pc_reset();
    }

    load_hot_state();

    if (inp.is_first_dispatch != 0u) {
        ingest_host_input();
    }

    h.g_cyc_per_sample = max(inp.cycles_per_sample, 20u);
    let cps = h.g_cyc_per_sample;
    let num_samples = min(inp.dispatch_samples, 2048u);
    let audio_base = inp.audio_offset;

    var s: u32 = 0u;
    while (s < num_samples) {
        let rem = num_samples - s;
        let bitbang = (h.p_port61 & 3u) == 2u;
        let spk_tone = (h.p_port61 & 3u) == 3u;
        let has_io_q = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head) || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);

        var block: u32 = 1u;
        if (!bitbang && !has_io_q && h.p_pit_c0 > 26u) {
            let safe_pit = (h.p_pit_c0 - 1u) / 25u;
            let max_blk = select(32u, 8u, spk_tone);
            block = min(rem, max(1u, min(max_blk, safe_pit)));
        }

        if (h.p_kbd_delay > 0u || h.p_kbd_tail != h.p_kbd_head) { kbd_pump(); }
        if (h.p_uart_rx_tail != h.p_uart_rx_head) { uart_pump(); }

        // O(1) HLT idle skip when no IRQ can wake the CPU in this block
        if (h.p_halted != 0u && pic_pending_irq() < 0) {
            for (var k: u32 = 0u; k < block; k = k + 1u) {
                let sample = pit_step_sample(false);
                let out_idx = audio_base + s + k;
                if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            }
            s = s + block;
            h.p_vga_beam = (h.p_vga_beam + block) % 800u;
            continue;
        }

        h.g_sample_cyc = 0u;
        if (bitbang) {
            h.g_spk_accum = 0.0;
            h.g_spk_last_cyc = 0u;
            h.p_spk_last_level = spk_instant_level();
        }

        let tgt_cyc = block * cps;
        var blk_cyc: u32 = 0u;
        var s_done: u32 = block;
        var safety: u32 = block * 128u;
        let orig_p61 = h.p_port61;
        h.p_io_sync = 0u;

        while (blk_cyc < tgt_cyc && safety > 0u) {
            let can_fast = (h.p_halted == 0u)
                        && (h.p_inhibit_irq == 0u)
                        && ((h.p_flags & F_TF) == 0u)
                        && (((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) == 0u) || ((h.p_flags & F_IF) == 0u));
            if (can_fast) {
                let fr = run_fast_burst(tgt_cyc - blk_cyc, safety);
                blk_cyc = blk_cyc + fr.x;
                safety = safety - fr.y;
                if (h.p_io_sync >= 2u) {
                    s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                    break;
                }
                if (blk_cyc >= tgt_cyc || safety == 0u) { break; }
            }

            // Cold fallback: execute 1 full instruction via cpu_step()
            safety = safety - 1u;
            h.g_sample_cyc = blk_cyc;
            let step_c = cpu_step();
            blk_cyc = blk_cyc + step_c;
            h.g_sample_cyc = blk_cyc;

            if (h.p_disk_cmd_req != 0u) {
                let cmd = h.p_disk_cmd_req & 0xFFu;
                h.p_disk_cmd_req = 0u;
                disk_exec_cmd(cmd);
            }
            if (h.p_reset_req != 0u) {
                h.p_reset_req = 0u;
                pc_reset();
                load_hot_state();
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
            if (h.p_halted != 0u && pic_pending_irq() < 0) {
                break;
            }
            if (h.p_io_sync >= 2u) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
            if (block > 1u && (h.p_port61 != orig_p61 || h.p_io_sync != 0u)) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
        }

        if (bitbang) {
            let sample = pit_step_sample(true);
            let out_idx = audio_base + s;
            if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            s = s + 1u;
            h.p_vga_beam = (h.p_vga_beam + 1u) % 800u;
        } else {
            for (var k: u32 = 0u; k < s_done; k = k + 1u) {
                let sample = pit_step_sample(false);
                let out_idx = audio_base + s + k;
                if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            }
            s = s + s_done;
            h.p_vga_beam = (h.p_vga_beam + s_done) % 800u;
        }

        // O(1) VSync (sync=2) & INT 16h keyboard idle (sync=3) spin-wait skip:
        // Advance PIT/audio sample-accurately to the next VBlank edge or IRQ0 tick
        if (h.p_io_sync >= 2u) {
            let sync_mode = h.p_io_sync;
            h.p_io_sync = 0u;
            h.p_3da_polls = 0u;
            h.p_idle_polls = 0u;
            if (s < num_samples && !bitbang) {
                let has_q2 = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head) || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);
                if (!has_q2 && pic_pending_irq() < 0 && h.p_pit_c0 > 26u) {
                    let safe_pit = (h.p_pit_c0 - 1u) / 25u;
                    var skip = min(num_samples - s, safe_pit);
                    if (sync_mode == 2u) {
                        let dist_edge = select(800u - h.p_vga_beam, 750u - h.p_vga_beam, h.p_vga_beam < 750u);
                        skip = min(skip, dist_edge);
                    }
                    for (var k: u32 = 0u; k < skip; k = k + 1u) {
                        let sample = pit_step_sample(false);
                        let out_idx = audio_base + s + k;
                        if (out_idx < 4096u) { audio_out[out_idx] = sample; }
                    }
                    s = s + skip;
                    h.p_vga_beam = (h.p_vga_beam + skip) % 800u;
                }
            }
        }
    }

    save_hot_state();
}

// ============================================================================
// Stage 3: GPU Indirect-Dispatch Split-Pipeline Entry Points
// (cold_init -> [compile_page -> fast_main -> cold_step] x N -> cold_finish)
// ============================================================================

fn is_cpu_hot_eligible() -> bool {
    let bitbang = (h.p_port61 & 3u) == 2u;
    let has_io_q = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head)
                || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);
    let irq_ready = ((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) != 0u) && ((h.p_flags & F_IF) != 0u);
    let pc = (h.p_sbase[1] + h.p_ip) & 0xFFFFFu;
    let near_edge = (h.p_ip >= 0xFFF8u) || (pc < 0x600u) || (pc >= 0x9FFF8u && pc < 0xC0000u) || (pc >= 0xFFFF8u);
    return (h.p_halted == 0u) && (h.p_inhibit_irq == 0u) && ((h.p_flags & F_TF) == 0u)
        && !irq_ready && !bitbang && !has_io_q && !near_edge;
}

fn is_next_op_known_cold() -> bool {
    let pc = (h.p_sbase[1] + h.p_ip) & 0xFFFFFu;
    let op = fm_r8(pc);
    if (op >= 0xE4u && op <= 0xE7u) {
        let port = fm_r8(pc + 1u);
        if (op == 0xE4u && port == 0x61u) { return false; }
        if (op == 0xE6u && (port == 0x20u || port == 0x61u)) { return false; }
        return true;
    }
    if (op == 0xF4u || op == 0x9Du || op == 0xF0u || (op == 0xF2u && fm_r8(pc + 1u) != 0xAEu)) { return true; }
    if (op == 0xEDu) {
        let port = h.p_regs[2];
        return !(port == 0x510u || port == 0x512u || port == 0x514u || port == 0x516u || port == 0x518u
              || port == 0x530u || port == 0x532u || port == 0x534u || port == 0x536u);
    }
    if (op == 0xECu) {
        let port = h.p_regs[2];
        return (port != 0x3DAu && port != 0x3BAu && port != 0x3C9u && port != 0x3CFu && port != 0x201u && port != 0x388u);
    }
    if (op == 0xEEu || op == 0xEFu) {
        let port = h.p_regs[2];
        if op == 0xEFu && port >= 0x530u && port <= 0x536u && (port & 1u) == 0u { return false; }
        return (port != 0x3C4u && port != 0x3C5u && port != 0x3CEu && port != 0x3CFu
             && port != 0x3D4u && port != 0x3D5u && port != 0x3B4u && port != 0x3B5u
             && port != 0x3C0u && port != 0x3C7u && port != 0x3C8u && port != 0x3C9u);
    }
    if (op == 0x0Fu || op == 0xCCu || op == 0xCEu) { return true; }
    if (op == 0x27u || op == 0x2Fu || op == 0x37u || op == 0x3Fu || op == 0xE0u || op == 0xE1u) { return true; }
    if ((op >= 0xD4u && op <= 0xD7u) || op == 0xA6u || op == 0xA7u || op == 0xAEu || op == 0xAFu) { return true; }
    if (op == 0x69u || op == 0x6Bu || (op >= 0x6Cu && op <= 0x6Fu)) { return true; }
    return false;
}

// Let fast_exec resume a live byte-copy stream across a packet or IRQ.
fn needs_decode_page(pc: u32, pg: u32) -> bool {
    if (st.page_valid[pg >> 5u] & (1u << (pg & 31u))) != 0u { return false; }
    let op = fm_r8(pc);
    return op != 0x8Au && op != 0xCBu && !(op == 0x26u && fm_r8(pc + 1u) == 0x88u);
}

fn route_next_init(s: u32, num_samples: u32) {
    if (s >= num_samples) {
        st.fs_state = 0u;
        st.fs_block_rem_cyc = 0u;
        ind_cf.comp_x = 0u; ind_fast.x = 0u; ind_cold.x = 0u; ind_cf.fin_x = 0u;
        return;
    }
    if (is_cpu_hot_eligible() && !is_next_op_known_cold()) {
        let pc = (h.p_sbase[1] + h.p_ip) & 0xFFFFFu;
        let pg = pc >> 12u;
        if needs_decode_page(pc, pg) {
            st.comp_page = pg;
            st.fs_state = 3u;
            ind_cf.comp_x = 64u; ind_fast.x = 0u; ind_cold.x = 0u; ind_cf.fin_x = 1u;
        } else {
            st.fs_state = 1u;
            ind_cf.comp_x = 0u; ind_fast.x = 1u; ind_cold.x = 0u; ind_cf.fin_x = 1u;
        }
    } else {
        st.fs_state = 2u;
        ind_cf.comp_x = 0u; ind_fast.x = 0u; ind_cold.x = 1u; ind_cf.fin_x = 1u;
    }
}

fn route_next_step(s: u32, num_samples: u32) {
    if (s >= num_samples) {
        st.fs_state = 0u;
        st.fs_block_rem_cyc = 0u;
        ind_cf.comp_x = 0u; ind_fast.x = 0u; ind_cf.fin_x = 0u;
        return;
    }
    if (is_cpu_hot_eligible() && !is_next_op_known_cold()) {
        let pc = (h.p_sbase[1] + h.p_ip) & 0xFFFFFu;
        let pg = pc >> 12u;
        if needs_decode_page(pc, pg) {
            st.comp_page = pg;
            st.fs_state = 3u;
            ind_cf.comp_x = 64u; ind_fast.x = 0u; ind_cf.fin_x = 1u;
        } else {
            st.fs_state = 1u;
            ind_cf.comp_x = 0u; ind_fast.x = 1u; ind_cf.fin_x = 1u;
        }
    } else {
        st.fs_state = 2u;
        ind_cf.comp_x = 0u; ind_fast.x = 0u; ind_cf.fin_x = 1u;
    }
}

fn do_io_sync_skip(s_in: u32, num_samples: u32, audio_base: u32, bitbang: bool, vga_crossed: bool) -> u32 {
    var s = s_in;
    if (h.p_io_sync >= 2u) {
        let sync_mode = h.p_io_sync;
        h.p_io_sync = 0u;
        h.p_3da_polls = 0u;
        h.p_idle_polls = 0u;
        if (s < num_samples && !bitbang) {
            let has_q2 = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head)
                      || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);
            if (!has_q2 && pic_pending_irq() < 0 && h.p_pit_c0 > 26u) {
                let safe_pit = (h.p_pit_c0 - 1u) / 25u;
                var skip = min(num_samples - s, safe_pit);
                if (sync_mode == 2u) {
                    let dist_edge = select(800u - h.p_vga_beam, 750u - h.p_vga_beam, h.p_vga_beam < 750u);
                    skip = select(min(skip, dist_edge), 0u, vga_crossed);
                }
                for (var k: u32 = 0u; k < skip; k = k + 1u) {
                    let sample = pit_step_sample(false);
                    let out_idx = audio_base + s + k;
                    if (out_idx < 4096u) { audio_out[out_idx] = sample; }
                }
                s = s + skip;
                h.p_vga_beam = (h.p_vga_beam + skip) % 800u;
            }
        }
    }
    return s;
}

// Once per packet, before cold_init overwrites the previous dispatch results.
struct Pacing {
    slots: u32, clock: u32, throttle: u32, spare: u32,
    elapsed: f32, completed: u32,
    prev_cycles: u32, used: u32, planned: u32,
    frame: u32, profile_age: u32, retry: u32, rebuild: u32,
    has_pipeline: u32, confirmed: u32, low: u32, profile_display: u32,
}

const PROFILE_META = 0x1c0000u;
const START_PROFILE = 1u;
const EARLY_PROBE = 2u;
const FULL_PROBE = 3u;
const REBUILD_PROBE = 4u;

fn profile_request() -> u32 {
    // Host phases: idle, profiling, compiling, full pipeline, compact pipeline.
    let phase = inp.phase;
    if phase == 2u { return 0u; }
    if phase == 1u {
        st.pace.has_pipeline = 0u;
        st.pace.profile_age++;
        let age = st.pace.profile_age;
        // Page flips distinguish a repeating workload from a loading loop.
        let flips = st.display_changes - st.pace.profile_display;
        let window = select(25u, select(48u, 18u, flips >= 2u), st.pace.rebuild != 0u);
        if age >= 96u || (age >= window && mem[PROFILE_META] >= 120000u) {
            st.pace.retry = 24u;
            return select(FULL_PROBE, REBUILD_PROBE, st.pace.rebuild != 0u);
        }
        if st.pace.rebuild == 0u && (age == 12u || age == 24u || age == 48u) {
            return EARLY_PROBE;
        }
        return 0u;
    }
    let compact = phase == 4u;
    if phase >= 3u && st.pace.has_pipeline == 0u {
        st.pace.has_pipeline = 1u;
        st.pace.retry = select(6u, 3u, compact);
    }
    if st.pace.retry > 1u {
        st.pace.retry--;
        return 0u;
    }
    if phase >= 3u {
        let translated = mem[PROFILE_META + 2u];
        let total = mem[PROFILE_META + 3u];
        mem[PROFILE_META + 2u] = 0u;
        mem[PROFILE_META + 3u] = 0u;
        let low = translated == 0u || translated * 2u < total;
        if !low || st.pace.low == 0u {
            st.pace.low = u32(low);
            st.pace.retry = select(30u, 10u, compact);
            if low { st.pace.retry = select(15u, 6u, compact); }
            else { st.pace.confirmed = 1u; }
            return 0u;
        }
    }
    st.pace.rebuild = u32(phase >= 3u && st.pace.confirmed == 0u);
    st.pace.has_pipeline = 0u;
    st.pace.low = 0u;
    st.pace.confirmed = 0u;
    st.pace.profile_age = 0u;
    st.pace.profile_display = st.display_changes;
    return START_PROFILE;
}

fn reset_window() {
    st.pace.completed = 0u;
    st.pace.elapsed = 0.0;
    st.pace.planned = 0u;
    st.pace.used = 0u;
}

fn auto_clock(boost: bool) -> u32 {
    let audio = inp.audio != 0u;
    let low = inp.low_audio != 0u;
    let ready = st.pace.confirmed != 0u;
    let ceiling = select(480u, 800u, ready);
    var rate = f32(st.pace.clock);
    if rate == 0.0 || inp.reset_speed != 0u {
        reset_window();
        return 80u;
    }
    if inp.audio_drop != 0u {
        st.pace.throttle = 2u;
        rate = max(20.0, floor(rate * select(0.65, 0.9, ready && inp.audio_drop == 1u)));
    }
    if boost && !low {
        reset_window();
        return min(ceiling, u32(round(rate * 2.05)));
    }
    let service = inp.service_ms / f32(max(1u, inp.completions));
    // Paired completions can make one packet look expensive. Average them
    // during compilation and playback while the queue has time to recover.
    let urgent = inp.audio_drop == 2u || inp.backlog_ms > 115.0 || (!ready && service > 48.0);
    if service > 30.0 && audio && (urgent || (!ready && (low || (inp.phase != 2u && inp.backlog_ms > 35.0)))) {
        reset_window();
        return max(20u, u32(floor(rate * max(0.4, 16.666667 / service))));
    }
    st.pace.elapsed += inp.service_ms;
    st.pace.completed += inp.completions;
    if !ready {
        st.pace.used += st.cycles_lo - st.pace.prev_cycles;
        st.pace.planned += st.fs_cps * st.fs_num_samples;
    }
    if st.pace.completed < 5u { return u32(rate); }
    let idle = st.pace.used * 3u < st.pace.planned;
    let ms = st.pace.elapsed / f32(st.pace.completed);
    reset_window();
    if idle && rate >= 80.0 { return 80u; }
    if st.pace.throttle > 0u { st.pace.throttle--; }
    let behind = low || inp.backlog_ms > 50.0 || (!audio && inp.queued_ms > 50.0);
    let goal = select(select(16.666667, 17.25, ready), select(14.0, 15.0, ready && !low), behind);
    let scale = goal / max(1.0, ms);
    let limit = select(1.2, 1.0, low || st.pace.throttle > 0u);
    let minimum = select(select(0.8, 0.5, ms > 30.0), 0.88, ready && audio);
    let ratio = clamp(select(1.0 + 0.46 * (scale - 1.0), scale, behind), minimum, limit);
    if abs(ratio - 1.0) <= 0.02 { return u32(rate); }
    return u32(clamp(round(rate * ratio), select(32.0, 20.0, audio), f32(ceiling)));
}

fn pace_packet() {
    let was_ready = st.pace.confirmed != 0u;
    ind_cf.request = profile_request();
    // Count consecutive packets that finish without cold_finish. Leave
    // room for interrupt bursts and react immediately to a spill.
    if st.pace.slots == 0u { st.pace.slots = 30u; }
    if st.pace.confirmed != 0u || st.pace.rebuild != 0u {
        if ind_cf.fin_x != 0u {
            st.pace.slots = clamp(st.pace.slots + 10u, 22u, 92u);
            st.pace.spare = 0u;
        } else {
            st.pace.spare++;
            if st.pace.spare >= 12u {
                st.pace.slots = max(select(18u, 12u, st.pace.confirmed != 0u), st.pace.slots - 2u);
                st.pace.spare = 0u;
            }
        }
    } else if inp.cycles_per_sample == 0u {
        st.pace.slots = clamp(select(st.pace.slots - 2u, st.pace.slots + 8u, ind_cf.fin_x != 0u), 18u, 92u);
    }
    ind_cf.slots = st.pace.slots;
    ind_cf.confirmed = st.pace.confirmed;
    if inp.cycles_per_sample == 0u {
        st.pace.clock = auto_clock(!was_ready && st.pace.confirmed != 0u);
    }
    st.pace.prev_cycles = st.cycles_lo;
    ind_cf.clock = st.pace.clock;
    ind_cf.samples = select(800u, 640u, inp.cycles_per_sample == 0u && st.pace.confirmed != 0u);
}

@compute @workgroup_size(1, 1, 1)
fn cold_init() {
    if (inp.reset_request != 0u) {
        pc_reset();
    }
    load_hot_state();
    if (inp.is_first_dispatch != 0u) {
        ingest_host_input();
    }

    if inp.phase != 5u && inp.is_first_dispatch != 0u { pace_packet(); }
    let cps = max(select(inp.cycles_per_sample, st.pace.clock, inp.cycles_per_sample == 0u), 20u);
    let num_samples = min(inp.dispatch_samples, 2048u);
    h.g_cyc_per_sample = cps;

    st.fs_s = 0u;
    st.fs_num_samples = num_samples;
    st.fs_audio_base = inp.audio_offset;
    st.fs_cps = cps;
    st.fs_block_rem_cyc = 0u;
    st.fs_block_samples = 0u;
    st.fs_block_cyc_done = 0u;
    st.fs_bitbang = 0u;
    st.fs_orig_p61 = h.p_port61;

    ind_cf.comp_y = 1u; ind_cf.comp_z = 1u;
    ind_cf.fin_y = 1u;  ind_cf.fin_z = 1u;
    ind_fast.y = 1u;     ind_fast.z = 1u;
    ind_cold.y = 1u;    ind_cold.z = 1u;

    save_hot_state();
    route_next_init(0u, num_samples);
}

@compute @workgroup_size(32)
fn cold_step(@builtin(local_invocation_index) lane: u32) {
    let run = lane == 0u && st.fs_s < st.fs_num_samples && st.fs_state == 2u;
    if run { run_cold_step(); }
    let bank = workgroupUniformLoad(&remap);
    if bank.x != 0u {
        storageBarrier();
        copy_ems_frame(bank, lane, 32u);
        storageBarrier();
    }
    // Routing can fetch the next opcode from the newly mapped bank.
    if run { route_next_step(st.fs_s, st.fs_num_samples); }
}

fn run_cold_step() {
    var s = st.fs_s;
    let num_samples = st.fs_num_samples;
    defer_ems = true;
    load_hot_state();
    let audio_base = st.fs_audio_base;
    let cps = st.fs_cps;
    h.g_cyc_per_sample = cps;

    if (st.fs_block_rem_cyc > 0u) {
        // Resuming mid-block after fast_main exited on a cold instruction
        let block = st.fs_block_samples;
        var blk_cyc = st.fs_block_cyc_done;
        let tgt_cyc = blk_cyc + st.fs_block_rem_cyc;
        let orig_p61 = h.p_port61;
        var s_done = block;
        var finish_blk = false;
        h.p_io_sync = 0u;

        // Finish short runs of port programming in one sample. A return
        // after every OUT can exhaust the dispatch budget mid-packet.
        let op = fm_r8((h.p_sbase[1] + h.p_ip) & 0xFFFFFu);
        let port_io = (op & 0xF4u) == 0xE4u;
        var cold_budget: u32 = select(32u, 1024u, !is_cpu_hot_eligible());
        while (blk_cyc < tgt_cyc && cold_budget > 0u) {
            if (cold_budget > 32u) {
                let can_fast = (h.p_halted == 0u) && (h.p_inhibit_irq == 0u) && ((h.p_flags & F_TF) == 0u)
                            && (((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) == 0u) || ((h.p_flags & F_IF) == 0u));
                if (can_fast) {
                    let fr = run_fast_burst(tgt_cyc - blk_cyc, cold_budget);
                    blk_cyc = blk_cyc + fr.x;
                    cold_budget = cold_budget - fr.y;
                    if (h.p_io_sync >= 2u) {
                        s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                        finish_blk = true;
                        break;
                    }
                    if (blk_cyc >= tgt_cyc || cold_budget == 0u) { finish_blk = (blk_cyc >= tgt_cyc); break; }
                }
            }
            cold_budget = cold_budget - 1u;
            h.g_sample_cyc = blk_cyc;
            let step_c = cpu_step();
            blk_cyc = blk_cyc + step_c;
            h.g_sample_cyc = blk_cyc;

            if (h.p_disk_cmd_req != 0u) {
                let cmd = h.p_disk_cmd_req & 0xFFu;
                h.p_disk_cmd_req = 0u;
                disk_exec_cmd(cmd);
            }
            if (h.p_reset_req != 0u) {
                h.p_reset_req = 0u;
                pc_reset();
                load_hot_state();
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                finish_blk = true;
                break;
            }
            if (h.p_halted != 0u && pic_pending_irq() < 0) {
                finish_blk = true;
                break;
            }
            if (h.p_io_sync >= 2u) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                finish_blk = true;
                break;
            }
            if (block > 1u && (h.p_port61 != orig_p61 || h.p_io_sync != 0u)) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                finish_blk = true;
                break;
            }
            if (blk_cyc >= tgt_cyc) {
                finish_blk = true;
                break;
            }
            if remap.x != 0u { break; }
            if ((!port_io || cold_budget <= 24u) && is_cpu_hot_eligible() && !is_next_op_known_cold()) {
                break;
            }
        }

        if (finish_blk || blk_cyc >= tgt_cyc) {
            for (var k: u32 = 0u; k < s_done; k = k + 1u) {
                let sample = pit_step_sample(false);
                let out_idx = audio_base + s + k;
                if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            }
            s = s + s_done;
            let bm0 = h.p_vga_beam;
            h.p_vga_beam = (bm0 + s_done) % 800u;
            let crossed = (s_done >= 50u) || ((bm0 >= 750u) != (h.p_vga_beam >= 750u));
            st.fs_block_rem_cyc = 0u;
            st.fs_block_samples = 0u;
            st.fs_block_cyc_done = 0u;
            s = do_io_sync_skip(s, num_samples, audio_base, false, crossed);
        } else {
            st.fs_block_samples = block;
            st.fs_block_cyc_done = blk_cyc;
            st.fs_block_rem_cyc = tgt_cyc - blk_cyc;
        }
    } else {
        // Fresh block start (HLT idle skip, bit-bang PWM audio, IRQ entry, kbd/uart pump, or cold op)
        var loop_guard: u32 = 1024u;
        while (s < num_samples && loop_guard > 0u) {
            loop_guard = loop_guard - 1u;
            let rem = num_samples - s;
            let bitbang = (h.p_port61 & 3u) == 2u;
            let spk_tone = (h.p_port61 & 3u) == 3u;
            let has_io_q = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head)
                        || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);

            var block: u32 = 1u;
            if (!bitbang && !has_io_q && h.p_pit_c0 > 26u) {
                let safe_pit = (h.p_pit_c0 - 1u) / 25u;
                let max_blk = select(32u, 8u, spk_tone);
                block = min(rem, max(1u, min(max_blk, safe_pit)));
            }

            if (h.p_kbd_delay > 0u || h.p_kbd_tail != h.p_kbd_head) { kbd_pump(); }
            if (h.p_uart_rx_tail != h.p_uart_rx_head) { uart_pump(); }

            if (h.p_halted != 0u && pic_pending_irq() < 0) {
                for (var k: u32 = 0u; k < block; k = k + 1u) {
                    let sample = pit_step_sample(false);
                    let out_idx = audio_base + s + k;
                    if (out_idx < 4096u) { audio_out[out_idx] = sample; }
                }
                s = s + block;
                h.p_vga_beam = (h.p_vga_beam + block) % 800u;
                continue;
            }

            defer_ems = !bitbang;
            if (bitbang) {
                h.g_sample_cyc = 0u;
                h.g_spk_accum = 0.0;
                h.g_spk_last_cyc = 0u;
                h.p_spk_last_level = spk_instant_level();
                var blk_cyc: u32 = 0u;
                var safety: u32 = 128u;
                h.p_io_sync = 0u;
                while (blk_cyc < cps && safety > 0u) {
                    let can_fast = (h.p_halted == 0u) && (h.p_inhibit_irq == 0u) && ((h.p_flags & F_TF) == 0u)
                                && (((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) == 0u) || ((h.p_flags & F_IF) == 0u));
                    if (can_fast) {
                        let fr = run_fast_burst(cps - blk_cyc, safety);
                        blk_cyc = blk_cyc + fr.x;
                        safety = safety - fr.y;
                        if (h.p_io_sync >= 2u || blk_cyc >= cps || safety == 0u) { break; }
                    }
                    safety = safety - 1u;
                    h.g_sample_cyc = blk_cyc;
                    let step_c = cpu_step();
                    blk_cyc = blk_cyc + step_c;
                    h.g_sample_cyc = blk_cyc;
                    if (h.p_disk_cmd_req != 0u) {
                        let cmd = h.p_disk_cmd_req & 0xFFu;
                        h.p_disk_cmd_req = 0u;
                        disk_exec_cmd(cmd);
                    }
                    if (h.p_reset_req != 0u) {
                        h.p_reset_req = 0u;
                        pc_reset();
                        load_hot_state();
                        break;
                    }
                    if ((h.p_halted != 0u && pic_pending_irq() < 0) || h.p_io_sync >= 2u) { break; }
                }
                let sample = pit_step_sample(true);
                let out_idx = audio_base + s;
                if (out_idx < 4096u) { audio_out[out_idx] = sample; }
                s = s + 1u;
                h.p_vga_beam = (h.p_vga_beam + 1u) % 800u;
                if ((h.p_port61 & 3u) != 2u) { break; }
                continue;
            }

            // Standard block start with cold op / IRQ / io_q / edge
            let tgt_cyc = block * cps;
            var blk_cyc: u32 = 0u;
            var s_done = block;
            var finish_blk = false;
            let orig_p61 = h.p_port61;
            h.p_io_sync = 0u;

            var cold_budget: u32 = select(32u, 1024u, has_io_q);
            while (blk_cyc < tgt_cyc && cold_budget > 0u) {
                if (has_io_q) {
                    let can_fast = (h.p_halted == 0u) && (h.p_inhibit_irq == 0u) && ((h.p_flags & F_TF) == 0u)
                                && (((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) == 0u) || ((h.p_flags & F_IF) == 0u));
                    if (can_fast) {
                        let fr = run_fast_burst(tgt_cyc - blk_cyc, cold_budget);
                        blk_cyc = blk_cyc + fr.x;
                        cold_budget = cold_budget - fr.y;
                        if (h.p_io_sync >= 2u) {
                            s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                            finish_blk = true;
                            break;
                        }
                        if (blk_cyc >= tgt_cyc || cold_budget == 0u) { finish_blk = (blk_cyc >= tgt_cyc); break; }
                    }
                }
                cold_budget = cold_budget - 1u;
                h.g_sample_cyc = blk_cyc;
                let step_c = cpu_step();
                blk_cyc = blk_cyc + step_c;
                h.g_sample_cyc = blk_cyc;

                if (h.p_disk_cmd_req != 0u) {
                    let cmd = h.p_disk_cmd_req & 0xFFu;
                    h.p_disk_cmd_req = 0u;
                    disk_exec_cmd(cmd);
                }
                if (h.p_reset_req != 0u) {
                    h.p_reset_req = 0u;
                    pc_reset();
                    load_hot_state();
                    s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                    finish_blk = true;
                    break;
                }
                if (h.p_halted != 0u && pic_pending_irq() < 0) {
                    finish_blk = true;
                    break;
                }
                if (h.p_io_sync >= 2u) {
                    s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                    finish_blk = true;
                    break;
                }
                if (block > 1u && (h.p_port61 != orig_p61 || h.p_io_sync != 0u)) {
                    s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                    finish_blk = true;
                    break;
                }
                if (blk_cyc >= tgt_cyc) {
                    finish_blk = true;
                    break;
                }
                if remap.x != 0u { break; }
                if (is_cpu_hot_eligible() && !is_next_op_known_cold()) {
                    break;
                }
            }

            if (finish_blk || blk_cyc >= tgt_cyc) {
                for (var k: u32 = 0u; k < s_done; k = k + 1u) {
                    let sample = pit_step_sample(false);
                    let out_idx = audio_base + s + k;
                    if (out_idx < 4096u) { audio_out[out_idx] = sample; }
                }
                s = s + s_done;
                let bm0 = h.p_vga_beam;
                h.p_vga_beam = (bm0 + s_done) % 800u;
                let crossed = (s_done >= 50u) || ((bm0 >= 750u) != (h.p_vga_beam >= 750u));
                s = do_io_sync_skip(s, num_samples, audio_base, false, crossed);
                let still_q = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head)
                           || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);
                if (remap.x == 0u && still_q && s < num_samples) { continue; }
            } else {
                st.fs_block_samples = block;
                st.fs_block_cyc_done = blk_cyc;
                st.fs_block_rem_cyc = tgt_cyc - blk_cyc;
            }
            break;
        }
    }

    st.fs_s = s;
    save_hot_state();
}

@compute @workgroup_size(1, 1, 1)
fn cold_finish() {
    var s = st.fs_s;
    let num_samples = st.fs_num_samples;
    if (s >= num_samples) {
        st.fs_state = 0u;
        st.fs_block_rem_cyc = 0u;
        return;
    }

    load_hot_state();
    let audio_base = st.fs_audio_base;
    let cps = st.fs_cps;
    h.g_cyc_per_sample = cps;

    // First finish any partial block left over from the slot loop
    if (st.fs_block_rem_cyc > 0u) {
        let block = st.fs_block_samples;
        var blk_cyc = st.fs_block_cyc_done;
        let tgt_cyc = blk_cyc + st.fs_block_rem_cyc;
        var s_done = block;
        var safety: u32 = block * 128u;
        let orig_p61 = h.p_port61;
        h.p_io_sync = 0u;
        st.fs_block_rem_cyc = 0u;
        st.fs_block_samples = 0u;
        st.fs_block_cyc_done = 0u;

        while (blk_cyc < tgt_cyc && safety > 0u) {
            let can_fast = (h.p_halted == 0u) && (h.p_inhibit_irq == 0u) && ((h.p_flags & F_TF) == 0u)
                        && (((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) == 0u) || ((h.p_flags & F_IF) == 0u));
            if (can_fast) {
                let fr = run_fast_burst(tgt_cyc - blk_cyc, safety);
                blk_cyc = blk_cyc + fr.x;
                safety = safety - fr.y;
                if (h.p_io_sync >= 2u) {
                    s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                    break;
                }
                if (blk_cyc >= tgt_cyc || safety == 0u) { break; }
            }
            safety = safety - 1u;
            h.g_sample_cyc = blk_cyc;
            let step_c = cpu_step();
            blk_cyc = blk_cyc + step_c;
            h.g_sample_cyc = blk_cyc;
            if (h.p_disk_cmd_req != 0u) {
                let cmd = h.p_disk_cmd_req & 0xFFu;
                h.p_disk_cmd_req = 0u;
                disk_exec_cmd(cmd);
            }
            if (h.p_reset_req != 0u) {
                h.p_reset_req = 0u;
                pc_reset();
                load_hot_state();
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
            if (h.p_halted != 0u && pic_pending_irq() < 0) { break; }
            if (h.p_io_sync >= 2u) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
            if (block > 1u && (h.p_port61 != orig_p61 || h.p_io_sync != 0u)) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
        }
        for (var k: u32 = 0u; k < s_done; k = k + 1u) {
            let sample = pit_step_sample(false);
            let out_idx = audio_base + s + k;
            if (out_idx < 4096u) { audio_out[out_idx] = sample; }
        }
        s = s + s_done;
        let bm0 = h.p_vga_beam;
        h.p_vga_beam = (bm0 + s_done) % 800u;
        let crossed = (s_done >= 50u) || ((bm0 >= 750u) != (h.p_vga_beam >= 750u));
        s = do_io_sync_skip(s, num_samples, audio_base, false, crossed);
    }

    // Complete all remaining samples deterministically
    while (s < num_samples) {
        let rem = num_samples - s;
        let bitbang = (h.p_port61 & 3u) == 2u;
        let spk_tone = (h.p_port61 & 3u) == 3u;
        let has_io_q = (h.p_kbd_delay > 0u) || (h.p_kbd_tail != h.p_kbd_head)
                    || ((h.p_uart_lsr & 1u) == 0u && h.p_uart_rx_tail != h.p_uart_rx_head);

        var block: u32 = 1u;
        if (!bitbang && !has_io_q && h.p_pit_c0 > 26u) {
            let safe_pit = (h.p_pit_c0 - 1u) / 25u;
            let max_blk = select(32u, 8u, spk_tone);
            block = min(rem, max(1u, min(max_blk, safe_pit)));
        }

        if (h.p_kbd_delay > 0u || h.p_kbd_tail != h.p_kbd_head) { kbd_pump(); }
        if (h.p_uart_rx_tail != h.p_uart_rx_head) { uart_pump(); }

        if (h.p_halted != 0u && pic_pending_irq() < 0) {
            for (var k: u32 = 0u; k < block; k = k + 1u) {
                let sample = pit_step_sample(false);
                let out_idx = audio_base + s + k;
                if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            }
            s = s + block;
            h.p_vga_beam = (h.p_vga_beam + block) % 800u;
            continue;
        }

        h.g_sample_cyc = 0u;
        if (bitbang) {
            h.g_spk_accum = 0.0;
            h.g_spk_last_cyc = 0u;
            h.p_spk_last_level = spk_instant_level();
        }

        let tgt_cyc = block * cps;
        var blk_cyc: u32 = 0u;
        var s_done: u32 = block;
        var safety: u32 = block * 128u;
        let orig_p61 = h.p_port61;
        h.p_io_sync = 0u;

        while (blk_cyc < tgt_cyc && safety > 0u) {
            let can_fast = (h.p_halted == 0u) && (h.p_inhibit_irq == 0u) && ((h.p_flags & F_TF) == 0u)
                        && (((h.p_pic_irr & (~h.p_pic_imr & 0xFFu)) == 0u) || ((h.p_flags & F_IF) == 0u));
            if (can_fast) {
                let fr = run_fast_burst(tgt_cyc - blk_cyc, safety);
                blk_cyc = blk_cyc + fr.x;
                safety = safety - fr.y;
                if (h.p_io_sync >= 2u) {
                    s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                    break;
                }
                if (blk_cyc >= tgt_cyc || safety == 0u) { break; }
            }
            safety = safety - 1u;
            h.g_sample_cyc = blk_cyc;
            let step_c = cpu_step();
            blk_cyc = blk_cyc + step_c;
            h.g_sample_cyc = blk_cyc;
            if (h.p_disk_cmd_req != 0u) {
                let cmd = h.p_disk_cmd_req & 0xFFu;
                h.p_disk_cmd_req = 0u;
                disk_exec_cmd(cmd);
            }
            if (h.p_reset_req != 0u) {
                h.p_reset_req = 0u;
                pc_reset();
                load_hot_state();
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
            if (h.p_halted != 0u && pic_pending_irq() < 0) { break; }
            if (h.p_io_sync >= 2u) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
            if (block > 1u && (h.p_port61 != orig_p61 || h.p_io_sync != 0u)) {
                s_done = max(1u, min(block, (blk_cyc + cps - 1u) / cps));
                break;
            }
        }

        let bm0 = h.p_vga_beam;
        var adv_s = 1u;
        if (bitbang) {
            let sample = pit_step_sample(true);
            let out_idx = audio_base + s;
            if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            s = s + 1u;
            h.p_vga_beam = (bm0 + 1u) % 800u;
        } else {
            for (var k: u32 = 0u; k < s_done; k = k + 1u) {
                let sample = pit_step_sample(false);
                let out_idx = audio_base + s + k;
                if (out_idx < 4096u) { audio_out[out_idx] = sample; }
            }
            s = s + s_done;
            adv_s = s_done;
            h.p_vga_beam = (bm0 + s_done) % 800u;
        }
        let crossed = (adv_s >= 50u) || ((bm0 >= 750u) != (h.p_vga_beam >= 750u));
        s = do_io_sync_skip(s, num_samples, audio_base, bitbang, crossed);
    }

    st.fs_s = s;
    st.fs_state = 0u;
    st.fs_block_rem_cyc = 0u;
    save_hot_state();
}

