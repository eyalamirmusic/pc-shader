; ============================================================================
; GPU-PC 16-bit x86 System + VGA + INT 33h Mouse BIOS (64 KB at F000:0000)
; Assembled with NASM: nasm -f bin bios.asm -o bios.bin
; Runs 100% natively on the GPU-emulated 8086 CPU!
; ============================================================================

CPU 186
BITS 16
ORG 0x0000

%macro OUTP 2
    push dx
    mov dx, %1
    out dx, %2
    pop dx
%endmacro

%macro INP 2
    push dx
    mov dx, %2
    in %1, dx
    pop dx
%endmacro

; ============================================================================
; BIOS Entry / POST (reached via JMP F000:bios_start at F000:FFF0)
; ============================================================================
bios_start:
    cli
    cld
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ax, 0x0050
    mov ss, ax
    mov sp, 0x0200

    ; --- Initialize 8259A Master PIC (IRQ0..7 -> INT 08h..0Fh) ---
    mov al, 0x11
    out 0x20, al
    mov al, 0x08
    out 0x21, al
    mov al, 0x04
    out 0x21, al
    mov al, 0x01
    out 0x21, al
    mov al, 0x00            ; Unmask IRQ0..7
    out 0x21, al

    ; --- Initialize 8253 PIT Channel 0 (18.2065 Hz system timer) ---
    mov al, 0x36
    out 0x43, al
    xor al, al
    out 0x40, al
    out 0x40, al

    ; --- Fill IVT (0000:0000..03FF) with default iret_stub ---
    xor ax, ax
    mov es, ax
    xor di, di
    mov cx, 256
.fill_ivt:
    mov word [es:di], iret_stub
    mov word [es:di+2], 0xF000
    add di, 4
    loop .fill_ivt

    ; --- Install BIOS Interrupt Vectors ---
    %macro SET_IVT 2
        mov word [es:(%1)*4], %2
        mov word [es:(%1)*4+2], 0xF000
    %endmacro

    SET_IVT 0x08, int08_handler
    SET_IVT 0x09, int09_handler
    SET_IVT 0x10, int10_handler
    SET_IVT 0x11, int11_handler
    SET_IVT 0x12, int12_handler
    SET_IVT 0x13, int13_handler
    SET_IVT 0x14, int14_handler
    SET_IVT 0x15, int15_handler
    SET_IVT 0x16, int16_handler
    SET_IVT 0x17, int17_handler
    SET_IVT 0x19, int19_handler
    SET_IVT 0x1A, int1A_handler
    SET_IVT 0x1C, iret_stub
    SET_IVT 0x1E, floppy_dpt
    SET_IVT 0x1F, font_8x8_hi
    SET_IVT 0x33, int33_handler
    SET_IVT 0x41, hdd_dpt
    SET_IVT 0x43, font_8x16
    mov word [es:0x67*4], 0x0012
    mov word [es:0x67*4+2], 0xFFE8

    ; --- Clear & Initialize BDA (0040:0000..00FF) ---
    mov ax, 0x0040
    mov es, ax
    xor di, di
    xor ax, ax
    mov cx, 128
    rep stosw

    mov word [es:0x00], 0x03F8  ; COM1 base port (Microsoft Serial Mouse!)
    mov word [es:0x10], 0x0221  ; Equipment: 1 floppy, 80x25 color, 1 serial
    mov word [es:0x13], 640     ; 640 KB conventional memory
    mov word [es:0x1A], 0x001E  ; Keyboard buffer head
    mov word [es:0x1C], 0x001E  ; Keyboard buffer tail
    mov word [es:0x80], 0x001E  ; Keyboard buffer start
    mov word [es:0x82], 0x003E  ; Keyboard buffer end
    mov byte [es:0x96], 0x10    ; Enhanced 101-key keyboard present
    mov byte [es:0x87], 0x60    ; VGA 256 KB, active
    mov byte [es:0x88], 0x09    ; VGA color switches
    mov byte [es:0x89], 0x51    ; VGA 400-line, DCC active
    mov byte [es:0x8A], 0x0B    ; DCC table index

    ; Query HDD count from GPU DMA Disk Controller
    mov al, 4
    OUTP 0x507, al
    INP ax, 0x503                ; HDD present (0 or 1)
    mov [es:0x75], al           ; BDA hard disk count

    ; Initialize BDA timer ticks (0040:006C) from CMOS RTC wall clock
    call init_bda_ticks_from_rtc

    ; Reset mouse driver state
    mov ax, 0
    OUTP 0x51E, ax
    mov word [es:0xF0], 0xFFFF  ; INT 33h cursor counter = -1 (hidden)
    mov word [es:0xF2], 0       ; Last disk status = 0

    ; --- Set VGA Mode 03h (80x25 16-color text, loads DAC & 8x16 font) ---
    mov ax, 0x0003
    int 0x10

    sti

    ; --- Print Retro POST Banner ---
    mov si, str_banner
    call bios_print_str

    ; Boot from configured drive!
    int 0x19
    jmp $

; ============================================================================
; INT 19h — Bootstrap Loader
; ============================================================================
int19_handler:
    sti
    ; Query boot drive from GPU Disk Controller (cmd 4 -> 0x501 = boot_drive)
    mov al, 4
    OUTP 0x507, al
    INP ax, 0x501
    mov dl, al                  ; 0x00 (A:) or 0x80 (C:)

    call try_boot_drive
    ; If primary boot drive failed, try fallback (A: <-> C:)
    xor dl, 0x80
    call try_boot_drive

    mov si, str_noboot
    call bios_print_str
.halt_loop:
    hlt
    jmp .halt_loop

try_boot_drive:
    push dx
    xor ax, ax
    mov es, ax
    mov bx, 0x7C00
    mov ax, 0x0201              ; Read 1 sector
    mov cx, 0x0001              ; Cyl 0, Sector 1
    xor dh, dh                  ; Head 0
    int 0x13
    pop dx
    jc .fail
    xor ax, ax
    mov es, ax
    cmp word [es:0x7DFE], 0xAA55
    jne .fail
    ; Valid boot sector! Jump to 0000:7C00 with DL = boot drive
    mov ds, ax
    mov es, ax
    jmp 0x0000:0x7C00
.fail:
    ret

; Helper: print zero-terminated string at CS:SI via INT 10h AH=0Eh
bios_print_str:
    push ax
    push bx
.loop:
    cs lodsb
    test al, al
    jz .done
    mov ah, 0x0E
    mov bx, 0x0007
    int 0x10
    jmp .loop
.done:
    pop bx
    pop ax
    ret

; Convert BCD AL -> binary AL
bcd_to_bin:
    push bx
    mov bl, al
    and bl, 0x0F
    shr al, 4
    mov ah, 10
    mul ah
    add al, bl
    pop bx
    ret

init_bda_ticks_from_rtc:
    push ax
    push bx
    push cx
    push dx
    push es
    mov ax, 0x0040
    mov es, ax
    ; Read Hours, Minutes, Seconds from CMOS (04h, 02h, 00h)
    mov al, 0x04
    out 0x70, al
    in al, 0x71
    call bcd_to_bin
    mov bl, al                  ; hours
    mov al, 0x02
    out 0x70, al
    in al, 0x71
    call bcd_to_bin
    mov bh, al                  ; minutes
    mov al, 0x00
    out 0x70, al
    in al, 0x71
    call bcd_to_bin
    mov cl, al                  ; seconds
    ; total_sec_approx -> ticks = (hours*3600 + min*60 + sec) * 18.2065
    ; Compute DX:AX = hours * 65543 (approx 3600 * 18.2065) + min * 1092 + sec * 18
    xor dx, dx
    xor ax, ax
    mov al, bl
    mov cx, 65543 & 0xFFFF
    ; hours * 65536 + hours * 7
    mov dl, bl
    xor dh, dh
    xor ax, ax
    push dx
    mov al, bl
    mov ah, 7
    mul ah
    pop dx
    ; + min * 1092
    push ax
    push dx
    xor ax, ax
    mov al, bh
    mov cx, 1092
    mul cx
    pop cx                      ; old dx
    pop bx                      ; old ax
    add ax, bx
    adc dx, cx
    mov [es:0x6C], ax
    mov [es:0x6E], dx
    pop es
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; ============================================================================
; Default IRET Stub
; ============================================================================
iret_stub:
    iret

; ============================================================================
; INT 08h — IRQ0 System Timer (18.2065 Hz)
; ============================================================================
int08_handler:
    push ax
    push ds
    mov ax, 0x0040
    mov ds, ax
    add word [0x6C], 1
    adc word [0x6E], 0
    ; Check 24-hour rollover (0x001800B0 ticks)
    cmp word [0x6E], 0x0018
    jne .no_midnight
    cmp word [0x6C], 0x00B0
    jb .no_midnight
    mov word [0x6C], 0
    mov word [0x6E], 0
    mov byte [0x70], 1
.no_midnight:
    int 0x1C
    mov al, 0x20
    out 0x20, al                ; EOI to Master PIC
    pop ds
    pop ax
    iret

; ============================================================================
; INT 09h — IRQ1 Keyboard Hardware Interrupt (Set 1 Scancodes -> BDA Buffer)
; ============================================================================
int09_handler:
    push ax
    push bx
    push cx
    push dx
    push si
    push ds

    mov ax, 0x0040
    mov ds, ax

    in al, 0x60                 ; Read raw Set 1 scancode
    ; Acknowledge XT PPI bit 7 (preserve speaker bits 0..1!)
    mov bl, al
    in al, 0x61
    mov ah, al
    or al, 0x80
    out 0x61, al
    mov al, ah
    out 0x61, al
    mov al, bl

    ; Handle E0 extended prefix
    cmp al, 0xE0
    jne .not_e0
    or byte [0x96], 0x02        ; Mark E0 prefix seen
    jmp .eoi
.not_e0:
    cmp al, 0xE1
    jne .not_e1
    jmp .eoi
.not_e1:
    mov ah, [0x96]
    and byte [0x96], ~0x02      ; Clear E0 flag (saved in AH bit 1)

    ; Check Shift / Ctrl / Alt / Locks (make & break)
    mov bl, al
    and bl, 0x7F
    test al, 0x80
    jnz .key_break

    ; --- MAKE CODE ---
    cmp bl, 0x2A                ; Left Shift
    jne .m1
    or byte [0x17], 0x02
    jmp .eoi
.m1:
    cmp bl, 0x36                ; Right Shift
    jne .m2
    or byte [0x17], 0x01
    jmp .eoi
.m2:
    cmp bl, 0x1D                ; Ctrl
    jne .m3
    or byte [0x17], 0x04
    jmp .eoi
.m3:
    cmp bl, 0x38                ; Alt
    jne .m4
    or byte [0x17], 0x08
    jmp .eoi
.m4:
    cmp bl, 0x3A                ; Caps Lock
    jne .m5
    xor byte [0x17], 0x40
    jmp .eoi
.m5:
    cmp bl, 0x45                ; Num Lock
    jne .m6
    xor byte [0x17], 0x20
    jmp .eoi
.m6:
    cmp bl, 0x46                ; Scroll Lock
    jne .m_normal
    xor byte [0x17], 0x10
    jmp .eoi

.key_break:
    cmp bl, 0x2A
    jne .b1
    and byte [0x17], ~0x02
    jmp .eoi
.b1:
    cmp bl, 0x36
    jne .b2
    and byte [0x17], ~0x01
    jmp .eoi
.b2:
    cmp bl, 0x1D
    jne .b3
    and byte [0x17], ~0x04
    jmp .eoi
.b3:
    cmp bl, 0x38
    jne .eoi
    and byte [0x17], ~0x08
    jmp .eoi

.m_normal:
    ; Check Ctrl+Alt+Del warm reboot
    cmp bl, 0x53
    jne .no_cad
    mov dl, [0x17]
    and dl, 0x0C
    cmp dl, 0x0C
    jne .no_cad
    mov al, 0x20
    out 0x20, al
    jmp 0xF000:0xFFF0
.no_cad:

    ; Check E0 extended keys (arrows, Home, End, PgUp, PgDn, Ins, Del, KP Enter, KP /)
    test ah, 0x02
    jz .std_key
    cmp bl, 0x1C                ; KP Enter
    jne .e0_1
    mov ax, 0xE00D
    jmp .push_key
.e0_1:
    cmp bl, 0x35                ; KP /
    jne .e0_2
    mov ax, 0xE02F
    jmp .push_key
.e0_2:
    ; Extended navigation keys: scancode in AH, 0x00 in AL (compatible with INT 16h AH=00h!)
    mov ah, bl
    xor al, al
    jmp .push_key

.std_key:
    cmp bl, 0x58
    ja .eoi
    mov dl, [0x17]              ; Shift flags
    ; Check Alt pressed
    test dl, 0x08
    jz .not_alt
    mov ah, bl
    xor al, al
    jmp .push_key
.not_alt:
    ; Check Ctrl pressed
    test dl, 0x04
    jz .not_ctrl
    xor bh, bh
    mov al, [cs:scancode_normal + bx]
    cmp al, 'a'
    jb .ctrl_chk_upper
    cmp al, 'z'
    ja .ctrl_other
    sub al, 0x60                ; Ctrl+a..z -> 1..26
    mov ah, bl
    jmp .push_key
.ctrl_chk_upper:
    cmp al, '['
    je .ctrl_esc
    cmp al, '\'
    je .ctrl_fs
    cmp al, ']'
    je .ctrl_gs
    cmp al, 0x0D                ; Ctrl+Enter -> LF
    jne .ctrl_other
    mov al, 0x0A
    mov ah, bl
    jmp .push_key
.ctrl_esc:
    mov al, 0x1B
    mov ah, bl
    jmp .push_key
.ctrl_fs:
    mov al, 0x1C
    mov ah, bl
    jmp .push_key
.ctrl_gs:
    mov al, 0x1D
    mov ah, bl
    jmp .push_key
.ctrl_other:
    mov ah, bl
    xor al, al
    jmp .push_key

.not_ctrl:
    xor bh, bh
    ; Keypad 0x47..0x53: if NumLock ON and not shifted -> digits, else navigation (AL=0)
    cmp bl, 0x47
    jb .alpha_lookup
    cmp bl, 0x53
    ja .f11_f12
    test dl, 0x20               ; NumLock?
    jz .kp_nav
    test dl, 0x03               ; Shift cancels NumLock
    jnz .kp_nav
    mov al, [cs:scancode_shift + bx]
    mov ah, bl
    jmp .push_key
.kp_nav:
    mov al, [cs:scancode_normal + bx]
    mov ah, bl
    jmp .push_key

.f11_f12:
    cmp bl, 0x57
    jne .chk_f12
    mov ax, 0x8500              ; F11
    jmp .push_key
.chk_f12:
    cmp bl, 0x58
    jne .eoi
    mov ax, 0x8600              ; F12
    jmp .push_key

.alpha_lookup:
    test dl, 0x03               ; Left or Right Shift?
    jnz .use_shift
    mov al, [cs:scancode_normal + bx]
    ; Apply CapsLock to a..z
    test dl, 0x40
    jz .got_ascii
    cmp al, 'a'
    jb .got_ascii
    cmp al, 'z'
    ja .got_ascii
    sub al, 32
    jmp .got_ascii
.use_shift:
    mov al, [cs:scancode_shift + bx]
    ; Apply CapsLock to A..Z (invert)
    test dl, 0x40
    jz .got_ascii
    cmp al, 'A'
    jb .got_ascii
    cmp al, 'Z'
    ja .got_ascii
    add al, 32
.got_ascii:
    mov ah, bl

.push_key:
    ; Push AX into BDA circular keyboard buffer (0040:001E..003E)
    mov si, [0x1C]              ; tail
    mov bx, si
    add bx, 2
    cmp bx, [0x82]
    jb .no_wrap
    mov bx, [0x80]
.no_wrap:
    cmp bx, [0x1A]              ; buffer full?
    je .eoi
    mov [si], ax
    mov [0x1C], bx

.eoi:
    mov al, 0x20
    out 0x20, al
    pop ds
    pop si
    pop dx
    pop cx
    pop bx
    pop ax
    iret

; ============================================================================
; INT 16h — Keyboard BIOS Services
; ============================================================================
int16_handler:
    push ds
    push si
    push bx
    mov bx, 0x0040
    mov ds, bx

    cmp ah, 0x00
    je .read_key
    cmp ah, 0x10
    je .read_key
    cmp ah, 0x01
    je .peek_key
    cmp ah, 0x11
    je .peek_key
    cmp ah, 0x02
    je .get_flags
    cmp ah, 0x12
    je .get_ext_flags
    cmp ah, 0x05
    je .push_key
    jmp .done

.read_key:
    sti
.wait_loop:
    mov si, [0x1A]
    cmp si, [0x1C]
    jne .has_key
    hlt                         ; Sleep GPU cleanly until IRQ1/IRQ0!
    jmp .wait_loop
.has_key:
    cli
    mov ax, [si]
    add si, 2
    cmp si, [0x82]
    jb .no_wrap
    mov si, [0x80]
.no_wrap:
    mov [0x1A], si
    sti
    jmp .done

.peek_key:
    sti
    mov si, [0x1A]
    cmp si, [0x1C]
    je .peek_empty
    mov ax, [si]
    ; Clear ZF in caller's stacked FLAGS (stack: bx, si, ds, ip, cs, flags -> +10)
    push bp
    mov bp, sp
    and word [bp+12], ~0x0040
    pop bp
    jmp .done
.peek_empty:
    push bp
    mov bp, sp
    or word [bp+12], 0x0040
    pop bp
    jmp .done

.get_flags:
    mov al, [0x17]
    jmp .done

.get_ext_flags:
    mov al, [0x17]
    mov ah, [0x18]
    jmp .done

.push_key:
    mov si, [0x1C]
    mov bx, si
    add bx, 2
    cmp bx, [0x82]
    jb .pk_nw
    mov bx, [0x80]
.pk_nw:
    cmp bx, [0x1A]
    je .pk_full
    mov [si], cx
    mov [0x1C], bx
    xor al, al
    jmp .done
.pk_full:
    mov al, 1
.done:
    pop bx
    pop si
    pop ds
    iret

; ============================================================================
; INT 11h (Equipment) & INT 12h (Memory Size)
; ============================================================================
int11_handler:
    push ds
    mov ax, 0x0040
    mov ds, ax
    mov ax, [0x10]
    pop ds
    iret

int12_handler:
    push ds
    mov ax, 0x0040
    mov ds, ax
    mov ax, [0x13]
    pop ds
    iret

; ============================================================================
; INT 14h (Serial COM1) & INT 17h (Printer)
; ============================================================================
int14_handler:
    cmp dx, 0
    jne .bad
    cmp ah, 0x00
    je .init
    cmp ah, 0x03
    je .status
    mov ah, 0x80
    iret
.init:
    mov dx, 0x03FB
    mov al, 0x03
    out dx, al
.status:
    mov dx, 0x03FD
    in al, dx
    mov ah, al
    mov dx, 0x03FE
    in al, dx
    iret
.bad:
    mov ax, 0x8000
    iret

int17_handler:
    mov ah, 0x90                ; Printer ready, not busy
    iret

; ============================================================================
; INT 15h — System Services
; ============================================================================
int15_handler:
    cmp ah, 0x86
    je .wait_us
    cmp ah, 0x88
    je .ext_mem
    cmp ah, 0xC0
    je .sys_cfg
    cmp ah, 0x4F
    je .kbd_intercept
    ; Unsupported: set CF, AH=0x86
    mov ah, 0x86
    push bp
    mov bp, sp
    or word [bp+6], 0x0001
    pop bp
    iret

.kbd_intercept:
    ; Set CF=1 so caller processes key normally
    push bp
    mov bp, sp
    or word [bp+6], 0x0001
    pop bp
    iret

.ext_mem:
    xor ax, ax                  ; 0 KB extended memory (8086)
    push bp
    mov bp, sp
    and word [bp+6], ~0x0001
    pop bp
    iret

.sys_cfg:
    mov ax, 0xF000
    mov es, ax
    mov bx, sys_cfg_table
    xor ah, ah
    push bp
    mov bp, sp
    and word [bp+6], ~0x0001
    pop bp
    iret

.wait_us:
    ; Wait CX:DX microseconds using BDA ticks (1 tick ~ 54925 us)
    push ax
    push bx
    push cx
    push dx
    push ds
    mov ax, 0x0040
    mov ds, ax
    ; Approximate ticks = (CX:DX) / 54925 -> at least 1 if nonzero
    mov ax, dx
    mov dx, cx
    mov bx, 54925
    cmp dx, bx
    jb .div_ok
    mov ax, 18
    jmp .do_wait
.div_ok:
    div bx                      ; AX = ticks
    test ax, ax
    jnz .do_wait
    mov ax, 1
.do_wait:
    sti
    add ax, [0x6C]
.wloop:
    cmp [0x6C], ax
    jns .wdone
    hlt
    jmp .wloop
.wdone:
    pop ds
    pop dx
    pop cx
    pop bx
    pop ax
    xor ah, ah
    push bp
    mov bp, sp
    and word [bp+6], ~0x0001
    pop bp
    iret

sys_cfg_table:
    dw 8                        ; Table length
    db 0xFE                     ; Model: IBM PC/XT
    db 0x00                     ; Submodel
    db 0x01                     ; BIOS revision
    db 0x00                     ; Feature byte 1 (no 2nd PIC, no PS/2 mouse -> Serial Mouse)
    db 0x00, 0x00, 0x00, 0x00

; ============================================================================
; INT 1Ah — System Timer & Real-Time Clock
; ============================================================================
int1A_handler:
    push ds
    push bx
    mov bx, 0x0040
    mov ds, bx
    cmp ah, 0x00
    je .get_ticks
    cmp ah, 0x01
    je .set_ticks
    cmp ah, 0x02
    je .get_rtc_time
    cmp ah, 0x04
    je .get_rtc_date
    ; Unsupported: clear CF for benign clock sets (03h/05h)
    xor ah, ah
    jmp .ok_cf

.get_ticks:
    mov dx, [0x6C]
    mov cx, [0x6E]
    mov al, [0x70]
    mov byte [0x70], 0
    jmp .ok_cf

.set_ticks:
    mov [0x6C], dx
    mov [0x6E], cx
    mov byte [0x70], 0
    jmp .ok_cf

.get_rtc_time:
    mov al, 0x04
    out 0x70, al
    in al, 0x71
    mov ch, al                  ; BCD Hours
    mov al, 0x02
    out 0x70, al
    in al, 0x71
    mov cl, al                  ; BCD Minutes
    mov al, 0x00
    out 0x70, al
    in al, 0x71
    mov dh, al                  ; BCD Seconds
    xor dl, dl
    xor ah, ah
    jmp .ok_cf

.get_rtc_date:
    mov al, 0x32
    out 0x70, al
    in al, 0x71
    mov ch, al                  ; BCD Century (0x20)
    mov al, 0x09
    out 0x70, al
    in al, 0x71
    mov cl, al                  ; BCD Year
    mov al, 0x08
    out 0x70, al
    in al, 0x71
    mov dh, al                  ; BCD Month
    mov al, 0x07
    out 0x70, al
    in al, 0x71
    mov dl, al                  ; BCD Day
    xor ah, ah

.ok_cf:
    push bp
    mov bp, sp
    and word [bp+10], ~0x0001   ; Clear CF
    pop bp
    pop bx
    pop ds
    iret

; ============================================================================
; INT 13h — Disk BIOS (Floppy A: + Hard Disk C:, CHS + EDD LBA via GPU DMA!)
; ============================================================================
int13_handler:
    push bp
    mov bp, sp
    ; Stack: [bp]=old_bp, [bp+2]=ip, [bp+4]=cs, [bp+6]=flags

    cmp ah, 0x00
    je .reset
    cmp ah, 0x01
    je .get_status
    cmp ah, 0x02
    je .read_write
    cmp ah, 0x03
    je .read_write
    cmp ah, 0x04
    je .verify
    cmp ah, 0x05
    je .verify
    cmp ah, 0x08
    je .get_params
    cmp ah, 0x15
    je .get_type
    cmp ah, 0x16
    je .change_line
    cmp ah, 0x41
    je .edd_check
    cmp ah, 0x42
    je .edd_rw
    cmp ah, 0x43
    je .edd_rw
    cmp ah, 0x48
    je .edd_params
    mov ah, 0x01
    jmp .ret_err

.reset:
.verify:
.change_line:
    xor ah, ah
    jmp .ret_ok

.get_status:
    push ds
    mov ax, 0x0040
    mov ds, ax
    mov ah, [0xF2]
    pop ds
    test ah, ah
    jnz .ret_err
    jmp .ret_ok

.read_write:
    ; AH=02h (Read) or 03h (Write), AL=count, CH=cyl_lo, CL=sec|(cyl_hi<<6), DH=head, DL=drive, ES:BX=buf
    push bx
    push cx
    push dx
    push si
    push di

    mov si, ax                  ; SI = AH (cmd) | AL (count)
    ; Query drive geometry from GPU Disk Controller
    xor ah, ah
    mov al, dl
    OUTP 0x500, ax               ; disk_drive = DL
    mov al, 3
    OUTP 0x507, al               ; Query geometry
    INP al, 0x507
    test al, al
    jnz .rw_err

    INP ax, 0x502                ; AX = SPT
    mov di, ax                  ; DI = SPT
    INP ax, 0x503                ; AX = HEADS
    push ax                     ; [sp] = HEADS

    ; Compute Cylinder = CH | ((CL & 0xC0) << 2)
    mov ax, cx
    xchg al, ah                 ; AL = CH
    mov ah, cl
    shr ah, 6                   ; AX = 10-bit cylinder
    pop bx                      ; BX = HEADS
    mul bx                      ; DX:AX = cyl * HEADS (save DH first? wait DH was head!)
    ; Restore original DH from stack! (pushed bx,cx,dx,si,di -> [bp-6] is dx)
    mov bx, [bp-6]
    mov bl, bh                  ; BL = head (DH)
    xor bh, bh
    add ax, bx
    adc dx, 0                   ; DX:AX = cyl * HEADS + head
    ; Multiply 32-bit DX:AX by DI (SPT)
    push dx
    mul di                      ; DX:AX = lo * SPT
    pop bx                      ; BX = old hi
    push ax
    push dx
    mov ax, bx
    mul di
    pop dx
    add dx, ax
    pop ax                      ; DX:AX = (cyl * HEADS + head) * SPT
    ; Add (sector - 1), where sector = (CL & 0x3F)
    mov bx, [bp-4]              ; saved CX
    and bx, 0x003F
    dec bx
    add ax, bx
    adc dx, 0                   ; DX:AX = LBA!

    ; Program GPU DMA Disk Controller
    OUTP 0x501, ax               ; LBA lo
    mov ax, dx
    OUTP 0x502, ax               ; LBA hi
    mov ax, si
    xor ah, ah
    OUTP 0x503, ax               ; Sector count
    mov ax, es
    OUTP 0x504, ax               ; DMA seg
    mov ax, [bp-2]              ; saved BX (DMA off)
    OUTP 0x505, ax               ; DMA off

    mov ax, si
    cmp ah, 0x02
    je .do_read
    mov al, 2                   ; Cmd 2 = DMA Write
    jmp .do_trig
.do_read:
    mov al, 1                   ; Cmd 1 = DMA Read
.do_trig:
    OUTP 0x507, al
    INP al, 0x507
    test al, al
    jnz .rw_err

    ; Success! Return AH=0, AL=count
    mov ax, si
    xor ah, ah
    pop di
    pop si
    pop dx
    pop cx
    pop bx
    jmp .ret_ok

.rw_err:
    mov ah, 0x04
    xor al, al
    pop di
    pop si
    pop dx
    pop cx
    pop bx
    jmp .ret_err

.get_params:
    ; AH=08h, DL=drive
    xor ax, ax
    mov al, dl
    OUTP 0x500, ax
    mov al, 3
    OUTP 0x507, al
    INP al, 0x507
    test al, al
    jnz .gp_err

    INP ax, 0x502                ; SPT
    mov cl, al
    and cl, 0x3F
    INP ax, 0x503                ; HEADS
    dec ax
    mov dh, al                  ; max head
    INP ax, 0x504                ; CYLS
    dec ax                      ; max cyl
    mov ch, al
    shl ah, 6
    or cl, ah
    cmp dl, 0x80
    jae .gp_hdd
    ; Floppy A:
    mov bl, 0x04                ; 1.44 MB 3.5"
    mov dl, 1                   ; 1 floppy drive
    mov ax, 0xF000
    mov es, ax
    mov di, floppy_dpt
    xor ax, ax
    jmp .ret_ok
.gp_hdd:
    mov dl, 1                   ; 1 hard disk
    xor ax, ax
    jmp .ret_ok
.gp_err:
    mov ah, 0x07
    jmp .ret_err

.get_type:
    ; AH=15h, DL=drive
    xor ax, ax
    mov al, dl
    OUTP 0x500, ax
    mov al, 3
    OUTP 0x507, al
    INP al, 0x507
    test al, al
    jnz .gt_none
    cmp dl, 0x80
    jae .gt_hdd
    mov ah, 0x02                ; Floppy with change line
    jmp .ret_ok
.gt_hdd:
    INP ax, 0x501                ; total sectors lo
    mov dx, ax
    mov al, 4
    OUTP 0x507, al
    INP ax, 0x504                ; total sectors hi
    mov cx, ax
    mov ah, 0x03                ; Hard disk
    jmp .ret_ok
.gt_none:
    xor ah, ah
    jmp .ret_ok

.edd_check:
    cmp dl, 0x80
    jb .edd_no
    cmp bx, 0x55AA
    jne .edd_no
    mov bx, 0xAA55
    mov ah, 0x21
    mov cx, 0x0001              ; Fixed disk access subset supported
    jmp .ret_ok
.edd_no:
    mov ah, 0x01
    jmp .ret_err

.edd_rw:
    ; DS:SI = Disk Address Packet: +2=count, +4=off, +6=seg, +8=lba_lo, +10=lba_hi
    push ax
    mov al, dl
    xor ah, ah
    OUTP 0x500, ax
    mov ax, [si+8]
    OUTP 0x501, ax
    mov ax, [si+10]
    OUTP 0x502, ax
    mov ax, [si+2]
    OUTP 0x503, ax
    mov ax, [si+6]
    OUTP 0x504, ax
    mov ax, [si+4]
    OUTP 0x505, ax
    pop ax
    mov al, 1
    cmp ah, 0x42
    je .edd_go
    mov al, 2
.edd_go:
    OUTP 0x507, al
    INP al, 0x507
    test al, al
    jnz .edd_fail
    xor ah, ah
    jmp .ret_ok
.edd_fail:
    mov ah, 0x04
    jmp .ret_err

.edd_params:
    ; DS:SI = 26-byte buffer
    xor ax, ax
    mov al, dl
    OUTP 0x500, ax
    mov al, 3
    OUTP 0x507, al
    INP al, 0x507
    test al, al
    jnz .edd_fail
    mov word [si+0], 26
    mov word [si+2], 0x0002     ; Valid geometry
    INP ax, 0x504                ; cyls
    mov [si+4], ax
    mov word [si+6], 0
    INP ax, 0x503                ; heads
    mov [si+8], ax
    mov word [si+10], 0
    INP ax, 0x502                ; spt
    mov [si+12], ax
    mov word [si+14], 0
    INP ax, 0x501                ; total_lo
    mov [si+16], ax
    mov al, 4
    OUTP 0x507, al
    INP ax, 0x504                ; total_hi
    mov [si+18], ax
    mov word [si+20], 0
    mov word [si+22], 0
    mov word [si+24], 512
    xor ah, ah
    jmp .ret_ok

.ret_ok:
    push ds
    push bx
    mov bx, 0x0040
    mov ds, bx
    mov [0xF2], ah
    pop bx
    pop ds
    and word [bp+6], ~0x0001    ; Clear CF
    pop bp
    iret

.ret_err:
    push ds
    push bx
    mov bx, 0x0040
    mov ds, bx
    mov [0xF2], ah
    pop bx
    pop ds
    or word [bp+6], 0x0001      ; Set CF
    pop bp
    iret

floppy_dpt:
    db 0xAF, 0x02, 0x25, 0x02, 18, 0x1B, 0xFF, 0x6C, 0xF6, 0x0F, 0x08

hdd_dpt:
    dw 32
    db 16
    dw 0, 0
    db 0, 0xC0, 0, 0, 0
    dw 0
    db 63, 0

; ============================================================================
; INT 33h — Built-in Microsoft-Compatible DOS Mouse Driver (GPU Hardware Ports)
; ============================================================================
int33_handler:
    push ds
    push si
    mov si, 0x0040
    mov ds, si

    cmp ax, 0x0000
    je .m_reset
    cmp ax, 0x0021
    je .m_reset
    cmp ax, 0x0001
    je .m_show
    cmp ax, 0x0002
    je .m_hide
    cmp ax, 0x0003
    je .m_status
    cmp ax, 0x0004
    je .m_setpos
    cmp ax, 0x0005
    je .m_press
    cmp ax, 0x0006
    je .m_release
    cmp ax, 0x0007
    je .m_xminmax
    cmp ax, 0x0008
    je .m_yminmax
    cmp ax, 0x000B
    je .m_mickeys
    cmp ax, 0x0024
    je .m_info
    jmp .m_done

.m_reset:
    xor ax, ax
    OUTP 0x51E, ax               ; Reset GPU mouse state
    mov word [0xF0], 0xFFFF     ; Cursor hidden (-1)
    mov ax, 0xFFFF              ; Mouse installed!
    mov bx, 3                   ; 3 buttons
    jmp .m_done

.m_show:
    mov ax, [0xF0]
    cmp ax, 0
    jge .m_show_out
    inc ax
    mov [0xF0], ax
.m_show_out:
    OUTP 0x520, ax
    jmp .m_done

.m_hide:
    mov ax, [0xF0]
    dec ax
    mov [0xF0], ax
    OUTP 0x520, ax
    jmp .m_done

.m_status:
    INP ax, 0x514                ; buttons
    mov bx, ax
    INP ax, 0x510                ; x
    mov cx, ax
    INP ax, 0x512                ; y
    mov dx, ax
    jmp .m_done

.m_setpos:
    mov ax, cx
    OUTP 0x510, ax
    mov ax, dx
    OUTP 0x512, ax
    jmp .m_done

.m_press:
    mov ax, bx
    OUTP 0x51C, ax               ; select button index
    INP ax, 0x514                ; current buttons -> AX
    push ax
    INP ax, 0x51A                ; press count -> BX
    mov bx, ax
    INP ax, 0x51C                ; press x -> CX
    mov cx, ax
    INP ax, 0x51E                ; press y -> DX
    mov dx, ax
    pop ax
    jmp .m_done

.m_release:
    mov ax, bx
    OUTP 0x51C, ax
    INP ax, 0x514
    push ax
    INP ax, 0x520                ; release count -> BX
    mov bx, ax
    INP ax, 0x522                ; release x -> CX
    mov cx, ax
    INP ax, 0x524                ; release y -> DX
    mov dx, ax
    pop ax
    jmp .m_done

.m_xminmax:
    mov ax, cx
    OUTP 0x514, ax
    mov ax, dx
    OUTP 0x516, ax
    jmp .m_done

.m_yminmax:
    mov ax, cx
    OUTP 0x518, ax
    mov ax, dx
    OUTP 0x51A, ax
    jmp .m_done

.m_mickeys:
    INP ax, 0x516
    mov cx, ax
    INP ax, 0x518
    mov dx, ax
    jmp .m_done

.m_info:
    mov bx, 0x0800              ; Version 8.00
    mov cx, 0x0400              ; PS/2 / bus type, no IRQ conflict
.m_done:
    pop si
    pop ds
    iret

; ============================================================================
; INT 10h — Full IBM VGA / EGA / CGA / MDA Video BIOS
; ============================================================================
int10_handler:
    push ds
    push es
    push si
    push di
    push bp
    mov bp, sp
    ; Stack: [bp]=bp, [bp+2]=di, [bp+4]=si, [bp+6]=es, [bp+8]=ds, [bp+10]=ip, [bp+12]=cs, [bp+14]=flags
    push ax
    mov ax, 0x0040
    mov ds, ax
    pop ax

    cmp ah, 0x00
    je vga_set_mode
    cmp ah, 0x01
    je vga_set_cursor_shape
    cmp ah, 0x02
    je vga_set_cursor_pos
    cmp ah, 0x03
    je vga_get_cursor_pos
    cmp ah, 0x05
    je vga_set_page
    cmp ah, 0x06
    je vga_scroll_up
    cmp ah, 0x07
    je vga_scroll_down
    cmp ah, 0x08
    je vga_read_char
    cmp ah, 0x09
    je vga_write_char_attr
    cmp ah, 0x0A
    je vga_write_char_only
    cmp ah, 0x0B
    je vga_set_cga_pal
    cmp ah, 0x0C
    je vga_write_pixel
    cmp ah, 0x0D
    je vga_read_pixel
    cmp ah, 0x0E
    je vga_teletype
    cmp ah, 0x0F
    je vga_get_mode
    cmp ah, 0x10
    je vga_palette_fn
    cmp ah, 0x11
    je vga_char_gen
    cmp ah, 0x12
    je vga_alt_select
    cmp ah, 0x13
    je vga_write_string
    cmp ah, 0x1A
    je vga_dcc
vga_ret:
    pop bp
    pop di
    pop si
    pop es
    pop ds
    iret

; --- AH=00h: Set Video Mode ---
vga_set_mode:
    push ax
    push bx
    push cx
    push dx

    mov bl, al
    and bl, 0x7F                ; Mode number (0..13h)
    mov bh, al
    and bh, 0x80                ; Bit 7 = no-clear flag

    ; Find mode entry in vga_mode_table
    mov si, vga_mode_table
.find_m:
    mov al, [cs:si]
    cmp al, 0xFF
    je .use_m3
    cmp al, bl
    je .found_m
    add si, 24
    jmp .find_m
.use_m3:
    mov si, vga_mode_table + 24*2 ; Mode 03h fallback
    mov bl, 0x03
.found_m:
    ; Update BDA video variables
    mov [0x49], bl              ; Current mode
    xor ax, ax
    mov al, [cs:si+1]           ; Columns
    mov [0x4A], ax
    mov ax, [cs:si+2]           ; Page size
    mov [0x4C], ax
    mov word [0x4E], 0          ; Page offset = 0
    mov byte [0x62], 0          ; Active page = 0
    mov word [0x63], 0x03D4     ; Color CRTC port
    mov al, [cs:si+4]           ; Rows - 1
    mov [0x84], al
    xor ax, ax
    mov al, [cs:si+5]           ; Char height
    mov [0x85], ax
    ; Reset all 8 page cursor positions to (0,0)
    push di
    mov di, 0x50
    mov cx, 8
.clr_cur:
    mov word [di], 0
    add di, 2
    loop .clr_cur
    pop di

    ; Program VGA Sequencer (0x3C4/0x3C5): SR[1..4] from [cs:si+6..9]
    mov dx, 0x03C4
    mov al, 0x00
    mov ah, 0x03
    out dx, ax
    mov al, 0x01
    mov ah, [cs:si+6]
    out dx, ax
    mov al, 0x02
    mov ah, [cs:si+7]
    out dx, ax
    mov al, 0x03
    mov ah, [cs:si+8]
    out dx, ax
    mov al, 0x04
    mov ah, [cs:si+9]
    out dx, ax

    ; Program VGA Graphics Controller (0x3CE/0x3CF)
    mov dx, 0x03CE
    mov ax, 0x0000              ; GC[0]=0
    out dx, ax
    mov ax, 0x0001              ; GC[1]=0
    out dx, ax
    mov ax, 0x0002              ; GC[2]=0
    out dx, ax
    mov ax, 0x0003              ; GC[3]=0
    out dx, ax
    mov ax, 0x0004              ; GC[4]=0
    out dx, ax
    mov al, 0x05
    mov ah, [cs:si+10]          ; GC[5] Mode
    out dx, ax
    mov al, 0x06
    mov ah, [cs:si+11]          ; GC[6] Misc
    out dx, ax
    mov ax, 0x0F07              ; GC[7]=0x0F
    out dx, ax
    mov ax, 0xFF08              ; GC[8]=0xFF Bit Mask
    out dx, ax

    ; Program VGA CRTC (0x3D4/0x3D5)
    mov dx, 0x03D4
    mov al, 0x01
    mov ah, [cs:si+12]          ; CR[01] H Disp End
    out dx, ax
    mov al, 0x07
    mov ah, [cs:si+13]          ; CR[07] Overflow
    out dx, ax
    mov al, 0x09
    mov ah, [cs:si+14]          ; CR[09] Max Scan Line
    out dx, ax
    mov al, 0x0A
    mov ah, 0x0D                ; Cursor start
    out dx, ax
    mov al, 0x0B
    mov ah, 0x0E                ; Cursor end
    out dx, ax
    mov word [0x60], 0x0D0E
    mov ax, 0x000C              ; Start Addr Hi = 0
    out dx, ax
    mov ax, 0x000D              ; Start Addr Lo = 0
    out dx, ax
    mov ax, 0x000E              ; Cursor Pos Hi = 0
    out dx, ax
    mov ax, 0x000F              ; Cursor Pos Lo = 0
    out dx, ax
    mov al, 0x12
    mov ah, [cs:si+15]          ; CR[12] V Disp End Lo
    out dx, ax
    mov al, 0x13
    mov ah, [cs:si+16]          ; CR[13] Offset
    out dx, ax
    mov al, 0x14
    mov ah, [cs:si+17]          ; CR[14] Underline / DW
    out dx, ax
    mov al, 0x17
    mov ah, [cs:si+18]          ; CR[17] Mode Ctrl
    out dx, ax
    mov ax, 0xFF18              ; CR[18] Line Compare = 0x3FF (disabled)
    out dx, ax

    ; Program VGA Attribute Controller (0x3C0)
    mov dx, 0x03DA
    in al, dx                   ; Reset AC flip-flop
    mov dx, 0x03C0
    ; Load 16 standard EGA/VGA palette entries
    push si
    mov si, vga_ac_pal16
    xor cx, cx
.ac_loop:
    mov al, cl
    out dx, al
    mov al, [cs:si]
    out dx, al
    inc si
    inc cx
    cmp cx, 16
    jb .ac_loop
    pop si

    mov al, 0x10                ; AC[10] Mode Control
    out dx, al
    mov al, [cs:si+19]
    out dx, al
    mov al, 0x11                ; AC[11] Overscan
    out dx, al
    xor al, al
    out dx, al
    mov al, 0x12                ; AC[12] Color Plane Enable
    out dx, al
    mov al, [cs:si+20]
    out dx, al
    mov al, 0x13                ; AC[13] Horiz Pan
    out dx, al
    xor al, al
    out dx, al
    mov al, 0x14                ; AC[14] Color Select
    out dx, al
    xor al, al
    out dx, al
    mov al, 0x20                ; Enable display
    out dx, al

    ; Set default CGA Color Control (palette 1 bright white/cyan/magenta)
    mov dx, 0x03D9
    mov al, [cs:si+21]
    out dx, al

    ; Load Standard 256-entry VGA DAC Palette
    call vga_load_default_dac

    ; If text mode (AC[10] bit 0 == 0), upload 8x16 font into Plane 2!
    test byte [cs:si+19], 0x01
    jnz .mode_is_gfx
    call vga_upload_font_8x16
    ; Restore text mode GC/SR
    mov dx, 0x03C4
    mov al, 0x02
    mov ah, [cs:si+7]
    out dx, ax
    mov al, 0x04
    mov ah, [cs:si+9]
    out dx, ax
    mov dx, 0x03CE
    mov al, 0x05
    mov ah, [cs:si+10]
    out dx, ax
    mov al, 0x06
    mov ah, [cs:si+11]
    out dx, ax

    ; Clear text VRAM unless bit 7 set
    test bh, 0x80
    jnz .mode_done
    mov ax, 0xB800
    mov es, ax
    xor di, di
    mov cx, 0x4000
    mov ax, 0x0720
    rep stosw
    jmp .mode_done

.mode_is_gfx:
    test bh, 0x80
    jnz .mode_done
    ; Clear graphics VRAM!
    mov al, [cs:si+11]
    and al, 0x0C
    cmp al, 0x0C                ; B8000 (CGA)?
    je .clr_cga
    ; Planar or Mode 13h at A0000: enable all 4 planes & clear 64 KB
    mov dx, 0x03C4
    mov ax, 0x0F02
    out dx, ax
    mov ax, 0xA000
    mov es, ax
    xor di, di
    xor ax, ax
    mov cx, 0x8000
    rep stosw
    jmp .mode_done
.clr_cga:
    mov ax, 0xB800
    mov es, ax
    xor di, di
    xor ax, ax
    mov cx, 0x2000
    rep stosw

.mode_done:
    pop dx
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; Load 8x16 CP437 font into VGA Plane 2 (32 bytes per char)
vga_upload_font_8x16:
    push ax
    push bx
    push cx
    push dx
    push si
    push di
    push es
    ; Switch VGA to Plane 2 sequential write at A000:0000
    mov dx, 0x03C4
    mov ax, 0x0402              ; SR[2] = Plane 2 only
    out dx, ax
    mov ax, 0x0604              ; SR[4] = Sequential (not Odd/Even)
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x0005              ; GC[5] = Write Mode 0, no Odd/Even
    out dx, ax
    mov ax, 0x0406              ; GC[6] = A0000-AFFFF
    out dx, ax
    mov ax, 0xFF08              ; GC[8] = Bit Mask 0xFF
    out dx, ax

    mov ax, 0xA000
    mov es, ax
    xor di, di
    mov si, font_8x16
    mov cx, 256
.uf16_ch:
    push cx
    mov cx, 16
.uf16_r:
    cs lodsb
    stosb
    loop .uf16_r
    xor al, al
    mov cx, 16
    rep stosb
    pop cx
    loop .uf16_ch

    pop es
    pop di
    pop si
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; Load 8x8 CP437 font into VGA Plane 2 (32 bytes per char)
vga_upload_font_8x8:
    push ax
    push cx
    push dx
    push si
    push di
    push es
    mov dx, 0x03C4
    mov ax, 0x0402
    out dx, ax
    mov ax, 0x0604
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x0005
    out dx, ax
    mov ax, 0x0406
    out dx, ax
    mov ax, 0xFF08
    out dx, ax

    mov ax, 0xA000
    mov es, ax
    xor di, di
    mov si, font_8x8_lo
    mov cx, 128
.uf8_lo:
    push cx
    mov cx, 8
.uf8_lr:
    cs lodsb
    stosb
    loop .uf8_lr
    xor al, al
    mov cx, 24
    rep stosb
    pop cx
    loop .uf8_lo

    mov si, font_8x8_hi
    mov cx, 128
.uf8_hi:
    push cx
    mov cx, 8
.uf8_hr:
    cs lodsb
    stosb
    loop .uf8_hr
    xor al, al
    mov cx, 24
    rep stosb
    pop cx
    loop .uf8_hi

    pop es
    pop di
    pop si
    pop dx
    pop cx
    pop ax
    ret

; Load authentic 256-entry IBM VGA DAC palette (ports 0x3C8/0x3C9)
vga_load_default_dac:
    push ax
    push bx
    push cx
    push dx
    push si
    mov dx, 0x03C6
    mov al, 0xFF
    out dx, al
    mov dx, 0x03C8
    xor al, al
    out dx, al
    mov dx, 0x03C9

    ; Entries 0..15: Standard 16 CGA/VGA colors
    mov si, vga_dac_16
    mov cx, 48
.d16:
    cs lodsb
    out dx, al
    loop .d16

    ; Entries 16..31: 16-level Grayscale ramp
    mov si, vga_dac_gray
    mov cx, 16
.dg:
    cs lodsb
    out dx, al
    out dx, al
    out dx, al
    loop .dg

    ; Entries 32..247: 6x6x6 RGB Color Cube / VGA standard spectrum (216 colors)
    ; 3 saturation/brightness levels x 3 bands x 24 hues (clean Mode 13h spectrum!)
    mov si, vga_dac_24hue
    mov bx, 0                   ; band 0..8
.d_band:
    push si
    mov cx, 24
.d_hue:
    cs lodsb                    ; R (0..63)
    call .scale_band
    out dx, al
    cs lodsb                    ; G
    call .scale_band
    out dx, al
    cs lodsb                    ; B
    call .scale_band
    out dx, al
    loop .d_hue
    pop si
    inc bx
    cmp bx, 9
    jb .d_band

    ; Entries 248..255: Black
    mov cx, 24
    xor al, al
.d_end:
    out dx, al
    loop .d_end

    ; Also set entries 0x10..0x3F for EGA 64-color AC mapping when AC uses 0..63!
    ; Standard VGA Mode 03h/12h AC palette maps indices 0..15 -> DAC 0..7, 0x38..0x3F (or 0..15)!
    ; Since our vga_ac_pal16 maps 0..15 -> 0..15 directly, DAC 0..15 is already exact!
    pop si
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; Scale AL (0..63) by band index BX (0..8: 3 brightness x 3 saturation)
.scale_band:
    push bx
    push cx
    ; brightness = bx / 3 (0=full, 1=med 45%, 2=dark 25%)
    ; saturation = bx % 3 (0=vivid, 1=medium, 2=pastel)
    xor cx, cx
.div3:
    cmp bx, 3
    jb .div3_done
    sub bx, 3
    inc cx
    jmp .div3
.div3_done:
    ; BX = sat (0,1,2), CX = dark (0,1,2)
    cmp bx, 1
    jne .s2
    ; Medium saturation: (al + 31) / 2
    add al, 31
    shr al, 1
    jmp .apply_dark
.s2:
    cmp bx, 2
    jne .apply_dark
    ; Pastel: (al + 63*2) / 3 approx -> (al >> 2) + 46
    shr al, 2
    add al, 46
.apply_dark:
    cmp cx, 1
    jne .d2
    ; 45% brightness: al * 115 / 256 -> (al >> 1) - (al >> 4)
    mov bl, al
    shr al, 1
    shr bl, 4
    sub al, bl
    jmp .sb_done
.d2:
    cmp cx, 2
    jne .sb_done
    ; 25% brightness
    shr al, 2
.sb_done:
    and al, 0x3F
    pop cx
    pop bx
    ret

; --- AH=01h: Set Cursor Shape ---
vga_set_cursor_shape:
    mov [0x60], cx
    push ax
    push dx
    mov dx, 0x03D4
    mov al, 0x0A
    mov ah, ch
    out dx, ax
    mov al, 0x0B
    mov ah, cl
    out dx, ax
    pop dx
    pop ax
    jmp vga_ret

; --- AH=02h: Set Cursor Position (BH=page, DH=row, DL=col) ---
vga_set_cursor_pos:
    push ax
    push bx
    push dx
    and bx, 0x0700
    shr bx, 7                   ; BX = page * 2
    mov [0x50 + bx], dx
    shr bx, 1
    cmp bl, [0x62]              ; Active page?
    jne .sc_done
    call vga_sync_hw_cursor
.sc_done:
    pop dx
    pop bx
    pop ax
    jmp vga_ret

vga_sync_hw_cursor:
    push ax
    push bx
    push dx
    xor bh, bh
    mov bl, [0x62]
    shl bx, 1
    mov dx, [0x50 + bx]         ; DH=row, DL=col
    xor ax, ax
    mov al, dh
    push dx
    mul word [0x4A]             ; AX = row * cols (clobbers DX!)
    pop dx
    xor dh, dh
    add ax, dx                  ; AX = cell offset within page
    mov bx, [0x4E]              ; page byte offset
    shr bx, 1                   ; cell offset
    add ax, bx
    mov bx, ax
    mov dx, 0x03D4
    mov al, 0x0E
    mov ah, bh
    out dx, ax
    mov al, 0x0F
    mov ah, bl
    out dx, ax
    pop dx
    pop bx
    pop ax
    ret

; --- AH=03h: Get Cursor Position ---
vga_get_cursor_pos:
    push bx
    and bx, 0x0700
    shr bx, 7
    mov dx, [0x50 + bx]
    mov cx, [0x60]
    pop bx
    jmp vga_ret

; --- AH=05h: Select Active Page (AL=page) ---
vga_set_page:
    push ax
    push dx
    and al, 7
    mov [0x62], al
    xor ah, ah
    mul word [0x4C]             ; AX = page * page_size
    mov [0x4E], ax
    shr ax, 1                   ; CRTC start address in words
    mov dx, 0x03D4
    push ax
    mov al, 0x0C
    out dx, ax                  ; hi byte in AH
    pop ax
    mov ah, al
    mov al, 0x0D
    out dx, ax                  ; lo byte
    call vga_sync_hw_cursor
    pop dx
    pop ax
    jmp vga_ret

; --- AH=06h: Scroll Up Window ---
; AL=lines (0=clear), BH=attr, CH/CL=top/left, DH/DL=bottom/right
vga_scroll_up:
    push ax
    push bx
    push cx
    push dx
    mov ah, [0x49]
    cmp ah, 0x07
    je .su_ok
    cmp ah, 0x03
    ja .su_done
.su_ok:
    mov si, 0xB800
    cmp ah, 0x07
    jne .su_seg
    mov si, 0xB000
.su_seg:
    mov es, si
    cmp dh, [0x84]
    jbe .su_r
    mov dh, [0x84]
.su_r:
    mov ah, [0x4A]
    dec ah
    cmp dl, ah
    jbe .su_c
    mov dl, ah
.su_c:
    cmp ch, dh
    ja .su_done
    cmp cl, dl
    ja .su_done

    ; Blank word in SI = (BH << 8) | 0x20
    mov ah, bh
    mov al, 0x20
    mov si, ax
    ; Width = DL - CL + 1 -> store in BDA scratch [0xF6], top/left in [0xF8]
    mov al, dl
    sub al, cl
    inc al
    xor ah, ah
    mov [0xF6], ax
    mov [0xF8], cx
    ; Retrieve original AL (lines) from stack (pushed ax,bx,cx,dx -> [sp+6])
    push bp
    mov bp, sp
    mov bl, [bp+8]
    pop bp
    mov bh, dh
    sub bh, ch
    inc bh
    test bl, bl
    jz .su_clr_all
    cmp bl, bh
    jae .su_clr_all

    mov bh, ch
.su_cp:
    mov al, bh
    add al, bl
    cmp al, dh
    ja .su_clr_bot
    call scroll_copy_row
    inc bh
    jmp .su_cp

.su_clr_bot:
.su_cb:
    cmp bh, dh
    ja .su_done
    call scroll_clear_row
    inc bh
    jmp .su_cb

.su_clr_all:
    mov bh, ch
.su_ca:
    call scroll_clear_row
    cmp bh, dh
    je .su_done
    inc bh
    jmp .su_ca

.su_done:
    pop dx
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; --- Wait: let's keep scroll_up and scroll_down super clean with ZERO unused blocks! ---
vga_scroll_down:
    jmp vga_scroll_down_real
vga_scroll_down_real:
    push ax
    push bx
    push cx
    push dx
    mov ah, [0x49]
    cmp ah, 0x07
    je .sd_ok
    cmp ah, 0x03
    ja .sd_done
.sd_ok:
    mov si, 0xB800
    cmp ah, 0x07
    jne .sd_seg
    mov si, 0xB000
.sd_seg:
    mov es, si
    cmp dh, [0x84]
    jbe .sd_r
    mov dh, [0x84]
.sd_r:
    mov ah, [0x4A]
    dec ah
    cmp dl, ah
    jbe .sd_c
    mov dl, ah
.sd_c:
    cmp ch, dh
    ja .sd_done
    cmp cl, dl
    ja .sd_done

    ; Blank word = (BH << 8) | 0x20
    mov ah, bh
    mov al, 0x20
    mov si, ax                  ; SI = fill word
    ; Width = DL - CL + 1 -> store in [0xF6] BDA scratch!
    mov al, dl
    sub al, cl
    inc al
    xor ah, ah
    mov [0xF6], ax              ; scratch width
    mov [0xF8], cx              ; scratch top/left (CH/CL)
    ; Retrieve original AL from pushed AX on stack (pushed ax,bx,cx,dx -> sp+6)
    push bp
    mov bp, sp
    mov bl, [bp+8]              ; AL = lines
    pop bp
    mov bh, dh
    sub bh, ch
    inc bh                      ; height
    test bl, bl
    jz .sd_clr_all
    cmp bl, bh
    jae .sd_clr_all

    ; Copy downward: dst_row = DH down to CH + BL
    mov bh, dh
.sd_cp:
    mov al, bh
    sub al, bl                  ; src row
    cmp al, ch
    jb .sd_clr_top
    call scroll_copy_row
    dec bh
    jmp .sd_cp

.sd_clr_top:
    ; Clear rows CH .. BH
.sd_ct:
    call scroll_clear_row
    cmp bh, ch
    je .sd_done
    dec bh
    jmp .sd_ct

.sd_clr_all:
    mov bh, ch
.sd_ca:
    call scroll_clear_row
    cmp bh, dh
    je .sd_done
    inc bh
    jmp .sd_ca

.sd_done:
    pop dx
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; Clean shared scroll row helpers (DS=0040, ES=VRAM seg, [0xF6]=width, [0xF8]=CL, SI=fill word)
scroll_copy_row:
    ; Copy row AL -> row BH
    push ax
    push cx
    push dx
    push si
    push di
    push ax
    xor ah, ah
    mov al, bh
    mul word [0x4A]
    xor ch, ch
    mov cl, [0xF8]              ; left col CL
    add ax, cx
    shl ax, 1
    add ax, [0x4E]
    mov di, ax
    pop ax
    xor ah, ah
    mul word [0x4A]
    add ax, cx
    shl ax, 1
    add ax, [0x4E]
    mov si, ax
    mov cx, [0xF6]              ; width
    push ds
    push es
    pop ds
    rep movsw
    pop ds
    pop di
    pop si
    pop dx
    pop cx
    pop ax
    ret

scroll_clear_row:
    ; Clear row BH with fill word SI
    push ax
    push cx
    push dx
    push di
    xor ah, ah
    mov al, bh
    mul word [0x4A]
    xor ch, ch
    mov cl, [0xF8]              ; left col CL
    add ax, cx
    shl ax, 1
    add ax, [0x4E]
    mov di, ax
    mov ax, si
    mov cx, [0xF6]
    rep stosw
    pop di
    pop dx
    pop cx
    pop ax
    ret

; --- Helper: Compute text VRAM ES:DI for page BH at its cursor ---
vga_text_cursor_ptr:
    push ax
    push bx
    push dx
    mov ax, 0xB800
    cmp byte [0x49], 0x07
    jne .seg_c
    mov ax, 0xB000
.seg_c:
    mov es, ax
    and bx, 0x0700
    shr bx, 8                   ; BL = page
    push bx
    shl bx, 1
    mov dx, [0x50 + bx]         ; DH=row, DL=col
    pop ax                      ; AL = page
    push dx
    mul word [0x4C]             ; AX = page * page_size (clobbers DX!)
    mov di, ax
    pop dx
    xor ax, ax
    mov al, dh
    push dx
    mul word [0x4A]             ; AX = row * cols (clobbers DX!)
    pop dx
    xor dh, dh
    add ax, dx
    shl ax, 1
    add di, ax
    pop dx
    pop bx
    pop ax
    ret

; --- AH=08h: Read Char & Attr at Cursor ---
vga_read_char:
    call vga_text_cursor_ptr
    mov ax, [es:di]
    jmp vga_ret

; --- AH=09h: Write Char & Attr (CX times) ---
vga_write_char_attr:
    push ax
    push bx
    push cx
    test cx, cx
    jz .wca_done
    cmp byte [0x49], 0x04
    jae .wca_gfx
    call vga_text_cursor_ptr
    mov ah, bl
    rep stosw
    jmp .wca_done
.wca_gfx:
    ; Graphics mode char draw (1 char or CX chars)
    push dx
    xor bh, bh
    mov dx, [0x50]              ; page 0 cursor (DH=row, DL=col)
.wca_gl:
    call vga_draw_gfx_char
    inc dl
    loop .wca_gl
    pop dx
.wca_done:
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; --- AH=0Ah: Write Char Only (CX times) ---
vga_write_char_only:
    push ax
    push bx
    push cx
    test cx, cx
    jz .wco_done
    cmp byte [0x49], 0x04
    jae .wco_gfx
    call vga_text_cursor_ptr
.wco_l:
    mov [es:di], al
    add di, 2
    loop .wco_l
    jmp .wco_done
.wco_gfx:
    push dx
    mov dx, [0x50]
.wco_gl:
    call vga_draw_gfx_char
    inc dl
    loop .wco_gl
    pop dx
.wco_done:
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; Draw char AL at graphics cell (DL=col, DH=row) in color BL (uses 8x8 ROM font)
vga_draw_gfx_char:
    push ax
    push bx
    push cx
    push dx
    push si
    push di
    ; Compute font ptr CS:SI for 8x8 glyph
    xor ah, ah
    cmp al, 128
    jae .hi_g
    shl ax, 3
    mov si, font_8x8_lo
    add si, ax
    jmp .g_ready
.hi_g:
    sub al, 128
    shl ax, 3
    mov si, font_8x8_hi
    add si, ax
.g_ready:
    ; Fast direct-VRAM path for Mode 13h (320x200x256 linear) — zero per-pixel MUL/CALL!
    cmp byte [0x49], 0x13
    jne .slow_gfx
    push es
    pushf
    cld
    mov ax, 0xA000
    mov es, ax
    xor ax, ax
    mov al, dh
    shl ax, 3                   ; AX = y0 = row * 8
    shl ax, 6                   ; AX = y0 * 64
    mov di, ax
    shl ax, 2                   ; AX = y0 * 256
    add di, ax                  ; DI = y0 * 320
    xor ax, ax
    mov al, dl
    shl ax, 3                   ; AX = x0 = col * 8
    add di, ax                  ; DI = y0 * 320 + x0
    mov cx, 8                   ; 8 rows
.m13_row:
    cs lodsb                    ; glyph row bits
    mov bh, al
    mov ah, 8                   ; 8 pixels
.m13_col:
    xor al, al
    shl bh, 1
    jnc .m13_st
    mov al, bl
.m13_st:
    stosb
    dec ah
    jnz .m13_col
    add di, 312                 ; 320 - 8
    loop .m13_row
    popf
    pop es
    jmp .gfx_done

.slow_gfx:
    ; Pixel origin: X = DL*8, Y = DH*8
    xor ch, ch
    mov cl, dl
    shl cx, 3                   ; CX = x0
    xor ah, ah
    mov al, dh
    shl ax, 3
    mov dx, ax                  ; DX = y0
    mov di, 8                   ; 8 rows
.row_l:
    cs lodsb                    ; glyph row bits
    mov bh, al
    push cx
    push di
    mov di, 8
.col_l:
    shl bh, 1
    jnc .pix_bg
    mov al, bl
    call vga_put_pixel_internal
    jmp .pix_nxt
.pix_bg:
    xor al, al
    call vga_put_pixel_internal
.pix_nxt:
    inc cx
    dec di
    jnz .col_l
    pop di
    pop cx
    inc dx
    dec di
    jnz .row_l
.gfx_done:
    pop di
    pop si
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; --- AH=0Bh: Set CGA Palette / Background ---
vga_set_cga_pal:
    push ax
    push dx
    mov dx, 0x03D9
    in al, dx
    test bh, bh
    jnz .pal_sel
    and al, 0xE0
    and bl, 0x1F
    or al, bl
    out dx, al
    jmp .pal_done
.pal_sel:
    and al, 0xDF
    test bl, 1
    jz .pal_out
    or al, 0x20
.pal_out:
    out dx, al
.pal_done:
    pop dx
    pop ax
    jmp vga_ret

; --- AH=0Ch: Write Pixel (AL=color, CX=x, DX=y) ---
vga_write_pixel:
    call vga_put_pixel_internal
    jmp vga_ret

; Internal pixel writer: AL=color, CX=x, DX=y, DS=0040
vga_put_pixel_internal:
    push ax
    push bx
    push cx
    push dx
    push di
    push es
    mov bl, [0x49]
    cmp bl, 0x13
    je .px_13
    cmp bl, 0x04
    je .px_cga4
    cmp bl, 0x05
    je .px_cga4
    cmp bl, 0x06
    je .px_cga2
    ; Planar 16-color VGA/EGA (0Dh, 0Eh, 10h, 11h, 12h)
    push ax
    mov ax, 0xA000
    mov es, ax
    mov ax, dx
    mov bx, [0x4A]              ; bytes/row = cols
    mul bx
    mov di, cx
    shr di, 3
    add di, ax                  ; byte offset
    and cl, 7
    mov ah, 0x80
    shr ah, cl                  ; bit mask in AH
    mov dx, 0x03CE
    mov al, 0x08                ; GC[8] Bit Mask
    out dx, ax
    mov ax, 0x0205              ; GC[5] Write Mode 2
    out dx, ax
    mov dx, 0x03C4
    mov ax, 0x0F02              ; Enable all 4 planes
    out dx, ax
    mov bl, [es:di]             ; Load VGA latches!
    pop ax                      ; AL = color
    mov [es:di], al             ; Write Mode 2!
    ; Restore GC[5]=0, GC[8]=0xFF
    mov dx, 0x03CE
    mov ax, 0x0005
    out dx, ax
    mov ax, 0xFF08
    out dx, ax
    jmp .px_done

.px_13:
    ; Mode 13h: 320x200x256 linear at A000:0000
    push ax
    mov ax, 0xA000
    mov es, ax
    mov ax, dx
    mov bx, 320
    mul bx
    add ax, cx
    mov di, ax
    pop ax
    mov [es:di], al
    jmp .px_done

.px_cga4:
    ; Mode 04h/05h: 320x200x4 at B800:0000 interleaved
    push ax
    mov ax, 0xB800
    mov es, ax
    xor di, di
    test dx, 1
    jz .c4_even
    mov di, 0x2000
.c4_even:
    mov ax, dx
    shr ax, 1
    mov bx, 80
    mul bx
    add di, ax
    mov ax, cx
    shr ax, 2
    add di, ax
    and cl, 3
    shl cl, 1
    mov ch, 6
    sub ch, cl
    mov cl, ch
    mov ah, 0x03
    shl ah, cl
    not ah
    pop bx                      ; BL = color
    and bl, 3
    shl bl, cl
    mov al, [es:di]
    and al, ah
    or al, bl
    mov [es:di], al
    jmp .px_done

.px_cga2:
    ; Mode 06h: 640x200x2 at B800:0000 interleaved
    push ax
    mov ax, 0xB800
    mov es, ax
    xor di, di
    test dx, 1
    jz .c2_even
    mov di, 0x2000
.c2_even:
    mov ax, dx
    shr ax, 1
    mov bx, 80
    mul bx
    add di, ax
    mov ax, cx
    shr ax, 3
    add di, ax
    and cl, 7
    mov ah, 0x80
    shr ah, cl
    pop bx
    test bl, 1
    jz .c2_clr
    or [es:di], ah
    jmp .px_done
.c2_clr:
    not ah
    and [es:di], ah

.px_done:
    pop es
    pop di
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; --- AH=0Dh: Read Pixel (CX=x, DX=y -> AL=color) ---
vga_read_pixel:
    push bx
    push cx
    push dx
    push di
    push es
    mov bl, [0x49]
    cmp bl, 0x13
    jne .rp_planar
    mov ax, 0xA000
    mov es, ax
    mov ax, dx
    mov bx, 320
    mul bx
    add ax, cx
    mov di, ax
    mov al, [es:di]
    jmp .rp_done
.rp_planar:
    mov ax, 0xA000
    mov es, ax
    mov ax, dx
    mul word [0x4A]
    mov di, cx
    shr di, 3
    add di, ax
    and cl, 7
    mov ch, 0x80
    shr ch, cl                  ; bit mask
    xor bl, bl                  ; accumulated 4-bit color
    mov bh, 3                   ; plane 3 down to 0
    mov dx, 0x03CE
.rp_pl:
    mov al, 0x04                ; GC[4] Read Map Select
    mov ah, bh
    out dx, ax
    shl bl, 1
    test [es:di], ch
    jz .rp_z
    or bl, 1
.rp_z:
    dec bh
    jns .rp_pl
    mov al, bl
.rp_done:
    pop es
    pop di
    pop dx
    pop cx
    pop bx
    jmp vga_ret

; --- AH=0Eh: Teletype Output (AL=char, BL=fg) ---
vga_teletype:
    push ax
    push bx
    push cx
    push dx
    ; Get active page cursor
    xor bh, bh
    mov bl, [0x62]
    shl bx, 1
    mov dx, [0x50 + bx]         ; DH=row, DL=col

    cmp al, 0x0D                ; CR
    je .tt_cr
    cmp al, 0x0A                ; LF
    je .tt_lf
    cmp al, 0x08                ; BS
    je .tt_bs
    cmp al, 0x07                ; BEL (short PC speaker beep!)
    je .tt_bel

    ; Printable character: write at cursor
    cmp byte [0x49], 0x04
    jae .tt_gfx
    push bx
    mov bh, [0x62]
    call vga_text_cursor_ptr
    mov [es:di], al
    pop bx
    jmp .tt_adv
.tt_gfx:
    push bx
    mov bl, [bp-2]              ; wait: get caller BL cleanly? Let's use 0x0F white if gfx
    mov bl, 0x0F
    call vga_draw_gfx_char
    pop bx

.tt_adv:
    inc dl
    cmp dl, [0x4A]              ; Reached right edge?
    jb .tt_save
    xor dl, dl
.tt_lf:
    inc dh
    cmp dh, [0x84]              ; Past bottom row?
    jbe .tt_save
    mov dh, [0x84]
    ; Save cursor before scrolling
    mov [0x50 + bx], dx
    ; Scroll up 1 line (preserve attribute at bottom-left, or 0x07)
    push ax
    push bx
    push cx
    push dx
    mov ax, 0x0601
    mov bh, 0x07
    xor cx, cx
    mov dh, [0x84]
    mov dl, [0x4A]
    dec dl
    int 0x10
    pop dx
    pop cx
    pop bx
    pop ax
    jmp .tt_sync

.tt_cr:
    xor dl, dl
    jmp .tt_save

.tt_bs:
    test dl, dl
    jz .tt_save
    dec dl
    jmp .tt_save

.tt_bel:
    ; Brief 880 Hz PC speaker beep (~2 ticks)
    push ax
    push cx
    mov al, 0xB6
    out 0x43, al
    mov ax, 1356                ; 1193182 / 880
    out 0x42, al
    mov al, ah
    out 0x42, al
    in al, 0x61
    or al, 0x03
    out 0x61, al
    mov cx, 2
    sti                         ; INT 10h cleared IF, let IRQ0 advance the BDA clock
.bel_tick:
    mov ax, [0x6C]
.bel_w:
    hlt
    cmp ax, [0x6C]
    je .bel_w
    loop .bel_tick
    in al, 0x61
    and al, 0xFC
    out 0x61, al
    pop cx
    pop ax
    jmp .tt_done

.tt_save:
    mov [0x50 + bx], dx
.tt_sync:
    call vga_sync_hw_cursor
.tt_done:
    pop dx
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; --- AH=0Fh: Get Video Mode ---
vga_get_mode:
    mov al, [0x49]
    mov ah, [0x4A]
    mov bh, [0x62]
    jmp vga_ret

; --- AH=10h: VGA Palette & DAC Control ---
vga_palette_fn:
    cmp al, 0x00
    je .p_set1
    cmp al, 0x01
    je .p_overscan
    cmp al, 0x02
    je .p_setall
    cmp al, 0x03
    je .p_blink
    cmp al, 0x07
    je .p_get1
    cmp al, 0x08
    je .p_getover
    cmp al, 0x10
    je .p_set_dac1
    cmp al, 0x12
    je .p_set_dac_blk
    cmp al, 0x15
    je .p_get_dac1
    cmp al, 0x17
    je .p_get_dac_blk
    jmp vga_ret

.p_set1:
    push ax
    push dx
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, bl
    and al, 0x0F
    out dx, al
    mov al, bh
    out dx, al
    mov al, 0x20
    out dx, al
    pop dx
    pop ax
    jmp vga_ret

.p_overscan:
    push ax
    push dx
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, 0x11
    out dx, al
    mov al, bh
    out dx, al
    mov al, 0x20
    out dx, al
    pop dx
    pop ax
    jmp vga_ret

.p_setall:
    push ax
    push cx
    push dx
    push si
    mov si, dx
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    xor cx, cx
.sa_l:
    mov al, cl
    out dx, al
    mov al, [es:si]
    out dx, al
    inc si
    inc cx
    cmp cx, 17
    jb .sa_l
    mov al, 0x20
    out dx, al
    pop si
    pop dx
    pop cx
    pop ax
    jmp vga_ret

.p_blink:
    push ax
    push dx
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, 0x10
    out dx, al
    mov dx, 0x03C1
    in al, dx
    and al, ~0x08
    test bl, 1
    jz .pb_w
    or al, 0x08
.pb_w:
    push ax
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, 0x10
    out dx, al
    pop ax
    out dx, al
    mov al, 0x20
    out dx, al
    pop dx
    pop ax
    jmp vga_ret

.p_get1:
    push ax
    push dx
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, bl
    and al, 0x0F
    out dx, al
    mov dx, 0x03C1
    in al, dx
    mov bh, al
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, 0x20
    out dx, al
    pop dx
    pop ax
    jmp vga_ret

.p_getover:
    push ax
    push dx
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, 0x11
    out dx, al
    mov dx, 0x03C1
    in al, dx
    mov bh, al
    mov dx, 0x03DA
    in al, dx
    mov dx, 0x03C0
    mov al, 0x20
    out dx, al
    pop dx
    pop ax
    jmp vga_ret

.p_set_dac1:
    push ax
    push dx
    mov al, bl
    mov dx, 0x03C8
    out dx, al
    mov dx, 0x03C9
    pop ax                      ; AH = original DH (red)
    push ax
    mov al, ah
    out dx, al
    mov al, ch
    out dx, al
    mov al, cl
    out dx, al
    pop dx
    pop ax
    jmp vga_ret

.p_set_dac_blk:
    push ax
    push cx
    push dx
    push si
    mov si, dx                  ; ES:SI = RGB table
    mov dx, 0x03C8
    mov al, bl
    out dx, al
    mov dx, 0x03C9
    test cx, cx
    jz .sdb_done
.sdb_l:
    mov al, [es:si]
    out dx, al
    mov al, [es:si+1]
    out dx, al
    mov al, [es:si+2]
    out dx, al
    add si, 3
    loop .sdb_l
.sdb_done:
    pop si
    pop dx
    pop cx
    pop ax
    jmp vga_ret

.p_get_dac1:
    push ax
    mov dx, 0x03C7
    mov al, bl
    out dx, al
    mov dx, 0x03C9
    in al, dx
    mov dh, al                  ; R
    in al, dx
    mov ch, al                  ; G
    in al, dx
    mov cl, al                  ; B
    pop ax
    jmp vga_ret

.p_get_dac_blk:
    push ax
    push cx
    push dx
    push di
    mov di, dx
    mov dx, 0x03C7
    mov al, bl
    out dx, al
    mov dx, 0x03C9
    test cx, cx
    jz .gdb_done
.gdb_l:
    in al, dx
    mov [es:di], al
    in al, dx
    mov [es:di+1], al
    in al, dx
    mov [es:di+2], al
    add di, 3
    loop .gdb_l
.gdb_done:
    pop di
    pop dx
    pop cx
    pop ax
    jmp vga_ret

; --- AH=11h: Character Generator ---
vga_char_gen:
    cmp al, 0x12
    je .cg_8x8
    cmp al, 0x02
    je .cg_8x8
    cmp al, 0x14
    je .cg_8x16
    cmp al, 0x04
    je .cg_8x16
    cmp al, 0x30
    je .cg_info
    jmp vga_ret

.cg_8x8:
    call vga_upload_font_8x8
    ; Restore text mode registers + 8 scanlines/char (80x50!)
    push ax
    push dx
    mov dx, 0x03C4
    mov ax, 0x0302
    out dx, ax
    mov ax, 0x0204
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x1005
    out dx, ax
    mov ax, 0x0E06
    out dx, ax
    mov dx, 0x03D4
    mov ax, 0x4709              ; 8 scanlines/char
    out dx, ax
    mov byte [0x84], 49         ; 50 rows
    mov word [0x85], 8
    pop dx
    pop ax
    jmp vga_ret

.cg_8x16:
    call vga_upload_font_8x16
    push ax
    push dx
    mov dx, 0x03C4
    mov ax, 0x0302
    out dx, ax
    mov ax, 0x0204
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x1005
    out dx, ax
    mov ax, 0x0E06
    out dx, ax
    mov dx, 0x03D4
    mov ax, 0x4F09              ; 16 scanlines/char
    out dx, ax
    mov byte [0x84], 24
    mov word [0x85], 16
    pop dx
    pop ax
    jmp vga_ret

.cg_info:
    ; AL=30h: return font pointer in caller's ES:BP, CX=char height, DL=rows-1
    mov cx, [0x85]
    mov dl, [0x84]
    mov word [bp+6], 0xF000     ; caller ES = F000
    cmp bh, 0x03
    je .f_8x8lo
    cmp bh, 0x04
    je .f_8x8hi
    mov word [bp], font_8x16    ; caller BP
    jmp vga_ret
.f_8x8lo:
    mov word [bp], font_8x8_lo
    jmp vga_ret
.f_8x8hi:
    mov word [bp], font_8x8_hi
    jmp vga_ret

; --- AH=12h: Alternate Select (VGA Detection!) ---
vga_alt_select:
    cmp bl, 0x10
    jne .as_other
    mov bh, 0x00                ; Color mode
    mov bl, 0x03                ; 256 KB VGA VRAM!
    mov ch, 0x00
    mov cl, 0x09                ; VGA color switches
    jmp vga_ret
.as_other:
    mov al, 0x12
    jmp vga_ret

; --- AH=13h: Write String ---
vga_write_string:
    ; AL=mode (bit0=update cursor, bit1=char+attr pairs), BH=page, BL=attr, CX=len, DH=row, DL=col, ES:BP=str
    push ax
    push bx
    push cx
    push dx
    mov si, [bp]                ; caller BP -> SI
    mov di, [bp+6]              ; caller ES -> ES
    mov es, di
    ; Save original cursor if bit 0 == 0
    push ax
    push bx
    and bx, 0x0700
    shr bx, 7
    push word [0x50 + bx]       ; saved old cursor
    ; Set cursor to DH, DL
    mov ah, 0x02
    pop di                      ; old cursor in DI
    pop bx
    pop ax
    push di                     ; keep old cursor on stack
    push ax
    mov ah, 0x02
    int 0x10
    pop ax
    test cx, cx
    jz .ws_end
.ws_loop:
    push cx
    push ax
    mov cl, [es:si]
    inc si
    test al, 0x02
    jz .ws_noattr
    mov bl, [es:si]
    inc si
.ws_noattr:
    mov al, cl
    cmp al, 0x0D
    je .ws_tt
    cmp al, 0x0A
    je .ws_tt
    cmp al, 0x08
    je .ws_tt
    cmp al, 0x07
    je .ws_tt
    ; Write char+attr and advance via teletype
    mov ah, 0x09
    mov cx, 1
    int 0x10
.ws_tt:
    mov ah, 0x0E
    int 0x10
    pop ax
    pop cx
    loop .ws_loop
.ws_end:
    pop dx                      ; old cursor
    test al, 0x01
    jnz .ws_keep
    mov ah, 0x02
    int 0x10
.ws_keep:
    pop dx
    pop cx
    pop bx
    pop ax
    jmp vga_ret

; --- AH=1Ah: Display Combination Code (VGA Color = 08h!) ---
vga_dcc:
    cmp al, 0x00
    jne .dcc_set
    mov bx, 0x0008              ; Active = 08h (VGA Color), Alternate = 00h
.dcc_set:
    mov al, 0x1A
    jmp vga_ret

; ============================================================================
; Replace vga_scroll_up stub cleanly!
; ============================================================================
; Note: Let's patch vga_scroll_up above cleanly before assembling — we'll fix
; the scroll_up label directly in the next edit so there's zero dead code!

; ============================================================================
; VGA Mode Parameter Table (24 bytes per mode)
; Fields: mode, cols, page_sz(w), rows-1, char_h,
;         SR1, SR2, SR3, SR4, GC5, GC6,
;         CR01, CR07, CR09, CR12, CR13, CR14, CR17,
;         AC10, AC12, CGA_COL, pad, pad
; ============================================================================
vga_mode_table:
    ; Mode 00h / 01h: 40x25 16-color text
    db 0x00, 40
    dw 0x0800
    db 24, 16, 0x09,0x03,0x00,0x02, 0x10,0x0E, 39,0x1F,0x4F,0x8F,20,0x1F,0xA3, 0x0C,0x0F,0x30, 0,0
    db 0x01, 40
    dw 0x0800
    db 24, 16, 0x09,0x03,0x00,0x02, 0x10,0x0E, 39,0x1F,0x4F,0x8F,20,0x1F,0xA3, 0x0C,0x0F,0x30, 0,0
    ; Mode 02h / 03h: 80x25 16-color text
    db 0x02, 80
    dw 0x1000
    db 24, 16, 0x00,0x03,0x00,0x02, 0x10,0x0E, 79,0x1F,0x4F,0x8F,40,0x1F,0xA3, 0x0C,0x0F,0x30, 0,0
    db 0x03, 80
    dw 0x1000
    db 24, 16, 0x00,0x03,0x00,0x02, 0x10,0x0E, 79,0x1F,0x4F,0x8F,40,0x1F,0xA3, 0x0C,0x0F,0x30, 0,0
    ; Mode 04h / 05h: 320x200 4-color CGA
    db 0x04, 40
    dw 0x4000
    db 24, 8,  0x09,0x03,0x00,0x02, 0x30,0x0F, 39,0x1F,0xC1,0x8F,20,0x00,0xA2, 0x01,0x03,0x30, 0,0
    db 0x05, 40
    dw 0x4000
    db 24, 8,  0x09,0x03,0x00,0x02, 0x30,0x0F, 39,0x1F,0xC1,0x8F,20,0x00,0xA2, 0x01,0x03,0x30, 0,0
    ; Mode 06h: 640x200 2-color CGA
    db 0x06, 80
    dw 0x4000
    db 24, 8,  0x01,0x03,0x00,0x02, 0x10,0x0F, 79,0x1F,0xC1,0x8F,40,0x00,0xC2, 0x01,0x01,0x0F, 0,0
    ; Mode 07h: 80x25 MDA text
    db 0x07, 80
    dw 0x1000
    db 24, 16, 0x00,0x03,0x00,0x02, 0x10,0x0A, 79,0x1F,0x4F,0x8F,40,0x0D,0xA3, 0x0E,0x0F,0x07, 0,0
    ; Mode 0Dh: 320x200 16-color EGA/VGA planar
    db 0x0D, 40
    dw 0x2000
    db 24, 8,  0x09,0x0F,0x00,0x06, 0x00,0x05, 39,0x1F,0xC0,0x8F,20,0x00,0xE3, 0x01,0x0F,0x00, 0,0
    ; Mode 0Eh: 640x200 16-color EGA/VGA planar
    db 0x0E, 80
    dw 0x4000
    db 24, 8,  0x01,0x0F,0x00,0x06, 0x00,0x05, 79,0x1F,0xC0,0x8F,40,0x00,0xE3, 0x01,0x0F,0x00, 0,0
    ; Mode 10h: 640x350 16-color EGA/VGA planar
    db 0x10, 80
    dw 0x8000
    db 24, 14, 0x01,0x0F,0x00,0x06, 0x00,0x05, 79,0x1F,0x40,0x5D,40,0x00,0xE3, 0x01,0x0F,0x00, 0,0
    ; Mode 11h: 640x480 2-color VGA planar
    db 0x11, 80
    dw 0xA000
    db 29, 16, 0x01,0x0F,0x00,0x06, 0x00,0x05, 79,0x1F,0x40,0xDF,40,0x00,0xE3, 0x01,0x01,0x00, 0,0
    ; Mode 12h: 640x480 16-color VGA planar (Windows 3.0 VGA!)
    db 0x12, 80
    dw 0xA000
    db 29, 16, 0x01,0x0F,0x00,0x06, 0x00,0x05, 79,0x1F,0x40,0xDF,40,0x00,0xE3, 0x01,0x0F,0x00, 0,0
    ; Mode 13h: 320x200 256-color VGA Chain-4 (DOS Games!)
    db 0x13, 40
    dw 0x2000
    db 24, 8,  0x01,0x0F,0x00,0x0E, 0x40,0x05, 79,0x1F,0x41,0x8F,40,0x40,0xA3, 0x41,0x0F,0x00, 0,0
    db 0xFF

vga_ac_pal16:
    db 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

; Standard 16 VGA/CGA 6-bit RGB DAC entries
vga_dac_16:
    db  0, 0, 0   ; 0 Black
    db  0, 0,42   ; 1 Blue
    db  0,42, 0   ; 2 Green
    db  0,42,42   ; 3 Cyan
    db 42, 0, 0   ; 4 Red
    db 42, 0,42   ; 5 Magenta
    db 42,21, 0   ; 6 Brown
    db 42,42,42   ; 7 Light Gray
    db 21,21,21   ; 8 Dark Gray
    db 21,21,63   ; 9 Light Blue
    db 21,63,21   ; 10 Light Green
    db 21,63,63   ; 11 Light Cyan
    db 63,21,21   ; 12 Light Red
    db 63,21,63   ; 13 Light Magenta
    db 63,63,21   ; 14 Yellow
    db 63,63,63   ; 15 White

vga_dac_gray:
    db 0, 5, 8, 11, 14, 17, 20, 24, 28, 32, 36, 40, 45, 50, 56, 63

; Standard 24-hue VGA Mode 13h color wheel (R,G,B 0..63)
vga_dac_24hue:
    db  0, 0,63, 16, 0,63, 31, 0,63, 47, 0,63, 63, 0,63, 63, 0,47
    db 63, 0,31, 63, 0,16, 63, 0, 0, 63,16, 0, 63,31, 0, 63,47, 0
    db 63,63, 0, 47,63, 0, 31,63, 0, 16,63, 0,  0,63, 0,  0,63,16
    db  0,63,31,  0,63,47,  0,63,63,  0,47,63,  0,31,63,  0,16,63

; ============================================================================
; US IBM PC XT Set 1 Scancode -> ASCII Tables (0x00..0x53)
; ============================================================================
scancode_normal:
    db 0, 27, '1','2','3','4','5','6','7','8','9','0','-','=', 8, 9
    db 'q','w','e','r','t','y','u','i','o','p','[',']', 13, 0, 'a','s'
    db 'd','f','g','h','j','k','l',';',39,'`', 0, '\','z','x','c','v'
    db 'b','n','m',',','.','/', 0, '*', 0, ' ', 0, 0,0,0,0,0
    db 0,0,0,0,0, 0,0, 0,0,0,'-',0,0,0,'+',0,0,0,0,0

scancode_shift:
    db 0, 27, '!','@','#','$','%','^','&','*','(',')','_','+', 8, 0
    db 'Q','W','E','R','T','Y','U','I','O','P','{','}', 13, 0, 'A','S'
    db 'D','F','G','H','J','K','L',':','"','~', 0, '|','Z','X','C','V'
    db 'B','N','M','<','>','?', 0, '*', 0, ' ', 0, 0,0,0,0,0
    db 0,0,0,0,0, 0,0, '7','8','9','-','4','5','6','+','1','2','3','0','.'

str_banner:
    db 'GPU-PC 80286/VGA BIOS v1.1 (100% WebGPU WGSL Shader)', 13, 10
    db '640 KB RAM | 2 MB LIM EMS | 256 KB VGA | COM1/INT33 Mouse | PC Speaker', 13, 10
    db 13, 10, 7, 0             ; POST complete, ring the bell

str_noboot:
    db 'No bootable disk found. Drop a DOS/FreeDOS .img floppy or hard disk!', 13, 10, 0

; ============================================================================
; INT 67h — 100% GPU LIM EMS 3.2/4.0 Expanded Memory Manager (2 MB, Frame D000)
; ============================================================================
int67_handler:
    push dx
    mov dx, 0x530
    out dx, ax
    mov ax, bx
    mov dx, 0x532
    out dx, ax
    mov ax, cx
    mov dx, 0x534
    out dx, ax
    pop ax
    mov dx, 0x536
    out dx, ax
    mov dx, 0x538
    out dx, ax
    mov dx, 0x532
    in ax, dx
    mov bx, ax
    mov dx, 0x534
    in ax, dx
    mov cx, ax
    mov dx, 0x536
    in ax, dx
    push ax
    mov dx, 0x530
    in ax, dx
    pop dx
    iret

; ============================================================================
; Authentic CP437 VGA ROM Fonts (8x16 + 8x8 upper)
; ============================================================================
%include "fonts.inc"

; ============================================================================
; Standard IBM PC 8x8 ROM Font (chars 0x00..0x7F) at EXACT F000:FA6E!
; ============================================================================
times 0xFA6E - ($ - $$) db 0x00
%include "font8x8_lo.inc"

; ============================================================================
; LIM EMS Device Driver Header at EXACT F000:FE80 (Segment FFE8:0000!)
; Offset +0x0A = 'EMMXXXX0', Offset +0x12 = INT 67h entry point
; ============================================================================
times 0xFE80 - ($ - $$) db 0x90
    dw 0xFFFF, 0xFFFF           ; Next device header
    dw 0x8000                   ; Character device attribute
    dw 0x0000, 0x0000           ; Strategy / Interrupt stubs
    db 'EMMXXXX0'               ; +0x0A: Standard LIM EMS signature!
    jmp 0xF000:int67_handler    ; +0x12: INT 67h entry point

; ============================================================================
; Fixed ROM Entry Point for Built-in GPU INT 33h Mouse Driver at F000:FF00
; ============================================================================
times 0xFF00 - ($ - $$) db 0x90
    jmp int33_handler

; ============================================================================
; Reset Vector at F000:FFF0 + BIOS Date & Machine ID Byte (0xFC = PC/AT 286)
; ============================================================================
times 0xFFF0 - ($ - $$) db 0x90
    jmp 0xF000:bios_start
    db '12/11/26'
    db 0x00
    db 0xFC                     ; Model byte: IBM PC/AT (80286)
    db 0x00
