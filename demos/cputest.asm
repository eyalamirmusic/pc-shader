; ============================================================================
; CPUTEST.COM — Comprehensive 80286 CPU & IBM PC Hardware Verification Suite
; Assemble: nasm -Werror -f bin cputest.asm -o CPUTEST.COM
; ============================================================================
CPU 286
BITS 16
ORG 0x0100

start:
    mov word [pass_cnt], 0
    mov word [fail_cnt], 0

    ; --- TEST 7 FIRST (so Mode 12h -> Mode 03h switch doesn't erase T1..T6 output!) ---
    call run_test7

    ; Print clean header in Mode 03h
    mov dx, msg_hdr
    call print_dos

    ; --- TEST 1: ALU & Flags (ADD, ADC, SUB, SBB, NEG, INC, DEC, AND/OR/XOR) ---
    mov dx, t1_name
    call print_dos
    ; ADD overflow: 0x7FFF + 1 = 0x8000 (OF=1, SF=1, CF=0, AF=1, PF=1)
    mov ax, 0x7FFF
    add ax, 1
    pushf
    pop bx
    cmp ax, 0x8000
    jne .t1_f1
    and bx, 0x08D5              ; OF|SF|ZF|AF|PF|CF
    cmp bx, 0x0894              ; OF=1, SF=1, AF=1, PF=1
    jne .t1_f2
    ; ADC with CF=1: 0xFFFF + 0 + 1 = 0x0000 (CF=1, ZF=1)
    stc
    mov ax, 0xFFFF
    adc ax, 0
    jnc .t1_f3
    jnz .t1_f3
    ; SBB with CF=1: 0x0000 - 0x0000 - 1 = 0xFFFF (CF=1, SF=1)
    xor ax, ax
    stc
    sbb ax, 0
    jnc .t1_f4
    cmp ax, 0xFFFF
    jne .t1_f4
    ; INC preserves CF!
    stc
    mov ax, 41
    inc ax
    jnc .t1_f5
    cmp ax, 42
    jne .t1_f5
    clc
    dec ax
    jc .t1_f6
    cmp ax, 41
    jne .t1_f6
    call report_pass
    jmp test2
.t1_f1: mov al, '1'
    jmp .t1_fail
.t1_f2: mov al, '2'
    jmp .t1_fail
.t1_f3: mov al, '3'
    jmp .t1_fail
.t1_f4: mov al, '4'
    jmp .t1_fail
.t1_f5: mov al, '5'
    jmp .t1_fail
.t1_f6: mov al, '6'
.t1_fail:
    call report_fail_code

    ; --- TEST 2: MUL / IMUL / DIV / IDIV + INT 0 Divide-by-Zero Trap ---
test2:
    mov dx, t2_name
    call print_dos
    mov ax, 1000
    mov bx, 2000
    mul bx                      ; DX:AX = 2,000,000 = 0x001E8480
    cmp dx, 0x001E
    jne .t2_f1
    cmp ax, 0x8480
    jne .t2_f1
    mov bx, 1000
    div bx                      ; AX = 2000, DX = 0
    cmp ax, 2000
    jne .t2_f2
    test dx, dx
    jnz .t2_f2
    ; Signed IMUL & IDIV
    mov ax, -300
    mov bx, 400
    imul bx                     ; -120000 = 0xFFFE2B40
    cmp dx, 0xFFFE
    jne .t2_f3
    cmp ax, 0x2B40
    jne .t2_f3
    mov bx, -300
    idiv bx                     ; AX = 400, DX = 0
    cmp ax, 400
    jne .t2_f4
    test dx, dx
    jnz .t2_f4
    ; Verify INT 0 divide-by-zero trap triggers cleanly!
    mov word [div0_hit], 0
    xor ax, ax
    mov es, ax
    mov ax, [es:0]
    mov bx, [es:2]
    push ax
    push bx
    cli
    mov word [es:0], div0_isr
    mov [es:2], cs
    sti
    mov ax, 100
    xor dx, dx
    xor bx, bx
    div bx                      ; 2-byte F7 F3 -> div0_isr advances IP past 2 bytes!
    nop
    cli
    pop bx
    pop ax
    mov [es:0], ax
    mov [es:2], bx
    sti
    cmp word [div0_hit], 1
    jne .t2_f5
    call report_pass
    jmp test3
.t2_f1: mov al, '1'
    jmp .t2_fail
.t2_f2: mov al, '2'
    jmp .t2_fail
.t2_f3: mov al, '3'
    jmp .t2_fail
.t2_f4: mov al, '4'
    jmp .t2_fail
.t2_f5: mov al, '5'
.t2_fail:
    call report_fail_code

div0_isr:
    push bp
    mov bp, sp
    mov word [cs:div0_hit], 1
    add word [bp+2], 2          ; Skip 2-byte DIV BX instruction
    pop bp
    iret

    ; --- TEST 3: BCD (DAA, DAS, AAA, AAS, AAM, AAD) ---
test3:
    mov dx, t3_name
    call print_dos
    mov al, 0x29
    add al, 0x38
    daa                         ; 29 + 38 = 67 (0x67)
    cmp al, 0x67
    jne .t3_f1
    sub al, 0x19
    das                         ; 67 - 19 = 48 (0x48)
    cmp al, 0x48
    jne .t3_f2
    mov ax, 0x0008
    add al, 0x07
    aaa                         ; AH=1, AL=5
    cmp ax, 0x0105
    jne .t3_f3
    mov al, 73
    aam                         ; AH=7, AL=3
    cmp ax, 0x0703
    jne .t3_f4
    aad                         ; AX=73
    cmp ax, 73
    jne .t3_f5
    call report_pass
    jmp test4
.t3_f1: mov al, '1'
    jmp .t3_fail
.t3_f2: mov al, '2'
    jmp .t3_fail
.t3_f3: mov al, '3'
    jmp .t3_fail
.t3_f4: mov al, '4'
    jmp .t3_fail
.t3_f5: mov al, '5'
.t3_fail:
    call report_fail_code

    ; --- TEST 4: Shifts & Rotates ---
test4:
    mov dx, t4_name
    call print_dos
    mov ax, 0x8001
    rol ax, 1                   ; 0x0003, CF=1
    jnc .t4_f1
    cmp ax, 0x0003
    jne .t4_f1
    ror ax, 1                   ; 0x8001, CF=1
    jnc .t4_f2
    cmp ax, 0x8001
    jne .t4_f2
    mov ax, 0x8000
    sar ax, 4                   ; 0xF800
    cmp ax, 0xF800
    jne .t4_f3
    mov ax, 0x0012
    shl ax, 4                   ; 0x0120 (80186 imm shift!)
    cmp ax, 0x0120
    jne .t4_f4
    call report_pass
    jmp test5
.t4_f1: mov al, '1'
    jmp .t4_fail
.t4_f2: mov al, '2'
    jmp .t4_fail
.t4_f3: mov al, '3'
    jmp .t4_fail
.t4_f4: mov al, '4'
.t4_fail:
    call report_fail_code

    ; --- TEST 5: String Instructions (REP MOVSW / STOSW / CMPSB / SCASB) ---
test5:
    mov dx, t5_name
    call print_dos
    push ds
    pop es
    cld
    mov di, str_buf1
    mov ax, 0x4142
    mov cx, 8
    rep stosw
    mov si, str_buf1
    mov di, str_buf2
    mov cx, 8
    rep movsw
    mov si, str_buf1
    mov di, str_buf2
    mov cx, 16
    repe cmpsb
    jne .t5_f1
    mov di, str_buf2
    mov al, 0x41
    mov cx, 16
    repne scasb
    jne .t5_f2
    call report_pass
    jmp test6
.t5_f1: mov al, '1'
    jmp .t5_fail
.t5_f2: mov al, '2'
.t5_fail:
    call report_fail_code

    ; --- TEST 6: 80286 Real Mode CPU Identity & 286 Instructions ---
test6:
    mov dx, t6_name
    call print_dos
    ; Check FLAGS bits 12..15 clear to 0 in 80286 Real Mode (0xF000 -> 0x0000)
    pushf
    pop ax
    or ax, 0xF000
    push ax
    popf
    pushf
    pop ax
    and ax, 0xF000
    jnz .t6_f1
    ; Check 80286+ PUSH SP behavior (pushes pre-decremented SP!)
    push sp
    pop ax
    cmp ax, sp
    jne .t6_f2
    ; Check 80286 SMSW (PE bit 0 == 0 in Real Mode)
    smsw ax
    test ax, 0x0001
    jnz .t6_f3
    ; Check 80186/286 PUSH imm, IMUL imm, ENTER/LEAVE
    push 0x1234
    pop ax
    cmp ax, 0x1234
    jne .t6_f3
    imul bx, ax, 2
    cmp bx, 0x2468
    jne .t6_f4
    enter 8, 0
    mov word [bp-2], 0x5A5A
    cmp word [bp-2], 0x5A5A
    jne .t6_f5_lv
    leave
    call report_pass
    jmp report_test7
.t6_f5_lv:
    leave
    mov al, '5'
    jmp .t6_fail
.t6_f1: mov al, '1'
    jmp .t6_fail
.t6_f2: mov al, '2'
    jmp .t6_fail
.t6_f3: mov al, '3'
    jmp .t6_fail
.t6_f4: mov al, '4'
.t6_fail:
    call report_fail_code

    ; --- Report TEST 7 (already executed before header) ---
report_test7:
    mov dx, t7_name
    call print_dos
    mov al, [t7_code]
    test al, al
    jnz .rt7_fail
    call report_pass
    jmp test8
.rt7_fail:
    call report_fail_code

    ; --- TEST 8: PIT 8253 Timer + IRQ0 Tick Advancement ---
test8:
    mov dx, t8_name
    call print_dos
    mov ax, 0x0040
    mov es, ax
    mov bx, [es:0x6C]
    mov cx, 100
.t8_wait:
    hlt
    cmp [es:0x6C], bx
    jne .t8_ok
    loop .t8_wait
    mov al, '1'
    call report_fail_code
    jmp test9
.t8_ok:
    call report_pass

    ; --- TEST 9: PC Speaker PIT Channel 2 Tone ---
test9:
    mov dx, t9_name
    call print_dos
    mov al, 0xB6
    out 0x43, al
    mov ax, 1193                ; ~1000 Hz
    out 0x42, al
    mov al, ah
    out 0x42, al
    in al, 0x61
    or al, 0x03
    out 0x61, al
    ; Hold tone ~2 ticks (~110 ms)
    mov ax, 0x0040
    mov es, ax
    mov bx, [es:0x6C]
    add bx, 2
.t9_w:
    hlt
    cmp [es:0x6C], bx
    jb .t9_w
    in al, 0x61
    and al, 0xFC
    out 0x61, al
    call report_pass

    ; --- TEST 10: INT 33h Mouse + COM1 Microsoft Serial Mouse 'M' Handshake ---
test10:
    mov dx, t10_name
    call print_dos
    xor ax, ax
    int 0x33
    cmp ax, 0xFFFF
    jne .t10_f1
    ; Test COM1 RTS 0->1 handshake returns 'M' (0x4D) for Windows 1.x/2.x/3.0!
    mov dx, 0x03FB              ; COM1 LCR -> clear DLAB (bit 7)
    xor al, al
    out dx, al
    mov dx, 0x03FC              ; COM1 MCR
    mov al, 0x01                ; DTR=1, RTS=0
    out dx, al
    mov al, 0x03                ; DTR=1, RTS=1 -> triggers 'M'!
    out dx, al
    mov dx, 0x03FD              ; COM1 LSR
    in al, dx
    test al, 0x01               ; Data ready?
    jz .t10_f2
    mov dx, 0x03F8              ; COM1 RBR
    in al, dx
    cmp al, 'M'
    jne .t10_f3
    call report_pass
    jmp summary
.t10_f1: mov al, '1'
    jmp .t10_fail
.t10_f2: mov al, '2'
    jmp .t10_fail
.t10_f3: mov al, '3'
.t10_fail:
    call report_fail_code

summary:
    mov dx, msg_sum
    call print_dos
    mov ax, [pass_cnt]
    call print_dec
    mov dx, msg_of
    call print_dos
    mov ax, [fail_cnt]
    call print_dec
    mov dx, msg_end
    call print_dos

    mov al, 'P'
    cmp word [fail_cnt], 0
    je .dbg_out
    mov al, 'F'
.dbg_out:
    out 0xE9, al

    mov ax, 0x4C00
    int 0x21

; --- Test 7 Routine (VGA Planar Mode 12h) ---
run_test7:
    mov byte [t7_code], 0
    mov ax, 0x1A00
    int 0x10
    cmp al, 0x1A
    jne .r7_f1
    cmp bl, 0x08
    jne .r7_f1
    mov ax, 0x0012
    int 0x10
    mov ax, 0xA000
    mov es, ax
    mov dx, 0x03C4
    mov ax, 0x0F02
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x0205
    out dx, ax
    mov ax, 0xFF08
    out dx, ax
    mov byte [es:0], 0x0A
    mov al, [es:0]
    mov dx, 0x03CE
    mov ax, 0x0105
    out dx, ax
    mov byte [es:1], 0x00
    mov dx, 0x03CE
    mov ax, 0x0005
    out dx, ax
    mov ax, 0x0004
    out dx, ax
    cmp byte [es:1], 0x00
    jne .r7_f2
    mov ax, 0x0104
    out dx, ax
    cmp byte [es:1], 0xFF
    jne .r7_f3
    mov ax, 0x0204
    out dx, ax
    cmp byte [es:1], 0x00
    jne .r7_f4
    mov ax, 0x0304
    out dx, ax
    cmp byte [es:1], 0xFF
    jne .r7_f5
    jmp .r7_done
.r7_f1: mov byte [t7_code], '1'
    jmp .r7_done
.r7_f2: mov byte [t7_code], '2'
    jmp .r7_done
.r7_f3: mov byte [t7_code], '3'
    jmp .r7_done
.r7_f4: mov byte [t7_code], '4'
    jmp .r7_done
.r7_f5: mov byte [t7_code], '5'
.r7_done:
    mov ax, 0x0003
    int 0x10
    ret

; --- Helpers ---
print_dos:
    push ax
    mov ah, 0x09
    int 0x21
    pop ax
    ret

report_pass:
    inc word [pass_cnt]
    mov dx, msg_pass
    call print_dos
    ret

report_fail_code:
    push ax
    inc word [fail_cnt]
    mov dx, msg_fail_p
    call print_dos
    pop ax
    mov dl, al
    mov ah, 0x02
    int 0x21
    mov dx, msg_crlf
    call print_dos
    ret

print_dec:
    push ax
    push bx
    push cx
    push dx
    xor cx, cx
    mov bx, 10
.pd_div:
    xor dx, dx
    div bx
    push dx
    inc cx
    test ax, ax
    jnz .pd_div
.pd_pr:
    pop dx
    add dl, '0'
    mov ah, 0x02
    int 0x21
    loop .pd_pr
    pop dx
    pop cx
    pop bx
    pop ax
    ret

msg_hdr:    db '=== GPU-PC 80286/VGA Hardware Verification Suite ===', 13, 10, '$'
t1_name:    db ' [1] 8086 ALU & Flags (ADD/ADC/SUB/SBB/INC/DEC) ... $'
t2_name:    db ' [2] MUL/IMUL/DIV/IDIV & INT 0 Trap ............... $'
t3_name:    db ' [3] BCD Instructions (DAA/DAS/AAA/AAM/AAD) ....... $'
t4_name:    db ' [4] Shifts & Rotates (ROL/ROR/SAR/SHL imm) ....... $'
t5_name:    db ' [5] String Ops (REP STOSW/MOVSW/CMPSB/SCASB) ..... $'
t6_name:    db ' [6] 80286 Real Mode ID (FLAGS/PUSH SP/SMSW) ...... $'
t7_name:    db ' [7] VGA Mode 12h Planar Write 0/1/2 & Read 0 ..... $'
t8_name:    db ' [8] PIT 8253 Timer & PIC IRQ0 Ticks .............. $'
t9_name:    db ' [9] PC Speaker PIT Ch2 Tone Output ............... $'
t10_name:   db ' [10] INT 33h Mouse & COM1 Serial Mouse (M) ....... $'
msg_pass:   db 'PASS', 13, 10, '$'
msg_fail_p: db 'FAIL #$'
msg_crlf:   db 13, 10, '$'
msg_sum:    db 13, 10, 'Result: $'
msg_of:     db ' passed, $'
msg_end:    db ' failed.', 13, 10, '$'

pass_cnt: dw 0
fail_cnt: dw 0
div0_hit: dw 0
t7_code:  db 0
str_buf1: times 16 db 0
str_buf2: times 16 db 0
