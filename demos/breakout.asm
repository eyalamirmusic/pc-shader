; ============================================================================
; BREAKOUT.COM — VGA Mode 13h (320x200x256) Arcade Game + Mouse + PC Speaker
; Assemble: nasm -Werror -f bin breakout.asm -o BREAKOUT.COM
; Controls: Mouse OR Left/Right Arrows (A/D) to move paddle, Space to launch,
;           ESC to exit back to DOS.
; ============================================================================
CPU 186
BITS 16
ORG 0x0100

SCREEN_W    equ 320
SCREEN_H    equ 200
PADDLE_W    equ 44
PADDLE_H    equ 6
PADDLE_Y    equ 184
BALL_SZ     equ 4
BRICK_COLS  equ 10
BRICK_ROWS  equ 6
BRICK_W     equ 28
BRICK_H     equ 8
BRICK_GAP   equ 2
BRICK_X0    equ 10
BRICK_Y0    equ 22

start:
    ; Enter VGA Mode 13h (320x200 256-color)
    mov ax, 0x0013
    int 0x10

    ; Initialize Mouse (INT 33h)
    xor ax, ax
    int 0x33
    mov [has_mouse], ax
    ; Set horizontal mouse range 0..319 and center cursor at x=160
    mov ax, 0x0007
    xor cx, cx
    mov dx, 319
    int 0x33
    mov ax, 0x0004
    mov cx, 160
    mov dx, 100
    int 0x33

    ; Hook INT 09h for real-time make/break key state (zero key-repeat lag!)
    cli
    xor ax, ax
    mov es, ax
    mov ax, [es:0x09 * 4]
    mov [old_int09_off], ax
    mov ax, [es:0x09 * 4 + 2]
    mov [old_int09_seg], ax
    mov word [es:0x09 * 4], kbd_isr
    mov [es:0x09 * 4 + 2], cs
    sti

    ; Program vibrant 256-color gradient palette for background & bricks
    call setup_palette

new_game:
    mov word [score], 0
    mov word [lives], 3
    mov word [bricks_left], BRICK_COLS * BRICK_ROWS
    mov byte [key_left], 0
    mov byte [key_right], 0
    mov byte [key_space], 0
    mov byte [key_esc], 0
    ; Fill brick grid (6 rows x 10 cols, color = row + 1)
    mov di, bricks
    mov cx, BRICK_ROWS
    mov al, 1
.init_r:
    push cx
    mov cx, BRICK_COLS
.init_c:
    mov [di], al
    inc di
    loop .init_c
    inc al
    pop cx
    loop .init_r

    call reset_ball
    mov word [paddle_x], 138
    call draw_full_scene

game_loop:
    ; Wait for VGA Vertical Retrace (port 0x3DA bit 3)
    call wait_vsync

    ; Tick down PC speaker SFX timer
    cmp word [sfx_ticks], 0
    je .no_sfx_dec
    dec word [sfx_ticks]
    jnz .no_sfx_dec
    call spk_off
.no_sfx_dec:

    ; Erase old ball & old paddle
    mov ax, [ball_x]
    mov bx, [ball_y]
    mov cx, BALL_SZ
    mov dx, BALL_SZ
    mov byte [fill_col], 16     ; dark navy bg
    call fill_rect

    mov ax, [paddle_x]
    mov bx, PADDLE_Y
    mov cx, PADDLE_W
    mov dx, PADDLE_H
    mov byte [fill_col], 16
    call fill_rect

    ; --- Read Mouse Position (if moved) ---
    cmp word [has_mouse], 0xFFFF
    jne .skip_mouse
    mov ax, 0x0003
    int 0x33                    ; BX=buttons, CX=x (0..319), DX=y
    cmp cx, [last_mx]
    je .chk_mbtn
    mov [last_mx], cx
    sub cx, PADDLE_W / 2
    cmp cx, 4
    jge .mx_lo
    mov cx, 4
.mx_lo:
    cmp cx, SCREEN_W - PADDLE_W - 4
    jle .mx_hi
    mov cx, SCREEN_W - PADDLE_W - 4
.mx_hi:
    mov [paddle_x], cx
.chk_mbtn:
    test bx, 1
    jz .skip_mouse
    mov byte [ball_stuck], 0
.skip_mouse:

    ; --- Apply Real-Time Held Key State (60 FPS smooth, zero repeat delay) ---
    cmp byte [key_esc], 0
    jne exit_game
    cmp byte [key_space], 0
    je .chk_kleft
    mov byte [ball_stuck], 0
.chk_kleft:
    cmp byte [key_left], 0
    je .chk_kright
    sub word [paddle_x], 5
    cmp word [paddle_x], 4
    jge .chk_kright
    mov word [paddle_x], 4
.chk_kright:
    cmp byte [key_right], 0
    je .key_drain
    add word [paddle_x], 5
    cmp word [paddle_x], SCREEN_W - PADDLE_W - 4
    jle .key_drain
    mov word [paddle_x], SCREEN_W - PADDLE_W - 4

    ; Drain BIOS keyboard buffer (prevents buffer-full beep and catches ESC/Space)
.key_drain:
    mov ah, 0x01
    int 0x16
    jz .keys_done
    xor ah, ah
    int 0x16
    cmp al, 27                  ; ESC -> exit!
    je exit_game
    cmp al, ' '
    jne .key_drain
    mov byte [ball_stuck], 0
    jmp .key_drain
.keys_done:

    ; --- Update Ball Physics ---
    cmp byte [ball_stuck], 0
    je .ball_free
    mov ax, [paddle_x]
    add ax, PADDLE_W / 2 - 2
    mov [ball_x], ax
    mov word [ball_y], PADDLE_Y - BALL_SZ - 1
    jmp .draw_dynamic

.ball_free:
    mov ax, [ball_x]
    add ax, [ball_vx]
    cmp ax, 4
    jge .bx_ok_l
    mov ax, 4
    neg word [ball_vx]
    mov ax, 2200
    call play_sfx
    mov ax, 4
.bx_ok_l:
    cmp ax, SCREEN_W - BALL_SZ - 4
    jle .bx_ok_r
    mov ax, SCREEN_W - BALL_SZ - 4
    neg word [ball_vx]
    push ax
    mov ax, 2200
    call play_sfx
    pop ax
.bx_ok_r:
    mov [ball_x], ax

    mov ax, [ball_y]
    add ax, [ball_vy]
    cmp ax, 14
    jge .by_ok_t
    mov ax, 14
    neg word [ball_vy]
    push ax
    mov ax, 2000
    call play_sfx
    pop ax
.by_ok_t:
    mov [ball_y], ax

    ; Check paddle collision
    cmp word [ball_vy], 0
    jle .chk_bricks
    mov ax, [ball_y]
    add ax, BALL_SZ
    cmp ax, PADDLE_Y
    jl .chk_bricks
    cmp ax, PADDLE_Y + PADDLE_H + 3
    jg .chk_miss
    mov ax, [ball_x]
    add ax, BALL_SZ
    cmp ax, [paddle_x]
    jl .chk_bricks
    mov bx, [paddle_x]
    add bx, PADDLE_W
    cmp [ball_x], bx
    jg .chk_bricks
    ; Bounce off paddle! Angle depends on hit offset
    mov word [ball_y], PADDLE_Y - BALL_SZ
    neg word [ball_vy]
    mov ax, [ball_x]
    sub ax, [paddle_x]
    cmp ax, 14
    jl .ang_left
    cmp ax, 30
    jg .ang_right
    jmp .pad_sfx
.ang_left:
    mov word [ball_vx], -2
    jmp .pad_sfx
.ang_right:
    mov word [ball_vx], 2
.pad_sfx:
    mov ax, 1500
    call play_sfx
    jmp .chk_bricks

.chk_miss:
    cmp word [ball_y], SCREEN_H - 4
    jl .chk_bricks
    ; Lost a life!
    mov ax, 5400
    call play_sfx
    dec word [lives]
    jz .game_over
    call reset_ball
    call draw_hud_nums
    jmp .draw_dynamic

.game_over:
    call spk_off
    mov ah, 0x02
    xor bh, bh
    mov dx, 0x0D0F
    int 0x10
    mov si, msg_gameover
    call print_bios_gfx
    xor ah, ah
    int 0x16
    cmp al, 27
    je exit_game
    jmp new_game

.chk_bricks:
    ; Test if ball center hits any brick
    mov ax, [ball_y]
    add ax, 2
    sub ax, BRICK_Y0
    jl .draw_dynamic
    xor dx, dx
    mov bx, BRICK_H + BRICK_GAP
    div bx                      ; AX = row
    cmp ax, BRICK_ROWS
    jae .draw_dynamic
    mov [tmp_row], ax
    mov ax, [ball_x]
    add ax, 2
    sub ax, BRICK_X0
    jl .draw_dynamic
    xor dx, dx
    mov bx, BRICK_W + BRICK_GAP
    div bx                      ; AX = col
    cmp ax, BRICK_COLS
    jae .draw_dynamic
    mov [tmp_col], ax

    ; Check brick[row * 10 + col]
    mov bx, [tmp_row]
    imul bx, bx, BRICK_COLS
    add bx, ax
    cmp byte [bricks + bx], 0
    je .draw_dynamic

    ; Brick hit! Destroy it, erase it, score +10, play rising pitch!
    mov byte [bricks + bx], 0
    neg word [ball_vy]
    add word [score], 10
    dec word [bricks_left]

    ; Compute brick pixel X, Y and erase
    mov ax, [tmp_col]
    imul ax, ax, BRICK_W + BRICK_GAP
    add ax, BRICK_X0
    mov bx, [tmp_row]
    imul bx, bx, BRICK_H + BRICK_GAP
    add bx, BRICK_Y0
    mov cx, BRICK_W
    mov dx, BRICK_H
    mov byte [fill_col], 16
    call fill_rect

    ; Higher pitch for higher rows!
    mov ax, [tmp_row]
    imul ax, ax, 220
    add ax, 900
    call play_sfx
    call draw_hud_nums

    cmp word [bricks_left], 0
    jne .draw_dynamic
    ; Victory!
    mov ah, 0x02
    xor bh, bh
    mov dx, 0x0D0E
    int 0x10
    mov si, msg_win
    call print_bios_gfx
    xor ah, ah
    int 0x16
    cmp al, 27
    je exit_game
    jmp new_game

.draw_dynamic:
    ; Draw glossy paddle
    mov ax, [paddle_x]
    mov bx, PADDLE_Y
    mov cx, PADDLE_W
    mov dx, 2
    mov byte [fill_col], 15     ; white highlight
    call fill_rect
    mov ax, [paddle_x]
    mov bx, PADDLE_Y + 2
    mov cx, PADDLE_W
    mov dx, PADDLE_H - 2
    mov byte [fill_col], 11     ; bright cyan body
    call fill_rect

    ; Draw bright yellow ball
    mov ax, [ball_x]
    mov bx, [ball_y]
    mov cx, BALL_SZ
    mov dx, BALL_SZ
    mov byte [fill_col], 14
    call fill_rect

    jmp game_loop

exit_game:
    cli
    xor ax, ax
    mov es, ax
    mov ax, [old_int09_off]
    mov [es:0x09 * 4], ax
    mov ax, [old_int09_seg]
    mov [es:0x09 * 4 + 2], ax
    sti
    call spk_off
    mov ax, 0x0003
    int 0x10
    mov ax, 0x4C00
    int 0x21

; Real-time INT 09h keyboard make/break state tracker (chains to BIOS)
kbd_isr:
    push ax
    in al, 0x60
    cmp al, 0xE0
    je .ki_chain
    mov ah, 1
    test al, 0x80
    jz .ki_make
    xor ah, ah
    and al, 0x7F
.ki_make:
    cmp al, 0x4B                ; Left arrow
    je .ki_left
    cmp al, 0x1E                ; A
    je .ki_left
    cmp al, 0x4D                ; Right arrow
    je .ki_right
    cmp al, 0x20                ; D
    je .ki_right
    cmp al, 0x39                ; Space
    je .ki_space
    cmp al, 0x01                ; ESC
    je .ki_esc
    jmp .ki_chain
.ki_left:
    mov [cs:key_left], ah
    jmp .ki_chain
.ki_right:
    mov [cs:key_right], ah
    jmp .ki_chain
.ki_space:
    mov [cs:key_space], ah
    jmp .ki_chain
.ki_esc:
    mov [cs:key_esc], ah
.ki_chain:
    pop ax
    jmp far [cs:old_int09_off]

; --- Helpers ---
reset_ball:
    mov word [ball_x], 158
    mov word [ball_y], PADDLE_Y - BALL_SZ - 1
    mov word [ball_vx], 2
    mov word [ball_vy], -2
    mov byte [ball_stuck], 1
    ret

setup_palette:
    ; Entry 16 = deep space navy (4, 6, 14)
    mov dx, 0x03C8
    mov al, 16
    out dx, al
    mov dx, 0x03C9
    mov al, 4
    out dx, al
    mov al, 6
    out dx, al
    mov al, 14
    out dx, al
    ; Entries 40..45 = 6 vibrant rainbow brick colors
    mov dx, 0x03C8
    mov al, 40
    out dx, al
    mov dx, 0x03C9
    mov si, brick_rgb
    mov cx, 18
.sp_l:
    lodsb
    out dx, al
    loop .sp_l
    ret

draw_full_scene:
    ; Clear screen to color 16 (deep navy)
    mov ax, 0xA000
    mov es, ax
    xor di, di
    mov ax, 0x1010
    mov cx, 32000
    rep stosw

    ; Border frame (left, right, top below HUD)
    mov ax, 0
    mov bx, 12
    mov cx, 320
    mov dx, 2
    mov byte [fill_col], 9
    call fill_rect
    mov ax, 0
    mov bx, 12
    mov cx, 3
    mov dx, 188
    call fill_rect
    mov ax, 317
    mov bx, 12
    mov cx, 3
    mov dx, 188
    call fill_rect

    ; Draw all alive bricks
    xor bp, bp                  ; row = 0..5
.dr_r:
    xor si, si                  ; col = 0..9
.dr_c:
    mov bx, bp
    imul bx, bx, BRICK_COLS
    add bx, si
    mov al, [bricks + bx]
    test al, al
    jz .dr_skip
    add al, 39                  ; palette 40..45
    mov [fill_col], al
    mov ax, si
    imul ax, ax, BRICK_W + BRICK_GAP
    add ax, BRICK_X0
    mov bx, bp
    imul bx, bx, BRICK_H + BRICK_GAP
    add bx, BRICK_Y0
    mov cx, BRICK_W
    mov dx, BRICK_H
    call fill_rect
.dr_skip:
    inc si
    cmp si, BRICK_COLS
    jb .dr_c
    inc bp
    cmp bp, BRICK_ROWS
    jb .dr_r

    call draw_hud
    ret

draw_hud:
    mov ah, 0x02
    xor bh, bh
    xor dx, dx
    int 0x10
    mov si, hud_txt
    call print_bios_gfx
    mov ah, 0x02
    xor bh, bh
    mov dx, 0x000B
    int 0x10
    mov si, hud_lives
    call print_bios_gfx
    mov ah, 0x02
    xor bh, bh
    mov dx, 0x0013
    int 0x10
    mov si, hud_help
    call print_bios_gfx
draw_hud_nums:
    mov ah, 0x02
    xor bh, bh
    mov dx, 0x0006
    int 0x10
    mov ax, [score]
    call print_num_gfx
    mov ah, 0x02
    xor bh, bh
    mov dx, 0x0011
    int 0x10
    mov ax, [lives]
    call print_num_gfx
    ret

print_bios_gfx:
    push ax
    push bx
.pbg:
    lodsb
    test al, al
    jz .pbg_d
    mov ah, 0x0E
    mov bx, 0x000F
    int 0x10
    jmp .pbg
.pbg_d:
    pop bx
    pop ax
    ret

print_num_gfx:
    push ax
    push bx
    push cx
    push dx
    xor cx, cx
    mov bx, 10
.png1:
    xor dx, dx
    div bx
    push dx
    inc cx
    test ax, ax
    jnz .png1
.png2:
    pop ax
    add al, '0'
    mov ah, 0x0E
    mov bx, 0x000E
    int 0x10
    loop .png2
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; Fill rectangle: AX=x, BX=y, CX=w, DX=h, [fill_col]=color
fill_rect:
    push ax
    push bx
    push cx
    push dx
    push di
    push es
    mov di, 0xA000
    mov es, di
    mov di, ax                  ; DI = x
    mov ax, bx                  ; AX = y
    shl ax, 6                   ; y * 64
    add di, ax
    shl ax, 2                   ; y * 256
    add di, ax                  ; DI = y*320 + x
    mov al, [fill_col]
.fr_row:
    push cx
    push di
    rep stosb
    pop di
    pop cx
    add di, 320
    dec dx
    jnz .fr_row
    pop es
    pop di
    pop dx
    pop cx
    pop bx
    pop ax
    ret

wait_vsync:
    push ax
    push dx
    mov dx, 0x03DA
.wv1:
    in al, dx
    test al, 8
    jnz .wv1
.wv2:
    in al, dx
    test al, 8
    jz .wv2
    pop dx
    pop ax
    ret

; Play PC Speaker tone with PIT divisor AX for 3 frames
play_sfx:
    push ax
    mov al, 0xB6
    out 0x43, al
    pop ax
    out 0x42, al
    mov al, ah
    out 0x42, al
    in al, 0x61
    or al, 0x03
    out 0x61, al
    mov word [sfx_ticks], 3
    ret

spk_off:
    push ax
    in al, 0x61
    and al, 0xFC
    out 0x61, al
    pop ax
    ret

brick_rgb:
    db 63, 14, 14   ; Red
    db 63, 36,  8   ; Orange
    db 63, 58, 10   ; Yellow
    db 16, 58, 22   ; Green
    db 14, 48, 63   ; Cyan
    db 46, 22, 63   ; Violet

hud_txt:      db 'SCORE:', 0
hud_lives:    db 'LIVES:', 0
hud_help:     db 'MOUSE/KEYS SPACE ESC', 0
msg_gameover: db 'GAME OVER! KEY=RETRY ESC=QUIT', 0
msg_win:      db 'YOU WIN! KEY=PLAY ESC=QUIT', 0

has_mouse:   dw 0
last_mx:     dw 160
paddle_x:    dw 138
ball_x:      dw 158
ball_y:      dw 170
ball_vx:     dw 2
ball_vy:     dw -2
ball_stuck:  db 1
fill_col:    db 0
score:       dw 0
lives:       dw 3
bricks_left: dw 60
sfx_ticks:   dw 0
tmp_row:     dw 0
tmp_col:     dw 0
old_int09_off: dw 0
old_int09_seg: dw 0
key_left:    db 0
key_right:   db 0
key_space:   db 0
key_esc:     db 0
bricks:      times 60 db 0
