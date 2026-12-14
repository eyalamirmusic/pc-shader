; ============================================================================
; PAINT.COM — VGA Mode 12h (640x480 16-Color Planar VGA!) Mouse Paint App
; Assemble: nasm -Werror -f bin paint.asm -o PAINT.COM
; Controls: Left-drag to paint, Right-drag to erase, click top palette bar to
;           pick color/size/clear, C = Clear, ESC = Exit to DOS.
; ============================================================================
CPU 186
BITS 16
ORG 0x0100

start:
    ; Enter VGA Mode 12h (640x480 16-color planar VGA!)
    mov ax, 0x0012
    int 0x10

    ; Init Mouse & set range 0..639 x 0..479
    xor ax, ax
    int 0x33
    mov ax, 0x0007
    xor cx, cx
    mov dx, 639
    int 0x33
    mov ax, 0x0008
    xor cx, cx
    mov dx, 479
    int 0x33

    mov byte [cur_col], 14      ; Bright Yellow
    mov word [brush_sz], 4
    call draw_canvas_and_ui

    ; Show GPU-rendered DOS mouse cursor!
    mov ax, 0x0001
    int 0x33

main_loop:
    ; Check keyboard
    mov ah, 0x01
    int 0x16
    jz .no_key
    xor ah, ah
    int 0x16
    cmp al, 27                  ; ESC
    je exit_paint
    cmp al, 'c'
    je .do_clear
    cmp al, 'C'
    je .do_clear
    cmp al, '1'
    je .sz1
    cmp al, '2'
    je .sz2
    cmp al, '3'
    je .sz3
    jmp .no_key
.sz1:
    mov word [brush_sz], 2
    jmp .no_key
.sz2:
    mov word [brush_sz], 4
    jmp .no_key
.sz3:
    mov word [brush_sz], 8
    jmp .no_key
.do_clear:
    call clear_canvas
    call click_beep

.no_key:
    ; Poll mouse
    mov ax, 0x0003
    int 0x33                    ; BX=buttons, CX=x (0..639), DX=y (0..479)
    test bx, 3
    jz .idle

    cmp dx, 28
    jb .toolbar_click

    ; Painting on canvas!
    mov al, [cur_col]
    test bx, 2                  ; Right button = erase to white (15)
    jz .paint_dot
    mov al, 15
.paint_dot:
    call draw_brush
    jmp main_loop

.toolbar_click:
    test bx, 1
    jz .idle
    ; Palette swatches at X = 4 .. 4 + 16*24 = 388
    cmp cx, 4
    jb .idle
    cmp cx, 388
    jb .pick_color
    ; Clear button at X = 560..632
    cmp cx, 560
    jb .chk_sizes
    call clear_canvas
    call click_beep
    jmp .wait_rel
.chk_sizes:
    cmp cx, 400
    jb .idle
    cmp cx, 440
    jb .set_s1
    cmp cx, 480
    jb .set_s2
    cmp cx, 520
    jb .set_s3
    jmp .idle
.set_s1:
    mov word [brush_sz], 2
    call click_beep
    jmp .wait_rel
.set_s2:
    mov word [brush_sz], 5
    call click_beep
    jmp .wait_rel
.set_s3:
    mov word [brush_sz], 10
    call click_beep
    jmp .wait_rel

.pick_color:
    mov ax, cx
    sub ax, 4
    xor dx, dx
    mov si, 24
    div si                      ; AL = color 0..15
    mov [cur_col], al
    call draw_active_swatch
    call click_beep
.wait_rel:
    mov ax, 0x0003
    int 0x33
    test bx, 1
    jnz .wait_rel
    jmp main_loop

.idle:
    hlt
    jmp main_loop

exit_paint:
    mov ax, 0x0002
    int 0x33
    mov ax, 0x0003
    int 0x10
    mov ax, 0x4C00
    int 0x21

; --- Clear drawing area (Y=30..479) to bright white (15) using fast VGA planar fill! ---
clear_canvas:
    push ax
    push cx
    push dx
    push di
    push es
    mov dx, 0x03C4
    mov ax, 0x0F02              ; Enable all 4 planes -> 0xFF = color 15 (White)!
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x0005              ; Write Mode 0
    out dx, ax
    mov ax, 0xFF08              ; Bit Mask 0xFF
    out dx, ax
    mov ax, 0xA000
    mov es, ax
    mov di, 30 * 80             ; Row 30 * 80 bytes/row
    mov cx, (450 * 80) / 2
    mov ax, 0xFFFF
    rep stosw
    pop es
    pop di
    pop dx
    pop cx
    pop ax
    ret

draw_canvas_and_ui:
    ; Gray toolbar background (Y=0..29, color 7 = Light Gray = planes 0,1,2)
    mov dx, 0x03C4
    mov ax, 0x0702
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x0005
    out dx, ax
    mov ax, 0xFF08
    out dx, ax
    mov ax, 0xA000
    mov es, ax
    xor di, di
    mov cx, (29 * 80) / 2
    mov ax, 0xFFFF
    rep stosw

    ; Dark separator line at Y=29
    mov dx, 0x03C4
    mov ax, 0x0F02
    out dx, ax
    mov di, 29 * 80
    mov cx, 40
    xor ax, ax
    rep stosw

    call clear_canvas

    ; Draw 16 color swatches (22x20 px each at X=4+i*24, Y=4)
    xor si, si
.sw_l:
    mov ax, si
    imul ax, ax, 24
    add ax, 4
    mov bx, 4
    mov cx, 20
    mov dx, 20
    mov [rect_col], si
    call vga12_fill_rect
    inc si
    cmp si, 16
    jb .sw_l

    ; Brush size buttons (S, M, L) & Clear box
    mov word [rect_col], 8
    mov ax, 404
    mov bx, 4
    mov cx, 32
    mov dx, 20
    call vga12_fill_rect
    mov ax, 444
    mov bx, 4
    mov cx, 32
    mov dx, 20
    call vga12_fill_rect
    mov ax, 484
    mov bx, 4
    mov cx, 32
    mov dx, 20
    call vga12_fill_rect
    mov word [rect_col], 4      ; Red Clear box
    mov ax, 560
    mov bx, 4
    mov cx, 72
    mov dx, 20
    call vga12_fill_rect

    ; Dot previews inside S / M / L buttons
    mov word [rect_col], 15
    mov ax, 419
    mov bx, 13
    mov cx, 3
    mov dx, 3
    call vga12_fill_rect
    mov ax, 457
    mov bx, 11
    mov cx, 6
    mov dx, 6
    call vga12_fill_rect
    mov ax, 495
    mov bx, 9
    mov cx, 10
    mov dx, 10
    call vga12_fill_rect

    call draw_active_swatch
    ret

draw_active_swatch:
    mov ax, 526
    mov bx, 4
    mov cx, 24
    mov dx, 20
    xor bh, bh
    mov bl, [cur_col]
    mov [rect_col], bx
    mov bx, 4
    call vga12_fill_rect
    ret

; Draw square brush of size [brush_sz] centered at (CX, DX) in color AL
draw_brush:
    push ax
    push bx
    push cx
    push dx
    xor ah, ah
    mov [rect_col], ax
    mov ax, cx
    mov bx, dx
    mov cx, [brush_sz]
    mov dx, cx
    shr cx, 1
    sub ax, cx
    sub bx, cx
    cmp bx, 31
    jge .db_yok
    mov bx, 31
.db_yok:
    mov cx, [brush_sz]
    mov dx, cx
    call vga12_fill_rect
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; Fast Mode 12h pixel rect using VGA Write Mode 2!
; AX=x, BX=y, CX=w, DX=h, [rect_col]=color
vga12_fill_rect:
    push ax
    push bx
    push cx
    push dx
    push si
    push di
    push es
    mov [r_x], ax
    mov [r_y], bx
    mov [r_w], cx
    mov [r_h], dx

    ; Setup VGA Write Mode 2, all 4 planes enabled
    mov dx, 0x03C4
    mov ax, 0x0F02
    out dx, ax
    mov dx, 0x03CE
    mov ax, 0x0205
    out dx, ax
    mov ax, 0xA000
    mov es, ax

    mov si, [r_h]
.vr_y:
    mov ax, [r_y]
    cmp ax, 480
    jae .vr_nexty
    imul ax, ax, 80
    mov [r_rowoff], ax

    mov cx, [r_w]
    mov bx, [r_x]
.vr_x:
    cmp bx, 640
    jae .vr_nextx
    mov di, bx
    shr di, 3
    add di, [r_rowoff]
    push cx
    mov cl, bl
    and cl, 7
    mov ah, 0x80
    shr ah, cl
    mov dx, 0x03CE
    mov al, 0x08
    out dx, ax
    mov al, [es:di]             ; Load VGA latches
    mov al, [rect_col]
    mov [es:di], al             ; Write Mode 2
    pop cx
.vr_nextx:
    inc bx
    loop .vr_x
.vr_nexty:
    inc word [r_y]
    dec si
    jnz .vr_y

    ; Restore GC[5]=0, GC[8]=0xFF
    mov dx, 0x03CE
    mov ax, 0x0005
    out dx, ax
    mov ax, 0xFF08
    out dx, ax

    pop es
    pop di
    pop si
    pop dx
    pop cx
    pop bx
    pop ax
    ret

click_beep:
    push ax
    push cx
    mov al, 0xB6
    out 0x43, al
    mov ax, 900
    out 0x42, al
    mov al, ah
    out 0x42, al
    in al, 0x61
    or al, 0x03
    out 0x61, al
    mov cx, 6000
.cb_l:
    loop .cb_l
    in al, 0x61
    and al, 0xFC
    out 0x61, al
    pop cx
    pop ax
    ret

cur_col:  db 14
brush_sz: dw 4
rect_col: dw 0
r_x:      dw 0
r_y:      dw 0
r_w:      dw 0
r_h:      dw 0
r_rowoff: dw 0
