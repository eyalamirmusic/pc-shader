bits 16
cpu 8086
org 0x7c00
    cli
    mov ax, 0xa000
    mov ds, ax
    mov es, ax
    mov si, 0x103
    mov di, 0x200

    ; Planar VGA, write mode 0, all planes enabled.
    mov dx, 0x3c4
    mov ax, 0x0604
    out dx, ax
    mov ax, 0x0f02
    out dx, ax
    mov dx, 0x3ce
    mov ax, 0x0506
    out dx, ax
    mov ax, 0x0005
    out dx, ax
    mov ax, 0xff08
    out dx, ax
    mov ax, 0x0001
    out dx, ax
    mov ax, 0x0003
    out dx, ax
    mov byte [si], 0xa5
    mov byte [si+1], 0x96
    mov byte [di], 0x33
    mov word [di+1], 0x3333
    mov byte [di+3], 0x33

    ; Give plane 2 distinct data, then enable only planes 0 and 2.
    mov dx, 0x3c4
    mov ax, 0x0402
    out dx, ax
    mov byte [si], 0x5a
    mov ax, 0x0502
    out dx, ax
    mov dx, 0x3ce
    mov ax, 0x0105
    out dx, ax
    mov ax, 0x0004
    out dx, ax

    ; Mode 1 copies all four latched bytes through the plane mask.
    mov cx, 4096
again:
    mov al, [si]
    mov [di], al
    mov word [di+1], 0
    loop again

    cmp al, 0xa5
    jne fail

    ; A split word reads plane 2 and latches the high byte on all planes.
    mov ax, 0x0204
    out dx, ax
    mov ax, 0x0ff0
    and ax, [es:si]
    jz fail
    mov byte [di+4], 0
    cmp ax, 0x0650
    jne fail
    xor ah, [si]
    cmp ax, 0x5c50
    jne fail
    cmp byte [di+4], 0x96
    jne fail

    ; A single backward MOVSB updates both pointers and keeps its latch.
    add di, 3
    std
    movsb
    cld
    mov byte [di+3], 0
    cmp si, 0x102
    jne fail
    sub di, 2
    cmp di, 0x200
    jne fail
    cmp byte [di+5], 0x5a
    jne fail
%macro check_plane 2
    mov ax, (%1 << 8) | 4
    out dx, ax
    cmp byte [di], %2
    jne fail
    cmp word [di+1], %2 * 0x101
    jne fail
    cmp byte [di+3], %2
    jne fail
%endmacro
    check_plane 0, 0xa5
    check_plane 1, 0x33
    check_plane 2, 0x5a
    check_plane 3, 0x33
    mov bx, 0xaaaa
    hlt
fail:
    mov bx, 0xbad
    hlt
times 510-($-$$) db 0
dw 0xaa55
