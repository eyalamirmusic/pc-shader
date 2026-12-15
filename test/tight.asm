bits 16
org 0x7c00
    cli
    mov ax, 0x1000
    mov ss, ax
    mov sp, 0xfffe
    mov ds, ax
    mov word [0], 1
    mov word [2], 16
    xor cx, cx
    xor bx, bx
    xor si, si
    xor di, di
    xor dx, dx
again:
    mov ax, [0]
    inc ax
    mov bp, ax
    add bx, ax
    xor di, ax
    inc dx
    add si, di
    times 5 add si, [0]
    dec cx
    jnz again
    dec word [2]
    jg again
    js done
    ; A partial pass makes every accumulated result observable.
    mov cx, 17
    jmp again
done:
    hlt
times 510-($-$$) db 0
dw 0xaa55
