bits 16
org 0x7c00
    cli
    mov ax, 0x1000
    mov ss, ax
    mov sp, 0xfffe
    mov ds, ax
    mov word [0], 1
    mov word [2], 16
    xor dx, dx
    xor ax, ax
    xor cx, cx
    xor bx, bx
    xor si, si
    xor di, di
again:
    inc si
    jmp short target
    nop
target:
    inc bx
    ; Reuse both halves of one RAM word, then read the new high half.
    add dx, [0]
    add dx, [2]
    mov [2], si
    add dx, [2]
    ; Exceed the compact compiler limit to exercise full translation.
    times 256 inc ax
    dec cx
    jz done
    jmp again
done:
    test di,di
    jnz finish
    ; After 65536 passes, replace INC BX with DEC BX for seven passes.
    mov byte [cs:target], 0x4b
    inc di
    mov cx,7
    jmp again
finish:
    hlt
times 510-($-$$) db 0
dw 0xaa55
