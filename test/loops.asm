bits 16
org 0x7c00
    cli
    cld
    xor ax, ax
    mov ss, ax
    mov sp, 0x7f80
    mov ax, 0x200
    mov ds, ax
    mov ax, 0x100
    mov es, ax
    mov word [0], 0x1234
    xor cx, cx
    mov dx, 4
align 2
repeat_loop:
    push cx
patch:
    mov bx, 0xffff
    test dx, dx
    jz done
    call copy
    pop cx
    cmp word [4], 0x1234
    jne fail
    loop repeat_loop
    dec dx
    jnz repeat_loop
    cmp sp, 0x7f80
    jne fail
    ; Reuse the hot PUSH to overwrite the next instruction's immediate.
    mov sp, patch+3
    mov cx, 0x3412
    jmp repeat_loop
fail:
    mov bx, 0xbad
done:
    hlt
copy:
    ; Forward overlap must propagate the first word to both destinations.
    mov word [2], 0xabcd
    xor si, si
    mov di, 0x1002
    mov cx, 4
    rep movsb
    ret
times 510-($-$$) db 0
dw 0xaa55
