bits 16
org 0x7c00
    cli
    cld
    mov ax, 0x1000
    mov ss, ax
    mov sp, 0xfffe
    mov ax, 0xd000
    mov es, ax
    mov ax, 0x4300
    mov bx, 2
    int 0x67
    test ah, ah
    jnz fail

    ; Alternate pages through slot 0. Check every word before overwriting it.
    xor si, si
again:
    mov bx, si
    and bx, 1
    call map
    cmp si, 2
    jb fill
    mov ax, si
    sub ax, 2
    call check
fill:
    mov ax, si
    xor di, di
    mov cx, 8192
    rep stosw
    inc si
    cmp si, 16
    jb again

    mov bx, 0xffff
    call map
    xor bx, bx
    call map
    mov ax, 14
    call check
    mov bx, 1
    call map
    mov ax, 15
    call check
    mov bx, 0xaaaa
    hlt

map:
    mov ax, 0x4400
    int 0x67
    test ah, ah
    jnz fail
    ret

check:
    xor di, di
    mov cx, 8192
    repe scasw
    jne fail
    ret

fail:
    mov bx, 0xbad
    hlt
times 510-($-$$) db 0
dw 0xaa55
