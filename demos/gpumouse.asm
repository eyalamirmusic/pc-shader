; ============================================================================
; GPUMOUSE.COM — Zero-RAM INT 33h Mouse Vector Activator for FreeDOS
; Assemble: nasm -Werror -f bin gpumouse.asm -o GPUMOUSE.COM
; Re-binds INT 33h to the GPU-PC BIOS ROM handler at F000:FF00 after FreeDOS
; initializes IVT 20h..3Fh. Consumes 0 bytes of conventional DOS memory!
; ============================================================================
CPU 186
BITS 16
ORG 0x0100

    mov ax, 0xF000
    mov ds, ax
    mov dx, 0xFF00
    mov ax, 0x2533
    int 0x21
    mov ax, 0x4C00
    int 0x21
