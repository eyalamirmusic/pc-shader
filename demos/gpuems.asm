; ============================================================================
; GPUEMS.SYS — Minimal 64-byte DOS Character Device Stub for GPU LIM EMS 4.0
; Registers character device 'EMMXXXX0' for programs using the LIM EMS
; Open-Handle detection method (e.g. Wolfenstein 3D). All EMS memory and
; INT 67h functions run 100% in GPU WebGPU compute shaders!
; ============================================================================
CPU 186
BITS 16
ORG 0x0000

header:
    dd 0xFFFFFFFF               ; Next device driver pointer (-1)
    dw 0x8000                   ; Character device attribute
    dw strategy                 ; Strategy routine offset
    dw interrupt                ; Interrupt routine offset
    db 'EMMXXXX0'               ; Standard LIM EMS device name

req_ptr:
    dd 0                        ; Saved ES:BX request header pointer

strategy:
    mov [cs:req_ptr], bx
    mov [cs:req_ptr + 2], es
    retf

interrupt:
    push bx
    push ds
    lds bx, [cs:req_ptr]
    mov word [bx + 3], 0x0100   ; Status = Done (bit 8), Busy = 0 (Output Ready)
    cmp byte [bx + 2], 0        ; Command 0 = INIT?
    jne .done
    mov word [bx + 14], res_end ; Resident break offset
    mov [bx + 16], cs           ; Resident break segment
.done:
    pop ds
    pop bx
    retf

res_end:
