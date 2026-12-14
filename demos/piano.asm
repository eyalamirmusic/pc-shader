; ============================================================================
; PIANO.COM — Interactive PC Speaker Synthesizer & Chiptune Player
; Assemble: nasm -Werror -f bin piano.asm -o PIANO.COM
; Controls: Z S X D C V G B H N J M (C4..B4), Q 2 W 3 E R 5 T 6 Y 7 U (C5..B5)
;           1 = Ode to Joy, 2 = Retro Arcade Fanfare, Space = Stop, ESC = Exit
; ============================================================================
CPU 186
BITS 16
ORG 0x0100

start:
    mov ax, 0x0003
    int 0x10

    mov dx, ui_text
    mov ah, 0x09
    int 0x21

.loop:
    xor ah, ah
    int 0x16
    cmp al, 27                  ; ESC
    je .exit
    cmp al, ' '
    je .stop_sound
    cmp al, '1'
    je .play_ode
    cmp al, '2'
    je .play_fanfare

    ; Convert uppercase to lowercase
    cmp al, 'A'
    jb .search
    cmp al, 'Z'
    ja .search
    add al, 32

.search:
    mov si, key_table
.s_loop:
    mov bl, [si]
    test bl, bl
    jz .loop
    cmp bl, al
    je .found_note
    add si, 3
    jmp .s_loop

.found_note:
    mov ax, [si+1]
    mov cx, 4                   ; ~220ms note
    call play_note
    jmp .loop

.stop_sound:
    call spk_off
    jmp .loop

.play_ode:
    mov si, song_ode
    call play_song
    jmp .loop

.play_fanfare:
    mov si, song_fanfare
    call play_song
    jmp .loop

.exit:
    call spk_off
    mov ax, 0x4C00
    int 0x21

; Play melody table at DS:SI (pairs of dw divisor, dw ticks; divisor=0 ends)
play_song:
    push ax
    push cx
    push si
.ps_l:
    mov ax, [si]
    test ax, ax
    jz .ps_done
    mov cx, [si+2]
    add si, 4
    cmp ax, 1                   ; Rest
    je .ps_rest
    call play_note
    jmp .ps_l
.ps_rest:
    call spk_off
    call wait_ticks
    jmp .ps_l
.ps_done:
    call spk_off
    pop si
    pop cx
    pop ax
    ret

; Play PIT divisor AX for CX ticks (18.2 Hz)
play_note:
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
    call wait_ticks
    call spk_off
    ret

wait_ticks:
    push ax
    push bx
    push es
    mov ax, 0x0040
    mov es, ax
    mov bx, [es:0x6C]
    add bx, cx
.wt_l:
    hlt
    cmp [es:0x6C], bx
    jb .wt_l
    pop es
    pop bx
    pop ax
    ret

spk_off:
    push ax
    in al, 0x61
    and al, 0xFC
    out 0x61, al
    pop ax
    ret

; PIT Divisors (1193182 / Hz)
C4  equ 4560
CS4 equ 4304
D4  equ 4063
DS4 equ 3835
E4  equ 3620
F4  equ 3416
FS4 equ 3225
G4  equ 3044
GS4 equ 2873
A4  equ 2712
AS4 equ 2560
B4  equ 2416
C5  equ 2280
CS5 equ 2152
D5  equ 2031
DS5 equ 1917
E5  equ 1810
F5  equ 1708
FS5 equ 1612
G5  equ 1522
GS5 equ 1436
A5  equ 1356
AS5 equ 1280
B5  equ 1208
C6  equ 1140

key_table:
    db 'z'
    dw C4
    db 's'
    dw CS4
    db 'x'
    dw D4
    db 'd'
    dw DS4
    db 'c'
    dw E4
    db 'v'
    dw F4
    db 'g'
    dw FS4
    db 'b'
    dw G4
    db 'h'
    dw GS4
    db 'n'
    dw A4
    db 'j'
    dw AS4
    db 'm'
    dw B4
    db 'q'
    dw C5
    db '2'
    dw CS5
    db 'w'
    dw D5
    db '3'
    dw DS5
    db 'e'
    dw E5
    db 'r'
    dw F5
    db '5'
    dw FS5
    db 't'
    dw G5
    db '6'
    dw GS5
    db 'y'
    dw A5
    db '7'
    dw AS5
    db 'u'
    dw B5
    db 0

song_ode:
    dw E4,5, E4,5, F4,5, G4,5, G4,5, F4,5, E4,5, D4,5
    dw C4,5, C4,5, D4,5, E4,5, E4,7, D4,3, D4,9, 1,2
    dw E4,5, E4,5, F4,5, G4,5, G4,5, F4,5, E4,5, D4,5
    dw C4,5, C4,5, D4,5, E4,5, D4,7, C4,3, C4,9, 0,0

song_fanfare:
    dw C5,3, E5,3, G5,3, C6,6, G5,3, C6,9, 0,0

ui_text:
    db '======================================================================', 13, 10
    db '        GPU-PC 8253 PIT PC SPEAKER SYNTHESIZER (100% GPU AUDIO)       ', 13, 10
    db '======================================================================', 13, 10, 13, 10
    db '  Octave 5:  | |2| |3| | | |5| |6| |7| |', 13, 10
    db '             |Q| |W| |E|R| |T| |Y| |U| |', 13, 10, 13, 10
    db '  Octave 4:  | |S| |D| | | |G| |H| |J| |', 13, 10
    db '             |Z| |X| |C|V| |B| |N| |M| |', 13, 10, 13, 10
    db '  [1] Play Ode to Joy     [2] Play Retro Fanfare     [ESC] Exit', 13, 10, '$'
