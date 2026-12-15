#!/usr/bin/env python3
"""
Builds the default GPU-PC disk images:
  1. disks/freedos.img — Official FreeDOS 1.4 Floppy Edition (1.44 MB FAT12)
     with fast-boot FDCONFIG.SYS / FDAUTO.BAT and included DOS demos:
     CPUTEST.COM, BREAKOUT.COM, PAINT.COM, PIANO.COM.
  2. disks/hdd.img     — 16 MB partitioned MBR + FAT16 hard disk (Drive C:)
     with a README.TXT file so FreeDOS mounts C: immediately on boot.
"""

import os
import struct
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DEMOS_DIR = os.path.join(ROOT_DIR, "demos")

FREEDOS_SRC_CANDIDATES = [
    "/tmp/fd14/144m/x86BOOT.img",
    os.path.join(SCRIPT_DIR, "freedos_orig.img"),
    os.path.join(SCRIPT_DIR, "freedos.img"),
]

KEEN4_DIR = os.path.join(SCRIPT_DIR, "keen4")
WOLF3D_DIR = os.path.join(SCRIPT_DIR, "wolf3d")

FDCONFIG_SYS = (
    "!LASTDRIVE=E\r\n"
    "!BUFFERS=6\r\n"
    "!FILES=16\r\n"
    "!STACKS=0,0\r\n"
    "DEVICE=\\GPUEMS.SYS\r\n"
    "SHELL=\\FREEDOS\\BIN\\COMMAND.COM \\FREEDOS\\BIN /E:512 /P=\\FDAUTO.BAT\r\n"
).encode("ascii")

KEEN_BAT = (
    "@echo off\r\n"
    "C:\r\n"
    "cd \\KEEN4\r\n"
    "KEEN4E.EXE\r\n"
    "A:\r\n"
).encode("ascii")

WOLF_BAT = (
    "@echo off\r\n"
    "C:\r\n"
    "cd \\WOLF3D\r\n"
    "WOLF3D.EXE\r\n"
    "A:\r\n"
).encode("ascii")

FDAUTO_BAT = (
    "@echo off\r\n"
    "SET DOSDRV=A:\r\n"
    "SET DOSDIR=A:\\FREEDOS\r\n"
    "SET LANG=EN\r\n"
    "SET PATH=A:\\;A:\\FREEDOS\\BIN;C:\\KEEN4;C:\\WOLF3D\r\n"
    "SET DIRCMD=/OGN /Y\r\n"
    "PROMPT $P$G\r\n"
    "GPUMOUSE\r\n"
    "echo.\r\n"
    "echo ===================================================================\r\n"
    "echo  GPU-PC 8086/VGA  --  FreeDOS 1.4 running 100%% inside GPU Shaders\r\n"
    "echo ===================================================================\r\n"
    "echo  Ready to play (type name + Enter):\r\n"
    "echo    WOLF      - Wolfenstein 3D v1.4 (Shareware VGA 3D FPS)\r\n"
    "echo    KEEN      - Commander Keen 4: Secret of the Oracle (Shareware EGA)\r\n"
    "echo    BREAKOUT  - VGA 320x200x256 (Mode 13h) game + mouse/kbd + SFX\r\n"
    "echo    PAINT     - VGA 640x480x16  (Mode 12h) mouse paint program\r\n"
    "echo    PIANO     - Interactive PC Speaker piano (keys A-K, Z-M)\r\n"
    "echo    CPUTEST   - 8086/VGA/PIT/PIC/Speaker/Mouse self-test suite\r\n"
    "echo  Drive C: is a 16 MB FAT16 HDD (C:\\WOLF3D, C:\\KEEN4). Drop .IMG!\r\n"
    "echo ===================================================================\r\n"
    "echo.\r\n"
).encode("ascii")

HDD_README = (
    "GPU-PC 16 MB FAT16 Hard Disk (Drive C:)\r\n"
    "=======================================\r\n"
    "Pre-installed software:\r\n"
    "  C:\\WOLF3D\\WOLF3D.EXE -- Wolfenstein 3D v1.4 (Shareware)\r\n"
    "                          Type WOLF from A:\\> or run C:\\WOLF3D\\WOLF3D.EXE.\r\n"
    "  C:\\KEEN4\\KEEN4E.EXE  -- Commander Keen 4: Secret of the Oracle (Shareware)\r\n"
    "                          Type KEEN from A:\\> or run C:\\KEEN4\\KEEN4E.EXE.\r\n"
    "You can also copy files here from A:, install DOS applications or\r\n"
    "Windows 1.x / 2.x / 3.0 (Real Mode), and click 'Save C:' in the\r\n"
    "toolbar to download the modified hard disk image from GPU memory.\r\n"
).encode("ascii")


def encode_83(filename):
    base, ext = (filename.upper().split(".", 1) + [""])[:2]
    return base.ljust(8)[:8].encode("ascii") + ext.ljust(3)[:3].encode("ascii")


class Fat12Image:
    def __init__(self, data: bytearray):
        self.data = data
        (
            self.bps,
            self.spc,
            self.rsv,
            self.nfats,
            self.nroot,
            self.tot16,
            self.media,
            self.spf,
        ) = struct.unpack_from("<HBHBHHBH", data, 11)
        self.fat_off = self.rsv * self.bps
        self.root_off = (self.rsv + self.nfats * self.spf) * self.bps
        self.data_off = self.root_off + self.nroot * 32
        self.cluster_bytes = self.spc * self.bps
        data_sectors = self.tot16 - (self.rsv + self.nfats * self.spf + (self.nroot * 32) // self.bps)
        self.max_cluster = data_sectors // self.spc + 1

    def get_fat(self, c):
        off = self.fat_off + (c * 3) // 2
        val = struct.unpack_from("<H", self.data, off)[0]
        return (val >> 4) if (c & 1) else (val & 0xFFF)

    def set_fat(self, c, val):
        val &= 0xFFF
        for f in range(self.nfats):
            off = self.fat_off + f * self.spf * self.bps + (c * 3) // 2
            cur = struct.unpack_from("<H", self.data, off)[0]
            if c & 1:
                cur = (cur & 0x000F) | (val << 4)
            else:
                cur = (cur & 0xF000) | val
            struct.pack_into("<H", self.data, off, cur)

    def free_chain(self, start_cluster):
        c = start_cluster
        while 2 <= c < 0xFF8:
            nxt = self.get_fat(c)
            self.set_fat(c, 0)
            c = nxt

    def alloc_clusters(self, count):
        allocated = []
        for c in range(2, self.max_cluster + 1):
            if self.get_fat(c) == 0:
                allocated.append(c)
                if len(allocated) == count:
                    break
        if len(allocated) < count:
            raise RuntimeError(f"Not enough free clusters in FAT12 image (needed {count})")
        for i, c in enumerate(allocated):
            self.set_fat(c, allocated[i + 1] if i + 1 < count else 0xFFF)
        return allocated

    def write_root_file(self, name83_str, content: bytes):
        name83 = encode_83(name83_str)
        existing_slot = None
        free_slot = None
        for i in range(self.nroot):
            off = self.root_off + i * 32
            first = self.data[off]
            if first == 0x00:
                if free_slot is None:
                    free_slot = i
                break
            if first == 0xE5:
                if free_slot is None:
                    free_slot = i
                continue
            if self.data[off : off + 11] == name83:
                existing_slot = i
                break

        if existing_slot is not None:
            off = self.root_off + existing_slot * 32
            old_clus = struct.unpack_from("<H", self.data, off + 26)[0]
            if old_clus >= 2:
                self.free_chain(old_clus)
            slot = existing_slot
        else:
            if free_slot is None:
                raise RuntimeError("Root directory is full")
            slot = free_slot

        if len(content) == 0:
            first_clus = 0
        else:
            n_clus = (len(content) + self.cluster_bytes - 1) // self.cluster_bytes
            chain = self.alloc_clusters(n_clus)
            first_clus = chain[0]
            for idx, c in enumerate(chain):
                chunk = content[idx * self.cluster_bytes : (idx + 1) * self.cluster_bytes]
                c_off = self.data_off + (c - 2) * self.cluster_bytes
                self.data[c_off : c_off + self.cluster_bytes] = b"\x00" * self.cluster_bytes
                self.data[c_off : c_off + len(chunk)] = chunk

        off = self.root_off + slot * 32
        # FAT timestamp: 2025-04-05 12:00:00
        ftime = (12 << 11) | (0 << 5) | 0
        fdate = ((2025 - 1980) << 9) | (4 << 5) | 5
        entry = struct.pack(
            "<11sBBBHHHHHHHI",
            name83,
            0x20,  # Archive attribute
            0,     # NTRes
            0,     # CrtTimeTenth
            ftime,
            fdate,
            fdate,
            0,
            ftime,
            fdate,
            first_clus,
            len(content),
        )
        assert len(entry) == 32
        self.data[off : off + 32] = entry


def build_freedos_floppy():
    src = None
    for cand in FREEDOS_SRC_CANDIDATES:
        if os.path.exists(cand):
            src = cand
            break
    if src is None:
        raise FileNotFoundError(
            f"Could not find official FreeDOS 1.4 x86BOOT.img in {FREEDOS_SRC_CANDIDATES}"
        )

    img = Fat12Image(bytearray(open(src, "rb").read()))
    img.write_root_file("FDCONFIG.SYS", FDCONFIG_SYS)
    img.write_root_file("FDAUTO.BAT", FDAUTO_BAT)
    img.write_root_file("KEEN.BAT", KEEN_BAT)
    img.write_root_file("WOLF.BAT", WOLF_BAT)

    for com in ["GPUEMS.SYS", "GPUMOUSE.COM", "CPUTEST.COM", "BREAKOUT.COM", "PAINT.COM", "PIANO.COM"]:
        path = os.path.join(DEMOS_DIR, com)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing assembled demo: {path}")
        img.write_root_file(com, open(path, "rb").read())

    out_path = os.path.join(SCRIPT_DIR, "freedos.img")
    with open(out_path, "wb") as f:
        f.write(img.data)
    print(f"Built {out_path} ({len(img.data)} bytes) from {src}")


def build_hdd_image():
    # 16 MB HDD: 32 cylinders x 16 heads x 63 sectors = 32,256 sectors (16,515,072 bytes)
    cyls, heads, spt = 32, 16, 63
    total_sectors = cyls * heads * spt  # 32,256 sectors = 16,515,072 bytes (< 16 MB)
    part_start = 63                     # Track 0, Head 1, Sector 1
    part_sectors = total_sectors - part_start  # 32,193 sectors (~15.72 MB)

    img = bytearray(total_sectors * 512)

    # ---- Sector 0: MBR with Partition 1 (FAT16, type 0x04) ----
    start_c, start_h, start_s = 0, 1, 1
    end_lba = total_sectors - 1
    end_c = end_lba // (heads * spt)
    end_h = (end_lba // spt) % heads
    end_s = (end_lba % spt) + 1

    def pack_chs(c, h, s):
        return bytes([h & 0xFF, (s & 0x3F) | ((c >> 2) & 0xC0), c & 0xFF])

    part_entry = (
        bytes([0x80])  # Bootable/active flag
        + pack_chs(start_c, start_h, start_s)
        + bytes([0x04])  # FAT16 < 32 MB
        + pack_chs(end_c, end_h, end_s)
        + struct.pack("<II", part_start, part_sectors)
    )
    img[446:462] = part_entry
    img[510:512] = b"\x55\xAA"

    # ---- Partition 1 VBR (FAT16) at LBA 63 ----
    bps = 512
    spc = 4             # 2 KB clusters (~8000 clusters -> clean FAT16!)
    cluster_bytes = spc * bps
    rsv = 1
    nfats = 2
    nroot = 512         # 32 root directory sectors
    root_secs = (nroot * 32) // bps
    est_clusters = (part_sectors - rsv - root_secs) // spc
    spf = ((est_clusters + 2) * 2 + bps - 1) // bps  # ~32 sectors

    vbr = bytearray(512)
    vbr[0:3] = b"\xEB\x3C\x90"
    vbr[3:11] = b"GPUPC1.0"
    struct.pack_into(
        "<HBHBHHBHHHII",
        vbr,
        11,
        bps,
        spc,
        rsv,
        nfats,
        nroot,
        part_sectors,  # Fits in 16-bit (< 65536)
        0xF8,          # Fixed disk media descriptor
        spf,
        spt,
        heads,
        part_start,
        0,
    )
    vbr[36] = 0x80      # Drive number
    vbr[38] = 0x29      # Extended boot signature
    struct.pack_into("<I", vbr, 39, 0x20250405)  # Volume serial
    vbr[43:54] = b"GPUPC-HDD  "
    vbr[54:62] = b"FAT16   "
    vbr[510:512] = b"\x55\xAA"

    part_off = part_start * 512
    img[part_off : part_off + 512] = vbr

    # ---- FAT16 Tables + Allocator ----
    fat1_off = part_off + rsv * 512
    fat2_off = fat1_off + spf * 512
    root_off = fat2_off + spf * 512
    data_off = root_off + root_secs * 512

    def set_fat16(c, val):
        for foff in (fat1_off, fat2_off):
            struct.pack_into("<H", img, foff + c * 2, val & 0xFFFF)

    set_fat16(0, 0xFFF8)
    set_fat16(1, 0xFFFF)
    next_clus = [2]

    def alloc_fat16_chain(content: bytes) -> int:
        if len(content) == 0:
            return 0
        n_clus = (len(content) + cluster_bytes - 1) // cluster_bytes
        first = next_clus[0]
        for i in range(n_clus):
            c = first + i
            set_fat16(c, c + 1 if i + 1 < n_clus else 0xFFFF)
            chunk = content[i * cluster_bytes : (i + 1) * cluster_bytes]
            c_off = data_off + (c - 2) * cluster_bytes
            img[c_off : c_off + len(chunk)] = chunk
        next_clus[0] = first + n_clus
        return first

    ftime = (12 << 11) | (0 << 5) | 0
    fdate = ((2025 - 1980) << 9) | (4 << 5) | 5

    def make_dir_entry(name83: bytes, attr: int, first_clus: int, size: int) -> bytes:
        ent = struct.pack(
            "<11sBBBHHHHHHHI",
            name83, attr, 0, 0, ftime, fdate, fdate, 0, ftime, fdate, first_clus, size,
        )
        assert len(ent) == 32
        return ent

    root_entries = []
    root_entries.append(make_dir_entry(b"GPUPC-HDD  ", 0x08, 0, 0))
    readme_clus = alloc_fat16_chain(HDD_README)
    root_entries.append(make_dir_entry(encode_83("README.TXT"), 0x20, readme_clus, len(HDD_README)))

    # Populate C:\KEEN4\ and C:\WOLF3D\ subdirectories
    for dos_dir_name, host_dir in [("KEEN4", KEEN4_DIR), ("WOLF3D", WOLF3D_DIR)]:
        if not os.path.isdir(host_dir):
            continue
        dir_files = sorted(
            f for f in os.listdir(host_dir)
            if os.path.isfile(os.path.join(host_dir, f))
        )
        dir_entries = [None, None]
        for fname in dir_files:
            content = open(os.path.join(host_dir, fname), "rb").read()
            fclus = alloc_fat16_chain(content)
            dir_entries.append(make_dir_entry(encode_83(fname), 0x20, fclus, len(content)))

        dir_first_clus = next_clus[0]
        dir_entries[0] = make_dir_entry(b".          ", 0x10, dir_first_clus, 0)
        dir_entries[1] = make_dir_entry(b"..         ", 0x10, 0, 0)
        dir_blob = b"".join(dir_entries)
        alloc_fat16_chain(dir_blob)
        root_entries.append(make_dir_entry(encode_83(dos_dir_name), 0x10, dir_first_clus, 0))
        print(f"Installed C:\\{dos_dir_name}\\ ({len(dir_files)} files) into FAT16 HDD")

    for idx, ent in enumerate(root_entries):
        img[root_off + idx * 32 : root_off + (idx + 1) * 32] = ent

    assert len(img) == total_sectors * 512

    out_path = os.path.join(SCRIPT_DIR, "hdd.img")
    with open(out_path, "wb") as f:
        f.write(img)
    print(f"Built {out_path} ({len(img)} bytes, {cyls}x{heads}x{spt} FAT16, used {next_clus[0]-2} clusters)")


if __name__ == "__main__":
    build_freedos_floppy()
    build_hdd_image()
