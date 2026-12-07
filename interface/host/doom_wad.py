#!/usr/bin/env python3
"""Put a WAD into the Doom firmware's flash region (teensy/src/doom), over USB serial.

  doom_wad.py doom1.wad              pack it and send it; the Teensy writes it to flash and reboots into Doom
  doom_wad.py doom1.wad --pack OUT   only pack it, into the file OUT (to compare with the C packer)

The Teensy must be running the Doom firmware (pio run -e doom -t upload): it takes the command whatever it is
doing (waiting for a WAD, or in the game). The WAD is not in the repository: use your own doom1.wad (shareware),
doom.wad / doomu.wad, or Freedoom. The region holds 4.75 MB, so the shareware WAD (4.2 MB) fits; registered and
Ultimate Doom (11-12 MB), Doom II (14 MB) and Freedoom (20+ MB) do not.

Packing (same bytes as wadimg_pack in teensy/src/doom/wad_image.c): the lumps in their order, each on an 8-byte
boundary with zero padding, then the directory with the new offsets. Doom reads the lumps in place from the
memory-mapped flash and casts them to structs of shorts and ints, so they must be aligned.

Protocol: 0xA5 'W', u32 size, u32 CRC-32, u32 original size, 32-byte name, then the image. The Teensy erases and
programs as the data arrives (USB flow control paces the sender: about 20-40 s for 4 MB), checks the CRC of what is
in flash, writes the header, answers "@WAD OK ..." and reboots.
"""
import argparse
import struct
import sys
import time
import zlib
from pathlib import Path

ALIGN = 8
REGION_SIZE = 0x607C0000 - 0x60300000 - 4096     # doomgeneric_teensy.cpp WAD_REGION..WAD_REGION_END, less the header


def pack(wad: bytes) -> bytes:
    ident, n, dirofs = struct.unpack_from("<4sii", wad, 0)
    if ident not in (b"IWAD", b"PWAD"):
        sys.exit("not a WAD (no IWAD/PWAD id)")
    if n <= 0 or n > 65534 or dirofs < 0 or dirofs + 16 * n > len(wad):
        sys.exit("bad WAD directory")
    entries = [struct.unpack_from("<ii8s", wad, dirofs + 16 * i) for i in range(n)]
    out = bytearray(16)                     # header (12 bytes), padded
    newdir = []
    for fp, size, name in entries:
        if size < 0 or fp < 0 or fp + size > len(wad):
            sys.exit(f"lump {name.rstrip(bytes(1)).decode(errors='replace')} lies outside the file")
        out += bytes(-len(out) % ALIGN)
        newdir.append(struct.pack("<ii8s", len(out), size, name))
        out += wad[fp:fp + size]
    out += bytes(-len(out) % ALIGN)
    struct.pack_into("<4sii", out, 0, ident, n, len(out))
    out += b"".join(newdir)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wad")
    ap.add_argument("--pack", metavar="OUT", help="write the packed image to OUT and stop")
    ap.add_argument("--port", help="serial port (default: the Teensy, USB 16C0:0483)")
    a = ap.parse_args()

    src = Path(a.wad).read_bytes()
    img = pack(src)
    crc = zlib.crc32(img)
    print(f"{a.wad}: {len(src)} bytes, packed to {len(img)} bytes, CRC {crc:08X}")
    if a.pack:
        Path(a.pack).write_bytes(img)
        return
    if len(img) > REGION_SIZE:
        sys.exit(f"too big: the flash region holds {REGION_SIZE} bytes")

    import serial
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from teensy import find_port
    port = a.port or find_port()
    if not port:
        sys.exit("Teensy not found (USB 16C0:0483): is it plugged in and running the Doom firmware?")
    s = serial.Serial(port, timeout=0.2, write_timeout=60)
    name = Path(a.wad).name.encode()[:31]
    s.write(b"\xA5W" + struct.pack("<III32s", len(img), crc, len(src), name))
    t0 = time.time()
    step = 65536
    for i in range(0, len(img), step):
        s.write(img[i:i + step])
        done = min(i + step, len(img))
        print(f"\r  sent {done >> 10} / {len(img) >> 10} KB  ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    # the answer, among whatever else the firmware prints
    buf = b""
    t1 = time.time()
    while time.time() - t1 < 30:
        buf += s.read(256)
        for line in buf.split(b"\n"):
            if line.startswith(b"@WAD OK") or line.startswith(b"@WAD ERROR"):
                print(line.decode(errors="replace").strip())
                s.close()
                sys.exit(0 if line.startswith(b"@WAD OK") else 1)
    s.close()
    sys.exit("no answer from the Teensy (is it running the Doom firmware?)")


if __name__ == "__main__":
    main()
