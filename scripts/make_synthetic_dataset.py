#!/usr/bin/env python3
"""Generates SYNTHETIC RGB TIFF images for smoke tests.

These images are computer-generated gradients and patterns (no photographs).
They exist only so the program and the tests can be exercised without
downloading the real dataset. Do not present them as the demo dataset.

Uses only the Python standard library; writes uncompressed 8-bit RGB TIFFs.

Usage: make_synthetic_dataset.py OUTPUT_DIR [COUNT] [WIDTH] [HEIGHT]
"""

import os
import struct
import sys


def write_rgb_tiff(path, width, height, rgb_bytes):
    """Writes a baseline, uncompressed, little-endian RGB TIFF."""
    assert len(rgb_bytes) == width * height * 3
    entries = 12
    ifd_offset = 8
    ifd_size = 2 + entries * 12 + 4
    bits_offset = ifd_offset + ifd_size  # 3 x SHORT = 6 bytes
    data_offset = bits_offset + 6
    tags = [  # (tag, type, count, value); type 3 = SHORT, 4 = LONG
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 3, bits_offset),
        (259, 3, 1, 1),  # No compression.
        (262, 3, 1, 2),  # RGB.
        (273, 4, 1, data_offset),
        (274, 3, 1, 1),  # Top-left orientation.
        (277, 3, 1, 3),
        (278, 4, 1, height),
        (279, 4, 1, len(rgb_bytes)),
        (284, 3, 1, 1),  # Chunky.
        (296, 3, 1, 1),  # No resolution unit.
    ]
    assert len(tags) == entries
    tags.sort()
    with open(path, "wb") as f:
        f.write(b"II*\x00" + struct.pack("<I", ifd_offset))
        f.write(struct.pack("<H", entries))
        for tag, typ, count, value in tags:
            if typ == 3 and count == 1:
                f.write(struct.pack("<HHIHH", tag, typ, count, value, 0))
            else:
                f.write(struct.pack("<HHII", tag, typ, count, value))
        f.write(struct.pack("<I", 0))
        f.write(struct.pack("<HHH", 8, 8, 8))
        f.write(rgb_bytes)


def make_image(index, width, height):
    """Deterministic pattern: gradients plus index-dependent stripes."""
    data = bytearray(width * height * 3)
    pos = 0
    for y in range(height):
        for x in range(width):
            r = (x * 255) // max(width - 1, 1)
            g = (y * 255) // max(height - 1, 1)
            b = ((x + y) * (index + 3)) % 256
            if (x // 16 + y // 16) % 2 == 0:
                r, g, b = 255 - r, 255 - g, 255 - b
            data[pos] = r
            data[pos + 1] = g
            data[pos + 2] = b
            pos += 3
    return bytes(data)


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 1
    out_dir = argv[1]
    count = int(argv[2]) if len(argv) > 2 else 10
    width = int(argv[3]) if len(argv) > 3 else 256
    height = int(argv[4]) if len(argv) > 4 else 256
    os.makedirs(out_dir, exist_ok=True)
    for i in range(count):
        path = os.path.join(out_dir, "synthetic_%04d.tif" % i)
        write_rgb_tiff(path, width, height, make_image(i, width, height))
    print("Wrote %d synthetic %dx%d TIFF image(s) to %s"
          % (count, width, height, out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
