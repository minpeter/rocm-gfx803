#!/usr/bin/env python3
"""Patch VtWaitPatch.kext binary with macOS Tahoe 26.7.3 (25G342) VideoToolbox page digest.

Usage (inside macOS guest with EFI mounted on /Volumes/EFI):
    sudo python3 patch-vtwait-25g342.py /Volumes/EFI/EFI/OC/Kexts/VtWaitPatch.kext/Contents/MacOS/VtWaitPatch

Replaces slot #2 (25G76 digest at file offset 0x1300) with 25G342's VideoToolbox convert page
SHA-256 (page_off=0x15481000 in dyld_shared_cache_x86_64h). VtWaitPatch has no LC_CODE_SIGNATURE.
"""
import shutil
import sys
from pathlib import Path

OLD_25G76_PREFIX = bytes.fromhex("1b0be512")
NEW_25G342_DIGEST = bytes.fromhex(
    "6974c5ec449c3b240640455766a669be340dc280a23708efa4dc0bf303d335ee"
)
SLOT2_OFFSET = 0x1300


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path-to-VtWaitPatch-binary>", file=sys.stderr)
        return 2

    target = Path(sys.argv[1])
    data = bytearray(target.read_bytes())

    slot = bytes(data[SLOT2_OFFSET : SLOT2_OFFSET + 32])
    if slot == NEW_25G342_DIGEST:
        print(f"Already patched for 25G342: {target}")
        return 0
    if not slot.startswith(OLD_25G76_PREFIX):
        print(
            f"Unexpected bytes at 0x{SLOT2_OFFSET:x}: {slot.hex()} "
            f"(expected prefix {OLD_25G76_PREFIX.hex()})",
            file=sys.stderr,
        )
        return 1

    backup = target.with_suffix(".orig")
    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"Backup saved to {backup}")

    data[SLOT2_OFFSET : SLOT2_OFFSET + 32] = NEW_25G342_DIGEST
    target.write_bytes(data)
    print(f"Patched {target} at 0x{SLOT2_OFFSET:x} with 25G342 digest ({NEW_25G342_DIGEST.hex()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
