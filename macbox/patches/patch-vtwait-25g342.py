#!/usr/bin/env python3
"""Patch VtWaitPatch.kext binary with macOS Tahoe 26.7.3 (25G342) VideoToolbox page digest.

Usage (inside macOS guest with EFI mounted on /Volumes/EFI):
    sudo python3 patch-vtwait-25g342.py /Volumes/EFI/EFI/OC/Kexts/VtWaitPatch.kext/Contents/MacOS/VtWaitPatch

Replaces slot #2 at file offset 0x1300 in VtWaitPatch (unsigned x86_64 Mach-O, no LC_CODE_SIGNATURE)
with macOS 26.7.3 (25G342)'s VideoToolbox convert page SHA-256 (page_off=0x15481000 in
dyld_shared_cache_x86_64h). Validates the Mach-O header and full 32-byte original digest, stores
the backup strictly outside the enclosing .kext bundle, validates any existing backup, and writes
atomically via fsync + os.replace.
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

MACHO_64_MAGIC = bytes.fromhex("cffaedfe")
SLOT2_OFFSET = 0x1300
OLD_SLOT2_DIGEST = bytes.fromhex(
    "1b0be51263c69f03d5cd0a2af4d6c44f1b7efdbc8038dbe032810cc541b82a47"
)
NEW_25G342_DIGEST = bytes.fromhex(
    "6974c5ec449c3b240640455766a669be340dc280a23708efa4dc0bf303d335ee"
)


def bundle_guard_root(target_resolved: Path) -> Path:
    for parent in target_resolved.parents:
        if parent.name.endswith(".kext"):
            return parent
    return target_resolved.parent


def is_valid_original(blob: bytes) -> bool:
    return (
        len(blob) >= SLOT2_OFFSET + 32
        and blob[:4] == MACHO_64_MAGIC
        and blob[SLOT2_OFFSET : SLOT2_OFFSET + 32] == OLD_SLOT2_DIGEST
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Path to VtWaitPatch Mach-O binary")
    parser.add_argument(
        "--backup",
        type=Path,
        default=Path.home() / "VtWaitPatch.orig",
        help="Backup path outside the .kext bundle (default: ~/VtWaitPatch.orig)",
    )
    args = parser.parse_args()

    target: Path = args.target
    backup: Path = args.backup

    if not target.is_file():
        print(f"Target not found: {target}", file=sys.stderr)
        return 1

    target_res = target.resolve()
    backup_res = backup.resolve()
    guard_root = bundle_guard_root(target_res)
    if backup_res == guard_root or guard_root in backup_res.parents:
        print(
            f"Refusing to place backup inside kext bundle ({guard_root}): {backup}",
            file=sys.stderr,
        )
        return 2

    data = bytearray(target_res.read_bytes())
    if len(data) < SLOT2_OFFSET + 32 or bytes(data[:4]) != MACHO_64_MAGIC:
        print(
            f"Invalid x86_64 Mach-O binary: {target} (len={len(data)}, magic={data[:4].hex()})",
            file=sys.stderr,
        )
        return 1

    slot = bytes(data[SLOT2_OFFSET : SLOT2_OFFSET + 32])
    if slot == NEW_25G342_DIGEST:
        print(f"Already patched for 25G342: {target}")
        return 0
    if slot != OLD_SLOT2_DIGEST:
        print(
            f"Unexpected digest at 0x{SLOT2_OFFSET:x}: {slot.hex()}\n"
            f"Expected original slot #2 digest: {OLD_SLOT2_DIGEST.hex()}",
            file=sys.stderr,
        )
        return 1

    if backup_res.exists():
        if not backup_res.is_file() or not is_valid_original(backup_res.read_bytes()):
            print(
                f"Existing backup failed integrity check (expected original unpatched VtWaitPatch): {backup}",
                file=sys.stderr,
            )
            return 2
        print(f"Verified existing backup outside bundle: {backup}")
    else:
        backup_res.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_res, backup_res)
        print(f"Backup saved outside bundle to {backup}")

    data[SLOT2_OFFSET : SLOT2_OFFSET + 32] = NEW_25G342_DIGEST
    mode = target_res.stat().st_mode

    fd, tmp_name = tempfile.mkstemp(prefix=".VtWaitPatch.", dir=str(target_res.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        verified = tmp_path.read_bytes()
        if verified[SLOT2_OFFSET : SLOT2_OFFSET + 32] != NEW_25G342_DIGEST:
            raise RuntimeError("Staged binary digest verification failed")
        os.replace(tmp_path, target_res)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"Atomically patched {target} at 0x{SLOT2_OFFSET:x} with 25G342 digest ({NEW_25G342_DIGEST.hex()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
